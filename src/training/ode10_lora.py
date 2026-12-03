"""End-to-end 10-step differentiable ODE rollout for SmolVLA Cross-Attention LoRA.

Key design choices verified empirically on frozen-VLM SmolVLA 450M + ``lerobot/metaworld_mt50``:
  1. Freeze 100% of VLM weights and precompute frozen VLM KV cache once per observation chunk.
  2. Differentiate through all 10 rectified-flow Euler steps using ``torch.utils.checkpoint``
     against uniform 50-step SmoothL1 action supervision (avoids 1-step CFM variance & exposure bias).
  3. Cache LoRA-adapted ``K, V`` outside the 10-step ODE loop (bit-exact forward & gradient parity).
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from src.adapters.cross_attn_lora import SmolVLACrossAttnLoRA


def compute_uniform_smoothl1(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_act: torch.Tensor,
    action_dim: int = 4,
    beta: float = 0.06,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniform 50-step SmoothL1 loss over valid action timesteps."""
    el = F.smooth_l1_loss(
        pred[:, :, :action_dim],
        target[:, :, :action_dim],
        beta=beta,
        reduction="none",
    ).mean(dim=-1)
    w = valid_act.to(torch.float32)
    per_sample = (el * w).sum(dim=-1) / w.sum(dim=-1).clamp_min(1.0)
    return per_sample.mean(), per_sample


def precompute_kv_with_lora(
    lm_expert: nn.Module,
    lora: SmolVLACrossAttnLoRA,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    n_heads: int = 15,
    n_kv_heads: int = 5,
    head_dim: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project frozen VLM KV cache once outside the 10-step ODE loop.

    When ``lora.mode == "qk"``, ``V`` projections require no gradients (strictly dV=0).
    """
    B, n_layers, P, _ = k_all.shape
    num_kv_groups = n_heads // n_kv_heads
    k_list, v_list = [], []

    for l in range(n_layers):
        sa = lm_expert.layers[l].self_attn
        k_in = k_all[:, l].to(dtype=sa.k_proj.weight.dtype)
        k = lora.apply_proj(k_in, sa.k_proj, "k", l).view(B, P, n_kv_heads, head_dim)
        k_exp = (
            k[:, :, :, None, :]
            .expand(B, P, n_kv_heads, num_kv_groups, head_dim)
            .reshape(B, P, n_heads, head_dim)
        )
        k_list.append(k_exp.float().transpose(1, 2).transpose(2, 3))

        v_in = v_all[:, l].to(dtype=sa.v_proj.weight.dtype)
        if "v" in lora.target_projs:
            v = lora.apply_proj(v_in, sa.v_proj, "v", l).view(B, P, n_kv_heads, head_dim)
        else:
            with torch.no_grad():
                v = sa.v_proj(v_in).view(B, P, n_kv_heads, head_dim)
        v_exp = (
            v[:, :, :, None, :]
            .expand(B, P, n_kv_heads, num_kv_groups, head_dim)
            .reshape(B, P, n_heads, head_dim)
        )
        v_list.append(v_exp.permute(0, 2, 1, 3))

    return torch.stack(k_list, dim=0), torch.stack(v_list, dim=0)


def denoise_step_cached(
    smolvla_model: nn.Module,
    apply_rope_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    lora: SmolVLACrossAttnLoRA,
    prefix_pad_masks: torch.Tensor,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
    k_exp_all: torch.Tensor,
    v_exp_all: torch.Tensor,
    n_heads: int = 15,
    head_dim: int = 64,
    horizon: int = 50,
) -> torch.Tensor:
    """Single rectified-flow velocity step through SmolVLA Action Expert with LoRA."""
    vwe = smolvla_model.vlm_with_expert
    suffix_embs, suffix_pad_masks, _ = smolvla_model.embed_suffix(x_t, timestep)
    B, S, P = prefix_pad_masks.shape[0], suffix_pad_masks.shape[1], prefix_pad_masks.shape[1]
    prefix_pad_2d = prefix_pad_masks[:, None, :].expand(B, S, P)
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    pos_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
    expert_pos_id = pos_ids - torch.min(pos_ids, dim=1, keepdim=True).values

    hidden_states = suffix_embs
    big_neg = torch.finfo(torch.float32).min
    mask_4d = prefix_pad_2d[:, None, :, :]
    scale = head_dim**-0.5

    for l in range(lora.n_layers):
        el = vwe.lm_expert.layers[l]
        sa = el.self_attn
        hs = el.input_layernorm(hidden_states).to(dtype=sa.q_proj.weight.dtype)
        q = lora.apply_proj(hs, sa.q_proj, "q", l).view(B, S, n_heads, head_dim)
        q = apply_rope_fn(q, expert_pos_id)

        att_w = torch.matmul(q.float().transpose(1, 2), k_exp_all[l]) * scale
        att_w = torch.where(mask_4d, att_w, big_neg)
        probs = F.softmax(att_w, dim=-1).to(dtype=v_exp_all[l].dtype)
        att_out = (
            torch.matmul(probs, v_exp_all[l])
            .permute(0, 2, 1, 3)
            .reshape(B, S, n_heads * head_dim)
        )
        out_emb = lora.apply_proj(att_out.to(dtype=sa.o_proj.weight.dtype), sa.o_proj, "o", l)
        out_emb = (out_emb.float() + hidden_states.float()).to(dtype=out_emb.dtype)
        resid = out_emb
        mlp_in = el.post_attention_layernorm(out_emb).to(dtype=el.mlp.gate_proj.weight.dtype)
        hidden_states = (el.mlp(mlp_in).float() + resid.float()).to(dtype=resid.dtype)

    suffix_out = vwe.lm_expert.norm(hidden_states)[:, -horizon:].float()
    return smolvla_model.action_out_proj(suffix_out)


def ode10_rollout_differentiable(
    smolvla_model: nn.Module,
    apply_rope_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    lora: SmolVLACrossAttnLoRA,
    prefix_pad_masks: torch.Tensor,
    noise: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    num_steps: int = 10,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Full 10-step differentiable Euler ODE integration with gradient checkpointing."""
    k_exp_all, v_exp_all = precompute_kv_with_lora(
        smolvla_model.vlm_with_expert.lm_expert, lora, k_all, v_all
    )
    dt = -1.0 / float(num_steps)
    x_t = noise
    B = noise.shape[0]
    device = noise.device

    for step in range(num_steps):
        t_val = 1.0 + step * dt
        t_tensor = torch.full((B,), t_val, dtype=torch.float32, device=device)
        if use_checkpoint and torch.is_grad_enabled():
            v_t = grad_checkpoint(
                lambda x_in, t_in, k_in, v_in: denoise_step_cached(
                    smolvla_model, apply_rope_fn, lora, prefix_pad_masks, x_in, t_in, k_in, v_in
                ),
                x_t,
                t_tensor,
                k_exp_all,
                v_exp_all,
                use_reentrant=False,
            )
        else:
            v_t = denoise_step_cached(
                smolvla_model, apply_rope_fn, lora, prefix_pad_masks, x_t, t_tensor, k_exp_all, v_exp_all
            )
        x_t = x_t + dt * v_t
    return x_t
