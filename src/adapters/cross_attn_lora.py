"""Cross-Attention LoRA adapters for frozen-VLM Flow-Matching VLAs (SmolVLA 450M).

Supports both:
  - ``mode="qkvo"``: Full cross-attention LoRA on ``q_proj, k_proj, v_proj, o_proj``
    (e.g., ``r=16, alpha=32`` -> 2,129,920 params; ``r=8, alpha=16`` -> 1,064,960 params).
  - ``mode="qk"``: Value/output-preserving QK-only LoRA on ``q_proj, k_proj`` (strictly dV=0, dO=0;
    ``r=32, alpha=64`` -> 2,129,920 params, exact parameter match to ``qkvo r=16``).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

# Default SmolVLA 450M Action Expert dimensions (`jadechoghari/smolvla_metaworld`)
SMOLVLA_DEFAULT_SPECS: dict[str, tuple[int, int]] = {
    "q": (480, 960),
    "k": (320, 320),
    "v": (320, 320),
    "o": (960, 480),
}


def svd_effective_rank(mat: torch.Tensor) -> tuple[float, float, float]:
    """Compute (frobenius_norm, top1_energy_ratio, spectral_effective_rank) of a 2D weight matrix."""
    s = torch.linalg.svdvals(mat.detach().float())
    energy = s.pow(2)
    tot = float(energy.sum().item())
    if tot <= 1e-18:
        return 0.0, 0.0, 0.0
    p = energy / tot
    eff_rank = float(torch.exp(-(p * (p + 1e-12).log()).sum()).item())
    return float(math.sqrt(tot)), float(p[0].item()), eff_rank


class SmolVLACrossAttnLoRA(nn.Module):
    """Low-rank adapter attached to SmolVLA Action-Expert cross-attention projections.

    By construction:
      - Zero-initialized ``B`` weights guarantee bit-exact identity at step 0 (``max|dx| == 0``).
      - Standard ``alpha / rank`` scaling prevents rank-1 Frobenius blow-up during flow-ODE backprop.
      - Can be merged into frozen base projection matrices at deployment for zero latency overhead.
    """

    def __init__(
        self,
        n_layers: int = 32,
        rank: int = 16,
        alpha: float = 32.0,
        mode: Literal["qkvo", "qk"] = "qkvo",
        proj_specs: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("qkvo", "qk"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'qkvo' or 'qk'.")
        self.n_layers = int(n_layers)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.mode: Literal["qkvo", "qk"] = mode
        self.proj_specs = dict(proj_specs or SMOLVLA_DEFAULT_SPECS)

        self.target_projs: tuple[str, ...] = ("q", "k", "v", "o") if mode == "qkvo" else ("q", "k")

        for proj_name in self.target_projs:
            in_f, out_f = self.proj_specs[proj_name]
            a_list = nn.ModuleList()
            b_list = nn.ModuleList()
            for _ in range(self.n_layers):
                la = nn.Linear(in_f, self.rank, bias=False)
                lb = nn.Linear(self.rank, out_f, bias=False)
                nn.init.kaiming_uniform_(la.weight, a=math.sqrt(5))
                nn.init.zeros_(lb.weight)
                a_list.append(la)
                b_list.append(lb)
            setattr(self, f"{proj_name}_A", a_list)
            setattr(self, f"{proj_name}_B", b_list)

    @classmethod
    def from_smolvla_expert(
        cls,
        lm_expert: nn.Module,
        rank: int = 16,
        alpha: float = 32.0,
        mode: Literal["qkvo", "qk"] = "qkvo",
    ) -> "SmolVLACrossAttnLoRA":
        """Infer exact projection shapes from an instantiated SmolVLA ``lm_expert`` module."""
        n_layers = len(lm_expert.layers)
        sa0 = lm_expert.layers[0].self_attn
        specs = {
            "q": (sa0.q_proj.in_features, sa0.q_proj.out_features),
            "k": (sa0.k_proj.in_features, sa0.k_proj.out_features),
            "v": (sa0.v_proj.in_features, sa0.v_proj.out_features),
            "o": (sa0.o_proj.in_features, sa0.o_proj.out_features),
        }
        return cls(n_layers=n_layers, rank=rank, alpha=alpha, mode=mode, proj_specs=specs)

    def apply_proj(
        self,
        x: torch.Tensor,
        base_proj: nn.Linear,
        proj_name: str,
        layer_idx: int,
    ) -> torch.Tensor:
        """Apply frozen base linear projection plus low-rank LoRA residual (if active)."""
        out = base_proj(x)
        if proj_name not in self.target_projs:
            return out
        la = getattr(self, f"{proj_name}_A")[layer_idx]
        lb = getattr(self, f"{proj_name}_B")[layer_idx]
        dx = lb(la(x.float())) * self.scale
        return out + dx.to(dtype=out.dtype)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict[str, Any]:
        return {
            "adapter_type": "SmolVLACrossAttnLoRA",
            "n_layers": self.n_layers,
            "rank": self.rank,
            "alpha": self.alpha,
            "scale": self.scale,
            "mode": self.mode,
            "target_projs": list(self.target_projs),
            "proj_specs": {k: list(v) for k, v in self.proj_specs.items()},
            "trainable_params": self.count_parameters(),
        }

    @torch.no_grad()
    def spectral_audit(self) -> dict[str, dict[str, float]]:
        """Inspect Frobenius norm, top-1 singular energy, and effective rank across all layers."""
        report: dict[str, dict[str, float]] = {}
        for name in self.target_projs:
            a_list = getattr(self, f"{name}_A")
            b_list = getattr(self, f"{name}_B")
            frobs, s1es, ranks = [], [], []
            for l in range(self.n_layers):
                dw = (b_list[l].weight.float() @ a_list[l].weight.float()) * self.scale
                fr, s1e, er = svd_effective_rank(dw)
                frobs.append(fr)
                s1es.append(s1e)
                ranks.append(er)
            report[name] = {
                "mean_frob": round(float(np.mean(frobs)), 4),
                "max_frob": round(float(np.max(frobs)), 4),
                "mean_eff_rank": round(float(np.mean(ranks)), 2),
                "min_eff_rank": round(float(np.min(ranks)), 2),
                "mean_s1_energy": round(float(np.mean(s1es)), 3),
            }
        return report

    def save_pretrained(self, save_dir: str | Path, extra_metadata: dict[str, Any] | None = None) -> None:
        """Save weights in FP32 ``adapter_model.safetensors`` alongside ``config.json``."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().float().contiguous() for k, v in self.state_dict().items()}
        save_safetensors(sd, str(out_dir / "adapter_model.safetensors"))
        cfg = self.config_dict()
        if extra_metadata:
            cfg.update(extra_metadata)
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    @classmethod
    def from_local_dir(cls, model_dir: str | Path, device: str | torch.device = "cpu") -> "SmolVLACrossAttnLoRA":
        """Load adapter from a local directory containing ``config.json`` and ``adapter_model.safetensors``."""
        d = Path(model_dir)
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        specs = {k: (int(v[0]), int(v[1])) for k, v in cfg["proj_specs"].items()}
        adapter = cls(
            n_layers=int(cfg["n_layers"]),
            rank=int(cfg["rank"]),
            alpha=float(cfg["alpha"]),
            mode=cfg["mode"],
            proj_specs=specs,
        )
        sd = load_safetensors(str(d / "adapter_model.safetensors"), device=str(device))
        adapter.load_state_dict(sd, strict=True)
        return adapter.to(device)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        subfolder: str = "lora_qkvo_r16",
        device: str | torch.device = "cpu",
        revision: str | None = None,
    ) -> "SmolVLACrossAttnLoRA":
        """Download and instantiate a saved adapter directly from the Hugging Face Hub."""
        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            subfolder=subfolder,
            revision=revision,
        )
        weights_path = hf_hub_download(
            repo_id=repo_id,
            filename="adapter_model.safetensors",
            subfolder=subfolder,
            revision=revision,
        )
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        specs = {k: (int(v[0]), int(v[1])) for k, v in cfg["proj_specs"].items()}
        adapter = cls(
            n_layers=int(cfg["n_layers"]),
            rank=int(cfg["rank"]),
            alpha=float(cfg["alpha"]),
            mode=cfg["mode"],
            proj_specs=specs,
        )
        sd = load_safetensors(weights_path, device=str(device))
        adapter.load_state_dict(sd, strict=True)
        return adapter.to(device)
