<div align="center">

# SmolVLA Cross-Attention LoRA & Perturbation Analysis

**Fine-tuning only the Cross-Attention layers (`0.47%` params) of a frozen-VLM `SmolVLA 450M` on MetaWorld, and testing why offline LoRA still misses when objects shift mid-episode.**

**English** | [**简体中文**](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![CPU Tests](https://img.shields.io/badge/CPU%20Tests-5%2F5%20Passing-22C55E.svg)](tests/test_cross_attn_lora.py)
[![HF Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Safetensors%20Weights-FFD21E.svg)](https://huggingface.co/desperati0n/smolvla-metaworld-cross-attn-lora)
[![Companion Repo](https://img.shields.io/badge/Companion-%CF%800.5%20Failure%20Monitor-0EA5E9.svg)](https://github.com/desperati0n/pi05-runtime-failure-monitor)

</div>

---

## Abstract

Pretrained Vision-Language-Action models like `SmolVLA 450M` often underperform on specific manipulation tasks out of the box, while full fine-tuning on small offline datasets is costly and risks forgetting unseen tasks. To test a minimal alternative, we freeze both the VLM (`SmolVLM2-500M`) and Action-Expert MLPs and add LoRA only to the 32 Cross-Attention projections (`Q, K, V, O`, `0.47%` of parameters), training end-to-end through all 10 flow-matching ODE denoising steps on official offline MetaWorld demos. On 4 seen tasks (`H=50`), this raises closed-loop success from `25.0%` to `47.5%` (`+22.5pp`, `p=0.0014`) while leaving 8 completely unseen tasks largely intact with zero replay data (`40.0%` vs. `45.0%` base, `p=0.48`; `43.75%` for `QK-only`).

After seeing strong gains on static scenes, we tested a harder deployment scenario: **what happens if the object shifts after the arm is already approaching it?** Physically shifting the object by `±3 cm` at `t=15` in MuJoCo drops closed-loop success to `18.8% (6/32)`, as the arm still pulls toward the object's original spot. Controlled perturbation checks rule out perception—the frozen VLM still localizes shifted objects within `7.9–14.3 mm`. Instead, visual responsiveness drops `3.7×` mid-approach (with the final denoising step `k=9` alone carrying `55.9%–85.6%` of visual positioning), and offline fine-tuning strengthens the policy's pull back to its own proprioceptive trajectory (`16.5×` vs. `9.5×` base). Even locking `V/O` and training an equal-parameter `LoRA QK-only (r=32)` from scratch learns the same state lock-in (`CKA = 0.970`) and ties `LoRA Full` identically (`6/32 = 18.8%`) on `±3 cm` shifts.

**Takeaway**: Frozen-VLM Cross-Attention LoRA is an effective, low-forgetting recipe for static offline VLA adaptation, but it does not solve dynamic mid-episode tracking—trajectory lock-in comes from static offline BC itself and needs dynamic perturbation data or online correction rather than different LoRA placement.

---

## Closed-Loop Rollouts (Same-Seed Paired)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_coffee_push_rescue.gif" width="100%" alt="Seen task rescue"/><br/>
      <b>1. Seen Task (<code>coffee-push-v3</code>, H=50)</b><br/>
      <sub><b>Left:</b> Frozen SmolVLA misses the mug (<code>42.9 mm</code> offset, times out at 200 steps).<br/>
      <b>Right:</b> 0.47% Cross-Attn LoRA (<code>r=16</code>) lines up cleanly (<code>11.3 mm</code>) and finishes in <b>53 steps</b>.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_unseen_door_open.gif" width="100%" alt="Unseen task retention"/><br/>
      <b>2. Unseen Task, Zero Replay (<code>door-open-v3</code>, H=50)</b><br/>
      <sub>Never shown during LoRA training (no replay data, no task ID).<br/>
      Base SmolVLA scores <b>9/10</b>, while both Cross-Attn LoRA adapters reach <b>10/10</b>.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_shift3cm_coffee_recovery.gif" width="100%" alt="Mid-approach +3cm shift recovery"/><br/>
      <b>3. Mid-Approach <code>+3 cm</code> Shift — Recovers (<code>coffee-push-v3</code>)</b><br/>
      <sub>At <code>t=15</code>, robot joints stay fixed while the mug is shifted <code>+3 cm</code> in MuJoCo.<br/>
      Comparing parameter-matched <code>LoRA Full (r=16)</code> vs <code>LoRA QK-only (r=32)</code>.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_shift3cm_pick_place_lockin.gif" width="100%" alt="Mid-approach +3cm shift failure"/><br/>
      <b>4. Mid-Approach <code>+3 cm</code> Shift — Pulls to Old Spot (<code>pick-place-v3</code>)</b><br/>
      <sub>Puck shifted <code>+3 cm</code> at <code>t=15</code>. The frozen VLM still sees the new spot (<code>13.2 mm</code> probe error),<br/>
      yet both LoRA variants pull back toward the nominal trajectory (<code>6/32 = 18.8%</code>).</sub>
    </td>
  </tr>
</table>

---

## 1. Closed-Loop Benchmarks (4 Seen + 8 Unseen Tasks)

All adapters are trained from scratch on the official zero-script [`lerobot/metaworld_mt50`](https://huggingface.co/datasets/lerobot/metaworld_mt50) split (`4` tasks × `45` train / `5` val episodes = `1,228` train / `135` val chunks), caching LoRA KV projections outside the 10-step ODE loop and supervising all 50 chunk steps with uniform `SmoothL1`.

Evaluations run with action-chunk horizon `H=50`, `B=1`, `TF32=off`, `MSAA=0`, and per-episode `obs0_hash` verification so base and adapter see identical initial states.

<p align="center">
  <img src="assets/fig1_smolvla_lora_benchmark.png" width="98%" alt="SmolVLA Cross-Attention LoRA closed-loop results"/>
</p>

| Model / Adapter (`jadechoghari/smolvla_metaworld`) | Trainable Params | Target Layers | Seen 4 Tasks (`N=80`) | vs. Base (Rescued / Hurt, McNemar `p`) | Unseen 8 Tasks (`N=80`, 0 Replay) | `t=15 ±3cm` Shift (`N=32`) | HF Weights |
|---|---:|---|---:|---|---:|---:|---|
| Frozen Base `SmolVLA 450M` | `0` (`0.00%`) | — | `20/80` (`25.0%`) | Baseline | `36/80` (`45.0%`) | — | [`smolvla_metaworld`](https://huggingface.co/jadechoghari/smolvla_metaworld) |
| Cross-Attn LoRA (`r=8, α=16`) | `1,064,960` (`0.24%`) | `Q, K, V, O` | `32/80` (`40.0%`) | `+16.25pp`* (`R=16 / H=3, p=0.0044`) | — *(H=10: `-3.75pp`)* | — | [`lora_qkvo_r8`](https://huggingface.co/desperati0n/smolvla-metaworld-cross-attn-lora) |
| Cross-Attn LoRA (`r=32, α=64`, QK-only) | `2,129,920` (`0.47%`) | `Q, K` (`ΔV=ΔO=0`) | `32/80` (`40.0%`) | `+15.0pp` (`R=20 / H=8, p=0.0357`) | **`35/80` (`43.75%`)** | `6/32` (`18.8%`) | [`lora_qk_only_r32`](https://huggingface.co/desperati0n/smolvla-metaworld-cross-attn-lora) |
| **Cross-Attn LoRA (`r=16, α=32`, Full)** | `2,129,920` (`0.47%`) | `Q, K, V, O` | **`38/80` (`47.5%`)** | **`+22.5pp` (`R=24 / H=6, p=0.0014`)** | `32/80` (`40.0%`, `p=0.48`) | `6/32` (`18.8%`) | [`lora_qkvo_r16`](https://huggingface.co/desperati0n/smolvla-metaworld-cross-attn-lora) |

<sub>*Note: `r=8` used `4,000` ODE rollouts (`BS=4`) against its paired base cache (`19/80 = 23.75% → 32/80 = 40.0%`); `r=16 Full` and `r=32 QK-only` used `8,000` ODE rollouts (`BS=8`) on the exact same `20/80` base cache. On the 8 unseen tasks, `door-open-v3` went from `9/10` (base) to `10/10` for both LoRA variants, and `faucet-open-v3` stayed at `10/10` across all models.</sub>

---

## 2. Why Does Offline LoRA Still Miss Mid-Episode Object Shifts?

To test reactivity, we freeze the robot arm's joint state at `t=15` (before contact) and move only the object by `±3 cm` or `±6 cm` in MuJoCo (verified `0.0` arm error and `0.00 mm` object placement error). Both `LoRA Full` and `LoRA QK-only` only succeed `6/32 (18.8%)` of the time. We checked three possible causes:

### Step 1: Rule out perception — the frozen VLM sees the object fine

Holding the robot fixed and shifting the object across seeds, a simple leave-one-seed-out Ridge probe on frozen VLM features recovers 3D object position to **`7.9–14.3 mm`** (`coffee-push R²=0.938`, `bin-picking 0.902`, `push 0.841`, `pick-place 0.803`).

<p align="center">
  <img src="assets/fig4_physical_counterfactual_strip.png" width="98%" alt="Zero-leakage physical object-shift counterfactual frames at t=0 with fixed robot arm"/><br/>
  <sub><b>Zero-leakage physical counterfactual setup (<code>t=0</code> initial frame, <code>pick-place-v3</code>):</b> robot joints stay strictly locked (<code>qpos diff = 0.0</code>) while only the red puck shifts by <code>±3 / ±6 cm</code>. At <code>t=0</code>, both base and LoRA still track the shifted puck cleanly (bottom labels); as shown in Step 2 below, this visual response drops <code>3.7×</code> once the arm is mid-approach at <code>t=15</code>.</sub>
</p>

### Step 2: Visual response drops mid-approach, and the last ODE step dominates

Measuring how much the predicted action moves when the object shifts:
- **Mid-approach drop**: On non-contact `t=15` frames (`n=31`), action sensitivity to object position drops **`3.7×`** compared to `t=0` (`+0.59 → +0.16`), and the `LoRA VO` half drops below base SmolVLA (`+0.13`).
- **Final denoising step matters most**: Splicing shifted vs. unshifted images across the 10 denoising steps shows that the first 5 steps (`k=0..4`) contribute only `2.3%–7.9%` of final positioning, while the single last step `k=9 (τ=0.1)` accounts for **`55.9%` (base) to `85.6%` (LoRA Full)**.

<p align="center">
  <img src="assets/fig5_flow_dynamics_and_servoing.png" width="98%" alt="Mid-approach visual sensitivity drop and flow denoising step attribution"/>
</p>

### Step 3: Splitting `QK` vs. `VO` — tracking the object vs. pulling back to arm state

Decomposing the layer output delta of `LoRA Full` shows **`98.7%`** of the energy sits in `ΔV`, `1.24%` in `QK`, and `0.06%` in `ΔO`.

On non-contact `t=15` frames of `pick-place-v3` (`n=10`), we then perturb object position and robot arm state separately to compare two slopes:
- **`J_obj` (higher = better tracking)**: how much the action shifts when the object moves.
- **`J_state_only` / `J_tcp_phys` (more negative = stronger pull-back)**: how strongly the policy pulls back toward its nominal trajectory when the arm position is perturbed.

<p align="center">
  <img src="assets/fig2_jacobian_and_energy.png" width="98%" alt="LoRA delta energy split and physical perturbation slopes"/>
</p>

| Variant (`pick-place-v3`, `t=15`, `n=10` non-contact) | Object Tracking `J_obj` ↑ | Visual Arm `J_vis_arm` | State Pull-Back `J_state_only` | Total Pull-Back `J_tcp_phys` | Pull-Back / Tracking ↓ | `t=15 ±3cm` Shift (`N=32`) |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Base `SmolVLA` | `+0.0432` | `-0.0471` | `-0.3074` | `-0.4105` | `9.5×` | — |
| **LoRA Full (`QKVO, r=16`)** | `+0.0294` | `-0.0274` | `-0.3627` | `-0.4852` | **`16.5×`** | `6/32` (`18.8%`) |
| LoRA Full (`QK` slice only at test time) | `+0.0683` | `-0.0711` | `-0.2905` | `-0.4146` | `6.1×` | — |
| **LoRA QK-only (`r=32`, trained from scratch)** | **`+0.0796`** | `-0.0439` | **`-0.4328`** | **`-0.5655`** | `7.1×` | **`6/32` (`18.8%`)** |

Zero-shot ablating `VO` out of `LoRA Full` raised `J_obj` from `+0.0294` to `+0.0683`, so a natural guess was that training only `QK` (with `ΔV = ΔO = 0`) might fix dynamic shifts. We trained an equal-parameter `LoRA QK-only (r=32)` from scratch to check: `J_obj` did rise to `+0.0796`, but state pull-back grew alongside it (`J_state_only = -0.4328`, action-feature `CKA = 0.970`), and on closed-loop `±3 cm` shifts it tied `LoRA Full` exactly (**`6/32 = 18.8%`**).

**Takeaway**: Offline BC fine-tuning on static demos tends to lock predicted actions tightly to proprioceptive state regardless of whether LoRA adapts `QKVO` or `QK` alone. Handling mid-episode object shifts likely needs dynamic perturbation data or online correction rather than just changing LoRA placement.

---

<details>
<summary><b>Debugging Notes & Pitfalls Fixed Along the Way (Click to Expand)</b></summary>

1. **Action clipping vs. unclipped `q01/q99` stats**: Clipping raw MetaWorld actions to `[-1, 1]` before applying unclipped `q01/q99` normalization cut `bin-picking` velocity by `~3×`; aligning them dropped initial validation MSE by **`59.1%`** (`0.3047 → 0.1247`).
2. **Rank-1 collapse without `alpha/r` under BF16 CFM**: Omitting `alpha/r` scaling with near-zero `1/t` flow amplification collapsed LoRA effective rank to `1.10` and broke healthy tasks; using standard `alpha/r = 2.0`, SVD rank checks (`eff_rank = 6.3–9.3`), and 10-step ODE loss fixed it.
3. **Zero-init and cached-KV gradient checks**: Unit tests verify `max|dx| == 0.0` at init and exact gradient parity (`k_grad_cos = 1.0`) when caching KV projections outside the 10-step ODE loop.
4. **Headless evaluation determinism**: Locking `MSAA=0`, `TF32=off`, `B=1`, and checking per-episode `obs0_hash` eliminated rendering drift and accidental seed mismatches.

</details>

---

## Quickstart

```bash
git clone https://github.com/desperati0n/smolvla-cross-attn-lora-diagnostics.git
cd smolvla-cross-attn-lora-diagnostics
pip install -r requirements.txt
pytest -v
```

Load the `FP32 safetensors` weights directly from Hugging Face:

```python
from src.adapters import SmolVLACrossAttnLoRA

lora = SmolVLACrossAttnLoRA.from_pretrained(
    repo_id="desperati0n/smolvla-metaworld-cross-attn-lora",
    subfolder="lora_qkvo_r16",   # also: "lora_qkvo_r8", "lora_qk_only_r32"
)
print(lora.count_parameters(), lora.spectral_audit())
```

Regenerate figures from `results/*.json` or verify HF checkpoints:

```bash
python scripts/generate_figures.py
python scripts/load_from_hf.py --repo-id desperati0n/smolvla-metaworld-cross-attn-lora --subfolder lora_qkvo_r16
```

---

## Repository Layout

```text
smolvla-cross-attn-lora-diagnostics/
├── README.md / README_zh.md            # English / Chinese documentation
├── pyproject.toml                      # Pytest path config
├── assets/                             # 4 paired rollout GIFs & 4 result figures
├── results/                            # Verified JSON summaries backing all tables & plots
├── scripts/
│   ├── generate_figures.py             # Regenerate Figs. 1, 2, 5 from results/*.json
│   └── load_from_hf.py                 # Download & run SVD rank check on HF checkpoints
├── src/
│   ├── adapters/cross_attn_lora.py     # SmolVLACrossAttnLoRA (QKVO & QK-only, safetensors)
│   ├── training/ode10_lora.py          # 10-step differentiable ODE rollout (cached KV + checkpointing)
│   ├── evaluation/paired_stats.py      # Exact McNemar, bootstrap CI, Clopper-Pearson UB, obs0_hash
│   └── utils/determinism.py            # MSAA=0, TF32=off, deterministic seeding helpers
└── tests/test_cross_attn_lora.py       # 5 fast CPU unit tests
```

> **Scope note**: This repository packages the core Cross-Attention LoRA and 10-step differentiable ODE modules, deterministic paired-statistics helpers, verified result JSONs, figure-generation scripts, Hugging Face checkpoints, and CPU unit tests. End-to-end MetaWorld training and closed-loop rollouts additionally require an upstream `lerobot` + `metaworld` + `mujoco` runtime.

## Related Repository & Acknowledgments

- Companion repo: [**`pi05-runtime-failure-monitor`**](https://github.com/desperati0n/pi05-runtime-failure-monitor) — A `0.27M` runtime failure detector on frozen `π0.5 (2.3B)` VLM features (`AUROC 0.950`) with exact MuJoCo state-rollback recovery tests.
- Built on [LeRobot](https://github.com/huggingface/lerobot), [`jadechoghari/smolvla_metaworld`](https://huggingface.co/jadechoghari/smolvla_metaworld), and [MetaWorld](https://github.com/Farama-Foundation/Metaworld). Licensed under the [MIT License](LICENSE).
