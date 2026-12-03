<div align="center">

# SmolVLA Cross-Attention LoRA & Physical Causal Diagnostics

**End-to-End 10-Step Differentiable ODE Interface LoRA (`0.47%` Params, Frozen VLM) and Physical Counterfactual Diagnostics for Flow-Matching VLAs**

**English** | [**简体中文**](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![CPU Tests](https://img.shields.io/badge/CPU%20Tests-5%2F5%20Passing-22C55E.svg)](tests/test_cross_attn_lora.py)
[![HF Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Safetensors%20Weights-FFD21E.svg)](https://huggingface.co/<HF_USERNAME>/smolvla-metaworld-cross-attn-lora)
[![Companion Repo](https://img.shields.io/badge/Companion-%CF%800.5%20Failure%20Monitor-0EA5E9.svg)](https://github.com/desperati0n/pi05-runtime-failure-monitor)

</div>

---

## Visual Showcase (Strict Same-Seed Paired Closed-Loop Rollouts)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_coffee_push_rescue.gif" width="100%" alt="Seen task rescue"/><br/>
      <b>1. Seen Task Rescue (<code>coffee-push-v3</code>, H=50)</b><br/>
      <sub><b>Left:</b> Frozen Native SmolVLA misses mug (<code>dxy=42.9 mm</code>, fails at 200 steps).<br/>
      <b>Right:</b> 0.47% Cross-Attn LoRA (<code>r=16</code>) aligns cleanly (<code>dxy=11.3 mm</code>) and succeeds in <b>53 steps</b>.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_unseen_door_open.gif" width="100%" alt="Zero-replay unseen retention"/><br/>
      <b>2. Zero-Replay Unseen Retention (<code>door-open-v3</code>, H=50)</b><br/>
      <sub>Never seen during LoRA training (0 replay, 0 task ID).<br/>
      Both Native and Cross-Attn LoRA cleanly grasp and pull the handle (<b>10/10</b> retained).</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_shift3cm_coffee_recovery.gif" width="100%" alt="Mid-approach +3cm coffee-push shift"/><br/>
      <b>3. Mid-Approach <code>+3 cm</code> Object Shift — Tracking (<code>coffee-push-v3</code>)</b><br/>
      <sub>Mug shifted <code>+3 cm</code> physically at <code>t=15</code> (zero-leakage MuJoCo state restore).<br/>
      Parameter-matched <code>LoRA Full (r=16)</code> vs <code>LoRA QK-only (r=32)</code> under dynamic shift.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_shift3cm_pick_place_lockin.gif" width="100%" alt="Mid-approach +3cm pick-place lock-in"/><br/>
      <b>4. Mid-Approach <code>+3 cm</code> Object Shift — Proprioceptive Lock-In (<code>pick-place-v3</code>)</b><br/>
      <sub>Puck shifted <code>+3 cm</code> at <code>t=15</code>. Despite intact VLM perception (<code>13.2 mm</code> MAE),<br/>
      both <code>LoRA Full</code> and standalone <code>LoRA QK</code> stay locked to the nominal trajectory (<code>6/32 = 18.8%</code>).</sub>
    </td>
  </tr>
</table>

---

## Highlights

- **+22.5pp Closed-Loop Gain with `0.47%` Parameters & Frozen VLM**: Keeping the entire VLM (`SmolVLM2-500M`) and Action-Expert MLPs frozen, adapting only the 32-layer **Cross-Attention interface (`Q, K, V, O`, `2.13M` params)** via **10-step differentiable ODE rollouts** (uniform 50-step `SmoothL1`) on 100% zero-script [`lerobot/metaworld_mt50`](https://huggingface.co/datasets/lerobot/metaworld_mt50) lifts `SmolVLA 450M` (`H=50`) from **`25.0% → 47.5%`** (`R=24, H=6, p=0.0014`).
- **No Catastrophic Forgetting on Unseen Tasks**: Evaluated always-on across **8 completely unseen MetaWorld tasks (`N=80`, zero replay, zero task IDs)**, `LoRA QKVO (r=16)` retains **`40.0%`** (vs `45.0%` native, `p=0.48`) and equal-parameter `LoRA QK-only (r=32)` retains **`43.75%`** (`p=1.00`), preserving `10/10` on both `door-open-v3` and `faucet-open-v3`.
- **Mechanistic & Physical Causal Dissection**:
  - **VLM Is Not Blind**: Leave-one-seed-out linear probes on frozen VLM features decode 3D object position to **`7.9–14.3 mm`** (`R² = 0.80–0.94`).
  - **Mid-Approach Visual Collapse & Final-Step Flow Dominance**: Even on non-contact `t=15` frames (`n=31`), visual servoing gain drops **`3.7×`** (`+0.59 → +0.16`), and the **single final denoising step `k=9 (τ=0.1)`** determines **`55.9%` (Native) to `85.6%` (LoRA Full)** of visual positioning.
  - **QK vs. VO Trade-Off & Offline PEFT Boundary**: `ΔV` carries **`98.7%`** of layer output delta energy (driving seen capacity), whereas `1.24%` `QK` carries visual servoing gain (`3.0×` `J_obj`). Yet a pre-registered standalone equal-parameter **`LoRA QK-only (r=32, ΔV=ΔO=0)`** still learns a strong proprioceptive attractor (`J_state = -0.433`, `CKA = 0.970`) and ties `LoRA Full` identically on `t=15 ±3 cm` dynamic shifts (**`6/32 == 6/32 = 18.8%`**).

---

## 1. Main Closed-Loop Benchmarks (`H=50`, Paired Seeds)

All adapters are trained **from scratch** on the identical zero-script official `lerobot/metaworld_mt50` split (`4` tasks × `45` train / `5` val trajectories = `1,228` train / `135` val chunks), with cached LoRA KV projections outside the 10-step ODE loop, gradient checkpointing, `B=1`, `TF32=off`, `MSAA=0`, and verified `obs0_hash` pairing.

<p align="center">
  <img src="assets/fig1_smolvla_lora_benchmark.png" width="98%" alt="SmolVLA Cross-Attention LoRA Seen and Unseen Benchmark"/>
</p>

| Model / Adapter (`jadechoghari/smolvla_metaworld`) | Trainable Params | Target Projs | Seen 4 Tasks (`H=50, N=80`) | `Δ` vs Native (`R / H`, McNemar `p`) | Unseen 8 Tasks (`H=50, N=80`, 0 Replay) | `t=15 ±3cm` Shift (`N=32`) | HF Subfolder |
|---|---:|---|---:|---|---:|---:|---|
| **Native Frozen `SmolVLA 450M`** | `0` (`0.00%`) | — | `20/80` (`25.0%`) | Baseline | `36/80` (`45.0%`) | — | [`smolvla_metaworld`](https://huggingface.co/jadechoghari/smolvla_metaworld) |
| **Cross-Attn LoRA (`r=8, α=16`)** | `1,064,960` (`0.24%`) | `Q, K, V, O` | `32/80` (`40.0%`) | `+16.25pp`* (`R=16, H=3, p=0.0044`) | — *(H=10: `-3.75pp`)* | — | [`lora_qkvo_r8`](https://huggingface.co/<HF_USERNAME>/smolvla-metaworld-cross-attn-lora) |
| **Cross-Attn LoRA (`r=32, α=64`, QK-only)** | `2,129,920` (`0.47%`) | `Q, K` (`ΔV≡0, ΔO≡0`) | `32/80` (`40.0%`) | `+15.0pp` (`R=20, H=8, p=0.0357`) | **`35/80` (`43.75%`)** | `6/32` (`18.8%`) | [`lora_qk_only_r32`](https://huggingface.co/<HF_USERNAME>/smolvla-metaworld-cross-attn-lora) |
| **Cross-Attn LoRA (`r=16, α=32`, Full)** | `2,129,920` (`0.47%`) | `Q, K, V, O` | **`38/80` (`47.5%`)** | **`+22.5pp` (`R=24, H=6, p=0.0014`)** | `32/80` (`40.0%`, `p=0.48`) | `6/32` (`18.8%`) | [`lora_qkvo_r16`](https://huggingface.co/<HF_USERNAME>/smolvla-metaworld-cross-attn-lora) |

<sub>*`r=8` was trained with `4,000` ODE rollouts (`BS=4`) on its paired native cache (`19/80 = 23.75% → 32/80 = 40.0%`); `r=16 Full` and `r=32 QK-only` are bit-matched at `8,000` ODE rollouts (`BS=8`) on the identical `20/80` native cache.</sub>

---

## 2. Physical Causal Diagnostics: Why Offline PEFT Stalls Under Mid-Episode Shifts

We construct a zero-leakage MuJoCo physical counterfactual harness (`max_eef_diff = 0.0`, `max_obj_err = 0.00 mm`) to separate **perception**, **mid-approach visual servoing**, **flow denoising dynamics**, and **offline BC proprioceptive lock-in**:

<p align="center">
  <img src="assets/fig4_physical_counterfactual_strip.png" width="98%" alt="Zero-leakage physical object-shift counterfactual strip"/><br/>
  <sub><b>1. Frozen VLM Perception Check:</b> Holding robot <code>qpos</code> strictly fixed while physically shifting the object by <code>±3 / ±6 cm</code>, leave-one-seed-out Ridge probes recover object position to <b><code>7.9–14.3 mm</code></b> (<code>coffee-push R²=0.938</code>, <code>bin-picking 0.902</code>, <code>push 0.841</code>, <code>pick-place 0.803</code>).</sub>
</p>

<p align="center">
  <img src="assets/fig5_flow_dynamics_and_servoing.png" width="98%" alt="Mid-approach visual gain collapse and final-step flow denoising dominance"/><br/>
  <sub><b>2. Mid-Approach Collapse & Flow Step Splicing:</b> (A) On strictly non-contact <code>t=15</code> frames (<code>n=31</code>), unclipped visual gain drops <b><code>3.7×</code></b> (<code>+0.59 → +0.16</code>), with <code>LoRA VO</code> degrading below Native (<code>+0.13</code>); (B–C) Early steps (<code>k=0..4</code>) retain only <code>2.3%–7.9%</code> of visual positioning, while the <b>final step <code>k=9 (τ=0.1)</code> alone accounts for <code>55.9%–85.6%</code></b>.</sub>
</p>

<p align="center">
  <img src="assets/fig2_jacobian_and_energy.png" width="98%" alt="LoRA energy split and 4-way physical coordinate Jacobian"/><br/>
  <sub><b>3. Energy Decomposition & 4-Way Coordinate Jacobian:</b> (A) <code>98.7%</code> of layer output delta energy resides in <code>ΔV</code>; (B) At <code>t=15</code> on <code>pick-place-v3</code>, <code>LoRA Full</code> strengthens the proprioceptive fixed-point attractor from <code>9.5×</code> to <b><code>16.5×</code></b>; (C) Training standalone equal-param <b><code>LoRA QK-only (r=32)</code></b> still converges to the same action subspace (<code>CKA=0.970</code>) and ties <code>LoRA Full</code> at <b><code>6/32 (18.8%)</code></b> on <code>±3 cm</code> closed-loop shifts.</sub>
</p>

| Model Variant (`pick-place-v3`, `t=15`, `n=10` non-contact) | Visual Gain `J_obj` ↑ | Visual Arm `J_vis_arm` | Proprio Pull `J_state_only` | Total TCP Attractor `J_tcp_phys` | Ratio `\|J_tcp\| / J_obj` ↓ | `t=15 ±3cm` Closed-Loop (`N=32`) |
|---|---:|---:|---:|---:|---:|---:|
| Native Frozen `SmolVLA` | `+0.0432` | `-0.0471` | `-0.3074` | `-0.4105` | `9.5×` | — |
| **LoRA Full (`QKVO, r=16`)** | `+0.0294` | `-0.0274` | `-0.3627` | `-0.4852` | **`16.5×`** | `6/32` (`18.8%`) |
| LoRA Full (`QK` slice only, zero-shot ablated) | `+0.0683` | `-0.0711` | `-0.2905` | `-0.4146` | `6.1×` | — |
| **LoRA QK-only (`r=32`, standalone trained)** | **`+0.0796`** | `-0.0439` | **`-0.4328`** | **`-0.5655`** | `7.1×` | **`6/32` (`18.8%`)** |

---

<details>
<summary><b>Engineering & Verification Pitfalls Caught (Click to Expand)</b></summary>

1. **Action Clipping vs. Unclipped `q01/q99` Statistics**: Clipping raw MetaWorld actions to `[-1, 1]` before applying unclipped `q01/q99` normalization compressed `bin-picking` velocity by `~3×`; fixing this reduced initial validation MSE by **`-59.1%`** (`0.3047 → 0.1247`).
2. **LoRA Rank-1 Collapse Without `alpha/r` & Near-Zero CFM $1/t$ Amplification**: Omitting `alpha/r` scaling under BF16 $t \to 0$ CFM training caused rank-1 collapse (`eff_rank = 1.10`) and catastrophic healthy regression; resolved via `alpha/r = 2.0`, SVD spectral auditing (`eff_rank = 6.3–9.3`), and 10-step differentiable ODE supervision.
3. **Zero-Init & Cached-KV Gradient Parity Gates**: Every adapter enforces `max|dx| == 0.0` at step 0 and verifies cached-KV forward/backward equivalence (`k_grad_cos = 1.0`) outside the 10-step ODE loop.
4. **Deterministic Headless Evaluation**: Locks `MSAA=0`, `TF32=off`, `B=1`, and per-episode `obs0_hash` assertions to eliminate rendering drift and unseeded `np.random` pseudo-pairing.

</details>

---

## Quickstart

```bash
git clone https://github.com/desperati0n/smolvla-cross-attn-lora-diagnostics.git
cd smolvla-cross-attn-lora-diagnostics
pip install -r requirements.txt
pytest -v
```

Load published `FP32 safetensors` checkpoints directly from Hugging Face:

```python
from src.adapters import SmolVLACrossAttnLoRA

lora = SmolVLACrossAttnLoRA.from_pretrained(
    repo_id="<HF_USERNAME>/smolvla-metaworld-cross-attn-lora",
    subfolder="lora_qkvo_r16",   # also: "lora_qkvo_r8", "lora_qk_only_r32"
)
print(lora.count_parameters(), lora.spectral_audit())
```

Regenerate figures directly from `results/*.json`:

```bash
python scripts/generate_figures.py
python scripts/load_from_hf.py --repo-id <HF_USERNAME>/smolvla-metaworld-cross-attn-lora --subfolder lora_qkvo_r16
```

---

## Repository Structure

```text
smolvla-cross-attn-lora-diagnostics/
├── README.md / README_zh.md            # Bilingual documentation (EN / 简体中文)
├── assets/                             # 4 paired demo GIFs & 4 causal diagnostic figures
├── results/                            # Verified JSON summaries backing all tables & plots
├── scripts/
│   ├── generate_figures.py             # Reproducibly regenerate Figs. 1, 2, 5 from results/*.json
│   └── load_from_hf.py                 # CLI loader & SVD spectral auditor for HF checkpoints
├── src/
│   ├── adapters/cross_attn_lora.py     # SmolVLACrossAttnLoRA (QKVO & QK-only, safetensors)
│   ├── training/ode10_lora.py          # 10-step differentiable ODE rollout (cached KV + checkpointing)
│   ├── evaluation/paired_stats.py      # Exact McNemar, bootstrap CI, Clopper-Pearson UB, obs0_hash
│   └── utils/determinism.py            # MSAA=0, TF32=off, deterministic seeding helpers
└── tests/test_cross_attn_lora.py       # 5 fast CPU unit tests
```

## Related Repository & Acknowledgments

- Companion repository: [**`pi05-runtime-failure-monitor`**](https://github.com/desperati0n/pi05-runtime-failure-monitor) — Frozen-VLM online failure detection (`0.27M`, `AUROC 0.950`), 32-sample ODE denoising forensics, and pixel-exact MuJoCo rollback causal evaluation on `π0.5 (2.3B)`.
- Built upon [LeRobot](https://github.com/huggingface/lerobot), [`jadechoghari/smolvla_metaworld`](https://huggingface.co/jadechoghari/smolvla_metaworld), and [MetaWorld](https://github.com/Farama-Foundation/Metaworld). Licensed under the [MIT License](LICENSE).
