<div align="center">

# SmolVLA 跨注意力接口 LoRA 与物理因果诊断

**冻结 VLM 的流匹配 VLA 轻量化后训练（`0.47%` 参数 · 10 步可微 ODE）与中段动作僵硬物理反事实剖析**

[**English**](README.md) | **简体中文**

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![CPU Tests](https://img.shields.io/badge/CPU%20Tests-5%2F5%20Passing-22C55E.svg)](tests/test_cross_attn_lora.py)
[![HF Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Safetensors%20Weights-FFD21E.svg)](https://huggingface.co/<HF_USERNAME>/smolvla-metaworld-cross-attn-lora)
[![Companion Repo](https://img.shields.io/badge/Companion-%CF%800.5%20Failure%20Monitor-0EA5E9.svg)](https://github.com/desperati0n/pi05-runtime-failure-monitor)

</div>

---

## 闭环视频对比展示（严格同种子配对评测）

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_coffee_push_rescue.gif" width="100%" alt="已见任务救回对比"/><br/>
      <b>1. 已见任务救回（<code>coffee-push-v3</code>, H=50）</b><br/>
      <sub><b>左：</b>冻结原生 SmolVLA 偏离水杯（<code>dxy=42.9 mm</code>，200 步失败）。<br/>
      <b>右：</b>仅 0.47% 参数跨注意力 LoRA（<code>r=16</code>）精准对准（<code>dxy=11.3 mm</code>），<b>53 步过关</b>。</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_unseen_door_open.gif" width="100%" alt="零回放未见任务保真"/><br/>
      <b>2. 零回放未见任务保真（<code>door-open-v3</code>, H=50）</b><br/>
      <sub>训练期完全未见（零回放、零任务 ID）。<br/>
      原生基座与跨注意力 LoRA 均干净抓握并拉开门把手（未见任务 <b>10/10</b> 零退化）。</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_shift3cm_coffee_recovery.gif" width="100%" alt="中段+3cm移位追踪"/><br/>
      <b>3. 接近中段 <code>+3 cm</code> 物理移位 — 动态追踪（<code>coffee-push-v3</code>）</b><br/>
      <sub>在 <code>t=15</code> 锁定机械臂关节位姿不变、仅将水杯物理平移 <code>+3 cm</code>。<br/>
      等参 <code>LoRA Full (r=16)</code> 与 <code>LoRA QK-only (r=32)</code> 的闭环动态响应对比。</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_shift3cm_pick_place_lockin.gif" width="100%" alt="中段+3cm移位本体锁死"/><br/>
      <b>4. 接近中段 <code>+3 cm</code> 物理移位 — 本体锁死失效（<code>pick-place-v3</code>）</b><br/>
      <sub>在 <code>t=15</code> 将红冰球平移 <code>+3 cm</code>。尽管冻结 VLM 精准解码位置（<code>13.2 mm</code> 误差），<br/>
      <code>LoRA Full</code> 与独立 <code>LoRA QK</code> 均被本体吸引子拉向旧坐标（闭环 <code>6/32 = 18.8%</code>）。</sub>
    </td>
  </tr>
</table>

---

## 核心亮点

- **仅用 `0.47%` 参数、冻结 VLM 拿到 `+22.5pp` 闭环提点**：保持 `SmolVLM2-500M` 视觉语言主干与动作专家 MLP 100% 冻结，仅在 32 层 **Cross-Attention 接口（`Q, K, V, O`, `2.13M` 参）** 挂接 LoRA，采用**全 10 步可微 ODE 端到端反传**（50 步纯均匀 `SmoothL1`）在 100% 零脚本官方 [`lerobot/metaworld_mt50`](https://huggingface.co/datasets/lerobot/metaworld_mt50) 上训练，4 个已见任务 `H=50` 成功率从 **`25.0% → 47.5%`**（`R=24, H=6, p=0.0014`）。
- **零回放未见任务无灾难性遗忘**：在 **8 个完全未见 MetaWorld 任务（`N=80`，零旧任务回放、零任务 ID）** 常开评测中，`LoRA QKVO (r=16)` 保持 **`40.0%`**（原生 `45.0%`, `p=0.48`），等参 `LoRA QK-only (r=32)` 保持 **`43.75%`**（`p=1.00`），其中 `door-open-v3` 与 `faucet-open-v3` 均守住 `10/10`。
- **深度物理因果诊断与离线 PEFT 边界证伪**：
  - **冻结 VLM 并未“失明”**：留一种子线性探针解码 3D 物体位置误差仅 **`7.9–14.3 mm`**（`R² = 0.80–0.94`）。
  - **中段视觉伺服暴跌与去噪末步主导定律**：即使限定非接触样本（`t=15, n=31`），视觉伺服增益仍暴跌 **`3.7×`**（`+0.59 → +0.16`），且 **Rectified Flow 单单最后一步 `k=9 (τ=0.1)`** 即决定了 **`55.9%`（原生）至 `85.6%`（LoRA Full）** 的视觉定位。
  - **QK vs. VO 功能分工与离线 PEFT 天花板**：`ΔV` 承载 **`98.7%`** 输出增量能量（主导已见容量），`1.24%` 的 `QK` 承担主要视觉伺服（`3.0×` `J_obj`）；但预注册独立训练的等参 **`LoRA QK-only (r=32, ΔV=ΔO=0)`** 依然学出强本体吸引子（`J_state = -0.433`, `CKA = 0.970`），并在 `t=15 ±3 cm` 动态移位闭环上与 `LoRA Full` 严格打平（**`6/32 == 6/32 = 18.8%`**）。

---

## 1. 主闭环基准评测（`H=50`，严格配对种子）

全部适配器均在 100% 零脚本官方 `lerobot/metaworld_mt50`（4 任务 × `45` 训 / `5` 验 = `1,228` 训 / `135` 验块）上从零训练，在 10 步 ODE 循环外缓存 LoRA KV 投影并开启 Gradient Checkpointing；评测严格锁定 `B=1`、`TF32=off`、`MSAA=0` 与逐局 `obs0_hash` 校验。

<p align="center">
  <img src="assets/fig1_smolvla_lora_benchmark.png" width="98%" alt="SmolVLA 跨注意力 LoRA 已见与未见任务基准"/>
</p>

| 模型 / 适配器（`jadechoghari/smolvla_metaworld`） | 可训参数量 | 挂载投影层 | 4 已见任务 (`H=50, N=80`) | 相对原生增益（`R / H`, McNemar `p`） | 8 未见任务 (`H=50, N=80`, 零回放) | `t=15 ±3cm` 移位 (`N=32`) | HF 子目录 |
|---|---:|---|---:|---|---:|---:|---|
| **冻结原生 `SmolVLA 450M`** | `0` (`0.00%`) | — | `20/80` (`25.0%`) | 基线 | `36/80` (`45.0%`) | — | [`smolvla_metaworld`](https://huggingface.co/jadechoghari/smolvla_metaworld) |
| **Cross-Attn LoRA (`r=8, α=16`)** | `1,064,960` (`0.24%`) | `Q, K, V, O` | `32/80` (`40.0%`) | `+16.25pp`*（`R=16, H=3, p=0.0044`） | — *(`H=10: -3.75pp`)* | — | [`lora_qkvo_r8`](https://huggingface.co/<HF_USERNAME>/smolvla-metaworld-cross-attn-lora) |
| **Cross-Attn LoRA (`r=32, α=64`, QK-only)** | `2,129,920` (`0.47%`) | `Q, K`（`ΔV≡0, ΔO≡0`） | `32/80` (`40.0%`) | `+15.0pp`（`R=20, H=8, p=0.0357`） | **`35/80` (`43.75%`)** | `6/32` (`18.8%`) | [`lora_qk_only_r32`](https://huggingface.co/<HF_USERNAME>/smolvla-metaworld-cross-attn-lora) |
| **Cross-Attn LoRA (`r=16, α=32`, Full)** | `2,129,920` (`0.47%`) | `Q, K, V, O` | **`38/80` (`47.5%`)** | **`+22.5pp`（`R=24, H=6, p=0.0014`）** | `32/80` (`40.0%`, `p=0.48`) | `6/32` (`18.8%`) | [`lora_qkvo_r16`](https://huggingface.co/<HF_USERNAME>/smolvla-metaworld-cross-attn-lora) |

<sub>*注：`r=8` 使用 `4,000` 次 ODE rollout（`BS=4`）在对应原生缓存上评测（`19/80 = 23.75% → 32/80 = 40.0%`）；`r=16 Full` 与 `r=32 QK-only` 在 `8,000` 次 ODE（`BS=8`）及完全同一份 `20/80` 原生缓存上严格逐比特对照。</sub>

---

## 2. 物理因果诊断：为什么离线接口 PEFT 扛不住中段动态偏移？

我们搭建了零泄漏 MuJoCo 物理反事实管线（`max_eef_diff = 0.0`, `max_obj_err = 0.00 mm`），依次把**视觉感知**、**中段视觉伺服**、**去噪动力学**与**离线 BC 本体锁死**剥离清楚：

<p align="center">
  <img src="assets/fig4_physical_counterfactual_strip.png" width="98%" alt="零泄漏物理物体移位反事实对照图"/><br/>
  <sub><b>1. 冻结 VLM 感知核验：</b>锁定机械臂关节 <code>qpos</code> 与背景完全不变、仅物理平移物体 <code>±3 / ±6 cm</code>，留一种子 Ridge 探针即可将物体 3D 位置解码到 <b><code>7.9–14.3 mm</code></b>（<code>coffee-push R²=0.938</code>、<code>bin-picking 0.902</code>、<code>push 0.841</code>、<code>pick-place 0.803</code>）。</sub>
</p>

<p align="center">
  <img src="assets/fig5_flow_dynamics_and_servoing.png" width="98%" alt="中段视觉增益暴跌与去噪末步主导定律"/><br/>
  <sub><b>2. 中段视觉暴跌与去噪步拼接归因：</b>（A）在严格非接触 <code>t=15</code> 帧（<code>n=31</code>）上，未裁剪视觉增益断崖暴跌 <b><code>3.7×</code></b>（<code>+0.59 → +0.16</code>），且 <code>LoRA VO</code> 反而低于原生（<code>+0.13</code>）；（B–C）前 5 步（<code>k=0..4</code>）仅留存 <code>2.3%–7.9%</code> 视觉定位，而 <b>单单末步 <code>k=9 (τ=0.1)</code> 即贡献了 <code>55.9%–85.6%</code></b>。</sub>
</p>

<p align="center">
  <img src="assets/fig2_jacobian_and_energy.png" width="98%" alt="LoRA 能量拆解与四元物理雅可比"/><br/>
  <sub><b>3. 能量拆解与四元物理雅可比：</b>（A）<code>98.7%</code> 的层输出增量能量落在 <code>ΔV</code>；（B）在 <code>pick-place-v3 t=15</code> 上，<code>LoRA Full</code> 将本体定点吸引子比值从原生 <code>9.5×</code> 推升至 <b><code>16.5×</code></b>；（C）独立训练等参 <b><code>LoRA QK-only (r=32)</code></b> 仍收敛到同动作子空间（<code>CKA=0.970</code>），在 <code>±3 cm</code> 动态移位闭环上与 <code>LoRA Full</code> 严格打平（<b><code>6/32 = 18.8%</code></b>）。</sub>
</p>

| 模型变体（`pick-place-v3`, `t=15`, `n=10` 非接触） | 视觉物体增益 `J_obj` ↑ | 视觉自感知 `J_vis_arm` | 本体拉回 `J_state_only` | 总末端吸引子 `J_tcp_phys` | 吸引子比值 `\|J_tcp\| / J_obj` ↓ | `t=15 ±3cm` 闭环 (`N=32`) |
|---|---:|---:|---:|---:|---:|---:|
| 冻结原生 `SmolVLA` | `+0.0432` | `-0.0471` | `-0.3074` | `-0.4105` | `9.5×` | — |
| **LoRA Full（`QKVO, r=16`）** | `+0.0294` | `-0.0274` | `-0.3627` | `-0.4852` | **`16.5×`** | `6/32` (`18.8%`) |
| LoRA Full（零样本仅保留 `QK` 切片） | `+0.0683` | `-0.0711` | `-0.2905` | `-0.4146` | `6.1×` | — |
| **LoRA QK-only（`r=32`, 独立从零训练）** | **`+0.0796`** | `-0.0439` | **`-0.4328`** | **`-0.5655`** | `7.1×` | **`6/32` (`18.8%`)** |

---

<details>
<summary><b>亲历排查并修复的关键工程坑（点击展开）</b></summary>

1. **动作 `[-1, 1]` 截断与未裁剪 `q01/q99` 统计失配**：送入基于未裁剪轨迹拟合的 `q01/q99` 统计前把 MetaWorld 原始动作裁至 `[-1, 1]`，会把 `bin-picking` 速度压缩至约 `1/3`；修复后初始验证 MSE 直降 **`-59.1%`**（`0.3047 → 0.1247`）。
2. **无 `alpha/r` 缩放 + 近零步 CFM $1/t$ 放大诱发 LoRA 秩-1 坍缩**：在 BF16 `t → 0` 叠加无缩放 LoRA 导致权重谱塌缩（`eff_rank = 1.10`）；通过标准 `alpha/r = 2.0`、SVD 有效秩审计（`eff_rank = 6.3–9.3`）与 10 步可微 ODE 彻底根治。
3. **零初始化与缓存 KV 梯度等价门禁**：每套适配器强制核验第 0 步 `max|dx| == 0.0` 及 10 步 ODE 外缓存 KV 的前反向等价性（`k_grad_cos = 1.0`）。
4. **无头确定性评测契约**：锁定 `MSAA=0`、`TF32=off`、`B=1` 与逐局 `obs0_hash` 断言，消除渲染漂移与伪配对随机种子漏洞。

</details>

---

## 快速开始

```bash
git clone https://github.com/desperati0n/smolvla-cross-attn-lora-diagnostics.git
cd smolvla-cross-attn-lora-diagnostics
pip install -r requirements.txt
pytest -v
```

直接从 Hugging Face 加载 `FP32 safetensors` 权重：

```python
from src.adapters import SmolVLACrossAttnLoRA

lora = SmolVLACrossAttnLoRA.from_pretrained(
    repo_id="<HF_USERNAME>/smolvla-metaworld-cross-attn-lora",
    subfolder="lora_qkvo_r16",   # 也提供："lora_qkvo_r8", "lora_qk_only_r32"
)
print(lora.count_parameters(), lora.spectral_audit())
```

从 `results/*.json` 一键复现全部图表：

```bash
python scripts/generate_figures.py
python scripts/load_from_hf.py --repo-id <HF_USERNAME>/smolvla-metaworld-cross-attn-lora --subfolder lora_qkvo_r16
```

---

## 关联仓库与致谢

- 姊妹仓库：[**`pi05-runtime-failure-monitor`**](https://github.com/desperati0n/pi05-runtime-failure-monitor) —— 冻结 `π0.5 (2.3B)` 的 `0.27M` 在线失败监控头（`AUROC 0.950`）、32 样本 ODE 去噪云取证与逐像素回滚因果评测。
- 基于 [LeRobot](https://github.com/huggingface/lerobot)、[`jadechoghari/smolvla_metaworld`](https://huggingface.co/jadechoghari/smolvla_metaworld) 与 [MetaWorld](https://github.com/Farama-Foundation/Metaworld) 构建，采用 [MIT License](LICENSE) 开源。
