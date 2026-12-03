<div align="center">

# SmolVLA Cross-Attention LoRA 微调与失效分析

**冻结 VLM，只训 `0.47%` 的 Cross-Attention 参数让 SmolVLA 在 MetaWorld 上提点；顺便拆解为什么离线微调完，物体中途动了 3 cm 机械臂还是容易抓偏。**

[**English**](README.md) | **简体中文**

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![CPU Tests](https://img.shields.io/badge/CPU%20Tests-5%2F5%20Passing-22C55E.svg)](tests/test_cross_attn_lora.py)
[![HF Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Safetensors%20Weights-FFD21E.svg)](https://huggingface.co/desperati0n/smolvla-metaworld-cross-attn-lora)
[![Companion Repo](https://img.shields.io/badge/Companion-%CF%800.5%20Failure%20Monitor-0EA5E9.svg)](https://github.com/desperati0n/pi05-runtime-failure-monitor)

</div>

---

## 摘要

预训练好的视觉-语言-动作模型（如 `SmolVLA 450M`）直接拿来跑具体操作任务时，成功率往往不够高；但如果直接全量微调，不仅训练开销大，还容易把原来会做的其他任务忘掉。为了试一条更轻量的路子，我们保持 `SmolVLM2-500M` 视觉语言主干和 Action Expert 的 MLP 完全冻结，只在 32 层 Cross-Attention（`Q, K, V, O`，仅占 `0.47%` 参数）上加 LoRA，并在官方离线数据上直接对完整的 10 步流匹配去噪过程反向传播。这套做法在 4 个训练任务上把闭环成功率从 `25.0%` 提到了 `47.5%`（`+22.5pp`, `p=0.0014`），同时在不加任何旧任务回放、评测常开的情况下，8 个完全没见过的任务也基本没有掉点（`40.0%` vs. 原版 `45.0%`, `p=0.48`；只训 `QK` 的版本为 `43.75%`）。

静态场景提点之后，我们进一步测了一个更贴近真实部署的问题：**机械臂快够到物体时，如果物体突然移动了怎么办？** 在 MuJoCo 里把物体于第 15 步平移 `±3 cm` 后，微调好的模型成功率跌到了 `18.8% (6/32)`，机械臂还是会惯性地往物体原来的位置走。顺着这个现象做控制变量排查，我们发现问题并不在“没看见”——冻结 VLM 对移位物体的 3D 定位误差只有 `7.9–14.3 mm`；真正的原因是接近中段时动作对视觉变化的响应下降了 `3.7×`（且最后一步去噪 `k=9` 就占了 `55.9%–85.6%` 的定位作用），同时离线行为克隆让模型更强烈地依赖自身手臂状态来续写轨迹（拉回力度与追物体幅度的比值从原版 `9.5×` 升到 `16.5×`）。哪怕把 `V/O` 锁死、用同样参数量从头单训 `LoRA QK-only (r=32)`，模型依然会学出同样的状态依赖（特征相似度 `CKA = 0.970`），并在 `±3 cm` 半路移位测试里和 `LoRA Full` 完全打平（同为 `6/32 = 18.8%`）。

**核心结论**：冻结 VLM 的 Cross-Attention LoRA 很适合用来低成本提升静态任务表现且几乎不遗忘；但它解决不了物体中途移位时的动态追踪——这是离线静态行为克隆本身带来的轨迹固化问题，单靠换 LoRA 挂载位置绕不开，需要动态扰动数据或在线纠偏。

---

## 闭环视频对比（同随机种子配对）

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_coffee_push_rescue.gif" width="100%" alt="训练集任务对比"/><br/>
      <b>1. 训练见过的任务（<code>coffee-push-v3</code>, H=50）</b><br/>
      <sub><b>左：</b>原版 SmolVLA 对不准水杯（水平偏差 <code>42.9 mm</code>），200 步超时失败。<br/>
      <b>右：</b><code>0.47%</code> 参数 Cross-Attn LoRA（<code>r=16</code>）对齐水杯（偏差 <code>11.3 mm</code>），<b>53 步完成</b>。</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_unseen_door_open.gif" width="100%" alt="未见任务对比"/><br/>
      <b>2. 训练没见过的任务（<code>door-open-v3</code>, H=50）</b><br/>
      <sub>微调阶段没给过这个任务的数据，也没加任务 ID。<br/>
      原版为 <b>9/10</b>，两种 Cross-Attn LoRA 均达到 <b>10/10</b>，未出现遗忘。</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_shift3cm_coffee_recovery.gif" width="100%" alt="半路移位追踪"/><br/>
      <b>3. 半路把水杯挪开 <code>3 cm</code>：还能追上（<code>coffee-push-v3</code>）</b><br/>
      <sub>第 <code>15</code> 步锁住机械臂关节不动，只把水杯平移 <code>+3 cm</code>。<br/>
      对比同参数量的 <code>LoRA Full (r=16)</code> 和只训 <code>QK</code> 的 <code>LoRA QK-only (r=32)</code>。</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_shift3cm_pick_place_lockin.gif" width="100%" alt="半路移位抓偏"/><br/>
      <b>4. 半路把红块挪开 <code>3 cm</code>：手还是往旧位置走（<code>pick-place-v3</code>）</b><br/>
      <sub>第 <code>15</code> 步把红块平移 <code>+3 cm</code>。其实冻结的 VLM 看得清位置（误差约 <code>13.2 mm</code>），<br/>
      但两种 LoRA 都会被原有动作轨迹拉向老位置（32 局都只成功 <code>6</code> 局，<code>18.8%</code>）。</sub>
    </td>
  </tr>
</table>

---

## 1. 主闭环评测（4 个训练任务 + 8 个未见任务）

所有 LoRA 都只用官方公开的离线演示数据 [`lerobot/metaworld_mt50`](https://huggingface.co/datasets/lerobot/metaworld_mt50) 从头训练（4 个任务 × `45` 条训练 / `5` 条验证 = `1,228` 个训练块 / `135` 个验证块，不额外用脚本生成数据，也不做在线采样）。训练时在 10 步去噪循环外缓存 KV 投影，对整段 50 步动作块算均匀 `SmoothL1`。

评测统一用 `H=50`（每次预测执行 50 步动作块），关掉 TF32 和 MSAA，用 `B=1` 单条串行跑，并核对每局初始画面 `obs0_hash` 保证原版和 LoRA 面对的初始状态完全一致。

<p align="center">
  <img src="assets/fig1_smolvla_lora_benchmark.png" width="98%" alt="SmolVLA 跨注意力 LoRA 闭环结果"/>
</p>

| 模型 / 适配器（基座 `jadechoghari/smolvla_metaworld`） | 可训参数量 | 挂载位置 | 4 个训练任务 (`N=80`) | 相对原版（救回 / 变差, McNemar `p`） | 8 个未见任务 (`N=80`, 无回放) | 半路 `±3cm` 移位 (`N=32`) | HF 权重 |
|---|---:|---|---:|---|---:|---:|---|
| 冻结原版 `SmolVLA 450M` | `0` (`0.00%`) | — | `20/80` (`25.0%`) | 基线 | `36/80` (`45.0%`) | — | [`smolvla_metaworld`](https://huggingface.co/jadechoghari/smolvla_metaworld) |
| Cross-Attn LoRA (`r=8, α=16`) | `1,064,960` (`0.24%`) | `Q, K, V, O` | `32/80` (`40.0%`) | `+16.25pp`* (`救 16 / 掉 3, p=0.0044`) | — *(H=10: `-3.75pp`)* | — | [`lora_qkvo_r8`](https://huggingface.co/desperati0n/smolvla-metaworld-cross-attn-lora) |
| Cross-Attn LoRA (`r=32, α=64`, 仅 QK) | `2,129,920` (`0.47%`) | `Q, K` (`ΔV=ΔO=0`) | `32/80` (`40.0%`) | `+15.0pp` (`救 20 / 掉 8, p=0.0357`) | **`35/80` (`43.75%`)** | `6/32` (`18.8%`) | [`lora_qk_only_r32`](https://huggingface.co/desperati0n/smolvla-metaworld-cross-attn-lora) |
| **Cross-Attn LoRA (`r=16, α=32`, Full)** | `2,129,920` (`0.47%`) | `Q, K, V, O` | **`38/80` (`47.5%`)** | **`+22.5pp` (`救 24 / 掉 6, p=0.0014`)** | `32/80` (`40.0%`, `p=0.48`) | `6/32` (`18.8%`) | [`lora_qkvo_r16`](https://huggingface.co/desperati0n/smolvla-metaworld-cross-attn-lora) |

<sub>*说明：`r=8` 训练了 `4,000` 次去噪 rollout（`BS=4`），对照各自同批随机种子的原版结果（原版 `19/80 = 23.75% → 32/80 = 40.0%`）；`r=16 Full` 和 `r=32 QK-only` 都是 `8,000` 次（`BS=8`），和同一份 `20/80` 原版结果逐局配对。在 8 个未见任务里，`door-open-v3` 从原版 `9/10` 升至 `10/10`（两种 LoRA 均达 `10/10`），`faucet-open-v3` 均保持 `10/10`。</sub>

---

## 2. 为什么物体中途动了 3 cm，机械臂还是抓不准？

静态场景涨了 22.5 个点之后，我在 MuJoCo 里加了一个简单测试：让机械臂正常往前走，到第 15 步（还没碰到物体）时把机械臂关节锁住不动，只把物体平移 `±3 cm` 或 `±6 cm`（核对机械臂位姿误差为 `0.0`，物体移位误差 `0.00 mm`）。结果无论 `LoRA Full` 还是 `LoRA QK-only`，成功率都掉到了 `6/32 (18.8%)`。

顺着这个问题，我分三步查了原因：

### 第一步：先排除了“VLM 没看见”

把机械臂锁在原位、只移动物体重新渲染画面，用冻结 VLM 的输出特征做留一种子线性回归（Ridge），就能把物体的 3D 位置解到 **`7.9–14.3 mm`**（`coffee-push R²=0.938`、`bin-picking 0.902`、`push 0.841`、`pick-place 0.803`）。视觉主干看得很清楚，问题不在感知端。

<p align="center">
  <img src="assets/fig4_physical_counterfactual_strip.png" width="98%" alt="t=0 初始帧锁住机械臂只平移物体的零泄露物理反事实对照"/><br/>
  <sub><b>零泄露物理反事实实验示意（<code>t=0</code> 初始帧，<code>pick-place-v3</code>）：</b>机械臂关节完全锁死（<code>qpos diff = 0.0</code>），仅将红色物体平移 <code>±3 / ±6 cm</code>。在刚起步的 <code>t=0</code> 帧，原版和 LoRA 都还能正常跟着物体移位走（见图底数值）；但正如第二步所示，一旦机械臂走到 <code>t=15</code> 接近中段，这种视觉响应会骤降 <code>3.7×</code>。</sub>
</p>

### 第二步：越靠近物体越不看图，而且主要靠去噪最后一步定位置

把动作输出对物体移位的响应量出来，能看到两个很明显的现象：
- **接近中段响应变钝**：同样是还没碰到物体，走到 `t=15` 时（`n=31`），动作跟着物体移位走的幅度比刚起步 `t=0` 掉了 **`3.7×`**（`+0.59 → +0.16`）；如果只看 `LoRA VO` 这一半，甚至比原版还低（`+0.13`）。
- **最后一步去噪权重大**：把 10 步去噪拆开拼接，前 5 步（`k=0..4`）只决定了 `2.3%–7.9%` 的视觉定位，单单最后一步 `k=9 (τ=0.1)` 就占了 **`55.9%`（原版）到 `85.6%`（LoRA Full）**。

<p align="center">
  <img src="assets/fig5_flow_dynamics_and_servoing.png" width="98%" alt="接近中段视觉响应下降与去噪步拆解"/>
</p>

### 第三步：拆开 `QK` 和 `VO`，测“追物体”与“拉回原轨迹”谁更强

先把 `LoRA Full` 每层输出的变化量按来源拆开，发现 **`98.7%`** 的能量都在 `ΔV` 上，`QK` 只占 `1.24%`，`ΔO` 只有 `0.06%`。

接着在 `pick-place-v3` 的 `t=15`（`n=10`，未接触）上分别做小扰动测试，量两个方向的灵敏度：
- **`J_obj`（越大越跟手）**：只把物体挪一点，预测动作跟着偏多少。
- **`J_state_only` / `J_tcp_phys`（负值绝对值越大，说明手越固执）**：只把机械臂状态挪一点，模型把它往原轨迹拉回来的劲有多大。

<p align="center">
  <img src="assets/fig2_jacobian_and_energy.png" width="98%" alt="LoRA 能量占比与扰动灵敏度拆解"/>
</p>

| 模型（`pick-place-v3`, `t=15`, `n=10` 未接触） | 追物体幅度 `J_obj` ↑ | 画面里看自己手臂 `J_vis_arm` | 本体状态拉回 `J_state_only` | 总拉回力度 `J_tcp_phys` | 拉回 / 追物体比值 ↓ | `t=15 ±3cm` 闭环 (`N=32`) |
|---|---:|---:|---:|---:|---:|---:|
| 冻结原版 `SmolVLA` | `+0.0432` | `-0.0471` | `-0.3074` | `-0.4105` | `9.5×` | — |
| **LoRA Full (`QKVO, r=16`)** | `+0.0294` | `-0.0274` | `-0.3627` | `-0.4852` | **`16.5×`** | `6/32` (`18.8%`) |
| LoRA Full（推理时只保留 `QK`） | `+0.0683` | `-0.0711` | `-0.2905` | `-0.4146` | `6.1×` | — |
| **LoRA QK-only (`r=32`, 从头单训)** | **`+0.0796`** | `-0.0439` | **`-0.4328`** | **`-0.5655`** | `7.1×` | **`6/32` (`18.8%`)** |

这里有一个容易踩偏的直觉：把 `LoRA Full` 里的 `VO` 切掉时，追物体的响应 `J_obj` 立刻从 `+0.0294` 涨回了 `+0.0683`，一开始我还以为“干脆只训 `QK` 就能解决移位问题”。结果真把 `V` 和 `O` 锁死、用同样参数量从头训了一套 `LoRA QK-only (r=32)` 之后，`J_obj` 确实拉高到了 `+0.0796`，但它的状态拉回也跟着涨到了 `-0.4328`（动作特征相似度 `CKA = 0.970`），放进 `±3 cm` 闭环实测还是和 `LoRA Full` 打成平手（都是 **`6/32 = 18.8%`**）。

**小结**：只要还是在静态演示上做离线行为克隆，不管是改 `QKVO` 还是只改 `QK`，模型都很容易学会把“当前手臂状态”和“下一段轨迹”死死绑在一起。想扛住物体中途移动，单换 LoRA 挂载位置不够，需要动态扰动数据或在线纠偏。

---

<details>
<summary><b>训练和评测里踩过的几个坑（点击展开）</b></summary>

1. **动作裁剪和归一化统计错位**：MetaWorld 原始动作在送进基于未裁剪数据算出来的 `q01/q99` 统计之前，如果先被裁到了 `[-1, 1]`，会把 `bin-picking` 的速度压成原来的约 1/3。改回未裁剪统计对齐后，初始验证 MSE 直接降了 **`59.1%`**（`0.3047 → 0.1247`）。
2. **BF16 下 LoRA 漏乘 `alpha/r` 加上流匹配近零步 `1/t` 放大导致秩塌缩**：早期在 BF16 训练里没加标准 `alpha/r` 缩放，权重有效秩掉到了 `1.10`，把原本能做的任务训坏了。改成标准 `alpha/r = 2.0`、全程监控 SVD 有效秩（稳定在 `6.3–9.3`），再加上 10 步 ODE 直接监督之后就没再复现。
3. **第 0 步零偏移和 KV 缓存梯度核验**：每次训完或改结构，都用单测卡住两件事——初始化时 `max|dx| == 0.0`，以及把 KV 缓存挪到 10 步 ODE 外面之后梯度完全等价（`k_grad_cos = 1.0`）。
4. **无头渲染漂移和伪配对**：MuJoCo 默认抗锯齿和 TF32 会让同一套权重偶发跑出不同轨迹，评测代码里锁死了 `MSAA=0`、`TF32=off`、`B=1`，并用 `obs0_hash` 检查每局初始帧一致。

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
    repo_id="desperati0n/smolvla-metaworld-cross-attn-lora",
    subfolder="lora_qkvo_r16",   # 也提供："lora_qkvo_r8", "lora_qk_only_r32"
)
print(lora.count_parameters(), lora.spectral_audit())
```

从 `results/*.json` 重绘图表或验证下载权重：

```bash
python scripts/generate_figures.py
python scripts/load_from_hf.py --repo-id desperati0n/smolvla-metaworld-cross-attn-lora --subfolder lora_qkvo_r16
```

> **代码范围说明**：本仓库开源了核心 Cross-Attention LoRA 与 10 步可微 ODE 模块、配对统计校验工具、实测结果 JSON、绘图脚本、Hugging Face 权重与 CPU 单元测试；如需完整端到端 MetaWorld 闭环训练与仿真评测，还需搭配上游 `lerobot` + `metaworld` + `mujoco` 运行环境。

---

## 相关仓库与致谢

- 姊妹仓库：[**`pi05-runtime-failure-monitor`**](https://github.com/desperati0n/pi05-runtime-failure-monitor) —— 冻结 `π0.5 (2.3B)` 上的 `0.27M` 在线失败检测头（`AUROC 0.950`）和仿真状态回退恢复测试。
- 基于 [LeRobot](https://github.com/huggingface/lerobot)、[`jadechoghari/smolvla_metaworld`](https://huggingface.co/jadechoghari/smolvla_metaworld) 与 [MetaWorld](https://github.com/Farama-Foundation/Metaworld) 构建，采用 [MIT License](LICENSE) 开源。
