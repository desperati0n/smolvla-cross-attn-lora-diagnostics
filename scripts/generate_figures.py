"""Reproducibly generate benchmark & causal diagnostic figures from ``results/*.json``."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#0F172A",
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
    }
)


def make_fig1_smolvla_benchmark() -> None:
    data = json.loads((RESULTS_DIR / "smolvla_lora_benchmark.json").read_text(encoding="utf-8"))
    r16_seen = data["lora_qkvo_r16"]["seen_4_h50"]
    qk_seen = data["lora_qk_only_r32"]["seen_4_h50"]
    r16_unseen = data["lora_qkvo_r16"]["unseen_8_h50"]
    qk_unseen = data["lora_qk_only_r32"]["unseen_8_h50"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.0, 1.35]})

    seen_tasks = ["coffee-push-v3", "pick-place-v3", "bin-picking-v3", "push-v3", "_pooled"]
    seen_labels = ["coffee-push", "pick-place", "bin-picking", "push", "Pooled\n(N=80)"]
    nat_s = [r16_seen[t]["nat_succ"] / r16_seen[t]["n"] * 100 for t in seen_tasks]
    r16_s = [r16_seen[t]["arm_succ"] / r16_seen[t]["n"] * 100 for t in seen_tasks]
    qk_s = [qk_seen[t]["qk_succ"] / qk_seen[t]["n"] * 100 for t in seen_tasks]

    x = np.arange(len(seen_tasks))
    w = 0.26
    b1 = ax1.bar(x - w, nat_s, w, label="Native Frozen SmolVLA", color="#94A3B8", edgecolor="#475569", linewidth=0.6)
    b2 = ax1.bar(x, qk_s, w, label="LoRA QK-only (r=32, 2.13M)", color="#0EA5E9", edgecolor="#0369A1", linewidth=0.6)
    b3 = ax1.bar(x + w, r16_s, w, label="LoRA QKVO (r=16, 2.13M)", color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.1f}%" if abs(h - round(h)) > 0.05 else f"{h:.0f}%"
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax1.axvline(3.5, color="#CBD5E1", linestyle=":", linewidth=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(seen_labels, fontsize=9)
    ax1.set_ylabel("Closed-Loop Success Rate (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 105)
    ax1.set_title("A. Seen Tasks (H=50, Paired N=80, Zero-Script MT50)", fontsize=11, fontweight="bold", pad=10)
    ax1.annotate(
        "+22.5pp (p=0.0014)\nR=24, H=6",
        xy=(4 + w, 53.5),
        xytext=(2.95, 79),
        fontsize=8.5,
        fontweight="bold",
        color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#2563EB", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2),
    )
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8)

    unseen_tasks = [
        "coffee-pull-v3",
        "peg-unplug-side-v3",
        "sweep-into-v3",
        "basketball-v3",
        "door-open-v3",
        "drawer-open-v3",
        "window-open-v3",
        "faucet-open-v3",
        "_pooled",
    ]
    unseen_labels = [
        "coffee\npull",
        "peg\nunplug",
        "sweep\ninto",
        "basket\nball",
        "door\nopen",
        "drawer\nopen",
        "window\nopen",
        "faucet\nopen",
        "Pooled\n(N=80)",
    ]
    nat_u = [r16_unseen[t]["nat_succ"] / r16_unseen[t]["n"] * 100 for t in unseen_tasks]
    r16_u = [r16_unseen[t]["arm_succ"] / r16_unseen[t]["n"] * 100 for t in unseen_tasks]
    qk_u = [qk_unseen[t]["qk_succ"] / qk_unseen[t]["n"] * 100 for t in unseen_tasks]

    x2 = np.arange(len(unseen_tasks))
    ax2.bar(x2 - w, nat_u, w, label="Native Frozen", color="#94A3B8", edgecolor="#475569", linewidth=0.6)
    ax2.bar(x2, qk_u, w, label="LoRA QK-only (r=32)", color="#0EA5E9", edgecolor="#0369A1", linewidth=0.6)
    ax2.bar(x2 + w, r16_u, w, label="LoRA QKVO (r=16)", color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.6)

    ax2.axvline(7.5, color="#CBD5E1", linestyle=":", linewidth=1.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(unseen_labels, fontsize=8)
    ax2.set_ylim(0, 122)
    ax2.set_title("B. Zero-Replay Unseen Generalization (8 Unseen Tasks, H=50, N=80)", fontsize=11, fontweight="bold", pad=10)
    ax2.annotate(
        "No catastrophic forgetting\nNative 45.0% | QK 43.8% | QKVO 40.0%",
        xy=(8, 46.5),
        xytext=(-0.2, 86),
        fontsize=8.5,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor="#16A34A", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )

    fig.suptitle(
        "Frozen-VLM SmolVLA 450M Cross-Attention LoRA (0.47% Params, 10-Step Differentiable ODE)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(ASSETS_DIR / "fig1_smolvla_lora_benchmark.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig2_mechanistic_jacobian() -> None:
    diag = json.loads((RESULTS_DIR / "smolvla_qk_vo_jacobian_shift.json").read_text(encoding="utf-8"))
    bench = json.loads((RESULTS_DIR / "smolvla_lora_benchmark.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.6), gridspec_kw={"width_ratios": [0.95, 1.35, 1.0]})

    energy = diag["lora_delta_o_energy_decomposition"]
    cats = ["ΔV\n(New Value)", "QK Reroute\n(In-Hull)", "ΔO\n(Out Proj)"]
    vals = [energy["new_V_energy_pct"], energy["reroute_QK_energy_pct"], energy["new_O_energy_pct"]]
    colors = ["#2563EB", "#10B981", "#F59E0B"]
    bars = ax1.bar(cats, vals, width=0.55, color=colors, edgecolor="#1E293B", linewidth=0.7)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Share of Layer Output ΔO Energy (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Cross-Attn LoRA Output Energy Split", fontsize=10.5, fontweight="bold", pad=10)
    ax1.text(
        0.5,
        0.52,
        "98.7% energy in ΔV drives\nin-domain capacity (+22.5pp),\nwhile 1.24% QK drives\nvisual servoing & OOD stability",
        transform=ax1.transAxes,
        ha="center",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFBEB", edgecolor="#D97706", lw=0.9),
    )

    jac = diag["four_way_physical_jacobian_t15"]["pick-place-v3"]["models"]
    m_keys = ["Native", "LoRA_Full_r16", "LoRA_QK_ablated", "LoRA_QK_standalone_r32"]
    m_labels = ["Native\nFrozen", "LoRA Full\n(r=16)", "LoRA QK\n(Ablated)", "LoRA QK\n(Indep. r=32)"]
    j_obj = [jac[m]["J_obj_20"] for m in m_keys]
    j_state = [abs(jac[m]["J_state_only_20"]) for m in m_keys]
    j_tcp = [abs(jac[m]["J_tcp_phys_20"]) for m in m_keys]

    x = np.arange(len(m_keys))
    w = 0.25
    ax2.bar(x - w, j_obj, w, label="Visual Object Gain |J_obj| (higher = better)", color="#10B981", edgecolor="#047857", lw=0.6)
    ax2.bar(x, j_state, w, label="Proprioceptive Pull |J_state| (shortcut)", color="#F97316", edgecolor="#C2410C", lw=0.6)
    ax2.bar(x + w, j_tcp, w, label="Total TCP Attractor |J_tcp|", color="#EF4444", edgecolor="#B91C1C", lw=0.6)
    for i in range(len(m_keys)):
        ratio = j_tcp[i] / max(j_obj[i], 1e-6)
        ax2.text(x[i] + w, j_tcp[i] + 0.018, f"{ratio:.1f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#991B1B")
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labels, fontsize=8.5)
    ax2.set_ylim(0, 0.68)
    ax2.set_ylabel("Dimensionless Coordinate Gain (20-step)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Mid-Approach (t=15) 4-Way Physical Jacobian (pick-place)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")

    r16_trace = bench["lora_qkvo_r16"]["val_trace"]
    qk_trace = bench["lora_qk_only_r32"]["val_trace"]
    ax3.plot([pt["step"] for pt in r16_trace], [pt["val_rel_sl1"] for pt in r16_trace], "-o", color="#1D4ED8", lw=2.0, ms=4.5, label="LoRA QKVO r=16 (val=0.650)")
    ax3.plot([pt["step"] for pt in qk_trace], [pt["val_rel_sl1"] for pt in qk_trace], "-s", color="#0EA5E9", lw=2.0, ms=4.5, label="LoRA QK-only r=32 (val=0.663)")
    ax3.axhline(1.0, color="#94A3B8", linestyle="--", lw=1.0, label="Native Frozen (1.00)")
    ax3.set_xlabel("Training Steps (10-Step ODE Rollouts)", fontsize=9.5, fontweight="bold")
    ax3.set_ylabel("Relative Validation SmoothL1", fontsize=9.5, fontweight="bold")
    ax3.set_ylim(0.55, 1.06)
    ax3.set_title("C. Offline Convergence vs Dynamic Shift Limit", fontsize=10.5, fontweight="bold", pad=10)
    ax3.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")
    ax3.text(
        0.5,
        0.10,
        "Dynamic t=15 (±3cm) Shift Closed-Loop (N=32):\nLoRA Full = 6/32 (18.8%) == LoRA QK = 6/32 (18.8%)\nOffline PEFT alone cannot cure proprioceptive lock-in",
        transform=ax3.transAxes,
        ha="center",
        fontsize=7.6,
        fontweight="bold",
        color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#DC2626", lw=0.9),
    )

    fig.suptitle(
        "Mechanistic Diagnostics: Why Offline Interface LoRA Helps Static Tasks Yet Stalls Under Mid-Episode Shifts",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "fig2_jacobian_and_energy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig5_flow_dynamics() -> None:
    d = json.loads((RESULTS_DIR / "smolvla_flow_dynamics_h1_h2_h3.json").read_text(encoding="utf-8"))
    h2 = d["h2_visual_vs_proprio_gain"]
    h3 = d["h3_flow_tau_splicing"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.6), gridspec_kw={"width_ratios": [1.1, 1.1, 1.0]})

    m_keys = ["Native", "LoRA_Full", "LoRA_QK", "LoRA_VO"]
    m_labels = ["Native\nFrozen", "LoRA Full\n(QKVO)", "LoRA QK\n(Ablated)", "LoRA VO\n(Ablated)"]
    t0_vals = [h2["SEEN_4_t0"]["models"][m]["g_vis_raw_peak"] for m in m_keys]
    t15_vals = [h2["SEEN_4_t15_noncontact"]["models"][m]["g_vis_raw_peak"] for m in m_keys]

    x = np.arange(len(m_keys))
    w = 0.34
    b1 = ax1.bar(x - w / 2, t0_vals, w, label="Start t=0 (n=40)", color="#2563EB", edgecolor="#1E3A8A", lw=0.6)
    b2 = ax1.bar(x + w / 2, t15_vals, w, label="Mid-Approach t=15 non-contact (n=31)", color="#F97316", edgecolor="#C2410C", lw=0.6)
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_labels, fontsize=8.5)
    ax1.set_ylim(0, 0.84)
    ax1.set_ylabel("Unclipped Visual Servoing Gain (g_vis)", fontsize=9.3, fontweight="bold")
    ax1.set_title("A. 3.7x Visual Gain Collapse at Mid-Approach (t=15)", fontsize=10.3, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")
    ax1.annotate(
        "3.7x drop (+0.59 → +0.16)",
        xy=(1 + w / 2, 0.21),
        xytext=(0.05, 0.72),
        fontsize=8,
        fontweight="bold",
        color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF7ED", edgecolor="#EA580C", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.1, connectionstyle="arc3,rad=-0.15"),
    )

    ks = np.arange(10)
    ax2.plot(ks, h3["LoRA_Full_t0"]["inst_g_vis_by_k"], "-o", color="#1D4ED8", lw=2.2, ms=5, label="LoRA Full (t=0)")
    ax2.plot(ks, h3["Native_t0"]["inst_g_vis_by_k"], "-s", color="#64748B", lw=2.0, ms=4.5, label="Native Frozen (t=0)")
    ax2.plot(ks, h3["LoRA_Full_t15"]["inst_g_vis_by_k"], "--^", color="#EA580C", lw=2.0, ms=5, label="LoRA Full (t=15)")
    ax2.axvspan(4.5, 9.4, color="#EFF6FF", alpha=0.6, zorder=0)
    ax2.text(7.0, 3.85, "Late low-noise\nsteps dominate", fontsize=8, fontweight="bold", color="#1E3A8A", ha="center")
    ax2.set_xticks(ks)
    ax2.set_xticklabels([f"k={k}" for k in ks], fontsize=8)
    ax2.set_xlabel("Rectified-Flow Denoising Step (τ = 1.0 → 0.1)", fontsize=9.3, fontweight="bold")
    ax2.set_ylabel("Instantaneous Visual Velocity Gain", fontsize=9.3, fontweight="bold")
    ax2.set_ylim(0, 4.55)
    ax2.set_title("B. Visual Sensitivity Ramps Into Final Step k=9", fontsize=10.3, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

    sp_keys = ["STEP0_ONLY", "EARLY_0_4", "LATE_5_9", "STEP9_ONLY"]
    sp_labels = ["Step 0\nOnly", "Early 5\n(k=0..4)", "Late 5\n(k=5..9)", "Final Step\n(k=9 Only)"]
    nat_sp = [h3["Native_t0"]["splicing"][k]["vis_frac_of_all_pk"] * 100 for k in sp_keys]
    lora_sp = [h3["LoRA_Full_t0"]["splicing"][k]["vis_frac_of_all_pk"] * 100 for k in sp_keys]

    x3 = np.arange(len(sp_keys))
    b3 = ax3.bar(x3 - w / 2, nat_sp, w, label="Native Frozen", color="#94A3B8", edgecolor="#475569", lw=0.6)
    b4 = ax3.bar(x3 + w / 2, lora_sp, w, label="LoRA Full (r=16)", color="#1D4ED8", edgecolor="#1E3A8A", lw=0.6)
    for bars in (b3, b4):
        for bar in bars:
            val = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(sp_labels, fontsize=8.3)
    ax3.set_ylim(0, 115)
    ax3.set_ylabel("Retained Visual Positioning (%)", fontsize=9.3, fontweight="bold")
    ax3.set_title("C. Causal Flow-Splicing Attribution (t=0)", fontsize=10.3, fontweight="bold", pad=10)
    ax3.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

    fig.suptitle(
        "Flow-Matching VLA Control Dynamics: Mid-Approach Visual Collapse & Final-Step Denoising Dominance",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "fig5_flow_dynamics_and_servoing.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_smolvla_benchmark()
    make_fig2_mechanistic_jacobian()
    make_fig5_flow_dynamics()
    print("Generated SmolVLA figures in", ASSETS_DIR)
