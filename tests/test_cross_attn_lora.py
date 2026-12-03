"""Fast CPU unit tests for SmolVLA Cross-Attention LoRA and paired statistics."""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.adapters import SmolVLACrossAttnLoRA
from src.evaluation import (
    auroc_exact,
    clopper_pearson_upper_onesided,
    mcnemar_exact_p,
    obs0_hash,
    paired_bootstrap_ci,
)
from src.training import compute_uniform_smoothl1


def test_lora_parameter_counts_and_exact_param_matching() -> None:
    lora_r8 = SmolVLACrossAttnLoRA(n_layers=32, rank=8, alpha=16.0, mode="qkvo")
    lora_r16 = SmolVLACrossAttnLoRA(n_layers=32, rank=16, alpha=32.0, mode="qkvo")
    lora_qk_r32 = SmolVLACrossAttnLoRA(n_layers=32, rank=32, alpha=64.0, mode="qk")

    assert lora_r8.count_parameters() == 1_064_960
    assert lora_r16.count_parameters() == 2_129_920
    assert lora_qk_r32.count_parameters() == 2_129_920
    assert lora_r16.count_parameters() == lora_qk_r32.count_parameters()


def test_lora_zero_init_bit_exact_identity() -> None:
    torch.manual_seed(0)
    lora = SmolVLACrossAttnLoRA(n_layers=2, rank=16, alpha=32.0, mode="qkvo")
    base_q = nn.Linear(480, 960, bias=False)
    x = torch.randn(2, 10, 480)
    y_base = base_q(x)
    y_lora = lora.apply_proj(x, base_q, "q", layer_idx=0)
    assert float((y_lora - y_base).abs().max().item()) == 0.0


def test_lora_qk_mode_leaves_v_and_o_frozen() -> None:
    torch.manual_seed(1)
    lora_qk = SmolVLACrossAttnLoRA(n_layers=2, rank=32, alpha=64.0, mode="qk")
    with torch.no_grad():
        for p in lora_qk.parameters():
            p.normal_(0.0, 0.05)
    base_v = nn.Linear(320, 320, bias=False)
    base_o = nn.Linear(960, 480, bias=False)
    xv = torch.randn(1, 8, 320)
    xo = torch.randn(1, 8, 960)
    assert float((lora_qk.apply_proj(xv, base_v, "v", 0) - base_v(xv)).abs().max().item()) == 0.0
    assert float((lora_qk.apply_proj(xo, base_o, "o", 0) - base_o(xo)).abs().max().item()) == 0.0


def test_safetensors_save_and_load_roundtrip() -> None:
    torch.manual_seed(42)
    lora = SmolVLACrossAttnLoRA(n_layers=4, rank=8, alpha=16.0, mode="qkvo")
    with torch.no_grad():
        for p in lora.parameters():
            p.normal_(0.0, 0.02)
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "lora_test"
        lora.save_pretrained(out_dir)
        reloaded = SmolVLACrossAttnLoRA.from_local_dir(out_dir)
    for k, v in lora.state_dict().items():
        assert float((v - reloaded.state_dict()[k]).abs().max().item()) == 0.0
    audit = reloaded.spectral_audit()
    assert set(audit.keys()) == {"q", "k", "v", "o"}
    assert audit["q"]["mean_eff_rank"] > 1.0


def test_uniform_smoothl1_and_paired_stats() -> None:
    pred = torch.zeros(2, 50, 32)
    target = torch.ones(2, 50, 32)
    valid = torch.ones(2, 50)
    loss, per_sample = compute_uniform_smoothl1(pred, target, valid, action_dim=4, beta=0.06)
    assert per_sample.shape == (2,)
    assert float(loss.item()) > 0.9

    assert pytest.approx(mcnemar_exact_p(24, 6), abs=1e-5) == 0.001431
    assert auroc_exact([False, False, True, True], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert clopper_pearson_upper_onesided(0, 20, alpha=0.05) < 0.15
    assert paired_bootstrap_ci([False] * 10, [True] * 10) == (1.0, 1.0)
    assert len(obs0_hash(np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((39,), dtype=np.float32))) == 16
