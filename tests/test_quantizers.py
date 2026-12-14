"""Tests for bit-packing, integer quantization, AWQ search, and SwitchableQuantLinear."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from quantprobe.quantizers import (
    QuantConfig,
    SwitchableQuantLinear,
    pack_codes,
    quantize_model,
    quantize_weight_matrix,
    search_awq_scale,
    unpack_codes,
)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("cols", [1, 3, 7, 8, 13, 64, 129])
def test_pack_unpack_exact_roundtrip(bits: int, cols: int) -> None:
    torch.manual_seed(0)
    rows = 5
    max_code = (1 << bits) - 1
    codes = torch.randint(0, max_code + 1, (rows, cols), dtype=torch.int32)
    packed, orig_cols = pack_codes(codes, bits)
    assert orig_cols == cols
    assert packed.dtype == torch.uint8

    # Verify packed byte count matches bit budget
    if bits == 8:
        expected_cols = cols
    elif bits == 4:
        expected_cols = math.ceil(cols / 2)
    elif bits == 2:
        expected_cols = math.ceil(cols / 4)
    else:
        expected_cols = math.ceil(cols / 8) * 3
    assert packed.shape == (rows, expected_cols)

    unpacked = unpack_codes(packed, bits, orig_cols, (rows,))
    assert torch.equal(codes, unpacked)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("group_size", [0, -1, 32, 64])
@pytest.mark.parametrize("symmetric", [True, False])
def test_quantize_weight_matrix_shapes_and_quality(
    bits: int, group_size: int, symmetric: bool
) -> None:
    torch.manual_seed(42)
    w = torch.randn(17, 99) * 0.2
    cfg = QuantConfig(bits=bits, group_size=group_size, symmetric=symmetric)
    state = quantize_weight_matrix(w, cfg)
    w_hat = state.dequantize()
    assert w_hat.shape == w.shape
    assert math.isfinite(state.weight_mse)
    assert math.isfinite(state.weight_sqnr_db)
    if bits == 8:
        assert state.weight_sqnr_db > 30.0
    elif bits == 4:
        assert state.weight_sqnr_db > 14.0


def test_storage_bytes_decrease_with_lower_bits() -> None:
    torch.manual_seed(1)
    w = torch.randn(64, 128)
    b8 = quantize_weight_matrix(w, QuantConfig(bits=8, group_size=64)).storage_bytes()
    b4 = quantize_weight_matrix(w, QuantConfig(bits=4, group_size=64)).storage_bytes()
    b3 = quantize_weight_matrix(w, QuantConfig(bits=3, group_size=64)).storage_bytes()
    b2 = quantize_weight_matrix(w, QuantConfig(bits=2, group_size=64)).storage_bytes()
    assert b8 > b4 > b3 > b2


def test_awq_scale_reduces_output_error_with_activation_outliers() -> None:
    torch.manual_seed(123)
    in_f, out_f = 128, 64
    w = torch.randn(out_f, in_f) * 0.1
    # Make weight row/column interaction sensitive on outlier input channels 0..3
    x = torch.randn(128, in_f) * 0.2
    x[:, :4] *= 30.0
    act_mean = x.abs().mean(dim=0)

    cfg = QuantConfig(bits=3, group_size=64, symmetric=True, method="awq")
    s_awq = search_awq_scale(w, act_mean, x, cfg)

    y_ref = x @ w.t()
    w_rtn = quantize_weight_matrix(w, QuantConfig(bits=3, group_size=64)).dequantize()
    w_awq = quantize_weight_matrix(w, cfg, input_scale=s_awq).dequantize_effective()

    mse_rtn = float((y_ref - x @ w_rtn.t()).pow(2).mean().item())
    mse_awq = float((y_ref - x @ w_awq.t()).pow(2).mean().item())
    assert mse_awq <= mse_rtn


def test_switchable_linear_ref_and_quant_modes() -> None:
    torch.manual_seed(5)
    lin = nn.Linear(48, 24, bias=True)
    x = torch.randn(3, 10, 48)
    expected_ref = lin(x)

    sw = SwitchableQuantLinear("test.lin", lin, QuantConfig(bits=4, group_size=32))
    sw.set_mode("ref")
    out_ref = sw(x)
    assert torch.allclose(out_ref, expected_ref, atol=1e-6)

    sw.set_mode("quant")
    out_q = sw(x)
    assert out_q.shape == expected_ref.shape
    assert not torch.allclose(out_q, expected_ref, atol=1e-6)
    assert sw.active_weight_bytes() < sw.ref_storage_bytes


def test_mixed_precision_model_tied_embedding_and_footprint() -> None:
    class TiedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.proj = nn.Linear(16, 16, bias=False)
            self.lm_head = nn.Linear(16, 32, bias=False)
            self.lm_head.weight = self.emb.weight

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.proj(self.emb(ids)))

    net = TiedNet()
    mpm = quantize_model(net, QuantConfig(bits=4, group_size=16), include_lm_head=True)
    assert "lm_head" in mpm._tied_ref_modules

    mpm.set_all_mode("quant")
    fp_q = mpm.weight_footprint()
    mpm.set_all_mode("ref")
    fp_ref = mpm.weight_footprint()
    assert fp_q["active_bytes"] < fp_ref["active_bytes"]
    assert fp_q["effective_bpw"] < fp_ref["effective_bpw"]


def test_cached_eval_matches_uncached_exactly() -> None:
    torch.manual_seed(11)
    net = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16))
    x = torch.randn(4, 32)
    mpm = quantize_model(net, QuantConfig(bits=4, group_size=16))

    mpm.set_all_mode("quant")
    y_uncached = mpm.model(x)
    with mpm.cached_eval():
        y_cached_1 = mpm.model(x)
        mpm.set_ref_modules({"0"})
        y_mixed = mpm.model(x)
        mpm.set_all_mode("quant")
        y_cached_2 = mpm.model(x)

    assert torch.equal(y_uncached, y_cached_1)
    assert torch.equal(y_uncached, y_cached_2)
    assert not torch.equal(y_uncached, y_mixed)


def test_multitier_switchable_and_cached_eval() -> None:
    torch.manual_seed(17)
    net = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16))
    x = torch.randn(3, 32)
    mpm = quantize_model(net, QuantConfig(bits=3, group_size=16))
    mpm.prepare_tiers(("int3", "int4", "int8", "ref"))

    t_map = {"0": "int8", "2": "int4"}
    mpm.set_precision_map(t_map)
    assert mpm.active_tier_map() == {"0": "int8", "2": "int4"}

    tb = mpm.tier_breakdown()
    total_frac = sum(v["weight_fraction"] for v in tb.values())
    assert abs(total_frac - 1.0) < 1e-6
    assert tb["int8"]["weight_fraction"] > 0.5 and tb["int4"]["weight_fraction"] > 0.2

    y_uncached = mpm.model(x)
    with mpm.cached_eval():
        y_cached = mpm.model(x)
        assert torch.equal(y_uncached, y_cached)

        mpm.set_precision_map({"0": "int3", "2": "ref"})
        y_sw = mpm.model(x)
        assert not torch.equal(y_cached, y_sw)

        mpm.set_precision_map(t_map)
        y_restored = mpm.model(x)
        assert torch.equal(y_cached, y_restored)
