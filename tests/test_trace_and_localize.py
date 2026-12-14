"""Tests for divergence tracing, logit-lens probing, and fault localization."""

from __future__ import annotations

import pytest

from quantprobe.adapters import inspect_model_structure
from quantprobe.localize import localize_faults
from quantprobe.quantizers import QuantConfig, quantize_model
from quantprobe.synthetic import train_synthetic_model
from quantprobe.trace import trace_divergence


def test_inspect_model_structure_synthetic() -> None:
    model, _, dev_batches, _ = train_synthetic_model(seed=1, steps=40, fault_mode="clean_control")
    struct = inspect_model_structure(model)
    assert len(struct.blocks) == 6
    assert struct.final_norm is not None
    assert struct.lm_head is not None
    assert dev_batches[0]["input_ids"].ndim == 2


def test_trace_divergence_int8_vs_int3() -> None:
    model, _, _, test_batches = train_synthetic_model(
        seed=2, steps=120, fault_mode="outlier_mlp_bottleneck"
    )

    mpm8 = quantize_model(model, QuantConfig(bits=8, group_size=64))
    t8 = trace_divergence(mpm8, test_batches[:2], compute_logit_lens=True)
    assert len(t8.layer_profile) == 6
    assert t8.summary["mean_kl"] < 0.05
    assert t8.worst_tokens[0].layer_logit_lens_kl is not None
    assert len(t8.worst_tokens[0].layer_logit_lens_kl) == 6

    # Unwrap cleanly by training a fresh reference model for INT3 test
    model3, _, _, test_batches3 = train_synthetic_model(
        seed=2, steps=120, fault_mode="outlier_mlp_bottleneck"
    )
    mpm3 = quantize_model(model3, QuantConfig(bits=3, group_size=64))
    t3 = trace_divergence(mpm3, test_batches3[:2], compute_logit_lens=True)
    assert t3.summary["mean_kl"] > t8.summary["mean_kl"]


@pytest.mark.parametrize("method", ["causal_rescue", "causal_fault", "layer_rescue", "taylor"])
def test_localize_faults_identifies_planted_bottleneck(method: str) -> None:
    model, _, dev_batches, _ = train_synthetic_model(
        seed=7, steps=240, fault_mode="outlier_mlp_bottleneck"
    )
    mpm = quantize_model(model, QuantConfig(bits=4, group_size=64))
    loc = localize_faults(mpm, dev_batches, method=method, also_compute_taylor=True)

    assert len(loc.modules) == len(mpm.modules)
    assert loc.baseline_kl > 0.0
    assert any(m.kl_sensitivity > 0.0 for m in loc.modules)
    assert "spearman_vs_weight_mse" in loc.rank_correlations
    if method != "taylor":
        assert loc.rank_correlations.get("spearman_vs_taylor", 0.0) > 0.05
    top5 = loc.top_k_names(5)
    assert "blocks.3.mlp.down_proj" in top5


def test_localize_strong_taylor_agreement_int3() -> None:
    model, _, dev_batches, _ = train_synthetic_model(
        seed=7, steps=240, fault_mode="outlier_mlp_bottleneck"
    )
    mpm = quantize_model(model, QuantConfig(bits=3, group_size=64))
    loc = localize_faults(mpm, dev_batches, method="causal_rescue", also_compute_taylor=True)
    assert loc.rank_correlations.get("spearman_vs_taylor", 0.0) > 0.5
