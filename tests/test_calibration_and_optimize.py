"""Tests for calibration-shift auditing and surgical mixed-precision optimization."""

from __future__ import annotations

from quantprobe.calibration import audit_calibration_shift
from quantprobe.localize import localize_faults
from quantprobe.optimize import (
    optimize_mixed_precision,
    optimize_multi_tier_precision,
    select_first_last_heuristic,
    select_greedy_dev_refined,
    select_knapsack,
    select_multi_tier_mckp,
    select_random,
)
from quantprobe.quantizers import QuantConfig, quantize_model
from quantprobe.synthetic import evaluate_synthetic_task_accuracy, train_synthetic_model


def test_audit_calibration_shift_detects_domain_mismatch() -> None:
    model, prose_batches, dev_batches, _ = train_synthetic_model(
        seed=9, steps=120, fault_mode="calibration_shift"
    )
    cfg = QuantConfig(bits=4, group_size=64, method="rtn")
    mpm = quantize_model(model, cfg)
    audit = audit_calibration_shift(mpm, prose_batches, dev_batches, quant_cfg=cfg)

    assert audit.summary["num_modules_audited"] == float(len(mpm.modules))
    assert audit.summary["max_channel_amplification"] > 1.0
    assert any(m.channel_peak_overflow_rate > 0.0 for m in audit.modules)


def test_knapsack_and_baselines_respect_byte_budgets() -> None:
    model, _, dev_batches, test_batches = train_synthetic_model(
        seed=7, steps=150, fault_mode="cascade_attention_fragility"
    )
    mpm = quantize_model(model, QuantConfig(bits=4, group_size=64))
    loc = localize_faults(mpm, dev_batches, method="causal_rescue", also_compute_taylor=False)

    total_extra = sum(m.extra_fp16_bytes for m in loc.modules)
    budget = int(0.12 * total_extra)
    cost_by_name = {m.name: m.extra_fp16_bytes for m in loc.modules}

    s_kp = select_knapsack(loc.modules, budget, value_fn=lambda m: m.kl_sensitivity)
    s_fl = select_first_last_heuristic(loc.modules, budget)
    s_rnd = select_random(loc.modules, budget, seed=42)

    assert sum(cost_by_name[n] for n in s_kp) <= budget
    assert sum(cost_by_name[n] for n in s_fl) <= budget
    assert sum(cost_by_name[n] for n in s_rnd) <= budget

    opt = optimize_mixed_precision(
        mpm,
        loc,
        test_batches[:2],
        keep_ratios=(0.0, 0.08, 0.20, 1.0),
        strategies=("quantprobe", "first_last", "weight_mse", "random"),
        task_eval_fn=lambda w: {
            "pass_rate": evaluate_synthetic_task_accuracy(w.model, test_batches)
        },
    )
    assert len(opt.points) == 4 * 4
    qp_0 = next(p for p in opt.points if p.strategy == "quantprobe" and p.target_keep_ratio == 0.0)
    qp_20 = next(
        p for p in opt.points if p.strategy == "quantprobe" and p.target_keep_ratio == 0.20
    )
    qp_1 = next(p for p in opt.points if p.strategy == "quantprobe" and p.target_keep_ratio == 1.0)
    assert qp_1.heldout_kl <= qp_0.heldout_kl + 1e-6
    assert qp_20.heldout_kl < qp_0.heldout_kl
    assert (qp_20.task_pass_rate or 0.0) >= (qp_0.task_pass_rate or 0.0)


def test_multi_tier_mckp_and_greedy_dev_refined() -> None:
    model, _, dev_batches, test_batches = train_synthetic_model(
        seed=13, steps=140, fault_mode="outlier_mlp_bottleneck"
    )
    mpm = quantize_model(model, QuantConfig(bits=3, group_size=64))
    loc = localize_faults(mpm, dev_batches, method="layer_rescue", also_compute_taylor=False)

    t_map = select_multi_tier_mckp(
        mpm,
        loc,
        target_bpw=4.5,
        candidate_tiers=("int3", "int4", "int8", "ref"),
        objective="kl_sensitivity",
    )
    mpm.set_precision_map(t_map)
    fp = mpm.weight_footprint()
    assert fp["effective_bpw"] <= 4.55
    assert set(t_map.values()).issubset({"int3", "int4", "int8", "ref"})

    t_map_floor = select_multi_tier_mckp(
        mpm,
        loc,
        target_bpw=4.6,
        candidate_tiers=("int3", "int4", "int8", "ref"),
        objective="kl_sensitivity",
        auto_floor=True,
    )
    assert "int3" not in t_map_floor.values()

    mt_opt = optimize_multi_tier_precision(
        mpm,
        loc,
        test_batches[:2],
        target_bpws=(3.75, 4.75),
        candidate_tiers=("int3", "int4", "int8", "ref"),
        strategies=("quantprobe_multitier", "mse_multitier", "quantprobe_binary"),
        dev_batches=dev_batches,
    )
    assert len(mt_opt.points) == 6
    assert all(p.tier_breakdown for p in mt_opt.points)
    assert all(p.precision_map for p in mt_opt.points)
    assert "quantprobe_multitier" in mt_opt.strategy_summaries

    budget = int(0.15 * sum(m.extra_fp16_bytes for m in loc.modules))
    greedy_sel = select_greedy_dev_refined(mpm, loc, dev_batches, budget_bytes=budget)
    cost_by_name = {m.name: m.extra_fp16_bytes for m in loc.modules}
    assert sum(cost_by_name[n] for n in greedy_sel) <= budget

    g_opt = optimize_mixed_precision(
        mpm,
        loc,
        test_batches[:2],
        keep_ratios=(0.0, 0.15, 1.0),
        strategies=("quantprobe", "quantprobe_greedy"),
        dev_batches=dev_batches,
    )
    g15 = next(
        p for p in g_opt.points if p.strategy == "quantprobe_greedy" and p.target_keep_ratio == 0.15
    )
    q0 = next(p for p in g_opt.points if p.strategy == "quantprobe" and p.target_keep_ratio == 0.0)
    assert g15.heldout_kl <= q0.heldout_kl + 1e-6
