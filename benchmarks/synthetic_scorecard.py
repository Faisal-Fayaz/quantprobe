"""Frozen synthetic validation scorecard across planted fault regimes and negative controls."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from quantprobe.calibration import audit_calibration_shift
from quantprobe.localize import localize_faults
from quantprobe.optimize import optimize_mixed_precision
from quantprobe.quantizers import QuantConfig, quantize_model
from quantprobe.report import generate_report
from quantprobe.synthetic import evaluate_synthetic_task_accuracy, train_synthetic_model

SCENARIOS: list[tuple[str, list[str], int]] = [
    ("outlier_mlp_bottleneck", ["blocks.3.mlp.down_proj"], 4),
    ("cascade_attention_fragility", ["blocks.1.attn.o_proj"], 4),
    ("calibration_shift", ["blocks.2.mlp.down_proj", "blocks.2.mlp.up_proj"], 4),
    ("clean_control", [], 8),
]


def run_scorecard(seeds: tuple[int, ...] = (7, 19, 42)) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    first_report_payload: dict[str, Any] | None = None

    for scenario, expected_targets, bits in SCENARIOS:
        for seed in seeds:
            model, prose_batches, dev_batches, test_batches = train_synthetic_model(
                seed=seed, device=device, steps=240, fault_mode=scenario
            )
            cfg = QuantConfig(bits=bits, group_size=64, symmetric=True, method="rtn")
            mpm = quantize_model(model, cfg, include_lm_head=False)

            mpm.set_all_mode("ref")
            ref_acc = evaluate_synthetic_task_accuracy(mpm.model, test_batches)
            mpm.set_all_mode("quant")
            quant_acc = evaluate_synthetic_task_accuracy(mpm.model, test_batches)

            loc = localize_faults(
                mpm, dev_batches, method="causal_rescue", also_compute_taylor=True
            )
            cal = audit_calibration_shift(mpm, prose_batches, dev_batches, quant_cfg=cfg)
            opt = optimize_mixed_precision(
                mpm,
                loc,
                test_batches,
                keep_ratios=(0.0, 0.04, 0.08, 0.16, 0.25, 1.0),
                strategies=("quantprobe", "first_last", "weight_mse", "random"),
                task_eval_fn=lambda w, tb=test_batches: {
                    "pass_rate": evaluate_synthetic_task_accuracy(w.model, tb)
                },
            )

            top3 = loc.top_k_names(3)
            hit_top3 = True if not expected_targets else any(t in top3 for t in expected_targets)
            qp_low = max(
                (
                    p
                    for p in opt.points
                    if p.strategy == "quantprobe" and p.target_keep_ratio <= 0.17
                ),
                key=lambda p: (p.task_pass_rate or 0.0, -p.heldout_kl),
            )
            fl_low = max(
                (
                    p
                    for p in opt.points
                    if p.strategy == "first_last" and p.target_keep_ratio <= 0.17
                ),
                key=lambda p: (p.task_pass_rate or 0.0, -p.heldout_kl),
            )

            row = {
                "scenario": scenario,
                "seed": seed,
                "bits": bits,
                "expected_targets": expected_targets,
                "top3_localized": top3,
                "hit_top3": hit_top3,
                "ref_acc": ref_acc,
                "quant_acc": quant_acc,
                "qp_repaired_acc_le16pct": qp_low.task_pass_rate,
                "fl_repaired_acc_le16pct": fl_low.task_pass_rate,
                "qp_keep_fraction": qp_low.achieved_ref_fraction,
                "spearman_causal_vs_taylor": loc.rank_correlations.get("spearman_vs_taylor"),
                "spearman_causal_vs_mse": loc.rank_correlations.get("spearman_vs_weight_mse"),
                "aurc_kl_quantprobe": opt.strategy_summaries["quantprobe"]["aurc_kl"],
                "aurc_kl_first_last": opt.strategy_summaries["first_last"]["aurc_kl"],
                "aurc_kl_weight_mse": opt.strategy_summaries["weight_mse"]["aurc_kl"],
                "aurc_kl_random": opt.strategy_summaries["random"]["aurc_kl"],
                "calib_max_amp": cal.summary["max_channel_amplification"],
            }
            rows.append(row)

            if scenario == "outlier_mlp_bottleneck" and seed == seeds[0]:
                first_report_payload = {
                    "scenario": scenario,
                    "device": str(device),
                    "quant_config": cfg.to_dict(),
                    "ref_accuracy": ref_acc,
                    "quant_accuracy": quant_acc,
                    "localization": loc.to_dict(),
                    "calibration": cal.to_dict(),
                    "optimization": opt.to_dict(),
                }

    fault_rows = [r for r in rows if r["expected_targets"]]
    agg = {
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "num_runs": len(rows),
        "fault_top3_hit_rate": sum(1 for r in fault_rows if r["hit_top3"])
        / max(1, len(fault_rows)),
        "mean_spearman_taylor": sum(r["spearman_causal_vs_taylor"] or 0.0 for r in fault_rows)
        / max(1, len(fault_rows)),
        "mean_spearman_mse": sum(r["spearman_causal_vs_mse"] or 0.0 for r in fault_rows)
        / max(1, len(fault_rows)),
        "mean_quant_acc_faults": sum(r["quant_acc"] for r in fault_rows) / max(1, len(fault_rows)),
        "mean_qp_repaired_acc_faults": sum(r["qp_repaired_acc_le16pct"] for r in fault_rows)
        / max(1, len(fault_rows)),
        "mean_fl_repaired_acc_faults": sum(r["fl_repaired_acc_le16pct"] for r in fault_rows)
        / max(1, len(fault_rows)),
        "qp_beats_first_last_aurc_kl_rate": sum(
            1 for r in fault_rows if r["aurc_kl_quantprobe"] < r["aurc_kl_first_last"]
        )
        / max(1, len(fault_rows)),
        "qp_beats_mse_aurc_kl_rate": sum(
            1 for r in fault_rows if r["aurc_kl_quantprobe"] < r["aurc_kl_weight_mse"]
        )
        / max(1, len(fault_rows)),
        "clean_control_min_quant_acc": min(
            r["quant_acc"] for r in rows if not r["expected_targets"]
        ),
    }

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"aggregate": agg, "runs": rows}
    (out_dir / "published_synthetic_scorecard.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    if first_report_payload is not None:
        generate_report(first_report_payload, out_dir / "synthetic_demo_report.html")
    return result


if __name__ == "__main__":
    res = run_scorecard()
    print(json.dumps(res["aggregate"], indent=2))
