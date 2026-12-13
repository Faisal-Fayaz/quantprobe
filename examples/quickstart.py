"""Minimal Python API example for quantprobe."""

from __future__ import annotations

import torch

from quantprobe import (
    QuantConfig,
    audit_calibration_shift,
    generate_report,
    localize_faults,
    optimize_mixed_precision,
    quantize_model,
    trace_divergence,
)
from quantprobe.synthetic import evaluate_synthetic_task_accuracy, train_synthetic_model


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, prose_batches, dev_batches, test_batches = train_synthetic_model(
        seed=7, device=device, fault_mode="outlier_mlp_bottleneck"
    )

    cfg = QuantConfig(bits=4, group_size=64, symmetric=True, method="rtn")
    mpm = quantize_model(model, cfg)

    trace = trace_divergence(mpm, test_batches[:2], compute_logit_lens=True)
    loc = localize_faults(mpm, dev_batches, method="causal_rescue")
    cal = audit_calibration_shift(mpm, prose_batches, dev_batches, quant_cfg=cfg)
    opt = optimize_mixed_precision(
        mpm,
        loc,
        test_batches,
        keep_ratios=(0.0, 0.08, 0.16, 1.0),
        strategies=("quantprobe", "first_last", "weight_mse"),
        task_eval_fn=lambda w: {
            "pass_rate": evaluate_synthetic_task_accuracy(w.model, test_batches)
        },
    )

    print(
        "Top localized module:",
        loc.modules[0].name,
        "sens=",
        round(loc.modules[0].kl_sensitivity, 4),
    )
    print(
        "AURC-KL comparison:",
        {k: round(v["aurc_kl"], 4) for k, v in opt.strategy_summaries.items()},
    )
    generate_report(
        {
            "scenario": "quickstart",
            "device": str(device),
            "trace": trace.to_dict(),
            "localization": loc.to_dict(),
            "calibration": cal.to_dict(),
            "optimization": opt.to_dict(),
        },
        "runs/quickstart_report.html",
    )


if __name__ == "__main__":
    main()
