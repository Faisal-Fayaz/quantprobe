"""Minimal offline Python API example for quantprobe v0.2."""

from __future__ import annotations

import torch

from quantprobe import (
    QuantConfig,
    audit_calibration_shift,
    export_all_recipes,
    generate_report,
    localize_faults,
    optimize_multi_tier_precision,
    quantize_model,
    trace_divergence,
)
from quantprobe.synthetic import evaluate_synthetic_task_accuracy, train_synthetic_model


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, prose_batches, dev_batches, test_batches = train_synthetic_model(
        seed=7, device=device, fault_mode="outlier_mlp_bottleneck"
    )

    cfg = QuantConfig(bits=3, group_size=64, symmetric=True, method="rtn")
    mpm = quantize_model(model, cfg)

    trace = trace_divergence(mpm, test_batches[:2], compute_logit_lens=True)
    loc = localize_faults(mpm, dev_batches, method="layer_rescue")
    cal = audit_calibration_shift(mpm, prose_batches, dev_batches, quant_cfg=cfg)
    opt = optimize_multi_tier_precision(
        mpm,
        loc,
        test_batches,
        target_bpws=(3.5, 4.0, 4.5),
        candidate_tiers=("int3", "int4", "int8", "ref"),
        dev_batches=dev_batches,
        task_eval_fn=lambda w: {
            "pass_rate": evaluate_synthetic_task_accuracy(w.model, test_batches)
        },
    )

    payload = {
        "scenario": "quickstart-multitier",
        "quant_config": cfg.to_dict(),
        "device": str(device),
        "trace": trace.to_dict(),
        "localization": loc.to_dict(),
        "calibration": cal.to_dict(),
        "optimization": opt.to_dict(),
    }
    payload["exports"] = export_all_recipes(
        payload,
        "runs/quickstart_recipes",
        strategy="quantprobe_multitier",
        target_bpw=4.0,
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
    print("Exported GGUF overrides:", payload["exports"]["llamacpp"]["num_overrides"])
    generate_report(payload, "runs/quickstart_report.html")


if __name__ == "__main__":
    main()
