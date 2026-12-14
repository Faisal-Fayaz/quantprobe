"""High-level one-liner orchestration API for quantprobe."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch.nn as nn

from .calibration import audit_calibration_shift
from .evals import (
    evaluate_perplexity,
    evaluate_structured_tasks,
    get_builtin_corpus,
    tokenize_task_pairs,
    tokenize_texts,
)
from .export import export_all_recipes
from .localize import localize_faults
from .optimize import optimize_mixed_precision, optimize_multi_tier_precision
from .quantizers import MixedPrecisionModel, QuantConfig, quantize_model
from .report import generate_report
from .trace import trace_divergence


def probe_model(
    model: nn.Module,
    tokenizer: Any,
    quant_config: QuantConfig | None = None,
    *,
    model_name: str | None = None,
    loc_method: str = "layer_rescue",
    multi_tier: bool = False,
    candidate_tiers: tuple[str, ...] = ("int3", "int4", "int8", "ref"),
    target_bpws: tuple[float, ...] = (3.5, 4.0, 4.25, 4.75),
    keep_ratios: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.25, 1.0),
    greedy_refine: bool = False,
    calibration_domain: str = "prose",
    evaluate_tasks: bool = True,
    max_new_tokens: int = 160,
    include_lm_head: bool = False,
    offload_ref_to_cpu: bool = False,
    batch_size: int = 6,
    out_dir: str | Path | None = None,
    export_dir: str | Path | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run full fault localization, calibration-shift audit, repair optimization, and export."""
    cfg = quant_config or QuantConfig(bits=3, group_size=64, symmetric=True, method="rtn")
    params = list(model.parameters())
    if not params:
        raise ValueError("probe_model requires a parameterized nn.Module")
    device = params[0].device
    dtype = params[0].dtype
    model.eval()

    def _notify(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    corpus = get_builtin_corpus()
    cal_batches = tokenize_texts(
        tokenizer, corpus["calibration_prose"], device=device, batch_size=4
    )
    heldout_prose_batches = tokenize_texts(
        tokenizer, corpus["heldout_prose"], device=device, batch_size=4
    )
    dev_batches = tokenize_task_pairs(
        tokenizer, corpus["localization_dev"], device=device, batch_size=batch_size
    )
    test_pair_batches = tokenize_task_pairs(
        tokenizer, corpus["heldout_test"], device=device, batch_size=batch_size
    )

    if calibration_domain == "prose":
        active_cal_batches = cal_batches
    elif calibration_domain == "mixed":
        active_cal_batches = cal_batches + dev_batches[:2]
    elif calibration_domain == "dev":
        active_cal_batches = dev_batches
    else:
        raise ValueError(
            f"Unknown calibration_domain '{calibration_domain}'; expected prose, mixed, or dev"
        )

    _notify(f"Wrapping linear layers with {cfg.label()} (calibration={calibration_domain})...")
    mpm = quantize_model(
        model,
        cfg,
        include_lm_head=include_lm_head,
        offload_ref_to_cpu=offload_ref_to_cpu,
        calibration_batches=active_cal_batches if cfg.method == "awq" else None,
    )

    _notify("Tracing layer & logit-lens divergence...")
    trace = trace_divergence(
        mpm,
        test_pair_batches[:8],
        tokenizer=tokenizer,
        compute_logit_lens=True,
    )

    _notify(f"Localizing faults via {loc_method}...")
    loc = localize_faults(
        mpm,
        dev_batches,
        method=loc_method,
        also_compute_taylor=True,
    )

    _notify("Auditing calibration-domain shift...")
    cal = audit_calibration_shift(mpm, active_cal_batches, dev_batches, quant_cfg=cfg)

    def _eval_fn(wrapper: MixedPrecisionModel) -> dict[str, Any]:
        task_res = evaluate_structured_tasks(
            wrapper.model,
            tokenizer,
            corpus["heldout_test"],
            device=device,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
        ppl = evaluate_perplexity(wrapper.model, heldout_prose_batches)
        task_res["perplexity"] = ppl
        return task_res

    eval_hook = _eval_fn if evaluate_tasks else None

    if multi_tier:
        _notify(f"Running multi-tier MCKP sweep across tiers {candidate_tiers}...")
        opt = optimize_multi_tier_precision(
            mpm,
            loc,
            test_pair_batches,
            target_bpws=target_bpws,
            candidate_tiers=candidate_tiers,
            strategies=("quantprobe_multitier", "mse_multitier", "quantprobe_binary"),
            task_eval_fn=eval_hook,
            dev_batches=dev_batches,
        )
    else:
        _notify("Running surgical Pareto sweep on held-out tasks...")
        strats = (
            ("quantprobe", "quantprobe_greedy", "first_last", "weight_mse", "random")
            if greedy_refine
            else ("quantprobe", "first_last", "weight_mse", "random")
        )
        opt = optimize_mixed_precision(
            mpm,
            loc,
            test_pair_batches,
            keep_ratios=keep_ratios,
            strategies=strats,
            task_eval_fn=eval_hook,
            dev_batches=dev_batches if greedy_refine else None,
        )

    resolved_name = model_name or model.__class__.__name__
    payload: dict[str, Any] = {
        "scenario": f"hf-audit:{Path(resolved_name).name}",
        "model": resolved_name,
        "device": str(device),
        "dtype": str(dtype),
        "calibration_domain": calibration_domain,
        "quant_config": cfg.to_dict(),
        "trace": trace.to_dict(),
        "localization": loc.to_dict(),
        "calibration": cal.to_dict(),
        "optimization": opt.to_dict(),
    }

    target_export = (
        Path(export_dir)
        if export_dir is not None
        else (Path(out_dir) / "recipes" if out_dir is not None else None)
    )
    if target_export is not None:
        _notify(f"Exporting llama.cpp / torchao / llm-compressor recipes to {target_export}...")
        payload["exports"] = export_all_recipes(payload, target_export)

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        generate_report(payload, out_path / "report.html")

    return payload
