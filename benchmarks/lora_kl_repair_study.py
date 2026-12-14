"""Benchmark surgical LoRA KL-distillation repair on quantized Qwen2.5-0.5B bottlenecks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantprobe import (
    QuantConfig,
    detach_lora_repairs,
    distill_quantized_repair,
    evaluate_perplexity,
    evaluate_structured_tasks,
    get_builtin_corpus,
    quantize_model,
)
from quantprobe.evals import tokenize_task_pairs, tokenize_texts
from quantprobe.export import resolve_precision_map_from_payload


def _measure_heldout_kl(
    mpm: Any,
    test_batches: list[dict[str, torch.Tensor]],
    precision_map: dict[str, str],
) -> float:
    from quantprobe.trace import trace_divergence

    tr = trace_divergence(
        mpm, test_batches[:6], compute_logit_lens=False, precision_map=precision_map
    )
    return round(float(tr.summary["mean_kl"]), 6)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only-multitier", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    model_path = "/home/faisal/projects/ferrule/models/Qwen2.5-0.5B-Instruct"
    ablation_path = Path(
        "/home/faisal/projects/quantprobe/benchmarks/results/published_qwen25_05b_multitier_ablation.json"
    )
    ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
    loc_modules = ablation["localization"]["modules"]
    qp_top16 = [m["name"] for m in loc_modules[:16]]
    mse_top16 = [
        m["name"] for m in sorted(loc_modules, key=lambda x: x["weight_mse"], reverse=True)[:16]
    ]
    p_mt_400, _ = resolve_precision_map_from_payload(
        ablation, strategy="quantprobe_multitier", target_bpw=4.0
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device).eval()

    corpus = get_builtin_corpus()
    cal_prose = tokenize_texts(tok, corpus["calibration_prose"][:8], device=device, batch_size=2)
    dev_batches = tokenize_task_pairs(tok, corpus["localization_dev"], device=device, batch_size=2)
    test_batches = tokenize_task_pairs(tok, corpus["heldout_test"], device=device, batch_size=4)
    h_prose = tokenize_texts(tok, corpus["heldout_prose"], device=device, batch_size=4)
    mixed_distill_batches = cal_prose + dev_batches

    cfg = QuantConfig(bits=3, group_size=64, symmetric=True, method="rtn")
    mpm = quantize_model(model, cfg, offload_ref_to_cpu=(device.type == "cuda"))
    mpm.prepare_tiers(("int3", "int4", "int8", "ref"))
    all_mods = list(mpm.modules)

    def _eval_row(
        label: str,
        base_bpw: float,
        precision_map: dict[str, str],
        rep: Any | None = None,
    ) -> dict[str, Any]:
        t_eval = evaluate_structured_tasks(
            mpm.model, tok, corpus["heldout_test"], device=device, max_new_tokens=160, batch_size=6
        )
        ppl = evaluate_perplexity(mpm.model, h_prose)
        h_kl = _measure_heldout_kl(mpm, test_batches, precision_map)
        extra_bpw = rep.extra_bpw if rep is not None else 0.0
        return {
            "condition": label,
            "base_bpw": round(base_bpw, 4),
            "extra_bpw": extra_bpw,
            "effective_bpw": round(base_bpw + extra_bpw, 4),
            "trainable_params": rep.trainable_params if rep is not None else 0,
            "distill_kl_before": rep.dev_kl_before if rep is not None else None,
            "distill_kl_after": rep.dev_kl_after if rep is not None else None,
            "heldout_kl": h_kl,
            "heldout_prose_ppl": round(float(ppl), 2),
            "task_pass_rate": round(float(t_eval["pass_rate"]), 4),
            "tasks_passed": int(t_eval["passed"]),
            "tasks_total": int(t_eval["total"]),
            "passed_ids": [r["task_id"] for r in t_eval["results"] if r["passed"]],
        }

    out_path = Path(
        "/home/faisal/projects/quantprobe/benchmarks/results/published_qwen25_05b_lora_kl_repair.json"
    )
    results: list[dict[str, Any]] = []
    int3_map = dict.fromkeys(all_mods, "int3")

    if args.only_multitier and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        results.extend(
            r for r in prev["results"] if not r["condition"].startswith("quantprobe_multitier_4.00")
        )
    else:
        # 1. Uniform INT3 baseline + LoRA KL (weight-MSE vs quantprobe targets, mixed prose+dev)
        mpm.set_precision_map(int3_map)
        int3_bpw = mpm.weight_footprint()["effective_bpw"]
        results.append(_eval_row("uniform_int3_baseline", int3_bpw, int3_map))

        for label, targets in [
            ("int3_lora_kl_top16_mse", mse_top16),
            ("int3_lora_kl_top16_quantprobe", qp_top16),
        ]:
            rep = distill_quantized_repair(
                mpm,
                targets,
                mixed_distill_batches,
                base_precision_map=int3_map,
                top_k=16,
                rank=8,
                alpha=16.0,
                steps=56,
                lr=6e-4,
            )
            results.append(_eval_row(label, int3_bpw, int3_map, rep))
            detach_lora_repairs(mpm.model)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # 2. Multi-tier 4.00 bpw baseline vs + LoRA KL (top-16 quantprobe targets)
    mpm.set_precision_map(p_mt_400)
    mt4_bpw = mpm.weight_footprint()["effective_bpw"]
    results.append(_eval_row("quantprobe_multitier_4.00_base", mt4_bpw, p_mt_400))

    torch.manual_seed(7)
    rep_mt = distill_quantized_repair(
        mpm,
        qp_top16,
        mixed_distill_batches,
        base_precision_map=p_mt_400,
        top_k=16,
        rank=8,
        alpha=16.0,
        steps=56,
        lr=4e-4,
    )
    results.append(_eval_row("quantprobe_multitier_4.00_plus_lora", mt4_bpw, p_mt_400, rep_mt))
    detach_lora_repairs(mpm.model)
    out_payload = {
        "model": "Qwen2.5-0.5B-Instruct",
        "quant_config": cfg.to_dict(),
        "distill_batches": "mixed(8 prose + 6 dev)",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    for r in results:
        print(
            f"{r['condition']:34s} bpw={r['effective_bpw']:.3f} kl={r['heldout_kl']:.4f} "
            f"ppl={r['heldout_prose_ppl']:7.2f} pass={r['task_pass_rate'] * 100:5.1f}% ({r['tasks_passed']}/{r['tasks_total']})"
        )
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
