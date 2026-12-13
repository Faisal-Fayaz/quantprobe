"""Empirical study on local open-weights instruct models (SmolLM2-135M & Qwen2.5-0.5B)."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantprobe.calibration import audit_calibration_shift
from quantprobe.evals import (
    evaluate_perplexity,
    evaluate_structured_tasks,
    get_builtin_corpus,
    tokenize_task_pairs,
    tokenize_texts,
)
from quantprobe.localize import localize_faults
from quantprobe.optimize import optimize_mixed_precision
from quantprobe.quantizers import QuantConfig, quantize_model
from quantprobe.report import generate_report
from quantprobe.trace import trace_divergence


def run_model_experiment(
    model_path: str,
    tag: str,
    bits: int,
    group_size: int,
    method: str,
    loc_method: str,
    include_lm_head: bool,
    keep_ratios: tuple[float, ...],
    out_dir: Path,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
    model.eval()

    corpus = get_builtin_corpus()
    cal_batches = tokenize_texts(
        tokenizer, corpus["calibration_prose"], device=device, batch_size=4
    )
    heldout_prose_batches = tokenize_texts(
        tokenizer, corpus["heldout_prose"], device=device, batch_size=4
    )
    dev_batches = tokenize_task_pairs(
        tokenizer, corpus["localization_dev"], device=device, batch_size=6
    )
    test_pair_batches = tokenize_task_pairs(
        tokenizer, corpus["heldout_test"], device=device, batch_size=6
    )

    cfg = QuantConfig(bits=bits, group_size=group_size, symmetric=True, method=method)
    mpm = quantize_model(
        model,
        cfg,
        include_lm_head=include_lm_head,
        offload_ref_to_cpu=False,
        calibration_batches=cal_batches if method == "awq" else None,
    )

    print(f"  [1/4] trace_divergence ({tag})...", flush=True)
    trace = trace_divergence(
        mpm, test_pair_batches[:8], tokenizer=tokenizer, compute_logit_lens=True
    )
    print(f"  [2/4] localize_faults ({loc_method})...", flush=True)
    loc = localize_faults(mpm, dev_batches, method=loc_method, also_compute_taylor=True)
    print("  [3/4] audit_calibration_shift...", flush=True)
    cal = audit_calibration_shift(mpm, cal_batches, dev_batches, quant_cfg=cfg)

    eval_idx = {"n": 0}

    def _eval_fn(wrapper: Any) -> dict[str, Any]:
        eval_idx["n"] += 1
        t_eval = time.perf_counter()
        task_res = evaluate_structured_tasks(
            wrapper.model,
            tokenizer,
            corpus["heldout_test"],
            device=device,
            max_new_tokens=160,
            batch_size=6,
        )
        ppl = evaluate_perplexity(wrapper.model, heldout_prose_batches)
        task_res["perplexity"] = ppl
        print(
            f"    eval #{eval_idx['n']}: pass={task_res['pass_rate'] * 100:.1f}% "
            f"ppl={ppl:.2f} ({time.perf_counter() - t_eval:.1f}s)",
            flush=True,
        )
        return task_res

    print("  [4/4] optimize_mixed_precision...", flush=True)
    opt = optimize_mixed_precision(
        mpm,
        loc,
        test_pair_batches,
        keep_ratios=keep_ratios,
        strategies=("quantprobe", "first_last", "weight_mse", "random"),
        task_eval_fn=_eval_fn,
    )

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)

    payload: dict[str, Any] = {
        "tag": tag,
        "scenario": f"real-llm:{tag}",
        "model_path": model_path,
        "device": str(device),
        "dtype": str(dtype),
        "include_lm_head": include_lm_head,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "elapsed_sec": elapsed_sec,
        "quant_config": cfg.to_dict(),
        "trace": trace.to_dict(),
        "localization": loc.to_dict(),
        "calibration": cal.to_dict(),
        "optimization": opt.to_dict(),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"published_{tag}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_report(payload, out_dir / f"report_{tag}.html")

    del mpm, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models-root",
        default="/home/faisal/projects/ferrule/models",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "results"),
    )
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated subset of tags to run",
    )
    args = parser.parse_args()
    root = Path(args.models_root)
    out_dir = Path(args.out_dir)
    only_tags = {t.strip() for t in args.only.split(",") if t.strip()}

    configs = [
        (
            root / "SmolLM2-135M-Instruct",
            "smollm2_135m_int3_rtn",
            3,
            64,
            "rtn",
            "causal_rescue",
            False,
            (0.0, 0.05, 0.10, 0.15, 0.25, 1.0),
        ),
        (
            root / "Qwen2.5-0.5B-Instruct",
            "qwen25_05b_int3_rtn",
            3,
            64,
            "rtn",
            "causal_rescue",
            False,
            (0.0, 0.05, 0.10, 0.15, 0.25, 1.0),
        ),
        (
            root / "Qwen2.5-0.5B-Instruct",
            "qwen25_05b_int3_awq",
            3,
            64,
            "awq",
            "causal_rescue",
            False,
            (0.0, 0.05, 0.10, 0.15, 0.25, 1.0),
        ),
        (
            root / "Qwen2.5-0.5B-Instruct",
            "qwen25_05b_int4_rtn",
            4,
            64,
            "rtn",
            "causal_rescue",
            False,
            (0.0, 0.05, 0.10, 0.15, 0.25, 1.0),
        ),
    ]

    summary = []
    for mpath, tag, bits, gs, method, loc_m, inc_head, ratios in configs:
        if only_tags and tag not in only_tags:
            continue
        if not mpath.exists():
            print(f"Skipping missing model {mpath}")
            continue
        print(f"\n=== Running {tag} ({mpath.name}) ===")
        res = run_model_experiment(
            str(mpath), tag, bits, gs, method, loc_m, inc_head, ratios, out_dir
        )
        pts = res["optimization"]["points"]
        p0 = next(p for p in pts if p["target_keep_ratio"] == 0.0)
        p1 = next(p for p in pts if p["target_keep_ratio"] == 1.0)
        p10_qp = next(
            p for p in pts if p["strategy"] == "quantprobe" and p["target_keep_ratio"] == 0.10
        )
        p15_qp = next(
            p for p in pts if p["strategy"] == "quantprobe" and p["target_keep_ratio"] == 0.15
        )
        row = {
            "tag": tag,
            "peak_vram_mb": res["peak_vram_mb"],
            "elapsed_sec": res["elapsed_sec"],
            "ref_pass": p1["task_pass_rate"],
            "ref_ppl": p1["perplexity"],
            "q0_pass": p0["task_pass_rate"],
            "q0_ppl": p0["perplexity"],
            "q0_kl": p0["heldout_kl"],
            "qp10_pass": p10_qp["task_pass_rate"],
            "qp10_kl": p10_qp["heldout_kl"],
            "qp15_pass": p15_qp["task_pass_rate"],
            "qp15_kl": p15_qp["heldout_kl"],
            "aurc_kl": res["optimization"]["strategy_summaries"],
            "calib_summary": res["calibration"]["summary"],
        }
        summary.append(row)
        print(json.dumps(row, indent=2))

    (out_dir / "published_real_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
