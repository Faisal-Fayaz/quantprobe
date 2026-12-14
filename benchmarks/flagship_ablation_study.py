"""Run flagship GPU ablations proving quantprobe v0.2 capabilities on Qwen2.5-0.5B-Instruct."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantprobe import (
    QuantConfig,
    audit_calibration_shift,
    compare_live_configurations,
    evaluate_perplexity,
    evaluate_structured_tasks,
    export_all_recipes,
    get_builtin_corpus,
    localize_faults,
    optimize_mixed_precision,
    optimize_multi_tier_precision,
    quantize_model,
    select_multi_tier_mckp,
    trace_divergence,
)
from quantprobe.evals import tokenize_task_pairs, tokenize_texts
from quantprobe.optimize import estimate_tier_kl_recovery

DEFAULT_MODEL = "/home/faisal/projects/ferrule/models/Qwen2.5-0.5B-Instruct"


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _make_eval_fn(
    tokenizer: Any,
    corpus: dict[str, Any],
    heldout_prose: list[Any],
    device: torch.device,
    label: str = "eval",
):
    counter = {"n": 0}

    def _eval_fn(wrapper: Any) -> dict[str, Any]:
        counter["n"] += 1
        t_ev = time.time()
        task_res = evaluate_structured_tasks(
            wrapper.model,
            tokenizer,
            corpus["heldout_test"],
            device=device,
            max_new_tokens=160,
            batch_size=6,
        )
        task_res["perplexity"] = evaluate_perplexity(wrapper.model, heldout_prose)
        fp = wrapper.weight_footprint()
        print(
            f"[{label}] #{counter['n']} bpw={fp['effective_bpw']:.2f} "
            f"pass={task_res['pass_rate'] * 100:.1f}% ppl={task_res['perplexity']:.1f} "
            f"({time.time() - t_ev:.1f}s)",
            flush=True,
        )
        return task_res

    return _eval_fn


def run_multitier_ablation(model_path: str, out_dir: Path, device: torch.device) -> dict[str, Any]:
    t0 = time.time()
    _clear_cuda()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
    model.eval()

    corpus = get_builtin_corpus()
    h_prose = tokenize_texts(tok, corpus["heldout_prose"], device=device, batch_size=4)
    dev_b = tokenize_task_pairs(tok, corpus["localization_dev"], device=device, batch_size=6)
    test_b = tokenize_task_pairs(tok, corpus["heldout_test"], device=device, batch_size=6)

    cfg = QuantConfig(bits=3, group_size=64, symmetric=True, method="rtn")
    mpm = quantize_model(model, cfg, offload_ref_to_cpu=(device.type == "cuda"))
    t_step = time.time()
    print("[multitier] tracing divergence...", flush=True)
    trace = trace_divergence(mpm, test_b[:4], tokenizer=tok, compute_logit_lens=False)
    print(f"[multitier] trace done in {time.time() - t_step:.1f}s; localizing...", flush=True)
    t_step = time.time()
    loc = localize_faults(mpm, dev_b, method="layer_rescue", also_compute_taylor=False)
    print(f"[multitier] localization done in {time.time() - t_step:.1f}s", flush=True)
    eval_fn = _make_eval_fn(tok, corpus, h_prose, device, label="multitier")

    print("[multitier] running multi-tier MCKP ablation...", flush=True)

    target_bpws = (3.5, 4.0, 4.25, 4.75)
    mt_opt = optimize_multi_tier_precision(
        mpm,
        loc,
        test_b,
        target_bpws=target_bpws,
        candidate_tiers=("int3", "int4", "int8", "ref"),
        strategies=("quantprobe_multitier", "mse_multitier", "quantprobe_binary"),
        task_eval_fn=eval_fn,
        dev_batches=dev_b,
    )

    partial_path = out_dir / "published_qwen25_05b_multitier_ablation.json"
    partial_payload: dict[str, Any] = {
        "tag": "qwen25_05b_multitier_ablation",
        "model": Path(model_path).name,
        "device": str(device),
        "quant_config": cfg.to_dict(),
        "trace": trace.to_dict(),
        "localization": loc.to_dict(),
        "optimization": mt_opt.to_dict(),
        "runtime_seconds": time.time() - t0,
    }
    partial_path.write_text(json.dumps(partial_payload, indent=2), encoding="utf-8")
    print("[multitier] saved intermediate multi-tier results; running uniform_int4...", flush=True)

    # Also evaluate single uniform INT4 reference point at ~4.25 bpw in the same run
    uniform_int4_map = {m.name: "int4" for m in loc.modules}
    u4_tr = trace_divergence(
        mpm, test_b, tokenizer=tok, compute_logit_lens=False, precision_map=uniform_int4_map
    )
    mpm.set_precision_map(uniform_int4_map)
    u4_fp = mpm.weight_footprint()
    with mpm.cached_eval():
        u4_eval = eval_fn(mpm)

    print("[multitier] running iso-BPW 4.00 bpw live diff...", flush=True)
    tier_rec = estimate_tier_kl_recovery(mpm, dev_b, ("int3", "int4", "int8", "ref"))
    map_mse_400 = select_multi_tier_mckp(
        mpm,
        loc,
        target_bpw=4.00,
        candidate_tiers=("int3", "int4", "int8", "ref"),
        objective="local_mse",
    )
    map_qp_400 = select_multi_tier_mckp(
        mpm,
        loc,
        target_bpw=4.00,
        candidate_tiers=("int3", "int4", "int8", "ref"),
        objective="kl_sensitivity",
        tier_recovery=tier_rec,
        auto_floor=True,
    )
    diff_400 = compare_live_configurations(
        mpm,
        map_mse_400,
        map_qp_400,
        tok,
        corpus["heldout_test"],
        test_b,
        prose_batches=h_prose,
        label_a="mse_multitier_4.00bpw",
        label_b="quantprobe_multitier_4.00bpw",
    )

    peak_vram = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )
    payload: dict[str, Any] = {
        "tag": "qwen25_05b_multitier_ablation",
        "model": Path(model_path).name,
        "device": str(device),
        "quant_config": cfg.to_dict(),
        "trace": trace.to_dict(),
        "localization": loc.to_dict(),
        "optimization": mt_opt.to_dict(),
        "uniform_int4_baseline": {
            "effective_bpw": u4_fp["effective_bpw"],
            "active_mb": u4_fp["active_mb"],
            "heldout_kl": u4_tr.summary["mean_kl"],
            "top1_agreement": u4_tr.summary["top1_agreement"],
            "task_pass_rate": u4_eval["pass_rate"],
            "perplexity": u4_eval["perplexity"],
        },
        "tier_kl_recovery_dev": tier_rec,
        "iso_400bpw_diff": diff_400.to_dict(),
        "peak_vram_mb": peak_vram,
        "runtime_seconds": time.time() - t0,
    }
    payload["exports"] = export_all_recipes(
        payload,
        out_dir / "recipes" / "qwen25_05b_multitier_400bpw",
        strategy="quantprobe_multitier",
        target_bpw=4.00,
    )
    partial_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    del mpm, model
    _clear_cuda()
    return payload


def run_domain_awq_ablation(model_path: str, out_dir: Path, device: torch.device) -> dict[str, Any]:
    t0 = time.time()
    _clear_cuda()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
    model.eval()

    corpus = get_builtin_corpus()
    cal_prose = tokenize_texts(tok, corpus["calibration_prose"], device=device, batch_size=4)
    h_prose = tokenize_texts(tok, corpus["heldout_prose"], device=device, batch_size=4)
    dev_b = tokenize_task_pairs(tok, corpus["localization_dev"], device=device, batch_size=6)
    test_b = tokenize_task_pairs(tok, corpus["heldout_test"], device=device, batch_size=6)

    mixed_cal = cal_prose + dev_b[:2]
    cfg = QuantConfig(bits=3, group_size=64, symmetric=True, method="awq")
    print("[domain_awq] calibrating AWQ on mixed domain...", flush=True)
    mpm = quantize_model(
        model, cfg, offload_ref_to_cpu=(device.type == "cuda"), calibration_batches=mixed_cal
    )
    trace = trace_divergence(mpm, test_b[:4], tokenizer=tok, compute_logit_lens=False)
    loc = localize_faults(mpm, dev_b, method="layer_rescue", also_compute_taylor=False)
    cal = audit_calibration_shift(mpm, mixed_cal, dev_b, quant_cfg=cfg)
    eval_fn = _make_eval_fn(tok, corpus, h_prose, device, label="domain_awq")

    mt_opt = optimize_multi_tier_precision(
        mpm,
        loc,
        test_b,
        target_bpws=(3.25, 3.75, 4.25),
        candidate_tiers=("int3", "int4", "int8", "ref"),
        strategies=("quantprobe_multitier",),
        task_eval_fn=eval_fn,
        dev_batches=dev_b,
    )

    peak_vram = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )
    payload: dict[str, Any] = {
        "tag": "qwen25_05b_domain_awq",
        "model": Path(model_path).name,
        "device": str(device),
        "calibration_domain": "mixed(prose+dev_pairs[:2])",
        "quant_config": cfg.to_dict(),
        "trace": trace.to_dict(),
        "localization": loc.to_dict(),
        "calibration": cal.to_dict(),
        "optimization": mt_opt.to_dict(),
        "peak_vram_mb": peak_vram,
        "runtime_seconds": time.time() - t0,
    }
    (out_dir / "published_qwen25_05b_domain_awq.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    del mpm, model
    _clear_cuda()
    return payload


def run_greedy_int4_ablation(
    model_path: str, out_dir: Path, device: torch.device
) -> dict[str, Any]:
    t0 = time.time()
    _clear_cuda()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
    model.eval()

    corpus = get_builtin_corpus()
    h_prose = tokenize_texts(tok, corpus["heldout_prose"], device=device, batch_size=4)
    dev_b = tokenize_task_pairs(tok, corpus["localization_dev"], device=device, batch_size=6)
    test_b = tokenize_task_pairs(tok, corpus["heldout_test"], device=device, batch_size=6)

    cfg = QuantConfig(bits=4, group_size=64, symmetric=True, method="rtn")
    mpm = quantize_model(model, cfg, offload_ref_to_cpu=False)
    print("[greedy_int4] running coupled greedy dev refinement sweep...", flush=True)
    int4_ref_json = out_dir / "published_qwen25_05b_int4_rtn.json"
    if int4_ref_json.exists():
        from quantprobe.localize import LocalizationReport, ModuleSensitivity

        saved_int4 = json.loads(int4_ref_json.read_text(encoding="utf-8"))
        trace_dict = saved_int4["trace"]
        loc_dict = saved_int4["localization"]
        loc = LocalizationReport(
            method=loc_dict["method"],
            baseline_kl=loc_dict["baseline_kl"],
            baseline_top1_flip_rate=loc_dict["baseline_top1_flip_rate"],
            modules=[ModuleSensitivity(**m) for m in loc_dict["modules"]],
            layer_summary=loc_dict["layer_summary"],
            proj_type_summary=loc_dict["proj_type_summary"],
            rank_correlations=loc_dict["rank_correlations"],
        )
    else:
        trace_dict = trace_divergence(
            mpm, test_b[:4], tokenizer=tok, compute_logit_lens=False
        ).to_dict()
        loc = localize_faults(mpm, dev_b, method="causal_rescue", also_compute_taylor=False)
    eval_fn = _make_eval_fn(tok, corpus, h_prose, device, label="greedy_int4")

    opt = optimize_mixed_precision(
        mpm,
        loc,
        test_b,
        keep_ratios=(0.0, 0.05, 0.15, 0.25),
        strategies=("quantprobe", "quantprobe_greedy"),
        task_eval_fn=eval_fn,
        dev_batches=dev_b,
    )

    # Extract 15% keep selection from both and diff on heldout tasks
    pt_kp = next(
        p for p in opt.points if p.strategy == "quantprobe" and p.target_keep_ratio == 0.15
    )
    pt_gr = next(
        p for p in opt.points if p.strategy == "quantprobe_greedy" and p.target_keep_ratio == 0.15
    )
    all_mods = list(mpm.modules)
    map_kp = {n: ("ref" if n in pt_kp.ref_modules else "int4") for n in all_mods}
    map_gr = {n: ("ref" if n in pt_gr.ref_modules else "int4") for n in all_mods}
    diff_15 = compare_live_configurations(
        mpm,
        map_kp,
        map_gr,
        tok,
        corpus["heldout_test"],
        test_b,
        prose_batches=h_prose,
        label_a="quantprobe_knapsack_15pct",
        label_b="quantprobe_greedy_15pct",
    )

    peak_vram = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )
    payload: dict[str, Any] = {
        "tag": "qwen25_05b_int4_greedy_refinement",
        "model": Path(model_path).name,
        "device": str(device),
        "quant_config": cfg.to_dict(),
        "trace": trace_dict,
        "localization": loc.to_dict(),
        "optimization": opt.to_dict(),
        "diff_15pct": diff_15.to_dict(),
        "peak_vram_mb": peak_vram,
        "runtime_seconds": time.time() - t0,
    }
    (out_dir / "published_qwen25_05b_int4_greedy.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    del mpm, model
    _clear_cuda()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quantprobe v0.2 flagship GPU ablations.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--only",
        nargs="*",
        default=["multitier", "domain_awq", "greedy_int4"],
        choices=["multitier", "domain_awq", "greedy_int4"],
    )
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    summary_path = out_dir / "published_flagship_ablation_summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )
    mt_path = out_dir / "published_qwen25_05b_multitier_ablation.json"
    if "multitier" in args.only:
        p1 = run_multitier_ablation(args.model, out_dir, device)
    elif mt_path.exists() and "multitier_ablation" not in summary:
        p1 = json.loads(mt_path.read_text(encoding="utf-8"))
    else:
        p1 = None
    if p1 is not None and "iso_400bpw_diff" in p1:
        summary["multitier_ablation"] = {
            "runtime_seconds": round(p1["runtime_seconds"], 1),
            "uniform_int4": p1["uniform_int4_baseline"],
            "iso_400_diff_summary": p1["iso_400bpw_diff"]["summary"],
            "iso_400_transitions": p1["iso_400bpw_diff"]["task_transitions"],
            "strategy_summaries": p1["optimization"]["strategy_summaries"],
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "domain_awq" in args.only:
        p2 = run_domain_awq_ablation(args.model, out_dir, device)
        summary["domain_awq"] = {
            "runtime_seconds": round(p2["runtime_seconds"], 1),
            "cal_summary": p2["calibration"]["summary"],
            "points": [
                {
                    "bpw": p["effective_bpw"],
                    "kl": p["heldout_kl"],
                    "pass_rate": p["task_pass_rate"],
                    "ppl": p["perplexity"],
                    "tier_breakdown": p["tier_breakdown"],
                }
                for p in p2["optimization"]["points"]
            ],
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "greedy_int4" in args.only:
        p3 = run_greedy_int4_ablation(args.model, out_dir, device)
        summary["greedy_int4"] = {
            "runtime_seconds": round(p3["runtime_seconds"], 1),
            "diff_15pct_summary": p3["diff_15pct"]["summary"],
            "points": [
                {
                    "strategy": p["strategy"],
                    "keep": p["target_keep_ratio"],
                    "bpw": p["effective_bpw"],
                    "kl": p["heldout_kl"],
                    "pass_rate": p["task_pass_rate"],
                }
                for p in p3["optimization"]["points"]
            ],
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
