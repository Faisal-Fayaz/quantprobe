"""Scale benchmark for 1.5B-7B+ HuggingFace models with optional GSM8K subset evaluation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from quantprobe import (
    QuantConfig,
    StructuredTask,
    audit_calibration_shift,
    evaluate_perplexity,
    evaluate_structured_tasks,
    export_all_recipes,
    generate_report,
    get_builtin_corpus,
    localize_faults,
    optimize_multi_tier_precision,
    quantize_model,
    trace_divergence,
)
from quantprobe.evals import tokenize_task_pairs, tokenize_texts


def _load_optional_gsm8k_tasks(limit: int) -> list[StructuredTask]:
    if limit <= 0:
        return []
    try:
        from datasets import load_dataset
    except ImportError:
        print("[scale] `datasets` not installed; skipping external GSM8K tasks.")
        return []

    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{limit}]")
    tasks: list[StructuredTask] = []
    for idx, row in enumerate(ds):
        ans_raw = str(row["answer"]).split("####")[-1].strip().replace(",", "")
        try:
            expected_int = int(ans_raw)
        except ValueError:
            continue
        tasks.append(
            StructuredTask(
                task_id=f"gsm8k_{idx:03d}",
                category="arithmetic",
                prompt=f"{row['question']}\nEnd your response with `Answer: <integer>`.",
                target_hint=f"Answer: {expected_int}",
                verifier_spec={"expected_int": expected_int},
            )
        )
    print(f"[scale] loaded {len(tasks)} external GSM8K tasks.")
    return tasks


def run_scale_benchmark(args: argparse.Namespace) -> Path:
    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    if args.smoke:
        from quantprobe.synthetic import evaluate_synthetic_task_accuracy, train_synthetic_model

        model, prose_b, dev_b, test_b = train_synthetic_model(
            seed=7, steps=80, device=device, fault_mode="outlier_mlp_bottleneck"
        )
        cfg = QuantConfig(bits=3, group_size=64, symmetric=True, method="rtn")
        mpm = quantize_model(model, cfg)
        tr = trace_divergence(mpm, test_b[:2], compute_logit_lens=True)
        loc = localize_faults(mpm, dev_b, method="layer_rescue")
        cal = audit_calibration_shift(mpm, prose_b, dev_b, quant_cfg=cfg)
        opt = optimize_multi_tier_precision(
            mpm,
            loc,
            test_b,
            target_bpws=(3.5, 4.0, 4.5),
            candidate_tiers=("int3", "int4", "int8", "ref"),
            dev_batches=dev_b,
            task_eval_fn=lambda w: {"pass_rate": evaluate_synthetic_task_accuracy(w.model, test_b)},
        )
        payload: dict[str, Any] = {
            "scenario": "scale-smoke-synthetic",
            "model": "TinyTransformerLM-smoke",
            "device": str(device),
            "quant_config": cfg.to_dict(),
            "trace": tr.to_dict(),
            "localization": loc.to_dict(),
            "calibration": cal.to_dict(),
            "optimization": opt.to_dict(),
            "runtime_seconds": time.time() - t0,
        }
        payload["exports"] = export_all_recipes(
            payload, out_dir / "recipes", strategy="quantprobe_multitier", target_bpw=4.0
        )
        res_path = out_dir / "results.json"
        res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        generate_report(payload, out_dir / "report.html")
        return res_path

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()

    corpus = get_builtin_corpus()
    cal_prose = tokenize_texts(tok, corpus["calibration_prose"], device=device, batch_size=4)
    h_prose = tokenize_texts(tok, corpus["heldout_prose"], device=device, batch_size=4)
    dev_b = tokenize_task_pairs(tok, corpus["localization_dev"], device=device, batch_size=4)
    test_tasks = list(corpus["heldout_test"]) + _load_optional_gsm8k_tasks(args.gsm8k_n)
    test_b = tokenize_task_pairs(
        tok, corpus["heldout_test"], device=device, batch_size=args.batch_size
    )

    mixed_cal = cal_prose + dev_b[:2] if args.calibration_domain == "mixed" else cal_prose
    cfg = QuantConfig(
        bits=args.bits, group_size=args.group_size, symmetric=True, method=args.method
    )
    mpm = quantize_model(
        model,
        cfg,
        offload_ref_to_cpu=args.offload_ref,
        calibration_batches=mixed_cal if cfg.method == "awq" else None,
    )

    trace = trace_divergence(mpm, test_b[:4], tokenizer=tok, compute_logit_lens=False)
    loc = localize_faults(mpm, dev_b, method=args.loc_method, also_compute_taylor=False)
    cal = audit_calibration_shift(mpm, mixed_cal, dev_b, quant_cfg=cfg)

    def _eval_fn(wrapper: Any) -> dict[str, Any]:
        task_res = evaluate_structured_tasks(
            wrapper.model,
            tok,
            test_tasks,
            device=device,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
        task_res["perplexity"] = evaluate_perplexity(wrapper.model, h_prose)
        return task_res

    target_bpws = tuple(float(x) for x in args.target_bpws.split(",") if x.strip())
    tiers = tuple(x.strip() for x in args.tiers.split(",") if x.strip())
    opt = optimize_multi_tier_precision(
        mpm,
        loc,
        test_b,
        target_bpws=target_bpws,
        candidate_tiers=tiers,
        strategies=("quantprobe_multitier", "mse_multitier", "quantprobe_binary"),
        task_eval_fn=_eval_fn,
        dev_batches=dev_b,
    )

    payload = {
        "scenario": f"scale:{Path(args.model).name}",
        "model": args.model,
        "device": str(device),
        "num_eval_tasks": len(test_tasks),
        "calibration_domain": args.calibration_domain,
        "quant_config": cfg.to_dict(),
        "trace": trace.to_dict(),
        "localization": loc.to_dict(),
        "calibration": cal.to_dict(),
        "optimization": opt.to_dict(),
        "runtime_seconds": time.time() - t0,
    }
    payload["exports"] = export_all_recipes(
        payload, out_dir / "recipes", strategy="quantprobe_multitier", target_bpw=4.0
    )
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_report(payload, out_dir / "report.html")
    return res_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run quantprobe scale study on 1.5B-7B models (Colab/Cloud ready)."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--bits", type=int, default=3, choices=[2, 3, 4])
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--method", default="awq", choices=["rtn", "awq"])
    parser.add_argument("--calibration-domain", default="mixed", choices=["prose", "mixed"])
    parser.add_argument(
        "--loc-method", default="layer_rescue", choices=["layer_rescue", "taylor", "causal_rescue"]
    )
    parser.add_argument("--tiers", default="int3,int4,int8,ref")
    parser.add_argument("--target-bpws", default="3.5,4.0,4.25,4.75")
    parser.add_argument("--gsm8k-n", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--offload-ref", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="runs/scale_study")
    parser.add_argument("--smoke", action="store_true", help="Run zero-download synthetic check")
    args = parser.parse_args()

    res_path = run_scale_benchmark(args)
    print(f"Saved scale benchmark artifact to: {res_path}")


if __name__ == "__main__":
    main()
