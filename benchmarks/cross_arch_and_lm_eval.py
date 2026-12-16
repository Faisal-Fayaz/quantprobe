"""Cross-architecture (LlamaForCausalLM SmolLM2-135M) and EleutherAI lm-eval benchmarks."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantprobe import QuantConfig, probe_model, quantize_model
from quantprobe.export import resolve_precision_map_from_payload
from quantprobe.harness import compare_lm_eval_configurations


def _extract_plans(ablation_payload: dict[str, Any]) -> dict[str, dict[str, str]]:
    all_mods = [m["name"] for m in ablation_payload["localization"]["modules"]]
    base_bits = int(ablation_payload["quant_config"]["bits"])
    base_tier = f"int{base_bits}"

    p_mse_400, _ = resolve_precision_map_from_payload(
        ablation_payload, strategy="mse_multitier", target_bpw=4.0
    )
    p_qp_400, _ = resolve_precision_map_from_payload(
        ablation_payload, strategy="quantprobe_multitier", target_bpw=4.0
    )
    p_qp_475, _ = resolve_precision_map_from_payload(
        ablation_payload, strategy="quantprobe_multitier", target_bpw=4.75
    )
    return {
        "fp16_reference": dict.fromkeys(all_mods, "ref"),
        "uniform_int3": dict.fromkeys(all_mods, base_tier),
        "mse_multitier_4.00": p_mse_400,
        "quantprobe_multitier_4.00": p_qp_400,
        "uniform_int4": dict.fromkeys(all_mods, "int4"),
        "quantprobe_multitier_4.75": p_qp_475,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-arch and lm-eval benchmark runner.")
    parser.add_argument("--smol-limit", type=int, default=100)
    parser.add_argument("--qwen-limit", type=int, default=75)
    parser.add_argument("--smol-model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--qwen-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--rerun-smollm2-probe", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    smol_out = results_dir / "published_smollm2_135m_multitier.json"

    smol_path = args.smol_model
    smol_tok = AutoTokenizer.from_pretrained(smol_path)
    if args.rerun_smollm2_probe or not smol_out.exists():
        print("=== [1/2] SmolLM2-135M-Instruct (LlamaForCausalLM) Multi-Tier Study ===")
        smol_model = AutoModelForCausalLM.from_pretrained(smol_path, dtype=dtype).to(device).eval()
        smol_payload = probe_model(
            smol_model,
            smol_tok,
            QuantConfig(bits=3, group_size=64, symmetric=True, method="rtn"),
            model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
            loc_method="layer_rescue",
            multi_tier=True,
            candidate_tiers=("int3", "int4", "int8", "ref"),
            target_bpws=(3.5, 4.0, 4.25, 4.75),
            evaluate_tasks=True,
            max_new_tokens=128,
            batch_size=6,
        )
        smol_out.write_text(json.dumps(smol_payload, indent=2), encoding="utf-8")
        del smol_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        print(f"=== [1/2] Reusing cached {smol_out.name} ===")
        smol_payload = json.loads(smol_out.read_text(encoding="utf-8"))

    smol_model = AutoModelForCausalLM.from_pretrained(smol_path, dtype=dtype).to(device).eval()
    smol_mpm = quantize_model(
        smol_model,
        QuantConfig(bits=3, group_size=64, symmetric=True, method="rtn"),
        offload_ref_to_cpu=(device.type == "cuda"),
    )
    smol_lmeval = compare_lm_eval_configurations(
        smol_mpm,
        smol_tok,
        _extract_plans(smol_payload),
        tasks=["arc_easy", "winogrande", "lambada_openai"],
        batch_size=8,
        limit=args.smol_limit,
    )
    del smol_mpm, smol_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    lmeval_out = results_dir / "published_lm_eval_cross_arch.json"
    lmeval_summary: dict[str, Any] = {
        "tasks": ["arc_easy", "winogrande", "lambada_openai"],
        "smol_limit_per_task": args.smol_limit,
        "qwen_limit_per_task": args.qwen_limit,
        "models": {
            "SmolLM2-135M-Instruct": {
                "architecture": "LlamaForCausalLM",
                "rank_correlations": smol_payload["localization"]["rank_correlations"],
                "strategy_summaries": smol_payload["optimization"]["strategy_summaries"],
                "results": smol_lmeval,
            },
        },
    }
    lmeval_out.write_text(json.dumps(lmeval_summary, indent=2), encoding="utf-8")
    print(f"Saved partial SmolLM2 lm-eval results -> {lmeval_out}")

    print("\n=== [2/2] Qwen2.5-0.5B-Instruct (Qwen2ForCausalLM) lm-eval Comparison ===")
    qwen_path = args.qwen_model
    qwen_ablation = json.loads(
        (results_dir / "published_qwen25_05b_multitier_ablation.json").read_text(encoding="utf-8")
    )
    qwen_tok = AutoTokenizer.from_pretrained(qwen_path)
    qwen_model = AutoModelForCausalLM.from_pretrained(qwen_path, dtype=dtype).to(device).eval()
    qwen_mpm = quantize_model(
        qwen_model,
        QuantConfig(bits=3, group_size=64, symmetric=True, method="rtn"),
        offload_ref_to_cpu=(device.type == "cuda"),
    )
    # Qwen2.5 has 151,936 vocab logits: use batch_size=4 + offloaded ref weights on 4 GB VRAM
    qwen_lmeval = compare_lm_eval_configurations(
        qwen_mpm,
        qwen_tok,
        _extract_plans(qwen_ablation),
        tasks=["arc_easy", "winogrande", "lambada_openai"],
        batch_size=4,
        limit=args.qwen_limit,
    )
    del qwen_mpm, qwen_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    lmeval_summary["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    lmeval_summary["models"] = {
        "Qwen2.5-0.5B-Instruct": {
            "architecture": "Qwen2ForCausalLM",
            "results": qwen_lmeval,
        },
        "SmolLM2-135M-Instruct": lmeval_summary["models"]["SmolLM2-135M-Instruct"],
    }
    lmeval_out.write_text(json.dumps(lmeval_summary, indent=2), encoding="utf-8")

    for mname, mdata in lmeval_summary["models"].items():
        print(f"\n--- {mname} ({mdata['architecture']}) ---")
        for row in mdata["results"]:
            print(
                f"{row['condition']:26s} bpw={row['effective_bpw']:.2f} "
                f"mean={row['mean_score'] * 100:5.1f}% tasks={row['tasks']}"
            )
    print(f"\nSaved {smol_out} and {lmeval_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
