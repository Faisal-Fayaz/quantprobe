"""End-to-end execution benchmark verifying quantprobe exported recipes in real torchao kernels."""

from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torchao

from quantprobe.evals import (
    evaluate_perplexity,
    evaluate_structured_tasks,
    get_builtin_corpus,
    tokenize_texts,
)
from quantprobe.export import apply_torchao_precision_map, export_all_recipes


def _run_condition(
    model_path: str,
    label: str,
    precision_map: dict[str, str] | None,
    *,
    payload_for_snippet: dict[str, Any] | None = None,
    strategy: str | None = None,
    target_bpw: float | None = None,
    group_size: int = 64,
    device: str = "cuda",
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(device)
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(dev).eval()
    corpus = get_builtin_corpus()
    h_prose = tokenize_texts(tok, corpus["heldout_prose"], device=dev, batch_size=4)

    applied_counts: dict[str, int] = {"ref": 0}
    if payload_for_snippet is not None:
        # Execute the real generated `torchao_recipe.py` file on disk
        with tempfile.TemporaryDirectory() as tmpdir:
            export_all_recipes(
                payload_for_snippet,
                tmpdir,
                strategy=strategy,
                target_bpw=target_bpw,
            )
            recipe_path = Path(tmpdir) / "torchao_recipe.py"
            spec = importlib.util.spec_from_file_location("qp_torchao_recipe", recipe_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.apply_quantprobe_torchao(model)
            applied_counts = {"from_generated_script": 1}
    elif precision_map is not None:
        applied_counts = apply_torchao_precision_map(model, precision_map, group_size=group_size)

    t0 = time.perf_counter()
    tasks = evaluate_structured_tasks(
        model,
        tok,
        corpus["heldout_test"],
        device=dev,
        max_new_tokens=160,
        batch_size=6,
    )
    eval_sec = time.perf_counter() - t0
    ppl = evaluate_perplexity(model, h_prose)
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2) if dev.type == "cuda" else 0.0
    )

    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "condition": label,
        "target_bpw": target_bpw,
        "task_pass_rate": round(float(tasks["pass_rate"]), 4),
        "tasks_passed": int(tasks["passed"]),
        "tasks_total": int(tasks["total"]),
        "heldout_prose_ppl": round(float(ppl), 2),
        "eval_seconds": round(eval_sec, 2),
        "peak_vram_mib": peak_vram_mib,
        "applied_tiers": applied_counts,
        "passed_ids": [r["task_id"] for r in tasks["results"] if r["passed"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify quantprobe recipes live in torchao.")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument(
        "--ablation-json",
        default=str(
            Path(__file__).resolve().parent
            / "results"
            / "published_qwen25_05b_multitier_ablation.json"
        ),
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "results" / "published_torchao_e2e.json"),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    payload = json.loads(Path(args.ablation_json).read_text(encoding="utf-8"))
    all_mods = [m["name"] for m in payload["localization"]["modules"]]

    rows = [
        _run_condition(args.model, "fp16_reference", None, target_bpw=16.0, device=args.device),
        _run_condition(
            args.model,
            "torchao_uniform_int3",
            dict.fromkeys(all_mods, "int3"),
            target_bpw=3.25,
            device=args.device,
        ),
        _run_condition(
            args.model,
            "torchao_mse_multitier_4.00",
            None,
            payload_for_snippet=payload,
            strategy="mse_multitier",
            target_bpw=4.0,
            device=args.device,
        ),
        _run_condition(
            args.model,
            "torchao_quantprobe_multitier_4.00",
            None,
            payload_for_snippet=payload,
            strategy="quantprobe_multitier",
            target_bpw=4.0,
            device=args.device,
        ),
        _run_condition(
            args.model,
            "torchao_uniform_int4",
            dict.fromkeys(all_mods, "int4"),
            target_bpw=4.25,
            device=args.device,
        ),
        _run_condition(
            args.model,
            "torchao_quantprobe_multitier_4.75",
            None,
            payload_for_snippet=payload,
            strategy="quantprobe_multitier",
            target_bpw=4.75,
            device=args.device,
        ),
    ]

    out_payload = {
        "torchao_version": torchao.__version__,
        "torch_version": torch.__version__,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model": Path(args.model).name,
        "results": rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    for r in rows:
        print(
            f"{r['condition']:34s} bpw={r['target_bpw']:<5} "
            f"pass={r['task_pass_rate'] * 100:5.1f}% ({r['tasks_passed']}/{r['tasks_total']}) "
            f"ppl={r['heldout_prose_ppl']:7.2f} vram={r['peak_vram_mib']:6.1f} MiB t={r['eval_seconds']:.1f}s"
        )
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
