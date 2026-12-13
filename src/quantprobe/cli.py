"""Command-line interface for quantprobe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from rich.table import Table

from .calibration import audit_calibration_shift
from .evals import (
    evaluate_perplexity,
    evaluate_structured_tasks,
    get_builtin_corpus,
    tokenize_task_pairs,
    tokenize_texts,
)
from .localize import localize_faults
from .optimize import optimize_mixed_precision
from .quantizers import QuantConfig, quantize_model
from .report import generate_report
from .synthetic import run_synthetic_demo
from .trace import trace_divergence

console = Console()


def _resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def _resolve_dtype(arg: str, device: torch.device) -> torch.dtype:
    if arg == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if arg not in mapping:
        raise ValueError(f"Unsupported dtype: {arg}")
    return mapping[arg]


def _print_summary_tables(payload: dict[str, Any]) -> None:
    loc = payload.get("localization", {})
    opt = payload.get("optimization", {})
    cal = payload.get("calibration", {})

    if loc.get("modules"):
        t = Table(title=f"Top Localized Faults ({loc.get('method', '?')})")
        t.add_column("Module", style="cyan")
        t.add_column("KL Sens", justify="right")
        t.add_column("Sens/MB", justify="right")
        t.add_column("W SQNR (dB)", justify="right")
        t.add_column("+FP16 KB", justify="right")
        for m in loc["modules"][:8]:
            t.add_row(
                m["name"],
                f"{m['kl_sensitivity']:.5f}",
                f"{m['sensitivity_per_mb']:.2f}",
                f"{m['weight_sqnr_db']:.1f}",
                f"{m['extra_fp16_bytes'] / 1024.0:.1f}",
            )
        console.print(t)

    if opt.get("points"):
        t2 = Table(title="Mixed-Precision Pareto Summary (quantprobe vs Baselines)")
        t2.add_column("Strategy", style="magenta")
        t2.add_column("Target Keep", justify="right")
        t2.add_column("Achieved Keep", justify="right")
        t2.add_column("BPW", justify="right")
        t2.add_column("Heldout KL", justify="right")
        t2.add_column("Top1 Agree", justify="right")
        t2.add_column("Task Pass", justify="right")
        for p in opt["points"]:
            if p["target_keep_ratio"] in (0.0, 1.0) and p["strategy"] != opt["strategies"][0]:
                continue
            pass_str = (
                f"{p['task_pass_rate'] * 100:.1f}%" if p.get("task_pass_rate") is not None else "-"
            )
            t2.add_row(
                p["strategy"],
                f"{p['target_keep_ratio'] * 100:.0f}%",
                f"{p['achieved_ref_fraction'] * 100:.1f}%",
                f"{p['effective_bpw']:.2f}",
                f"{p['heldout_kl']:.4f}",
                f"{p['heldout_top1_agreement'] * 100:.1f}%",
                pass_str,
            )
        console.print(t2)

    if cal.get("summary"):
        cs = cal["summary"]
        console.print(
            f"[bold]Calibration Shift:[/bold] kurtosis {cs['mean_calib_kurtosis']:.1f} -> "
            f"{cs['mean_target_kurtosis']:.1f} | max amp {cs['max_channel_amplification']:.2f}x | "
            f"mean AWQ SQNR gap {cs['mean_awq_sqnr_gap_db']:.2f} dB"
        )


def _cmd_demo(args: argparse.Namespace) -> int:
    device = _resolve_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        f"[bold cyan]quantprobe demo[/bold cyan] scenario=[bold]{args.scenario}[/bold] device={device}"
    )
    payload = run_synthetic_demo(seed=args.seed, device=device, fault_mode=args.scenario)

    json_path = out_dir / "results.json"
    html_path = out_dir / "report.html"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_report(payload, html_path)

    _print_summary_tables(payload)
    console.print(
        f"\n[green]Saved JSON:[/green] {json_path}\n[green]Saved HTML report:[/green] {html_path}"
    )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        console.print(
            f"[red]Missing transformers package (`pip install quantprobe[hf]`): {exc}[/red]"
        )
        return 1

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold cyan]Loading model[/bold cyan] {args.model} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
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

    cfg = QuantConfig(
        bits=args.bits,
        group_size=args.group_size,
        symmetric=not args.asymmetric,
        method=args.method,
    )
    console.print(f"[bold cyan]Wrapping linear layers[/bold cyan] with {cfg.label()}...")
    mpm = quantize_model(
        model,
        cfg,
        include_lm_head=args.include_lm_head,
        offload_ref_to_cpu=args.offload_ref,
        calibration_batches=cal_batches if cfg.method == "awq" else None,
    )

    console.print("[bold cyan]Tracing layer & logit-lens divergence...[/bold cyan]")
    trace = trace_divergence(
        mpm,
        test_pair_batches[:8],
        tokenizer=tokenizer,
        compute_logit_lens=True,
    )

    console.print(f"[bold cyan]Localizing faults[/bold cyan] via {args.loc_method}...")
    loc = localize_faults(
        mpm,
        dev_batches,
        method=args.loc_method,
        also_compute_taylor=True,
    )

    console.print("[bold cyan]Auditing prose -> structured calibration shift...[/bold cyan]")
    cal = audit_calibration_shift(mpm, cal_batches, dev_batches, quant_cfg=cfg)

    def _eval_fn(wrapper: Any) -> dict[str, Any]:
        task_res = evaluate_structured_tasks(
            wrapper.model,
            tokenizer,
            corpus["heldout_test"],
            device=device,
            max_new_tokens=args.max_new_tokens,
        )
        ppl = evaluate_perplexity(wrapper.model, heldout_prose_batches)
        task_res["perplexity"] = ppl
        return task_res

    keep_ratios = tuple(float(x) for x in args.keep_ratios.split(","))
    console.print("[bold cyan]Running surgical Pareto sweep on held-out tasks...[/bold cyan]")
    opt = optimize_mixed_precision(
        mpm,
        loc,
        test_pair_batches,
        keep_ratios=keep_ratios,
        strategies=("quantprobe", "first_last", "weight_mse", "random"),
        task_eval_fn=_eval_fn,
    )

    payload: dict[str, Any] = {
        "scenario": f"hf-audit:{Path(args.model).name}",
        "model": args.model,
        "device": str(device),
        "dtype": str(dtype),
        "quant_config": cfg.to_dict(),
        "trace": trace.to_dict(),
        "localization": loc.to_dict(),
        "calibration": cal.to_dict(),
        "optimization": opt.to_dict(),
    }

    json_path = out_dir / "results.json"
    html_path = out_dir / "report.html"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_report(payload, html_path)

    _print_summary_tables(payload)
    console.print(
        f"\n[green]Saved JSON:[/green] {json_path}\n[green]Saved HTML report:[/green] {html_path}"
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    in_path = Path(args.input_json)
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else in_path.with_suffix(".html")
    generate_report(payload, out)
    console.print(f"[green]Generated HTML report:[/green] {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantprobe",
        description="Mechanistic quantization fault localizer and surgical mixed-precision optimizer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run zero-download synthetic quantization diagnostic demo")
    p_demo.add_argument(
        "--scenario",
        default="outlier_mlp_bottleneck",
        choices=[
            "outlier_mlp_bottleneck",
            "calibration_shift",
            "cascade_attention_fragility",
            "clean_control",
        ],
    )
    p_demo.add_argument("--seed", type=int, default=7)
    p_demo.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_demo.add_argument("--out", default="runs/demo")
    p_demo.set_defaults(func=_cmd_demo)

    p_audit = sub.add_parser("audit", help="Audit and surgically repair a HuggingFace causal LM")
    p_audit.add_argument("--model", required=True, help="HF model ID or local model directory")
    p_audit.add_argument("--bits", type=int, default=4, choices=[2, 3, 4, 8])
    p_audit.add_argument("--group-size", type=int, default=64)
    p_audit.add_argument("--asymmetric", action="store_true")
    p_audit.add_argument("--method", default="rtn", choices=["rtn", "awq"])
    p_audit.add_argument(
        "--loc-method",
        default="layer_rescue",
        choices=["taylor", "causal_fault", "causal_rescue", "layer_rescue"],
    )
    p_audit.add_argument("--include-lm-head", action="store_true")
    p_audit.add_argument("--offload-ref", action="store_true")
    p_audit.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_audit.add_argument("--dtype", default="auto")
    p_audit.add_argument("--keep-ratios", default="0.0,0.05,0.10,0.15,0.25,1.0")
    p_audit.add_argument("--max-new-tokens", type=int, default=64)
    p_audit.add_argument("--out", default="runs/audit")
    p_audit.set_defaults(func=_cmd_audit)

    p_rep = sub.add_parser("report", help="Render interactive HTML report from saved results.json")
    p_rep.add_argument("input_json")
    p_rep.add_argument("--out", default=None)
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
