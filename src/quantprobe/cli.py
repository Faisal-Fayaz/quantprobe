"""Command-line interface for quantprobe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from rich.table import Table

from .api import probe_model
from .compare import compare_saved_reports, load_json_report
from .distill import distill_quantized_repair, extract_lora_state_dict
from .evals import (
    evaluate_perplexity,
    evaluate_structured_tasks,
    get_builtin_corpus,
    tokenize_task_pairs,
    tokenize_texts,
)
from .export import export_all_recipes, resolve_precision_map_from_payload
from .harness import compare_lm_eval_configurations, evaluate_with_lm_eval
from .localize import localize_faults
from .quantizers import QuantConfig, quantize_model
from .report import generate_report
from .synthetic import run_synthetic_demo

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
        has_tiers = any(bool(p.get("tier_breakdown")) for p in opt["points"])
        t2 = Table(title="Mixed-Precision Pareto Summary (quantprobe vs Baselines)")
        t2.add_column("Strategy", style="magenta")
        t2.add_column("Budget", justify="right")
        t2.add_column("Ref Keep", justify="right")
        t2.add_column("BPW", justify="right")
        t2.add_column("Heldout KL", justify="right")
        t2.add_column("Top1 Agree", justify="right")
        t2.add_column("Task Pass", justify="right")
        if has_tiers:
            t2.add_column("Tier Mix", justify="left")
        for p in opt["points"]:
            t_val = float(p["target_keep_ratio"])
            if t_val in (0.0, 1.0) and p["strategy"] != opt["strategies"][0]:
                continue
            budget_str = f"{t_val:.2f} bpw" if t_val > 1.0 else f"{t_val * 100:.0f}%"
            pass_str = (
                f"{p['task_pass_rate'] * 100:.1f}%" if p.get("task_pass_rate") is not None else "-"
            )
            row = [
                p["strategy"],
                budget_str,
                f"{p['achieved_ref_fraction'] * 100:.1f}%",
                f"{p['effective_bpw']:.2f}",
                f"{p['heldout_kl']:.4f}",
                f"{p['heldout_top1_agreement'] * 100:.1f}%",
                pass_str,
            ]
            if has_tiers:
                tb = p.get("tier_breakdown") or {}
                mix_parts = []
                for k, v in tb.items():
                    wf = float(v["weight_fraction"]) if isinstance(v, dict) else float(v)
                    if wf > 0.001:
                        mix_parts.append(f"{k}:{wf * 100:.0f}%")
                row.append(" ".join(mix_parts) or "-")
            t2.add_row(*row)
        console.print(t2)

    exports = payload.get("exports")
    if exports and exports.get("llamacpp"):
        lcpp = exports["llamacpp"]
        console.print(
            f"[bold]Export Recipes:[/bold] {lcpp['num_overrides']} GGUF overrides "
            f"(base {lcpp['base_gguf_preset']}) -> {', '.join(exports.get('files', []))}"
        )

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

    if getattr(args, "export_dir", None):
        payload["exports"] = export_all_recipes(payload, args.export_dir)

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

    console.print(f"[bold cyan]Loading model[/bold cyan] {args.model} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()

    cfg = QuantConfig(
        bits=args.bits,
        group_size=args.group_size,
        symmetric=not args.asymmetric,
        method=args.method,
    )
    keep_ratios = tuple(float(x) for x in args.keep_ratios.split(","))
    candidate_tiers = tuple(x.strip() for x in args.tiers.split(",") if x.strip())
    target_bpws = tuple(float(x) for x in args.target_bpws.split(",") if x.strip())

    payload = probe_model(
        model,
        tokenizer,
        quant_config=cfg,
        model_name=args.model,
        loc_method=args.loc_method,
        multi_tier=args.multi_tier,
        candidate_tiers=candidate_tiers,
        target_bpws=target_bpws,
        keep_ratios=keep_ratios,
        greedy_refine=args.greedy_refine,
        calibration_domain=args.calibration_domain,
        max_new_tokens=args.max_new_tokens,
        include_lm_head=args.include_lm_head,
        offload_ref_to_cpu=args.offload_ref,
        out_dir=out_dir,
        export_dir=args.export_dir,
        progress_cb=lambda msg: console.print(f"[bold cyan]{msg}[/bold cyan]"),
    )

    _print_summary_tables(payload)
    console.print(
        f"\n[green]Saved JSON:[/green] {out_dir / 'results.json'}\n"
        f"[green]Saved HTML report:[/green] {out_dir / 'report.html'}"
    )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    payload = load_json_report(args.input_json)
    out_dir = Path(args.out)
    exports = export_all_recipes(
        payload,
        out_dir,
        strategy=args.strategy,
        target_bpw=args.target_bpw,
        keep_ratio=args.keep_ratio,
        imatrix_path=args.imatrix,
        cap_ref_to_q8=args.cap_ref_to_q8,
    )
    meta = exports["meta"]
    lcpp = exports["llamacpp"]
    tao = exports["torchao"]
    console.print(
        f"[bold cyan]quantprobe export[/bold cyan] strategy={meta.get('strategy')} "
        f"bpw={meta.get('effective_bpw')} overrides={lcpp['num_overrides']}"
    )
    console.print(f"Tier module counts: {tao['tier_counts']}")
    for fp in exports["files"]:
        console.print(f"[green]Wrote:[/green] {fp}")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    payload_a = load_json_report(args.report_a)
    payload_b = load_json_report(args.report_b)
    diff = compare_saved_reports(
        payload_a,
        payload_b,
        label_a=args.label_a or Path(args.report_a).stem,
        label_b=args.label_b or Path(args.report_b).stem,
    )

    t = Table(title=f"Checkpoint Sensitivity Diff ({diff.label_a} -> {diff.label_b})")
    t.add_column("Module", style="cyan")
    t.add_column("KL Sens A", justify="right")
    t.add_column("KL Sens B", justify="right")
    t.add_column("Delta (B-A)", justify="right")
    for r in diff.top_module_shifts[:12]:
        t.add_row(
            r["name"],
            f"{r['kl_sens_a']:.5f}",
            f"{r['kl_sens_b']:.5f}",
            f"{r['delta']:+.5f}",
        )
    console.print(t)
    sp = diff.summary.get("localization_rank_spearman")
    sp_str = f"{sp:.3f}" if sp is not None else "-"
    mk_a = diff.summary.get("mean_kl_a")
    mk_b = diff.summary.get("mean_kl_b")
    mk_d = diff.summary.get("mean_kl_delta")
    kl_str = (
        f"{mk_a:.4f} -> {mk_b:.4f} ({mk_d:+.4f})"
        if (mk_a is not None and mk_b is not None and mk_d is not None)
        else "-"
    )
    console.print(
        f"[bold]Summary:[/bold] Trace Mean KL {kl_str} | Spearman rank stability={sp_str}"
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(diff.to_dict(), indent=2), encoding="utf-8")
        console.print(f"[green]Saved diff JSON:[/green] {out_path}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    in_path = Path(args.input_json)
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else in_path.with_suffix(".html")
    generate_report(payload, out)
    console.print(f"[green]Generated HTML report:[/green] {out}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        console.print(f"[red]Missing transformers (`pip install quantprobe-llm[hf]`): {exc}[/red]")
        return 1

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    console.print(f"[bold cyan]Loading {args.model}[/bold cyan] for lm-eval tasks={tasks}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    if args.recipe_json:
        payload = load_json_report(args.recipe_json)
        p_map, meta = resolve_precision_map_from_payload(
            payload, strategy=args.strategy, target_bpw=args.target_bpw
        )
        qcfg = payload.get("quant_config", {})
        cfg = QuantConfig(
            bits=int(qcfg.get("bits", args.bits)),
            group_size=int(qcfg.get("group_size", args.group_size)),
            symmetric=bool(qcfg.get("symmetric", True)),
            method=str(qcfg.get("method", "rtn")),
        )
        mpm = quantize_model(model, cfg)
        all_mods = list(mpm.modules)
        base_tier = f"int{cfg.bits}"
        configs: dict[str, dict[str, str]] = {}
        if args.include_fp16:
            configs["fp16_reference"] = dict.fromkeys(all_mods, "ref")
        configs[f"uniform_{base_tier}"] = dict.fromkeys(all_mods, base_tier)
        configs[str(meta.get("strategy") or "quantprobe")] = p_map

        rows = compare_lm_eval_configurations(
            mpm,
            tok,
            configs,
            tasks,
            batch_size=args.batch_size,
            limit=args.limit,
            num_fewshot=args.num_fewshot,
        )
    else:
        res = evaluate_with_lm_eval(
            model,
            tok,
            tasks,
            batch_size=args.batch_size,
            limit=args.limit,
            num_fewshot=args.num_fewshot,
            device=device,
        )
        rows = [
            {
                "condition": "fp16_reference",
                "effective_bpw": 16.0,
                "mean_score": res["mean_score"],
                "tasks": res["tasks"],
            }
        ]

    t = Table(title=f"lm-evaluation-harness Results ({Path(args.model).name})")
    t.add_column("Condition", style="cyan")
    t.add_column("BPW", justify="right")
    t.add_column("Mean Score", justify="right")
    for tk in tasks:
        t.add_column(tk, justify="right")
    for r in rows:
        task_vals = []
        for tk in tasks:
            m = r["tasks"].get(tk, {})
            val = m.get("acc_norm") or m.get("acc") or m.get("exact_match")
            task_vals.append(f"{val * 100:.1f}%" if val is not None else "-")
        mean_str = f"{r['mean_score'] * 100:.1f}%" if r["mean_score"] is not None else "-"
        t.add_row(r["condition"], f"{r['effective_bpw']:.2f}", mean_str, *task_vals)
    console.print(t)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"model": args.model, "results": rows}, indent=2), encoding="utf-8"
        )
        console.print(f"[green]Saved benchmark JSON:[/green] {out_path}")
    return 0


def _cmd_repair_lora(args: argparse.Namespace) -> int:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        console.print(f"[red]Missing transformers (`pip install quantprobe-llm[hf]`): {exc}[/red]")
        return 1

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device)
    console.print(f"[bold cyan]Loading {args.model}[/bold cyan] for surgical LoRA KL repair...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    corpus = get_builtin_corpus()
    dev_batches = tokenize_task_pairs(tok, corpus["localization_dev"], device=device, batch_size=2)
    h_prose = tokenize_texts(tok, corpus["heldout_prose"], device=device, batch_size=4)

    cfg = QuantConfig(
        bits=args.bits, group_size=args.group_size, symmetric=True, method=args.method
    )
    mpm = quantize_model(model, cfg, offload_ref_to_cpu=(device.type == "cuda"))
    loc = localize_faults(mpm, dev_batches, method=args.loc_method, also_compute_taylor=False)
    rep = distill_quantized_repair(
        mpm,
        loc,
        dev_batches,
        top_k=args.top_k,
        rank=args.rank,
        alpha=args.alpha,
        steps=args.steps,
        lr=args.lr,
    )
    tasks = evaluate_structured_tasks(
        mpm.model, tok, corpus["heldout_test"], device=device, max_new_tokens=160, batch_size=6
    )
    ppl = evaluate_perplexity(mpm.model, h_prose)

    console.print(
        f"[bold green]LoRA KL Repair complete:[/bold green] dev KL {rep.dev_kl_before:.4f} -> "
        f"{rep.dev_kl_after:.4f} | +{rep.extra_bpw:.4f} bpw | "
        f"held-out task={tasks['pass_rate'] * 100:.1f}% ({tasks['passed']}/{tasks['total']}) | ppl={ppl:.1f}"
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": args.model,
        "quant_config": cfg.to_dict(),
        "distillation": rep.to_dict(),
        "heldout_task_pass_rate": round(float(tasks["pass_rate"]), 4),
        "heldout_tasks_passed": int(tasks["passed"]),
        "heldout_tasks_total": int(tasks["total"]),
        "heldout_prose_ppl": round(float(ppl), 2),
    }
    (out_dir / "lora_repair_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    torch.save(extract_lora_state_dict(mpm.model), out_dir / "lora_repair_adapters.pt")
    console.print(f"[green]Saved LoRA adapters & summary in:[/green] {out_dir}")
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
    p_demo.add_argument("--export-dir", default=None)
    p_demo.set_defaults(func=_cmd_demo)

    p_audit = sub.add_parser("audit", help="Audit and surgically repair a HuggingFace causal LM")
    p_audit.add_argument("--model", required=True, help="HF model ID or local model directory")
    p_audit.add_argument("--bits", type=int, default=4, choices=[2, 3, 4, 8])
    p_audit.add_argument("--group-size", type=int, default=64)
    p_audit.add_argument("--asymmetric", action="store_true")
    p_audit.add_argument("--method", default="rtn", choices=["rtn", "awq"])
    p_audit.add_argument(
        "--calibration-domain",
        default="prose",
        choices=["prose", "mixed", "dev"],
        help="Calibration source for AWQ and shift audit",
    )
    p_audit.add_argument(
        "--loc-method",
        default="layer_rescue",
        choices=["taylor", "causal_fault", "causal_rescue", "layer_rescue"],
    )
    p_audit.add_argument("--multi-tier", action="store_true", help="Run multi-tier MCKP sweep")
    p_audit.add_argument("--tiers", default="int3,int4,int8,ref")
    p_audit.add_argument("--target-bpws", default="3.5,4.0,4.25,4.75")
    p_audit.add_argument(
        "--greedy-refine",
        action="store_true",
        help="Include coupled dev-refined greedy strategy in binary mode",
    )
    p_audit.add_argument("--include-lm-head", action="store_true")
    p_audit.add_argument("--offload-ref", action="store_true")
    p_audit.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_audit.add_argument("--dtype", default="auto")
    p_audit.add_argument("--keep-ratios", default="0.0,0.05,0.10,0.15,0.25,1.0")
    p_audit.add_argument("--max-new-tokens", type=int, default=160)
    p_audit.add_argument("--out", default="runs/audit")
    p_audit.add_argument("--export-dir", default=None)
    p_audit.set_defaults(func=_cmd_audit)

    p_exp = sub.add_parser(
        "export",
        help="Export deployment recipes (llama.cpp, torchao, llm-compressor) from results.json",
    )
    p_exp.add_argument("input_json")
    p_exp.add_argument("--out", default="runs/export")
    p_exp.add_argument("--strategy", default=None)
    p_exp.add_argument("--target-bpw", type=float, default=None)
    p_exp.add_argument("--keep-ratio", type=float, default=None)
    p_exp.add_argument("--imatrix", default=None)
    p_exp.add_argument("--cap-ref-to-q8", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    p_diff = sub.add_parser(
        "diff",
        help="Compare two saved quantprobe JSON reports to localize regime/checkpoint shifts",
    )
    p_diff.add_argument("report_a")
    p_diff.add_argument("report_b")
    p_diff.add_argument("--label-a", default=None)
    p_diff.add_argument("--label-b", default=None)
    p_diff.add_argument("--out", default=None)
    p_diff.set_defaults(func=_cmd_diff)

    p_rep = sub.add_parser("report", help="Render interactive HTML report from saved results.json")
    p_rep.add_argument("input_json")
    p_rep.add_argument("--out", default=None)
    p_rep.set_defaults(func=_cmd_report)

    p_bench = sub.add_parser(
        "benchmark",
        help="Run standardized EleutherAI lm-eval benchmarks comparing uniform vs quantprobe recipes",
    )
    p_bench.add_argument("--model", required=True)
    p_bench.add_argument("--tasks", default="arc_easy,piqa")
    p_bench.add_argument("--recipe-json", default=None)
    p_bench.add_argument("--strategy", default=None)
    p_bench.add_argument("--target-bpw", type=float, default=None)
    p_bench.add_argument("--bits", type=int, default=4, choices=[2, 3, 4, 8])
    p_bench.add_argument("--group-size", type=int, default=64)
    p_bench.add_argument("--include-fp16", action="store_true")
    p_bench.add_argument("--limit", type=int, default=None)
    p_bench.add_argument("--num-fewshot", type=int, default=None)
    p_bench.add_argument("--batch-size", type=int, default=8)
    p_bench.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_bench.add_argument("--dtype", default="auto")
    p_bench.add_argument("--out", default=None)
    p_bench.set_defaults(func=_cmd_benchmark)

    p_lora = sub.add_parser(
        "repair-lora",
        help="Attach and KL-distill lightweight FP32 LoRA adapters strictly on localized bottlenecks",
    )
    p_lora.add_argument("--model", required=True)
    p_lora.add_argument("--bits", type=int, default=3, choices=[2, 3, 4, 8])
    p_lora.add_argument("--group-size", type=int, default=64)
    p_lora.add_argument("--method", default="rtn", choices=["rtn", "awq"])
    p_lora.add_argument(
        "--loc-method",
        default="layer_rescue",
        choices=["taylor", "causal_fault", "causal_rescue", "layer_rescue"],
    )
    p_lora.add_argument("--top-k", type=int, default=12)
    p_lora.add_argument("--rank", type=int, default=8)
    p_lora.add_argument("--alpha", type=float, default=16.0)
    p_lora.add_argument("--steps", type=int, default=48)
    p_lora.add_argument("--lr", type=float, default=1.5e-3)
    p_lora.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_lora.add_argument("--dtype", default="auto")
    p_lora.add_argument("--out", default="runs/lora_repair")
    p_lora.set_defaults(func=_cmd_repair_lora)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
