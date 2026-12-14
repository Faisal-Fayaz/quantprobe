"""Differential comparison between two quantprobe audit payloads or configurations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .evals import evaluate_perplexity, evaluate_structured_tasks
from .localize import _spearman_rank_corr
from .quantizers import MixedPrecisionModel
from .trace import trace_divergence


@dataclass
class CheckpointDiff:
    """Structured delta comparing baseline `run_a` against candidate `run_b`."""

    label_a: str
    label_b: str
    summary: dict[str, float | None]
    task_transitions: dict[str, list[dict[str, Any]]]
    top_module_shifts: list[dict[str, Any]]
    proj_type_shifts: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pick_reference_point(
    payload: dict[str, Any],
    strategy: str | None = None,
    keep_ratio: float | None = None,
) -> dict[str, Any] | None:
    pts = payload.get("optimization", {}).get("points", [])
    if not pts:
        return None
    pool = pts
    if strategy is not None:
        sub = [p for p in pts if p.get("strategy") == strategy]
        if sub:
            pool = sub
    if keep_ratio is not None:
        return min(pool, key=lambda p: abs(float(p["target_keep_ratio"]) - keep_ratio))
    return min(pool, key=lambda p: float(p["target_keep_ratio"]))


def compare_saved_reports(
    payload_a: dict[str, Any],
    payload_b: dict[str, Any],
    strategy_a: str | None = None,
    strategy_b: str | None = None,
    keep_ratio_a: float | None = None,
    keep_ratio_b: float | None = None,
    label_a: str | None = None,
    label_b: str | None = None,
) -> CheckpointDiff:
    """Compare localization profiles, KL metrics, and optimization summaries across two runs."""
    lbl_a = label_a or str(payload_a.get("tag") or payload_a.get("scenario") or "run_a")
    lbl_b = label_b or str(payload_b.get("tag") or payload_b.get("scenario") or "run_b")

    pt_a = _pick_reference_point(payload_a, strategy=strategy_a, keep_ratio=keep_ratio_a)
    pt_b = _pick_reference_point(payload_b, strategy=strategy_b, keep_ratio=keep_ratio_b)

    tr_a = payload_a.get("trace", {}).get("summary", {})
    tr_b = payload_b.get("trace", {}).get("summary", {})

    def _f(d: dict[str, Any] | None, k: str) -> float | None:
        if d is None or d.get(k) is None:
            return None
        return float(d[k])

    kl_a = _f(pt_a, "heldout_kl") if pt_a else _f(tr_a, "mean_kl")
    kl_b = _f(pt_b, "heldout_kl") if pt_b else _f(tr_b, "mean_kl")
    mkl_a = _f(tr_a, "mean_kl")
    mkl_b = _f(tr_b, "mean_kl")
    pass_a = _f(pt_a, "task_pass_rate")
    pass_b = _f(pt_b, "task_pass_rate")
    ppl_a = _f(pt_a, "perplexity")
    ppl_b = _f(pt_b, "perplexity")
    bpw_a = _f(pt_a, "effective_bpw")
    bpw_b = _f(pt_b, "effective_bpw")

    # Module sensitivity shift
    mods_a = {m["name"]: m for m in payload_a.get("localization", {}).get("modules", [])}
    mods_b = {m["name"]: m for m in payload_b.get("localization", {}).get("modules", [])}
    shared_names = sorted(set(mods_a) & set(mods_b))
    shifts: list[dict[str, Any]] = []
    xs_sens: list[float] = []
    ys_sens: list[float] = []
    for name in shared_names:
        sa = float(mods_a[name]["kl_sensitivity"])
        sb = float(mods_b[name]["kl_sensitivity"])
        xs_sens.append(sa)
        ys_sens.append(sb)
        shifts.append(
            {
                "name": name,
                "kl_sens_a": sa,
                "kl_sens_b": sb,
                "delta": sb - sa,
                "abs_delta": abs(sb - sa),
            }
        )
    shifts.sort(key=lambda r: r["abs_delta"], reverse=True)

    summary: dict[str, float | None] = {
        "kl_a": kl_a,
        "kl_b": kl_b,
        "kl_delta": (kl_b - kl_a) if (kl_a is not None and kl_b is not None) else None,
        "mean_kl_a": mkl_a,
        "mean_kl_b": mkl_b,
        "mean_kl_delta": (mkl_b - mkl_a) if (mkl_a is not None and mkl_b is not None) else None,
        "task_pass_a": pass_a,
        "task_pass_b": pass_b,
        "task_pass_delta": (
            (pass_b - pass_a) if (pass_a is not None and pass_b is not None) else None
        ),
        "ppl_a": ppl_a,
        "ppl_b": ppl_b,
        "bpw_a": bpw_a,
        "bpw_b": bpw_b,
        "bpw_delta": (bpw_b - bpw_a) if (bpw_a is not None and bpw_b is not None) else None,
        "localization_rank_spearman": (
            _spearman_rank_corr(xs_sens, ys_sens) if len(xs_sens) >= 2 else None
        ),
    }

    proj_a = payload_a.get("localization", {}).get("proj_type_summary", {})
    proj_b = payload_b.get("localization", {}).get("proj_type_summary", {})
    proj_shifts: dict[str, dict[str, float]] = {}
    for p in sorted(set(proj_a) | set(proj_b)):
        va = float(proj_a.get(p, {}).get("mean_kl_sensitivity", 0.0))
        vb = float(proj_b.get(p, {}).get("mean_kl_sensitivity", 0.0))
        proj_shifts[p] = {"mean_kl_a": va, "mean_kl_b": vb, "delta": vb - va}

    return CheckpointDiff(
        label_a=lbl_a,
        label_b=lbl_b,
        summary=summary,
        task_transitions={"recovered": [], "regressed": [], "unchanged": []},
        top_module_shifts=shifts[:15],
        proj_type_shifts=proj_shifts,
    )


def compare_live_configurations(
    mpm: MixedPrecisionModel,
    tier_map_a: dict[str, str],
    tier_map_b: dict[str, str],
    tokenizer: Any,
    tasks: list[Any],
    probe_batches: list[Any],
    prose_batches: list[Any] | None = None,
    label_a: str = "config_a",
    label_b: str = "config_b",
    max_new_tokens: int = 160,
) -> CheckpointDiff:
    """Compare two live mixed-precision maps task-by-task on the same model."""
    dev = next(mpm.model.parameters()).device if any(True for _ in mpm.model.parameters()) else None
    if dev is None:
        dev = next(iter(mpm.modules.values()))._packed_codes.device

    def _run_cfg(t_map: dict[str, str]):
        mpm.set_precision_map(t_map)
        fp = mpm.weight_footprint()
        with mpm.cached_eval():
            task_res = evaluate_structured_tasks(
                mpm.model,
                tokenizer,
                tasks,
                device=dev,
                max_new_tokens=max_new_tokens,
            )
            ppl = evaluate_perplexity(mpm.model, prose_batches) if prose_batches else None
        tr = trace_divergence(
            mpm,
            probe_batches[:4],
            tokenizer=tokenizer,
            compute_logit_lens=False,
            precision_map=t_map,
        )
        return fp, task_res, ppl, tr

    fp_a, res_a, ppl_a, tr_a = _run_cfg(tier_map_a)
    fp_b, res_b, ppl_b, tr_b = _run_cfg(tier_map_b)

    by_id_a = {r["task_id"]: r for r in res_a["results"]}
    by_id_b = {r["task_id"]: r for r in res_b["results"]}
    recovered: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    unchanged: list[dict[str, Any]] = []

    for tid, ra in by_id_a.items():
        rb = by_id_b.get(tid)
        if rb is None:
            continue
        rec = {
            "task_id": tid,
            "category": ra["category"],
            "passed_a": ra["passed"],
            "passed_b": rb["passed"],
            "reason_a": ra["reason"],
            "reason_b": rb["reason"],
            "preview_a": ra["output_preview"],
            "preview_b": rb["output_preview"],
        }
        if not ra["passed"] and rb["passed"]:
            recovered.append(rec)
        elif ra["passed"] and not rb["passed"]:
            regressed.append(rec)
        else:
            unchanged.append(rec)

    summary = {
        "kl_a": tr_a.summary["mean_kl"],
        "kl_b": tr_b.summary["mean_kl"],
        "kl_delta": tr_b.summary["mean_kl"] - tr_a.summary["mean_kl"],
        "task_pass_a": float(res_a["pass_rate"]),
        "task_pass_b": float(res_b["pass_rate"]),
        "task_pass_delta": float(res_b["pass_rate"]) - float(res_a["pass_rate"]),
        "ppl_a": ppl_a,
        "ppl_b": ppl_b,
        "bpw_a": fp_a["effective_bpw"],
        "bpw_b": fp_b["effective_bpw"],
        "bpw_delta": fp_b["effective_bpw"] - fp_a["effective_bpw"],
    }

    return CheckpointDiff(
        label_a=label_a,
        label_b=label_b,
        summary=summary,
        task_transitions={
            "recovered": recovered,
            "regressed": regressed,
            "unchanged": unchanged,
        },
        top_module_shifts=[],
        proj_type_shifts={},
    )


def load_json_report(path: str | Path) -> dict[str, Any]:
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))
