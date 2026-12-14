"""Optional EleutherAI lm-evaluation-harness integration for standardized benchmarking."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from .quantizers import MixedPrecisionModel


def _normalize_task_metrics(raw_results: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Extract compact numeric metrics per lm-eval task."""
    cleaned: dict[str, dict[str, float]] = {}
    for task_name, metrics in raw_results.items():
        row: dict[str, float] = {}
        for k, v in metrics.items():
            if k in ("alias", "sample_len") or "_stderr" in k:
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                short = k.split(",")[0]
                row[short] = round(float(v), 4)
        cleaned[task_name] = row
    return cleaned


def _mean_primary_score(cleaned: dict[str, dict[str, float]]) -> float | None:
    scores: list[float] = []
    for metrics in cleaned.values():
        for key in ("acc_norm", "acc", "exact_match", "pass@1"):
            if key in metrics:
                scores.append(metrics[key])
                break
    return round(sum(scores) / len(scores), 4) if scores else None


def evaluate_with_lm_eval(
    model_or_mpm: Any,
    tokenizer: Any,
    tasks: list[str] | tuple[str, ...],
    *,
    precision_map: dict[str, str] | None = None,
    batch_size: int | str = 8,
    limit: int | float | None = None,
    num_fewshot: int | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Run EleutherAI `lm_eval.simple_evaluate` on an in-memory model or MixedPrecisionModel."""
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError as exc:
        raise ImportError(
            "lm-eval and accelerate are required for `evaluate_with_lm_eval` "
            "(`pip install 'quantprobe-llm[eval]'`)."
        ) from exc

    is_mpm = hasattr(model_or_mpm, "set_precision_map") and hasattr(model_or_mpm, "model")
    inner_model = model_or_mpm.model if is_mpm else model_or_mpm
    prev_map = model_or_mpm.active_tier_map() if (is_mpm and precision_map is not None) else None

    first_param = next(inner_model.parameters(), None)
    resolved_dev = str(device or (first_param.device if first_param is not None else "cpu"))
    resolved_dtype = first_param.dtype if first_param is not None else torch.float32

    from contextlib import nullcontext

    try:
        if is_mpm and precision_map is not None:
            model_or_mpm.set_precision_map(precision_map)
        inner_model.eval()
        lm = HFLM(
            pretrained=inner_model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            device=resolved_dev,
            dtype=resolved_dtype,
        )
        ctx = model_or_mpm.cached_eval() if is_mpm else nullcontext()
        with ctx:
            raw = lm_eval.simple_evaluate(
                model=lm,
                tasks=list(tasks),
                num_fewshot=num_fewshot,
                batch_size=batch_size,
                device=resolved_dev,
                limit=limit,
                log_samples=False,
            )
    finally:
        if prev_map is not None:
            model_or_mpm.set_precision_map(prev_map)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    raw_results = (raw or {}).get("results", {})
    cleaned = _normalize_task_metrics(raw_results)
    return {
        "tasks": cleaned,
        "mean_score": _mean_primary_score(cleaned),
        "limit": limit,
        "num_fewshot": num_fewshot,
    }


def compare_lm_eval_configurations(
    mpm: MixedPrecisionModel,
    tokenizer: Any,
    configs: dict[str, dict[str, str]],
    tasks: list[str] | tuple[str, ...],
    *,
    batch_size: int | str = 8,
    limit: int | float | None = None,
    num_fewshot: int | None = None,
) -> list[dict[str, Any]]:
    """Benchmark multiple precision maps on `mpm` using `lm_eval` without reloading weights."""
    needed_tiers = {tier for pmap in configs.values() for tier in pmap.values()}
    mpm.prepare_tiers(tuple(sorted(needed_tiers)))
    prev_map = mpm.active_tier_map()

    rows: list[dict[str, Any]] = []
    try:
        for label, pmap in configs.items():
            mpm.set_precision_map(pmap)
            bpw = mpm.weight_footprint()["effective_bpw"]
            eval_out = evaluate_with_lm_eval(
                mpm,
                tokenizer,
                tasks,
                batch_size=batch_size,
                limit=limit,
                num_fewshot=num_fewshot,
            )
            rows.append(
                {
                    "condition": label,
                    "effective_bpw": round(float(bpw), 4),
                    "mean_score": eval_out["mean_score"],
                    "tasks": eval_out["tasks"],
                }
            )
    finally:
        mpm.set_precision_map(prev_map)

    return rows
