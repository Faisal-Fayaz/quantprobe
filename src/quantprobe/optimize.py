"""Budget-constrained surgical mixed-precision optimizer and baseline Pareto sweep."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import torch

from .localize import (
    LocalizationReport,
    ModuleSensitivity,
    _collect_reference_targets,
    _eval_against_cached_ref,
)
from .quantizers import MixedPrecisionModel

StrategyName = str


@dataclass
class ParetoPoint:
    """Single evaluated point along a mixed-precision memory-vs-fidelity curve."""

    strategy: str
    target_keep_ratio: float
    achieved_ref_fraction: float
    effective_bpw: float
    active_mb: float
    compression_ratio: float
    num_ref_modules: int
    ref_modules: list[str]
    heldout_kl: float
    heldout_top1_agreement: float
    task_pass_rate: float | None = None
    perplexity: float | None = None
    extra_metrics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OptimizationResult:
    """Full Pareto comparison across surgical optimization and baselines."""

    quant_label: str
    strategies: list[str]
    points: list[ParetoPoint]
    strategy_summaries: dict[str, dict[str, float | None]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "quant_label": self.quant_label,
            "strategies": self.strategies,
            "points": [p.to_dict() for p in self.points],
            "strategy_summaries": self.strategy_summaries,
        }


def select_knapsack(
    modules: list[ModuleSensitivity],
    budget_bytes: int,
    value_fn: Callable[[ModuleSensitivity], float],
    scale_buckets: int = 1000,
) -> list[str]:
    """Select modules maximizing `sum(value_fn(m))` subject to `sum(extra_fp16_bytes) <= budget_bytes`."""
    if budget_bytes <= 0 or not modules:
        return []

    total_possible = sum(m.extra_fp16_bytes for m in modules)
    if budget_bytes >= total_possible:
        return [m.name for m in modules]

    # Fast scaled 0-1 knapsack DP (exact up to budget quantization, guaranteed feasible <= budget_bytes)
    eligible = [m for m in modules if m.extra_fp16_bytes <= budget_bytes and value_fn(m) > 0.0]
    if not eligible:
        return []

    unit = max(1, budget_bytes // scale_buckets)
    cap = budget_bytes // unit
    weights = [max(1, (m.extra_fp16_bytes + unit - 1) // unit) for m in eligible]
    values = [max(0.0, float(value_fn(m))) for m in eligible]

    # Filter items whose rounded weight exceeds cap
    dp = [0.0] * (cap + 1)
    choice: list[list[bool]] = [[False] * (cap + 1) for _ in range(len(eligible))]

    for i, (w_i, v_i) in enumerate(zip(weights, values, strict=True)):
        if w_i > cap:
            continue
        for c in range(cap, w_i - 1, -1):
            cand = dp[c - w_i] + v_i
            if cand > dp[c]:
                dp[c] = cand
                choice[i][c] = True

    selected_idx: list[int] = []
    c = cap
    for i in range(len(eligible) - 1, -1, -1):
        if choice[i][c]:
            selected_idx.append(i)
            c -= weights[i]

    # Enforce exact byte ceiling in case integer rounding pushed boundary
    selected = [eligible[i] for i in reversed(selected_idx)]
    used_bytes = sum(m.extra_fp16_bytes for m in selected)
    if used_bytes > budget_bytes:
        # Fallback to strict density-greedy
        selected = []
        used = 0
        for m in sorted(
            eligible, key=lambda x: value_fn(x) / max(1, x.extra_fp16_bytes), reverse=True
        ):
            if used + m.extra_fp16_bytes <= budget_bytes:
                selected.append(m)
                used += m.extra_fp16_bytes

    # Opportunistic greedy top-up with remaining budget
    sel_set = {m.name for m in selected}
    used = sum(m.extra_fp16_bytes for m in selected)
    for m in sorted(eligible, key=lambda x: value_fn(x) / max(1, x.extra_fp16_bytes), reverse=True):
        if m.name not in sel_set and used + m.extra_fp16_bytes <= budget_bytes:
            selected.append(m)
            sel_set.add(m.name)
            used += m.extra_fp16_bytes

    return [m.name for m in selected]


def select_first_last_heuristic(
    modules: list[ModuleSensitivity],
    budget_bytes: int,
) -> list[str]:
    """Keep boundary layers (layer 0, layer L-1, 1, L-2, ...) and lm_head in FP16 within budget."""
    if budget_bytes <= 0 or not modules:
        return []
    layer_indices = [m.layer_idx for m in modules if m.layer_idx is not None]
    max_layer = max(layer_indices) if layer_indices else 0

    def _priority(m: ModuleSensitivity) -> tuple[int, int, int]:
        if m.layer_idx is None:
            # Non-block module such as lm_head gets high boundary priority
            return (0, 0, -m.extra_fp16_bytes)
        dist_from_edge = min(m.layer_idx, max_layer - m.layer_idx)
        # Prefer outer layers, tie-break by earlier layer then smaller cost so budget packs cleanly
        return (1, dist_from_edge, m.layer_idx)

    selected: list[str] = []
    used = 0
    for m in sorted(modules, key=_priority):
        if used + m.extra_fp16_bytes <= budget_bytes:
            selected.append(m.name)
            used += m.extra_fp16_bytes
    return selected


def select_random(
    modules: list[ModuleSensitivity],
    budget_bytes: int,
    seed: int = 42,
) -> list[str]:
    """Select modules in deterministic random order up to `budget_bytes`."""
    if budget_bytes <= 0 or not modules:
        return []
    rng = random.Random(seed)
    shuffled = list(modules)
    rng.shuffle(shuffled)
    selected: list[str] = []
    used = 0
    for m in shuffled:
        if used + m.extra_fp16_bytes <= budget_bytes:
            selected.append(m.name)
            used += m.extra_fp16_bytes
    return selected


def _trapezoid_auc(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float(ys[0]) if ys else 0.0
    pairs = sorted(zip(xs, ys, strict=True), key=lambda p: p[0])
    total = 0.0
    width = pairs[-1][0] - pairs[0][0]
    if width <= 1e-12:
        return float(sum(ys) / len(ys))
    for i in range(len(pairs) - 1):
        x0, y0 = pairs[i]
        x1, y1 = pairs[i + 1]
        total += 0.5 * (y0 + y1) * (x1 - x0)
    return float(total / width)


@torch.no_grad()
def optimize_mixed_precision(
    mpm: MixedPrecisionModel,
    loc_report: LocalizationReport,
    heldout_batches: list[dict[str, torch.Tensor] | torch.Tensor],
    keep_ratios: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.25, 1.0),
    strategies: tuple[str, ...] = (
        "quantprobe",
        "first_last",
        "weight_mse",
        "random",
    ),
    task_eval_fn: Callable[[MixedPrecisionModel], dict[str, Any]] | None = None,
    random_seed: int = 42,
) -> OptimizationResult:
    """Sweep precision budgets across strategies and verify every Pareto point on held-out inputs."""
    was_training = mpm.model.training
    mpm.model.eval()
    modules = loc_report.modules
    total_extra_bytes = sum(m.extra_fp16_bytes for m in modules)

    try:
        ref_cache = _collect_reference_targets(mpm, heldout_batches)
        points: list[ParetoPoint] = []

        # Cache identical endpoints (0.0 and 1.0) so we don't repeat identical forward passes
        endpoint_cache: dict[
            float, tuple[dict[str, float], float, float, dict[str, Any] | None]
        ] = {}

        for ratio in keep_ratios:
            r_clamped = min(max(float(ratio), 0.0), 1.0)
            budget_bytes = int(round(r_clamped * total_extra_bytes))

            for strat in strategies:
                if r_clamped <= 0.0:
                    selected: list[str] = []
                elif r_clamped >= 1.0:
                    selected = [m.name for m in modules]
                elif strat == "quantprobe":
                    selected = select_knapsack(
                        modules, budget_bytes, value_fn=lambda m: m.kl_sensitivity
                    )
                elif strat == "first_last":
                    selected = select_first_last_heuristic(modules, budget_bytes)
                elif strat == "weight_mse":
                    selected = select_knapsack(
                        modules,
                        budget_bytes,
                        value_fn=lambda m: m.weight_mse * max(1, m.num_weights),
                    )
                elif strat == "random":
                    selected = select_random(modules, budget_bytes, seed=random_seed)
                else:
                    raise ValueError(f"Unknown optimization strategy: {strat}")

                use_endpoint = r_clamped <= 0.0 or r_clamped >= 1.0
                if use_endpoint and r_clamped in endpoint_cache:
                    footprint, kl, top1_agree, eval_out = endpoint_cache[r_clamped]
                else:
                    mpm.set_ref_modules(set(selected))
                    footprint = mpm.weight_footprint()
                    with mpm.cached_eval():
                        kl, flip = _eval_against_cached_ref(mpm, heldout_batches, ref_cache)
                        top1_agree = 1.0 - flip
                        eval_out = task_eval_fn(mpm) if task_eval_fn is not None else None
                    if use_endpoint:
                        endpoint_cache[r_clamped] = (footprint, kl, top1_agree, eval_out)

                task_pass = (
                    float(eval_out["pass_rate"])
                    if eval_out is not None and "pass_rate" in eval_out
                    else None
                )
                ppl = (
                    float(eval_out["perplexity"])
                    if eval_out is not None and "perplexity" in eval_out
                    else None
                )
                extra = (
                    {
                        k: v
                        for k, v in eval_out.items()
                        if k not in ("pass_rate", "perplexity", "results")
                    }
                    if eval_out is not None
                    else None
                )

                points.append(
                    ParetoPoint(
                        strategy=strat,
                        target_keep_ratio=r_clamped,
                        achieved_ref_fraction=footprint["ref_weight_fraction"],
                        effective_bpw=footprint["effective_bpw"],
                        active_mb=footprint["active_mb"],
                        compression_ratio=footprint["compression_ratio"],
                        num_ref_modules=len(selected),
                        ref_modules=list(selected),
                        heldout_kl=kl,
                        heldout_top1_agreement=top1_agree,
                        task_pass_rate=task_pass,
                        perplexity=ppl,
                        extra_metrics=extra,
                    )
                )
    finally:
        mpm.set_all_mode("quant")
        if was_training:
            mpm.model.train()

    # Build summary per strategy
    strategy_summaries: dict[str, dict[str, float | None]] = {}
    for strat in strategies:
        s_pts = [p for p in points if p.strategy == strat]
        xs = [p.achieved_ref_fraction for p in s_pts]
        kls = [p.heldout_kl for p in s_pts]
        agrees = [p.heldout_top1_agreement for p in s_pts]

        ref_pt = max(s_pts, key=lambda p: p.achieved_ref_fraction)
        ref_pass = ref_pt.task_pass_rate

        min_95_top1 = next(
            (
                p.achieved_ref_fraction
                for p in sorted(s_pts, key=lambda x: x.achieved_ref_fraction)
                if p.heldout_top1_agreement >= 0.95
            ),
            None,
        )
        min_90_task = None
        aurc_pass = None
        if ref_pass is not None and all(p.task_pass_rate is not None for p in s_pts):
            passes = [float(p.task_pass_rate) for p in s_pts if p.task_pass_rate is not None]
            aurc_pass = _trapezoid_auc(xs, passes)
            threshold = 0.90 * ref_pass
            min_90_task = next(
                (
                    p.achieved_ref_fraction
                    for p in sorted(s_pts, key=lambda x: x.achieved_ref_fraction)
                    if p.task_pass_rate is not None and p.task_pass_rate >= threshold
                ),
                None,
            )

        strategy_summaries[strat] = {
            "aurc_kl": _trapezoid_auc(xs, kls),
            "aurc_top1_agreement": _trapezoid_auc(xs, agrees),
            "aurc_task_pass_rate": aurc_pass,
            "min_ref_fraction_for_95pct_top1": min_95_top1,
            "min_ref_fraction_for_90pct_task": min_90_task,
        }

    return OptimizationResult(
        quant_label=mpm.cfg.label(),
        strategies=list(strategies),
        points=points,
        strategy_summaries=strategy_summaries,
    )
