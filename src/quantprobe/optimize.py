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
    precision_map: dict[str, str] | None = None
    tier_breakdown: dict[str, dict[str, float]] | None = None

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


@torch.no_grad()
def select_greedy_dev_refined(
    mpm: MixedPrecisionModel,
    loc_report: LocalizationReport,
    dev_batches: list[dict[str, torch.Tensor] | torch.Tensor],
    budget_bytes: int,
    candidate_pool_size: int = 6,
) -> list[str]:
    """Greedily refine FP16 selection using real dev-set KL to capture coupled module interactions."""
    if budget_bytes <= 0 or not loc_report.modules:
        return []
    total_extra = sum(m.extra_fp16_bytes for m in loc_report.modules)
    if budget_bytes >= total_extra:
        return [m.name for m in loc_report.modules]

    was_training = mpm.model.training
    mpm.model.eval()
    selected: list[str] = []
    sel_set: set[str] = set()
    used = 0

    try:
        ref_cache = _collect_reference_targets(mpm, dev_batches)
        with mpm.cached_eval():
            mpm.set_all_mode("quant")
            cur_kl, _ = _eval_against_cached_ref(mpm, dev_batches, ref_cache)

            ranked = sorted(
                loc_report.modules,
                key=lambda m: (m.sensitivity_per_mb, m.kl_sensitivity),
                reverse=True,
            )

            while True:
                remaining_budget = budget_bytes - used
                pool = [
                    m
                    for m in ranked
                    if m.name not in sel_set and 0 < m.extra_fp16_bytes <= remaining_budget
                ][:candidate_pool_size]
                if not pool:
                    break

                best_mod: ModuleSensitivity | None = None
                best_gain_per_mb = 0.0
                best_new_kl = cur_kl

                for cand in pool:
                    mpm.set_ref_modules(sel_set | {cand.name})
                    cand_kl, _ = _eval_against_cached_ref(mpm, dev_batches, ref_cache)
                    kl_drop = cur_kl - cand_kl
                    mb = max(cand.extra_fp16_bytes / (1024.0 * 1024.0), 1e-6)
                    gain_per_mb = kl_drop / mb
                    if gain_per_mb > best_gain_per_mb:
                        best_gain_per_mb = gain_per_mb
                        best_mod = cand
                        best_new_kl = cand_kl

                if best_mod is None:
                    break
                selected.append(best_mod.name)
                sel_set.add(best_mod.name)
                used += best_mod.extra_fp16_bytes
                cur_kl = best_new_kl
    finally:
        mpm.set_all_mode("quant")
        if was_training:
            mpm.model.train()

    return selected


def estimate_tier_kl_recovery(
    mpm: MixedPrecisionModel,
    dev_batches: list[dict[str, torch.Tensor] | torch.Tensor],
    candidate_tiers: tuple[str, ...],
) -> dict[str, float]:
    """Measure uniform-tier causal KL recovery fraction (0=base, 1=ref) on dev_batches[:2]."""
    if not candidate_tiers or not dev_batches:
        return {}
    probe = dev_batches[:2]
    orig_map = mpm.active_tier_map()
    was_training = mpm.model.training
    mpm.model.eval()
    mpm.prepare_tiers(candidate_tiers)
    all_names = list(mpm.modules)

    try:
        ref_cache = _collect_reference_targets(mpm, probe)
        kls: dict[str, float] = {}
        with mpm.cached_eval():
            for t in candidate_tiers:
                if t == "ref":
                    kls[t] = 0.0
                    continue
                mpm.set_precision_map(dict.fromkeys(all_names, t), default_tier=t)
                kl_t, _ = _eval_against_cached_ref(mpm, probe, ref_cache)
                kls[t] = max(0.0, float(kl_t))
        base_kl = max(kls.get(candidate_tiers[0], 0.0), 1e-8)
        recovery: dict[str, float] = {}
        prev = 0.0
        for t in candidate_tiers:
            raw = 1.0 if t == "ref" else max(0.0, 1.0 - min(1.0, kls[t] / base_kl))
            val = max(prev, raw)
            recovery[t] = val
            prev = val
        recovery[candidate_tiers[0]] = 0.0
        return recovery
    finally:
        mpm.set_precision_map(orig_map)
        if was_training:
            mpm.model.train()


def select_multi_tier_mckp(
    mpm: MixedPrecisionModel,
    loc_report: LocalizationReport,
    target_bpw: float,
    candidate_tiers: tuple[str, ...] = ("int3", "int4", "int8", "ref"),
    objective: str = "kl_sensitivity",
    scale_buckets: int = 600,
    tier_recovery: dict[str, float] | None = None,
    auto_floor: bool = False,
) -> dict[str, str]:
    """Solve Multiple-Choice Knapsack across precision tiers under a target average BPW."""
    if not candidate_tiers:
        raise ValueError("candidate_tiers cannot be empty")
    modules = loc_report.modules
    if not modules:
        return {}

    mpm.prepare_tiers(candidate_tiers)
    total_weights = sum(m.num_weights for m in modules)
    target_bytes = int(round((target_bpw / 8.0) * total_weights))

    eff_tiers = candidate_tiers
    if auto_floor and len(candidate_tiers) >= 2:
        floor_idx = 0
        for idx, t in enumerate(candidate_tiers[:-1]):
            t_bytes = sum(mpm.modules[m.name].tier_storage_bytes(t) for m in modules)
            if t_bytes <= target_bytes:
                floor_idx = idx
        eff_tiers = candidate_tiers[floor_idx:]

    base_tier = eff_tiers[0]
    base_bytes = sum(mpm.modules[m.name].tier_storage_bytes(base_tier) for m in modules)
    max_bytes = sum(mpm.modules[m.name].tier_storage_bytes(eff_tiers[-1]) for m in modules)

    if target_bytes <= base_bytes:
        return {m.name: base_tier for m in modules}
    if target_bytes >= max_bytes:
        return {m.name: eff_tiers[-1] for m in modules}

    headroom = target_bytes - base_bytes
    unit = max(1, headroom // scale_buckets)
    cap = headroom // unit
    floor_rec = float(tier_recovery.get(base_tier, 0.0)) if tier_recovery else 0.0

    # Build per-module tier options: list of (tier_name, extra_bytes, bucket_cost, value_saved)
    mod_options: list[list[tuple[str, int, int, float]]] = []
    for m in modules:
        sw = mpm.modules[m.name]
        b_base = sw.tier_storage_bytes(base_tier)
        mse_base = max(sw.tier_weight_mse(base_tier), 1e-12)
        if objective == "kl_sensitivity":
            base_val = max(0.0, float(m.kl_sensitivity))
        elif objective == "local_mse":
            base_val = max(0.0, float(m.weight_mse * max(1, m.num_weights)))
        else:
            raise ValueError(f"Unknown MCKP objective: {objective}")

        opts: list[tuple[str, int, int, float]] = [(base_tier, 0, 0, 0.0)]
        for t in eff_tiers[1:]:
            b_t = sw.tier_storage_bytes(t)
            extra = max(0, b_t - b_base)
            if extra > headroom:
                continue
            mse_t = sw.tier_weight_mse(t)
            if objective == "kl_sensitivity" and tier_recovery is not None and t in tier_recovery:
                saved = base_val * max(0.0, float(tier_recovery[t]) - floor_rec)
            else:
                saved = base_val * max(0.0, 1.0 - min(1.0, mse_t / mse_base))
            w_b = (extra + unit - 1) // unit if extra > 0 else 0
            if w_b <= cap:
                opts.append((t, extra, w_b, saved))
        mod_options.append(opts)

    dp = [0.0] * (cap + 1)
    choices: list[list[int]] = [[0] * (cap + 1) for _ in range(len(modules))]

    for i, opts in enumerate(mod_options):
        new_dp = list(dp)
        for c in range(cap + 1):
            best_v = dp[c]
            best_opt = 0
            for opt_idx, (_t, _extra, w_b, val) in enumerate(opts):
                if opt_idx == 0:
                    continue
                if w_b <= c:
                    cand = dp[c - w_b] + val
                    if cand > best_v:
                        best_v = cand
                        best_opt = opt_idx
            new_dp[c] = best_v
            choices[i][c] = best_opt
        dp = new_dp

    tier_map: dict[str, str] = {}
    c = cap
    used_extra = 0
    for i in range(len(modules) - 1, -1, -1):
        opt_idx = choices[i][c]
        t_name, extra, w_b, _val = mod_options[i][opt_idx]
        tier_map[modules[i].name] = t_name
        used_extra += extra
        c = max(0, c - w_b)

    # Enforce strict byte ceiling if integer bucket rounding pushed slightly over
    if used_extra > headroom:
        # Downgrade lowest value-density upgrades until within headroom
        idx_by_name = {m.name: idx for idx, m in enumerate(modules)}
        while used_extra > headroom:
            worst_name = None
            worst_density = float("inf")
            worst_drop = 0
            for name, cur_t in tier_map.items():
                if cur_t == base_tier:
                    continue
                opts = mod_options[idx_by_name[name]]
                cur_opt = next(o for o in opts if o[0] == cur_t)
                prev_opt = opts[0]
                d_bytes = max(1, cur_opt[1] - prev_opt[1])
                density = (cur_opt[3] - prev_opt[3]) / d_bytes
                if density < worst_density:
                    worst_density = density
                    worst_name = name
                    worst_drop = cur_opt[1] - prev_opt[1]
            if worst_name is None:
                break
            tier_map[worst_name] = base_tier
            used_extra -= worst_drop

    # Opportunistic greedy upgrade using any leftover headroom
    idx_by_name = {m.name: idx for idx, m in enumerate(modules)}
    while True:
        rem = headroom - used_extra
        best_upg: tuple[str, str, int, float] | None = None
        for m in modules:
            cur_t = tier_map[m.name]
            opts = mod_options[idx_by_name[m.name]]
            cur_opt = next((o for o in opts if o[0] == cur_t), opts[0])
            for cand_t, cand_extra, _wb, cand_val in opts:
                d_extra = cand_extra - cur_opt[1]
                d_val = cand_val - cur_opt[3]
                if 0 < d_extra <= rem and d_val > 0:
                    dens = d_val / d_extra
                    if best_upg is None or dens > best_upg[3]:
                        best_upg = (m.name, cand_t, d_extra, dens)
        if best_upg is None:
            break
        m_name, new_t, d_extra, _ = best_upg
        tier_map[m_name] = new_t
        used_extra += d_extra

    return tier_map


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
    dev_batches: list[dict[str, torch.Tensor] | torch.Tensor] | None = None,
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
                elif strat == "quantprobe_greedy":
                    if not dev_batches:
                        raise ValueError("quantprobe_greedy strategy requires dev_batches")
                    selected = select_greedy_dev_refined(mpm, loc_report, dev_batches, budget_bytes)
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


@torch.no_grad()
def optimize_multi_tier_precision(
    mpm: MixedPrecisionModel,
    loc_report: LocalizationReport,
    heldout_batches: list[dict[str, torch.Tensor] | torch.Tensor],
    target_bpws: tuple[float, ...] = (3.25, 3.75, 4.25, 4.75, 5.5),
    candidate_tiers: tuple[str, ...] = ("int3", "int4", "int8", "ref"),
    strategies: tuple[str, ...] = (
        "quantprobe_multitier",
        "mse_multitier",
        "quantprobe_binary",
    ),
    task_eval_fn: Callable[[MixedPrecisionModel], dict[str, Any]] | None = None,
    dev_batches: list[dict[str, torch.Tensor] | torch.Tensor] | None = None,
) -> OptimizationResult:
    """Compare multi-tier MCKP vs local-MSE multi-tier vs binary mixed precision across BPW budgets."""
    was_training = mpm.model.training
    mpm.model.eval()
    mpm.prepare_tiers(candidate_tiers)
    base_tier = candidate_tiers[0]
    tier_rec = (
        estimate_tier_kl_recovery(mpm, dev_batches, candidate_tiers)
        if dev_batches and "quantprobe_multitier" in strategies
        else None
    )

    try:
        ref_cache = _collect_reference_targets(mpm, heldout_batches)
        points: list[ParetoPoint] = []

        for bpw in target_bpws:
            for strat in strategies:
                if strat == "quantprobe_multitier":
                    t_map = select_multi_tier_mckp(
                        mpm,
                        loc_report,
                        target_bpw=bpw,
                        candidate_tiers=candidate_tiers,
                        objective="kl_sensitivity",
                        tier_recovery=tier_rec,
                        auto_floor=True,
                    )
                elif strat == "mse_multitier":
                    t_map = select_multi_tier_mckp(
                        mpm,
                        loc_report,
                        target_bpw=bpw,
                        candidate_tiers=candidate_tiers,
                        objective="local_mse",
                    )
                elif strat == "quantprobe_binary":
                    t_map = select_multi_tier_mckp(
                        mpm,
                        loc_report,
                        target_bpw=bpw,
                        candidate_tiers=(base_tier, "ref"),
                        objective="kl_sensitivity",
                    )
                elif strat == "uniform_int4":
                    t_map = {m.name: "int4" for m in loc_report.modules}
                else:
                    raise ValueError(f"Unknown multi-tier strategy: {strat}")

                mpm.set_precision_map(t_map, default_tier=base_tier)
                footprint = mpm.weight_footprint()
                t_break = mpm.tier_breakdown()
                with mpm.cached_eval():
                    kl, flip = _eval_against_cached_ref(mpm, heldout_batches, ref_cache)
                    top1_agree = 1.0 - flip
                    eval_out = task_eval_fn(mpm) if task_eval_fn is not None else None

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
                ref_mods = [n for n, t in t_map.items() if t == "ref"]
                points.append(
                    ParetoPoint(
                        strategy=strat,
                        target_keep_ratio=bpw,
                        achieved_ref_fraction=footprint["ref_weight_fraction"],
                        effective_bpw=footprint["effective_bpw"],
                        active_mb=footprint["active_mb"],
                        compression_ratio=footprint["compression_ratio"],
                        num_ref_modules=len(ref_mods),
                        ref_modules=ref_mods,
                        heldout_kl=kl,
                        heldout_top1_agreement=top1_agree,
                        task_pass_rate=task_pass,
                        perplexity=ppl,
                        extra_metrics=extra,
                        precision_map=t_map,
                        tier_breakdown=t_break,
                    )
                )
    finally:
        mpm.set_all_mode("quant")
        if was_training:
            mpm.model.train()

    strategy_summaries: dict[str, dict[str, float | None]] = {}
    for strat in strategies:
        s_pts = [p for p in points if p.strategy == strat]
        xs = [p.effective_bpw for p in s_pts]
        kls = [p.heldout_kl for p in s_pts]
        agrees = [p.heldout_top1_agreement for p in s_pts]
        passes = [float(p.task_pass_rate) for p in s_pts if p.task_pass_rate is not None]
        strategy_summaries[strat] = {
            "aurc_kl": _trapezoid_auc(xs, kls),
            "aurc_top1_agreement": _trapezoid_auc(xs, agrees),
            "aurc_task_pass_rate": _trapezoid_auc(xs, passes)
            if len(passes) == len(s_pts)
            else None,
            "min_ref_fraction_for_95pct_top1": None,
            "min_ref_fraction_for_90pct_task": None,
        }

    return OptimizationResult(
        quant_label=f"multitier-{'-'.join(candidate_tiers)}",
        strategies=list(strategies),
        points=points,
        strategy_summaries=strategy_summaries,
    )
