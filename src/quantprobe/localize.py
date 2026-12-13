"""Fault localization and module sensitivity scoring (counterfactual, layer-level, and 1-pass Taylor)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters import forward_model, inspect_model_structure
from .quantizers import MixedPrecisionModel, SwitchableQuantLinear
from .trace import _select_eval_positions

LocalizationMethod = Literal["taylor", "causal_fault", "causal_rescue", "layer_rescue"]


@dataclass
class ModuleSensitivity:
    """Sensitivity and cost profile for a single quantizable linear module."""

    name: str
    layer_idx: int | None
    proj_type: str
    num_weights: int
    extra_fp16_bytes: int
    weight_mse: float
    weight_rel_l2: float
    weight_sqnr_db: float
    kl_sensitivity: float
    top1_flip_impact: float
    sensitivity_per_mb: float
    method: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LocalizationReport:
    """Ranked module sensitivities and summary diagnostics."""

    method: str
    baseline_kl: float
    baseline_top1_flip_rate: float
    modules: list[ModuleSensitivity]
    layer_summary: list[dict[str, Any]]
    proj_type_summary: dict[str, dict[str, float]]
    rank_correlations: dict[str, float]

    def top_k_names(self, k: int) -> list[str]:
        return [m.name for m in self.modules[:k]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "baseline_kl": self.baseline_kl,
            "baseline_top1_flip_rate": self.baseline_top1_flip_rate,
            "modules": [m.to_dict() for m in self.modules],
            "layer_summary": self.layer_summary,
            "proj_type_summary": self.proj_type_summary,
            "rank_correlations": self.rank_correlations,
        }


def _parse_layer_and_proj(module_name: str) -> tuple[int | None, str]:
    parts = module_name.split(".")
    layer_idx: int | None = None
    for part in parts:
        if part.isdigit():
            layer_idx = int(part)
            break
    proj_type = parts[-1] if parts else module_name
    return layer_idx, proj_type


def _spearman_rank_corr(xs: list[float], ys: list[float]) -> float:
    """Compute Spearman rank correlation without requiring scipy."""
    n = len(xs)
    if n < 2:
        return 0.0

    def _ranks(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda p: p[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den_x = sum((a - mx) ** 2 for a in rx) ** 0.5
    den_y = sum((b - my) ** 2 for b in ry) ** 0.5
    if den_x < 1e-12 or den_y < 1e-12:
        return 0.0
    return float(num / (den_x * den_y))


@torch.no_grad()
def _collect_reference_targets(
    mpm: MixedPrecisionModel,
    batches: list[dict[str, torch.Tensor] | torch.Tensor],
    max_gpu_cache_bytes: int = 160 * 1024 * 1024,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run reference model once and cache `(eval_mask, ref_log_probs_flat, ref_top1_flat)`."""
    mpm.set_all_mode("ref")
    cached: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    used_gpu_bytes = 0
    for batch in batches:
        logits = forward_model(mpm.model, batch)
        bsz, seq_len = logits.shape[0], logits.shape[1]
        mask = _select_eval_positions(batch, seq_len, bsz, logits.device)
        flat_logits = logits.reshape(-1, logits.shape[-1])[mask.reshape(-1)].float()
        log_p = F.log_softmax(flat_logits, dim=-1)
        top1 = flat_logits.argmax(dim=-1)
        need_bytes = int(log_p.numel() * log_p.element_size())
        if logits.device.type == "cuda" and (used_gpu_bytes + need_bytes) <= max_gpu_cache_bytes:
            used_gpu_bytes += need_bytes
            cached.append((mask, log_p, top1))
        else:
            cached.append((mask.cpu(), log_p.cpu(), top1.cpu()))
    return cached


@torch.no_grad()
def _eval_against_cached_ref(
    mpm: MixedPrecisionModel,
    batches: list[dict[str, torch.Tensor] | torch.Tensor],
    ref_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[float, float]:
    """Evaluate mean KL divergence and top-1 flip rate against cached reference targets."""
    kl_sum = 0.0
    flip_sum = 0.0
    tok_count = 0

    for batch, (mask_cached, ref_log_p_cached, ref_top1_cached) in zip(
        batches, ref_cache, strict=True
    ):
        logits = forward_model(mpm.model, batch)
        dev = logits.device
        mask_dev = mask_cached if mask_cached.device == dev else mask_cached.to(dev)
        flat_q = logits.reshape(-1, logits.shape[-1])[mask_dev.reshape(-1)].float()
        log_q = F.log_softmax(flat_q, dim=-1)
        ref_lp = (
            ref_log_p_cached if ref_log_p_cached.device == dev else ref_log_p_cached.to(dev)
        ).float()
        p_ref = ref_lp.exp()
        kl = (p_ref * (ref_lp - log_q)).sum(dim=-1).clamp(min=0.0)
        ref_t1 = ref_top1_cached if ref_top1_cached.device == dev else ref_top1_cached.to(dev)
        q_top1 = flat_q.argmax(dim=-1)
        flips = (q_top1 != ref_t1).float()

        kl_sum += float(kl.sum().item())
        flip_sum += float(flips.sum().item())
        tok_count += int(kl.numel())

    denom = max(1, tok_count)
    return kl_sum / denom, flip_sum / denom


@torch.enable_grad()
def _taylor_kl_attribution(
    mpm: MixedPrecisionModel,
    batches: list[dict[str, torch.Tensor] | torch.Tensor],
    ref_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> dict[str, float]:
    """Compute 1-pass first-order KL sensitivity `|-<dKL/dy_m, x_q @ (W_ref - W_q).T>|` per module."""
    model = mpm.model
    was_training = model.training
    model.eval()

    # Ensure parameters do not allocate parameter gradients
    prev_req_grad = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    scores: dict[str, float] = {name: 0.0 for name in mpm.modules}
    total_tokens = 0

    try:
        mpm.set_all_mode("quant")
        for batch, (mask_cpu, ref_log_p_cpu, _ref_top1_cpu) in zip(batches, ref_cache, strict=True):
            captured_inputs: dict[str, torch.Tensor] = {}
            grad_dots: dict[str, float] = {name: 0.0 for name in mpm.modules}
            hooks = []

            # Activate autograd on the first block or embedding output so grads flow back without param grads
            struct = inspect_model_structure(model)
            anchor_hooks = []

            def _enable_grad_pre(_m: nn.Module, inp: tuple[Any, ...]) -> Any:
                if inp and isinstance(inp[0], torch.Tensor) and not inp[0].requires_grad:
                    return (inp[0].detach().requires_grad_(True), *inp[1:])
                return None

            def _enable_grad_post(_m: nn.Module, _inp: Any, out: Any) -> Any:
                if isinstance(out, torch.Tensor) and not out.requires_grad:
                    return out.detach().requires_grad_(True)
                return None

            if struct.blocks:
                anchor_hooks.append(struct.blocks[0][1].register_forward_pre_hook(_enable_grad_pre))
            else:
                first_mod = next(iter(mpm.modules.values()))
                anchor_hooks.append(first_mod.register_forward_pre_hook(_enable_grad_pre))

            # Also attach to embedding if present
            for mod in model.modules():
                if isinstance(mod, nn.Embedding):
                    anchor_hooks.append(mod.register_forward_hook(_enable_grad_post))

            for name, mod in mpm.modules.items():

                def _make_mod_hooks(
                    m_name: str,
                    m_ref: SwitchableQuantLinear,
                    inp_store: dict[str, torch.Tensor],
                    grad_store: dict[str, float],
                ):
                    def _fwd_hook(_m: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
                        if not inp or not isinstance(inp[0], torch.Tensor):
                            return out
                        x_in = inp[0]
                        if not isinstance(out, torch.Tensor):
                            return out
                        if not out.requires_grad:
                            out = out.detach().requires_grad_(True)
                        inp_store[m_name] = x_in.detach()

                        def _tensor_bwd_hook(grad_y: torch.Tensor) -> None:
                            x_q = inp_store.get(m_name)
                            if x_q is None:
                                return
                            w_ref = m_ref.ref_weight.to(device=grad_y.device, dtype=torch.float32)
                            w_q = m_ref.quant_state.dequantize_effective(
                                dtype=torch.float32, device=grad_y.device
                            )
                            dw = w_ref - w_q
                            dy = F.linear(x_q.float(), dw)
                            directional = float((-(grad_y.float() * dy)).sum().item())
                            abs_bound = float((grad_y.float() * dy).abs().sum().item())
                            grad_store[m_name] += max(directional, 0.0) + 0.25 * abs_bound

                        out.register_hook(_tensor_bwd_hook)
                        return out

                    return _fwd_hook

                hooks.append(
                    mod.register_forward_hook(
                        _make_mod_hooks(name, mod, captured_inputs, grad_dots)
                    )
                )

            try:
                logits = forward_model(model, batch)
                mask_dev = mask_cpu.to(logits.device)
                flat_q = logits.reshape(-1, logits.shape[-1])[mask_dev.reshape(-1)].float()
                n_tok = int(flat_q.shape[0])
                total_tokens += n_tok
                if n_tok > 0 and flat_q.requires_grad:
                    log_q = F.log_softmax(flat_q, dim=-1)
                    log_p_ref = ref_log_p_cpu.to(logits.device)
                    p_ref = log_p_ref.exp()
                    kl_sum = (p_ref * (log_p_ref - log_q)).sum()
                    kl_sum.backward()
            finally:
                for h in hooks:
                    h.remove()
                for h in anchor_hooks:
                    h.remove()
                captured_inputs.clear()

            for name, val in grad_dots.items():
                scores[name] += val

    finally:
        for p, orig in prev_req_grad.items():
            p.requires_grad_(orig)
        if was_training:
            model.train()

    denom = max(1, total_tokens)
    return {name: val / denom for name, val in scores.items()}


@torch.no_grad()
def localize_faults(
    mpm: MixedPrecisionModel,
    batches: list[dict[str, torch.Tensor] | torch.Tensor],
    method: LocalizationMethod = "causal_rescue",
    also_compute_taylor: bool = True,
) -> LocalizationReport:
    """Rank every quantizable linear module by its impact on output KL divergence.

    Supported methods:
    - `causal_rescue`: Quantize all modules except `m`; measures `KL(all_quant) - KL(rescue m)`.
    - `causal_fault`: Quantize only module `m` while all others are ref; measures `KL(only m quant)`.
    - `layer_rescue`: Quantize all except block `l` (fast O(L) proxy distributing block rescue).
    - `taylor`: Single-pass O(1) first-order gradient attribution `|<dKL/dy_m, delta_y_m>|`.
    """
    was_training = mpm.model.training
    mpm.model.eval()
    try:
        ref_cache = _collect_reference_targets(mpm, batches)
        with mpm.cached_eval():
            mpm.set_all_mode("quant")
            base_kl, base_flip = _eval_against_cached_ref(mpm, batches, ref_cache)

            raw_scores: dict[str, float] = {name: 0.0 for name in mpm.modules}
            flip_impacts: dict[str, float] = {name: 0.0 for name in mpm.modules}

            if method == "taylor":
                raw_scores = _taylor_kl_attribution(mpm, batches, ref_cache)
            elif method == "causal_fault":
                for name in mpm.modules:
                    mpm.set_only_quantized({name})
                    kl, flip = _eval_against_cached_ref(mpm, batches, ref_cache)
                    raw_scores[name] = max(0.0, kl)
                    flip_impacts[name] = max(0.0, flip)
            elif method == "causal_rescue":
                for name in mpm.modules:
                    mpm.set_ref_modules({name})
                    kl, flip = _eval_against_cached_ref(mpm, batches, ref_cache)
                    raw_scores[name] = max(0.0, base_kl - kl)
                    flip_impacts[name] = max(0.0, base_flip - flip)
            elif method == "layer_rescue":
                struct = inspect_model_structure(mpm.model)
                by_layer: dict[int, list[str]] = {}
                unassigned: list[str] = []
                for name in mpm.modules:
                    l_idx, _ = _parse_layer_and_proj(name)
                    if l_idx is not None:
                        by_layer.setdefault(l_idx, []).append(name)
                    else:
                        unassigned.append(name)

                for _l_idx, mod_names in by_layer.items():
                    mpm.set_ref_modules(set(mod_names))
                    kl, flip = _eval_against_cached_ref(mpm, batches, ref_cache)
                    gain = max(0.0, base_kl - kl)
                    flip_gain = max(0.0, base_flip - flip)
                    total_err = sum(mpm.modules[n].quant_state.weight_mse for n in mod_names)
                    for n in mod_names:
                        share = (
                            mpm.modules[n].quant_state.weight_mse / total_err
                            if total_err > 1e-12
                            else 1.0 / len(mod_names)
                        )
                        raw_scores[n] = gain * share
                        flip_impacts[n] = flip_gain * share

                for n in unassigned:
                    mpm.set_ref_modules({n})
                    kl, flip = _eval_against_cached_ref(mpm, batches, ref_cache)
                    raw_scores[n] = max(0.0, base_kl - kl)
                    flip_impacts[n] = max(0.0, base_flip - flip)
                _ = struct
            else:
                raise ValueError(f"Unknown localization method: {method}")

            taylor_scores: dict[str, float] | None = None
            if also_compute_taylor and method != "taylor":
                taylor_scores = _taylor_kl_attribution(mpm, batches, ref_cache)

            mpm.set_all_mode("quant")
    finally:
        if was_training:
            mpm.model.train()

    rows: list[ModuleSensitivity] = []
    for name, mod in mpm.modules.items():
        l_idx, proj = _parse_layer_and_proj(name)
        extra_bytes = mod.extra_fp16_bytes()
        extra_mb = max(extra_bytes / (1024.0 * 1024.0), 1e-6)
        score = float(raw_scores[name])
        rows.append(
            ModuleSensitivity(
                name=name,
                layer_idx=l_idx,
                proj_type=proj,
                num_weights=mod.num_weights(),
                extra_fp16_bytes=extra_bytes,
                weight_mse=mod.quant_state.weight_mse,
                weight_rel_l2=mod.quant_state.weight_rel_l2,
                weight_sqnr_db=mod.quant_state.weight_sqnr_db,
                kl_sensitivity=score,
                top1_flip_impact=float(flip_impacts[name]),
                sensitivity_per_mb=score / extra_mb,
                method=method,
            )
        )

    rows.sort(key=lambda r: (r.kl_sensitivity, r.weight_mse), reverse=True)

    # Layer aggregation
    layer_agg: dict[int, dict[str, Any]] = {}
    proj_agg: dict[str, dict[str, float]] = {}
    for r in rows:
        if r.layer_idx is not None:
            entry = layer_agg.setdefault(
                r.layer_idx,
                {
                    "layer_idx": r.layer_idx,
                    "total_kl_sensitivity": 0.0,
                    "max_kl_sensitivity": 0.0,
                    "mean_weight_sqnr_db": 0.0,
                    "count": 0,
                },
            )
            entry["total_kl_sensitivity"] += r.kl_sensitivity
            entry["max_kl_sensitivity"] = max(entry["max_kl_sensitivity"], r.kl_sensitivity)
            entry["mean_weight_sqnr_db"] += r.weight_sqnr_db
            entry["count"] += 1

        p_entry = proj_agg.setdefault(
            r.proj_type,
            {
                "count": 0.0,
                "total_kl_sensitivity": 0.0,
                "mean_kl_sensitivity": 0.0,
                "mean_weight_sqnr_db": 0.0,
            },
        )
        p_entry["count"] += 1.0
        p_entry["total_kl_sensitivity"] += r.kl_sensitivity
        p_entry["mean_weight_sqnr_db"] += r.weight_sqnr_db

    layer_summary = []
    for l_idx in sorted(layer_agg):
        e = layer_agg[l_idx]
        e["mean_weight_sqnr_db"] /= max(1, e["count"])
        layer_summary.append(e)

    for _proj, pe in proj_agg.items():
        c = max(1.0, pe["count"])
        pe["mean_kl_sensitivity"] = pe["total_kl_sensitivity"] / c
        pe["mean_weight_sqnr_db"] /= c

    # Rank correlations against causal/primary scores
    ordered_names = list(mpm.modules.keys())
    primary_vec = [raw_scores[n] for n in ordered_names]
    mse_vec = [mpm.modules[n].quant_state.weight_mse for n in ordered_names]
    rel_l2_vec = [mpm.modules[n].quant_state.weight_rel_l2 for n in ordered_names]
    rank_corrs = {
        "spearman_vs_weight_mse": _spearman_rank_corr(primary_vec, mse_vec),
        "spearman_vs_weight_rel_l2": _spearman_rank_corr(primary_vec, rel_l2_vec),
    }
    if taylor_scores is not None:
        taylor_vec = [taylor_scores[n] for n in ordered_names]
        rank_corrs["spearman_vs_taylor"] = _spearman_rank_corr(primary_vec, taylor_vec)

    return LocalizationReport(
        method=method,
        baseline_kl=base_kl,
        baseline_top1_flip_rate=base_flip,
        modules=rows,
        layer_summary=layer_summary,
        proj_type_summary=proj_agg,
        rank_correlations=rank_corrs,
    )
