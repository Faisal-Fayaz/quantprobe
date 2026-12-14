"""Paired forward-pass divergence tracing, residual drift, and logit-lens profiling."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters import (
    extract_tensor_from_hook_output,
    forward_model,
    inspect_model_structure,
)
from .quantizers import MixedPrecisionModel


@dataclass
class LayerDivergence:
    """Divergence statistics at a single transformer block output."""

    layer_idx: int
    layer_name: str
    cosine_dist: float
    rel_l2: float
    sqnr_db: float
    error_amplification: float
    logit_lens_kl: float | None
    logit_lens_top1_agree: float | None


@dataclass
class ModuleDivergence:
    """Local input/output error statistics for a quantized linear projection."""

    name: str
    output_rel_l2: float
    output_sqnr_db: float
    weight_sqnr_db: float
    input_kurtosis: float
    input_outlier_ratio: float


@dataclass
class TokenDivergence:
    """Details for a single worst-diverging token prediction."""

    batch_idx: int
    seq_pos: int
    ref_top1_id: int
    quant_top1_id: int
    ref_top1_prob: float
    quant_top1_prob: float
    kl_div: float
    margin_ref: float
    margin_quant: float
    ref_top1_text: str | None = None
    quant_top1_text: str | None = None
    layer_logit_lens_kl: list[float] | None = None


@dataclass
class DivergenceTrace:
    """Complete summary of a paired reference vs. quantized divergence run."""

    arch_name: str
    quant_label: str
    summary: dict[str, float]
    layer_profile: list[LayerDivergence]
    module_profile: list[ModuleDivergence]
    worst_tokens: list[TokenDivergence]

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_name": self.arch_name,
            "quant_label": self.quant_label,
            "summary": self.summary,
            "layer_profile": [asdict(x) for x in self.layer_profile],
            "module_profile": [asdict(x) for x in self.module_profile],
            "worst_tokens": [asdict(x) for x in self.worst_tokens],
        }


def _select_eval_positions(
    batch: dict[str, torch.Tensor] | torch.Tensor,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Return boolean mask `(batch_size, seq_len)` of positions to evaluate."""
    if isinstance(batch, dict):
        if "target_mask" in batch:
            return batch["target_mask"].to(device=device, dtype=torch.bool)
        if "attention_mask" in batch:
            return batch["attention_mask"].to(device=device, dtype=torch.bool)
    return torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)


def _compute_logit_metrics(
    logits_ref: torch.Tensor,
    logits_q: torch.Tensor,
    chunk_size: int = 32,
) -> dict[str, torch.Tensor]:
    """Compute per-token KL, JS, agreement, and logit margins without materializing huge vocab intermediates."""
    n = logits_ref.shape[0]
    kls = []
    jss = []
    top1_match = []
    top5_hit = []
    margin_ref_list = []
    margin_q_list = []
    ref_top1_ids = []
    q_top1_ids = []
    ref_top1_probs = []
    q_top1_probs = []

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        lr = logits_ref[start:end].float()
        lq = logits_q[start:end].float()

        log_pr = F.log_softmax(lr, dim=-1)
        log_pq = F.log_softmax(lq, dim=-1)
        pr = log_pr.exp()
        pq = log_pq.exp()

        kl = (pr * (log_pr - log_pq)).sum(dim=-1).clamp(min=0.0)
        m = (0.5 * (pr + pq)).clamp(min=1e-12)
        log_m = m.log()
        js = 0.5 * (
            (pr * (log_pr - log_m)).sum(dim=-1) + (pq * (log_pq - log_m)).sum(dim=-1)
        ).clamp(min=0.0)

        top_k = min(5, lr.shape[-1])
        top_r_vals, top_r_idx = torch.topk(lr, k=top_k, dim=-1)
        top_q_vals, top_q_idx = torch.topk(lq, k=top_k, dim=-1)

        r1 = top_r_idx[:, 0]
        q1 = top_q_idx[:, 0]
        match1 = (r1 == q1).float()
        hit5 = (top_q_idx == r1.unsqueeze(-1)).any(dim=-1).float()

        mr = top_r_vals[:, 0] - (top_r_vals[:, 1] if top_k >= 2 else 0.0)
        mq = top_q_vals[:, 0] - (top_q_vals[:, 1] if top_k >= 2 else 0.0)

        r_prob1 = pr.gather(dim=-1, index=r1.unsqueeze(-1)).squeeze(-1)
        q_prob1 = pq.gather(dim=-1, index=q1.unsqueeze(-1)).squeeze(-1)

        kls.append(kl.cpu())
        jss.append(js.cpu())
        top1_match.append(match1.cpu())
        top5_hit.append(hit5.cpu())
        margin_ref_list.append(mr.cpu())
        margin_q_list.append(mq.cpu())
        ref_top1_ids.append(r1.cpu())
        q_top1_ids.append(q1.cpu())
        ref_top1_probs.append(r_prob1.cpu())
        q_top1_probs.append(q_prob1.cpu())

    return {
        "kl": torch.cat(kls),
        "js": torch.cat(jss),
        "top1_match": torch.cat(top1_match),
        "top5_hit": torch.cat(top5_hit),
        "margin_ref": torch.cat(margin_ref_list),
        "margin_q": torch.cat(margin_q_list),
        "ref_top1_id": torch.cat(ref_top1_ids),
        "quant_top1_id": torch.cat(q_top1_ids),
        "ref_top1_prob": torch.cat(ref_top1_probs),
        "quant_top1_prob": torch.cat(q_top1_probs),
    }


def _apply_logit_lens(
    hidden: torch.Tensor,
    final_norm: nn.Module | None,
    lm_head: nn.Module,
) -> torch.Tensor:
    h = final_norm(hidden) if final_norm is not None else hidden
    # Align dtype with lm_head if needed
    target_dtype = None
    if hasattr(lm_head, "ref_dtype"):
        target_dtype = lm_head.ref_dtype
    elif hasattr(lm_head, "weight"):
        target_dtype = lm_head.weight.dtype
    if target_dtype is not None and h.dtype != target_dtype:
        h = h.to(target_dtype)
    return lm_head(h)


@torch.no_grad()
def trace_divergence(
    mpm: MixedPrecisionModel,
    batches: list[dict[str, torch.Tensor] | torch.Tensor],
    tokenizer: Any | None = None,
    max_worst_tokens: int = 12,
    compute_logit_lens: bool = True,
    collect_module_errors: bool = True,
    ref_override_names: set[str] | None = None,
    precision_map: dict[str, str] | None = None,
) -> DivergenceTrace:
    """Trace token, layer, logit-lens, and module divergence between ref and quantized passes."""
    model = mpm.model
    was_training = model.training
    orig_tier_map = mpm.active_tier_map()
    model.eval()
    struct = inspect_model_structure(model)

    def _apply_candidate_precision() -> None:
        if precision_map is not None:
            mpm.set_precision_map(precision_map)
        elif ref_override_names is not None:
            mpm.set_ref_modules(ref_override_names)
        else:
            mpm.set_all_mode("quant")

    # Accumulators across all batches
    all_kl: list[torch.Tensor] = []
    all_js: list[torch.Tensor] = []
    all_top1: list[torch.Tensor] = []
    all_top5: list[torch.Tensor] = []
    all_mref: list[torch.Tensor] = []
    all_mq: list[torch.Tensor] = []
    token_records: list[TokenDivergence] = []

    n_blocks = len(struct.blocks)
    layer_cos_sum = [0.0] * n_blocks
    layer_l2_err_sq = [0.0] * n_blocks
    layer_l2_ref_sq = [0.0] * n_blocks
    layer_ll_kl_sum = [0.0] * n_blocks
    layer_ll_top1_sum = [0.0] * n_blocks
    layer_ll_count = [0] * n_blocks
    layer_tok_count = [0] * n_blocks

    mod_err_sq: dict[str, float] = {name: 0.0 for name in mpm.modules}
    mod_ref_sq: dict[str, float] = {name: 0.0 for name in mpm.modules}
    mod_kurt_sum: dict[str, float] = {name: 0.0 for name in mpm.modules}
    mod_out_ratio_sum: dict[str, float] = {name: 0.0 for name in mpm.modules}
    mod_batch_count: dict[str, int] = {name: 0 for name in mpm.modules}

    can_logit_lens = compute_logit_lens and n_blocks > 0 and struct.lm_head is not None

    try:
        for b_idx, batch in enumerate(batches):
            # Capture reference states on CPU (float32 for hidden summaries, float16 for compact eval vectors)
            ref_block_h: list[torch.Tensor] = [torch.empty(0)] * n_blocks
            ref_mod_out: dict[str, torch.Tensor] = {}
            hooks = []

            for l_idx, (_lname, blk) in enumerate(struct.blocks):

                def _make_blk_hook(idx: int, store: list[torch.Tensor]):
                    def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                        t = extract_tensor_from_hook_output(out)
                        if t is not None:
                            store[idx] = t.detach().cpu()

                    return _hook

                hooks.append(blk.register_forward_hook(_make_blk_hook(l_idx, ref_block_h)))

            if collect_module_errors:
                for m_name, mod in mpm.modules.items():

                    def _make_mod_hook(name: str, store: dict[str, torch.Tensor]):
                        def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                            if isinstance(out, torch.Tensor):
                                store[name] = out.detach().cpu()

                        return _hook

                    hooks.append(mod.register_forward_hook(_make_mod_hook(m_name, ref_mod_out)))

            mpm.set_all_mode("ref")
            try:
                ref_logits = forward_model(model, batch)
            finally:
                for h in hooks:
                    h.remove()

            bsz, seq_len = ref_logits.shape[0], ref_logits.shape[1]
            eval_mask = _select_eval_positions(batch, seq_len, bsz, ref_logits.device)
            flat_mask_cpu = eval_mask.reshape(-1).cpu()
            flat_ref_logits = ref_logits.reshape(-1, ref_logits.shape[-1])[
                eval_mask.reshape(-1)
            ].cpu()

            # Capture quantized / candidate mixed-precision pass
            q_block_h: list[torch.Tensor] = [torch.empty(0)] * n_blocks
            q_mod_out: dict[str, torch.Tensor] = {}
            q_mod_in_kurt: dict[str, tuple[float, float]] = {}
            hooks = []

            for l_idx, (_lname, blk) in enumerate(struct.blocks):

                def _make_blk_hook_q(idx: int, store: list[torch.Tensor]):
                    def _hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                        t = extract_tensor_from_hook_output(out)
                        if t is not None:
                            store[idx] = t.detach().cpu()

                    return _hook

                hooks.append(blk.register_forward_hook(_make_blk_hook_q(l_idx, q_block_h)))

            if collect_module_errors:
                for m_name, mod in mpm.modules.items():

                    def _make_mod_hook_q(
                        name: str,
                        out_store: dict[str, torch.Tensor],
                        kurt_store: dict[str, tuple[float, float]],
                    ):
                        def _hook(_m: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                            if isinstance(out, torch.Tensor):
                                out_store[name] = out.detach().cpu()
                            if inp and isinstance(inp[0], torch.Tensor):
                                x = inp[0].detach().float()
                                mu = x.mean()
                                std = x.std(unbiased=False).clamp(min=1e-6)
                                z = (x - mu) / std
                                kurt = float((z.pow(4).mean()).item())
                                outlier = float((z.abs() > 6.0).float().mean().item())
                                kurt_store[name] = (kurt, outlier)

                        return _hook

                    hooks.append(
                        mod.register_forward_hook(
                            _make_mod_hook_q(m_name, q_mod_out, q_mod_in_kurt)
                        )
                    )

            _apply_candidate_precision()

            try:
                q_logits = forward_model(model, batch)
            finally:
                for h in hooks:
                    h.remove()

            flat_q_logits = q_logits.reshape(-1, q_logits.shape[-1])[eval_mask.reshape(-1)].cpu()
            tok_metrics = _compute_logit_metrics(flat_ref_logits, flat_q_logits)

            all_kl.append(tok_metrics["kl"])
            all_js.append(tok_metrics["js"])
            all_top1.append(tok_metrics["top1_match"])
            all_top5.append(tok_metrics["top5_hit"])
            all_mref.append(tok_metrics["margin_ref"])
            all_mq.append(tok_metrics["margin_q"])

            # Map flat mask positions back to (batch_row, seq_pos)
            eval_coords = torch.nonzero(eval_mask.cpu(), as_tuple=False)
            per_tok_layer_ll: list[list[float]] | None = None

            # Layer metrics + streaming logit-lens
            if n_blocks > 0:
                device = ref_logits.device
                if can_logit_lens:
                    per_tok_layer_ll = [[] for _ in range(eval_coords.shape[0])]

                for l_idx in range(n_blocks):
                    hr = ref_block_h[l_idx]
                    hq = q_block_h[l_idx]
                    if hr.numel() == 0 or hq.numel() == 0:
                        continue
                    hr_eval = hr.reshape(-1, hr.shape[-1])[flat_mask_cpu].float()
                    hq_eval = hq.reshape(-1, hq.shape[-1])[flat_mask_cpu].float()
                    if hr_eval.numel() == 0:
                        continue

                    cos = F.cosine_similarity(hr_eval, hq_eval, dim=-1)
                    layer_cos_sum[l_idx] += float((1.0 - cos).sum().item())
                    diff = hr_eval - hq_eval
                    layer_l2_err_sq[l_idx] += float(diff.pow(2).sum().item())
                    layer_l2_ref_sq[l_idx] += float(hr_eval.pow(2).sum().item())
                    layer_tok_count[l_idx] += hr_eval.shape[0]

                    if can_logit_lens and struct.lm_head is not None:
                        # Project in chunks of 32 tokens to preserve VRAM
                        chunk_sz = 32
                        for s_i in range(0, hr_eval.shape[0], chunk_sz):
                            e_i = min(s_i + chunk_sz, hr_eval.shape[0])
                            mpm.set_all_mode("ref")
                            ll_ref = _apply_logit_lens(
                                hr_eval[s_i:e_i].to(device), struct.final_norm, struct.lm_head
                            )
                            _apply_candidate_precision()
                            ll_q = _apply_logit_lens(
                                hq_eval[s_i:e_i].to(device), struct.final_norm, struct.lm_head
                            )
                            ll_metrics = _compute_logit_metrics(ll_ref, ll_q, chunk_size=chunk_sz)
                            layer_ll_kl_sum[l_idx] += float(ll_metrics["kl"].sum().item())
                            layer_ll_top1_sum[l_idx] += float(ll_metrics["top1_match"].sum().item())
                            layer_ll_count[l_idx] += e_i - s_i
                            if per_tok_layer_ll is not None:
                                kl_vals = ll_metrics["kl"].tolist()
                                for offset, v in enumerate(kl_vals):
                                    per_tok_layer_ll[s_i + offset].append(float(v))

            # Module local error accumulation
            if collect_module_errors:
                for m_name in mpm.modules:
                    if m_name not in ref_mod_out or m_name not in q_mod_out:
                        continue
                    mr = ref_mod_out[m_name].float()
                    mq = q_mod_out[m_name].float()
                    mod_err_sq[m_name] += float((mr - mq).pow(2).sum().item())
                    mod_ref_sq[m_name] += float(mr.pow(2).sum().item())
                    if m_name in q_mod_in_kurt:
                        k_val, o_val = q_mod_in_kurt[m_name]
                        mod_kurt_sum[m_name] += k_val
                        mod_out_ratio_sum[m_name] += o_val
                        mod_batch_count[m_name] += 1

            # Record worst tokens from this batch
            kls_np = tok_metrics["kl"].tolist()
            for t_i, kl_val in enumerate(kls_np):
                r_id = int(tok_metrics["ref_top1_id"][t_i].item())
                q_id = int(tok_metrics["quant_top1_id"][t_i].item())
                r_txt = tokenizer.decode([r_id]) if tokenizer is not None else None
                q_txt = tokenizer.decode([q_id]) if tokenizer is not None else None
                coord = eval_coords[t_i]
                token_records.append(
                    TokenDivergence(
                        batch_idx=b_idx,
                        seq_pos=int(coord[1].item()),
                        ref_top1_id=r_id,
                        quant_top1_id=q_id,
                        ref_top1_prob=float(tok_metrics["ref_top1_prob"][t_i].item()),
                        quant_top1_prob=float(tok_metrics["quant_top1_prob"][t_i].item()),
                        kl_div=float(kl_val),
                        margin_ref=float(tok_metrics["margin_ref"][t_i].item()),
                        margin_quant=float(tok_metrics["margin_q"][t_i].item()),
                        ref_top1_text=r_txt,
                        quant_top1_text=q_txt,
                        layer_logit_lens_kl=(
                            per_tok_layer_ll[t_i] if per_tok_layer_ll is not None else None
                        ),
                    )
                )

    finally:
        mpm.set_precision_map(orig_tier_map)
        if was_training:
            model.train()

    kl_cat = torch.cat(all_kl) if all_kl else torch.zeros(1)
    js_cat = torch.cat(all_js) if all_js else torch.zeros(1)
    top1_cat = torch.cat(all_top1) if all_top1 else torch.ones(1)
    top5_cat = torch.cat(all_top5) if all_top5 else torch.ones(1)
    mref_cat = torch.cat(all_mref) if all_mref else torch.zeros(1)
    mq_cat = torch.cat(all_mq) if all_mq else torch.zeros(1)

    margin_collapse = ((mref_cat > 0.5) & (mq_cat < 0.25 * mref_cat)).float().mean()

    summary = {
        "num_tokens_evaluated": float(kl_cat.numel()),
        "mean_kl": float(kl_cat.mean().item()),
        "p95_kl": float(torch.quantile(kl_cat, 0.95).item()),
        "max_kl": float(kl_cat.max().item()),
        "mean_js": float(js_cat.mean().item()),
        "top1_agreement": float(top1_cat.mean().item()),
        "top1_flip_rate": float(1.0 - top1_cat.mean().item()),
        "top5_recall": float(top5_cat.mean().item()),
        "mean_margin_ref": float(mref_cat.mean().item()),
        "mean_margin_quant": float(mq_cat.mean().item()),
        "margin_collapse_rate": float(margin_collapse.item()),
    }

    layer_profile: list[LayerDivergence] = []
    prev_rel = None
    for l_idx, (lname, _blk) in enumerate(struct.blocks):
        cnt = max(1, layer_tok_count[l_idx])
        cos_d = layer_cos_sum[l_idx] / cnt
        err_sq = layer_l2_err_sq[l_idx]
        ref_sq = max(layer_l2_ref_sq[l_idx], 1e-12)
        rel_l2 = math.sqrt(err_sq / ref_sq)
        sqnr = 10.0 * math.log10(ref_sq / max(err_sq, 1e-12))
        amp = (rel_l2 / max(prev_rel, 1e-8)) if prev_rel is not None else 1.0
        prev_rel = rel_l2

        ll_cnt = layer_ll_count[l_idx]
        ll_kl = (layer_ll_kl_sum[l_idx] / ll_cnt) if ll_cnt > 0 else None
        ll_t1 = (layer_ll_top1_sum[l_idx] / ll_cnt) if ll_cnt > 0 else None
        layer_profile.append(
            LayerDivergence(
                layer_idx=l_idx,
                layer_name=lname,
                cosine_dist=cos_d,
                rel_l2=rel_l2,
                sqnr_db=sqnr,
                error_amplification=amp,
                logit_lens_kl=ll_kl,
                logit_lens_top1_agree=ll_t1,
            )
        )

    module_profile: list[ModuleDivergence] = []
    for name, mod in mpm.modules.items():
        ref_s = max(mod_ref_sq[name], 1e-12)
        err_s = mod_err_sq[name]
        rel = math.sqrt(err_s / ref_s)
        sqnr = 10.0 * math.log10(ref_s / max(err_s, 1e-12))
        bc = max(1, mod_batch_count[name])
        cand_sqnr = mod.quant_state.weight_sqnr_db
        if precision_map and name in precision_map:
            t_name = precision_map[name]
            if t_name in mod.tier_states:
                cand_sqnr = mod.tier_states[t_name].weight_sqnr_db
        module_profile.append(
            ModuleDivergence(
                name=name,
                output_rel_l2=rel,
                output_sqnr_db=sqnr,
                weight_sqnr_db=cand_sqnr,
                input_kurtosis=mod_kurt_sum[name] / bc,
                input_outlier_ratio=mod_out_ratio_sum[name] / bc,
            )
        )

    token_records.sort(key=lambda r: (r.kl_div, r.ref_top1_id != r.quant_top1_id), reverse=True)
    worst = token_records[:max_worst_tokens]

    return DivergenceTrace(
        arch_name=struct.arch_name,
        quant_label=mpm.cfg.label(),
        summary=summary,
        layer_profile=layer_profile,
        module_profile=module_profile,
        worst_tokens=worst,
    )
