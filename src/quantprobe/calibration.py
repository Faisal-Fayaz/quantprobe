"""Calibration distribution shift, activation outlier, and scale-mismatch auditor."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from .adapters import forward_model
from .quantizers import MixedPrecisionModel, QuantConfig, quantize_weight_matrix, search_awq_scale


@dataclass
class ModuleCalibrationShift:
    """Activation distribution and AWQ-scale drift for one linear module."""

    name: str
    calib_kurtosis: float
    target_kurtosis: float
    calib_outlier_6sigma_rate: float
    target_outlier_6sigma_rate: float
    channel_peak_overflow_rate: float
    max_channel_amplification: float
    salience_cosine_sim: float
    top_outlier_channel_overlap: float
    sqnr_calib_awq_db: float
    sqnr_target_awq_db: float
    sqnr_gap_db: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationAuditReport:
    """Summary of calibration vs. target-domain activation shift across the model."""

    summary: dict[str, float]
    modules: list[ModuleCalibrationShift]

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "modules": [m.to_dict() for m in self.modules],
        }


@torch.no_grad()
def _collect_domain_stats(
    model: nn.Module,
    batches: list[dict[str, torch.Tensor] | torch.Tensor],
    target_names: set[str],
    max_samples_per_module: int = 256,
    overflow_caps: dict[str, torch.Tensor] | None = None,
) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    hooks = []

    def make_hook(name: str):
        def _hook(_mod: nn.Module, inputs: tuple[Any, ...], _out: Any) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            if x.numel() == 0:
                return
            abs_x = x.abs()
            entry = stats.get(name)
            if entry is None:
                d = x.shape[-1]
                entry = {
                    "count": 0,
                    "sum": torch.zeros(d, dtype=torch.float64),
                    "sum_abs": torch.zeros(d, dtype=torch.float64),
                    "sum_sq": torch.zeros(d, dtype=torch.float64),
                    "max_abs": torch.zeros(d, dtype=torch.float32),
                    "kurt_sum": 0.0,
                    "outlier_sum": 0.0,
                    "batch_cnt": 0,
                    "overflow_hits": 0,
                    "overflow_total": 0,
                    "samples": [],
                }
                stats[name] = entry

            x_cpu = x.cpu()
            abs_cpu = abs_x.cpu()
            entry["count"] += int(x_cpu.shape[0])
            entry["sum"] += x_cpu.sum(dim=0, dtype=torch.float64)
            entry["sum_abs"] += abs_cpu.sum(dim=0, dtype=torch.float64)
            entry["sum_sq"] += x_cpu.pow(2).sum(dim=0, dtype=torch.float64)
            entry["max_abs"] = torch.maximum(entry["max_abs"], abs_cpu.amax(dim=0))

            mu = x_cpu.mean()
            std = x_cpu.std(unbiased=False).clamp(min=1e-6)
            z = (x_cpu - mu) / std
            entry["kurt_sum"] += float(z.pow(4).mean().item())
            entry["outlier_sum"] += float((z.abs() > 6.0).float().mean().item())
            entry["batch_cnt"] += 1

            if overflow_caps is not None and name in overflow_caps:
                cap = overflow_caps[name]
                hits = int((abs_cpu > cap.unsqueeze(0)).sum().item())
                entry["overflow_hits"] += hits
                entry["overflow_total"] += int(abs_cpu.numel())

            cur_s = sum(s.shape[0] for s in entry["samples"])
            if cur_s < max_samples_per_module:
                entry["samples"].append(x_cpu[: max_samples_per_module - cur_s])

        return _hook

    for name, mod in model.named_modules():
        if name in target_names:
            hooks.append(mod.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        for batch in batches:
            forward_model(model, batch)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    for _name, entry in stats.items():
        cnt = max(1, entry["count"])
        entry["mean_abs"] = (entry["sum_abs"] / cnt).to(torch.float32)
        entry["kurtosis"] = entry["kurt_sum"] / max(1, entry["batch_cnt"])
        entry["outlier_rate"] = entry["outlier_sum"] / max(1, entry["batch_cnt"])
        entry["samples_tensor"] = (
            torch.cat(entry["samples"], dim=0) if entry["samples"] else torch.empty(0)
        )
        del entry["samples"]
        del entry["sum"]
        del entry["sum_abs"]
        del entry["sum_sq"]

    return stats


@torch.no_grad()
def audit_calibration_shift(
    mpm: MixedPrecisionModel,
    calib_batches: list[dict[str, torch.Tensor] | torch.Tensor],
    target_batches: list[dict[str, torch.Tensor] | torch.Tensor],
    quant_cfg: QuantConfig | None = None,
    top_channel_frac: float = 0.05,
) -> CalibrationAuditReport:
    """Measure how activation outliers and AWQ scales shift between calibration and target domains."""
    if not calib_batches or not target_batches:
        raise ValueError("Both calib_batches and target_batches must be non-empty")

    cfg = quant_cfg if quant_cfg is not None else mpm.cfg
    target_names = set(mpm.modules.keys())

    mpm.set_all_mode("ref")
    with mpm.cached_eval():
        cal_stats = _collect_domain_stats(mpm.model, calib_batches, target_names)
        overflow_caps = {name: st["max_abs"] for name, st in cal_stats.items()}
        tgt_stats = _collect_domain_stats(
            mpm.model, target_batches, target_names, overflow_caps=overflow_caps
        )

    rows: list[ModuleCalibrationShift] = []
    for name, mod in mpm.modules.items():
        if name not in cal_stats or name not in tgt_stats:
            continue
        cs = cal_stats[name]
        ts = tgt_stats[name]

        cal_mean_abs = cs["mean_abs"]
        tgt_mean_abs = ts["mean_abs"]
        cal_max = cs["max_abs"].clamp(min=1e-6)
        tgt_max = ts["max_abs"]

        # Max ratio of target channel peak over calibration peak
        amp = float((tgt_max / cal_max).max().item())
        overflow_rate = float(ts["overflow_hits"] / max(1, ts["overflow_total"]))

        # Cosine similarity of channel salience profiles
        dot = float((cal_mean_abs * tgt_mean_abs).sum().item())
        denom = float(cal_mean_abs.norm().item() * tgt_mean_abs.norm().item())
        sal_cos = dot / max(denom, 1e-12)

        # Top-k% outlier channel Jaccard overlap
        k = max(1, int(math.ceil(cal_mean_abs.numel() * top_channel_frac)))
        top_cal = set(torch.topk(cal_mean_abs, k=k).indices.tolist())
        top_tgt = set(torch.topk(tgt_mean_abs, k=k).indices.tolist())
        union = len(top_cal | top_tgt)
        overlap = len(top_cal & top_tgt) / max(1, union)

        # Compare target-domain linear projection SQNR using calib-tuned AWQ vs target-tuned AWQ
        comp_dev = mod._packed_codes.device
        w_ref = mod.ref_weight.detach().to(device=comp_dev, dtype=torch.float32)
        x_tgt = ts["samples_tensor"].to(device=comp_dev, dtype=torch.float32)
        x_cal = cs["samples_tensor"].to(device=comp_dev, dtype=torch.float32)

        if x_tgt.numel() > 0:
            s_cal = search_awq_scale(w_ref, cal_mean_abs.to(comp_dev), x_cal, cfg)
            s_tgt = search_awq_scale(w_ref, tgt_mean_abs.to(comp_dev), x_tgt, cfg)

            w_cal_q = quantize_weight_matrix(w_ref, cfg, input_scale=s_cal).dequantize_effective(
                dtype=torch.float32, device=comp_dev
            )
            w_tgt_q = quantize_weight_matrix(w_ref, cfg, input_scale=s_tgt).dequantize_effective(
                dtype=torch.float32, device=comp_dev
            )

            y_ref = x_tgt @ w_ref.t()
            y_cal = x_tgt @ w_cal_q.t()
            y_tgt = x_tgt @ w_tgt_q.t()

            sig_pow = float(y_ref.pow(2).mean().item())
            err_cal = float((y_ref - y_cal).pow(2).mean().item())
            err_tgt = float((y_ref - y_tgt).pow(2).mean().item())
            sqnr_cal = 10.0 * math.log10(max(sig_pow, 1e-12) / max(err_cal, 1e-12))
            sqnr_tgt = 10.0 * math.log10(max(sig_pow, 1e-12) / max(err_tgt, 1e-12))
        else:
            sqnr_cal = 0.0
            sqnr_tgt = 0.0

        rows.append(
            ModuleCalibrationShift(
                name=name,
                calib_kurtosis=float(cs["kurtosis"]),
                target_kurtosis=float(ts["kurtosis"]),
                calib_outlier_6sigma_rate=float(cs["outlier_rate"]),
                target_outlier_6sigma_rate=float(ts["outlier_rate"]),
                channel_peak_overflow_rate=overflow_rate,
                max_channel_amplification=amp,
                salience_cosine_sim=sal_cos,
                top_outlier_channel_overlap=overlap,
                sqnr_calib_awq_db=sqnr_cal,
                sqnr_target_awq_db=sqnr_tgt,
                sqnr_gap_db=sqnr_tgt - sqnr_cal,
            )
        )

    rows.sort(
        key=lambda r: (r.sqnr_gap_db, r.max_channel_amplification, r.channel_peak_overflow_rate),
        reverse=True,
    )

    n = max(1, len(rows))
    summary = {
        "num_modules_audited": float(len(rows)),
        "mean_calib_kurtosis": sum(r.calib_kurtosis for r in rows) / n,
        "mean_target_kurtosis": sum(r.target_kurtosis for r in rows) / n,
        "mean_peak_overflow_rate": sum(r.channel_peak_overflow_rate for r in rows) / n,
        "max_channel_amplification": max((r.max_channel_amplification for r in rows), default=1.0),
        "mean_salience_cosine_sim": sum(r.salience_cosine_sim for r in rows) / n,
        "mean_outlier_channel_overlap": sum(r.top_outlier_channel_overlap for r in rows) / n,
        "mean_awq_sqnr_gap_db": sum(r.sqnr_gap_db for r in rows) / n,
    }
    return CalibrationAuditReport(summary=summary, modules=rows)
