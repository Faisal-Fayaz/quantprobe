"""Surgical post-quantization LoRA KL-distillation repair restricted to localized bottlenecks."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters import forward_model
from .quantizers import _get_parent_and_attr
from .trace import _select_eval_positions


def _batch_mean_kl(
    ref_logits: torch.Tensor,
    student_logits: torch.Tensor,
    batch: dict[str, torch.Tensor] | torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    bsz, seq_len, vocab = student_logits.shape
    mask = _select_eval_positions(batch, seq_len, bsz, student_logits.device).reshape(-1)
    ref_flat = ref_logits.float().reshape(-1, vocab)[mask]
    stu_flat = student_logits.float().reshape(-1, vocab)[mask]
    t = float(temperature)
    p_teacher = F.softmax(ref_flat / t, dim=-1)
    log_p_student = F.log_softmax(stu_flat / t, dim=-1)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (t * t)


if TYPE_CHECKING:
    from .localize import LocalizationReport
    from .quantizers import MixedPrecisionModel


class LoRALinearRepair(nn.Module):
    """Low-rank FP32 residual adapter wrapping a frozen quantized linear layer."""

    def __init__(self, base: nn.Module, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        in_features = int(base.in_features)  # type: ignore[arg-type]
        out_features = int(base.out_features)  # type: ignore[arg-type]
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)

        # Check quantized buffers before parameters because SwitchableQuantLinear may offload ref_weight to CPU
        buf = getattr(base, "_packed_codes", None)
        if isinstance(buf, torch.Tensor):
            device = buf.device
        else:
            ref_t = next((b for b in base.buffers()), None)
            if ref_t is None:
                ref_t = next((p for p in base.parameters()), None)
            device = ref_t.device if ref_t is not None else torch.device("cpu")

        # Keep trainable adapter weights in FP32 so mixed-precision FP16 base models train stably
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, in_features), device=device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((out_features, self.rank), device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_f32 = x.float()
        delta = F.linear(F.linear(x_f32, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(dtype=out.dtype)

    def lora_param_count(self) -> int:
        return int(self.lora_A.numel() + self.lora_B.numel())


@dataclass
class DistillationReport:
    """Summary of localized LoRA KL-distillation repair."""

    target_modules: list[str]
    rank: int
    alpha: float
    steps: int
    lr: float
    trainable_params: int
    total_managed_weights: int
    extra_bpw: float
    dev_kl_before: float
    dev_kl_after: float
    loss_history: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def attach_lora_repairs(
    model: nn.Module,
    target_modules: list[str],
    *,
    rank: int = 8,
    alpha: float = 16.0,
) -> dict[str, LoRALinearRepair]:
    """Wrap named linear/switchable modules with frozen-base LoRALinearRepair adapters."""
    attached: dict[str, LoRALinearRepair] = {}
    for name in target_modules:
        parent, attr = _get_parent_and_attr(model, name)
        mod = getattr(parent, attr)
        if isinstance(mod, LoRALinearRepair):
            attached[name] = mod
            continue
        wrapped = LoRALinearRepair(mod, rank=rank, alpha=alpha)
        setattr(parent, attr, wrapped)
        attached[name] = wrapped
    return attached


def detach_lora_repairs(model: nn.Module, target_modules: list[str] | None = None) -> None:
    """Remove LoRALinearRepair wrappers, restoring underlying modules."""
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoRALinearRepair):
            if target_modules is not None and name not in target_modules:
                continue
            parent, attr = _get_parent_and_attr(model, name)
            setattr(parent, attr, mod.base)


def extract_lora_state_dict(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Return lightweight CPU tensors for all attached LoRALinearRepair adapters."""
    out: dict[str, dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinearRepair):
            out[name] = {
                "rank": mod.rank,
                "alpha": mod.alpha,
                "lora_A": mod.lora_A.detach().cpu(),
                "lora_B": mod.lora_B.detach().cpu(),
            }
    return out


def distill_quantized_repair(
    mpm: MixedPrecisionModel,
    loc: LocalizationReport | list[str],
    dev_batches: list[dict[str, torch.Tensor]],
    *,
    base_precision_map: dict[str, str] | None = None,
    top_k: int = 12,
    rank: int = 8,
    alpha: float = 16.0,
    steps: int = 40,
    lr: float = 5e-4,
    temperature: float = 1.0,
) -> DistillationReport:
    """Recover quantized downstream logits via low-rank KL distillation on localized modules."""
    if not dev_batches:
        raise ValueError("dev_batches must be non-empty for KL distillation repair")

    if isinstance(loc, list):
        targets = list(loc[:top_k]) if top_k > 0 else list(loc)
    else:
        targets = [m.name for m in loc.modules[:top_k]]

    if not targets:
        raise ValueError("No target modules available for LoRA KL distillation repair")

    # 1. Record reference teacher logits on CPU to minimize GPU VRAM overhead
    prev_map = mpm.active_tier_map()
    mpm.set_all_mode("ref")
    mpm.model.eval()
    ref_logits_cpu: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in dev_batches:
            ref_logits_cpu.append(forward_model(mpm.model, batch).detach().cpu())

    # 2. Switch to target quantized map and measure baseline KL before adapter updates
    if base_precision_map is not None:
        mpm.set_precision_map(base_precision_map)
    else:
        mpm.set_precision_map(prev_map)

    for p in mpm.model.parameters():
        p.requires_grad_(False)

    kl_before_vals: list[float] = []
    with torch.no_grad(), mpm.cached_eval():
        for batch, ref_l in zip(dev_batches, ref_logits_cpu, strict=True):
            q_l = forward_model(mpm.model, batch)
            kl = float(_batch_mean_kl(ref_l.to(device=q_l.device), q_l, batch).item())
            kl_before_vals.append(kl)
    dev_kl_before = float(sum(kl_before_vals) / max(1, len(kl_before_vals)))

    # 3. Attach FP32 low-rank repair adapters ONLY on localized bottleneck modules
    attached = attach_lora_repairs(mpm.model, targets, rank=rank, alpha=alpha)
    params = []
    trainable_params = 0
    for wrapper in attached.values():
        params.extend([wrapper.lora_A, wrapper.lora_B])
        trainable_params += wrapper.lora_param_count()

    # Keep dequantized base weights cached while frozen base weights are constant across steps
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    loss_history: list[float] = []
    n_batches = len(dev_batches)

    mpm.model.eval()
    with mpm.cached_eval():
        # Warm frozen quantized weight caches under no_grad so autograd only tracks x and LoRA weights
        with torch.no_grad():
            _ = forward_model(mpm.model, dev_batches[0])
        dev = params[0].device
        for step in range(steps):
            b_idx = step % n_batches
            batch = dev_batches[b_idx]
            ref_l = ref_logits_cpu[b_idx].to(device=dev)

            optimizer.zero_grad(set_to_none=True)
            student_l = forward_model(mpm.model, batch)
            loss = _batch_mean_kl(ref_l, student_l, batch, temperature=temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            loss_history.append(round(float(loss.item()), 6))

    kl_after_vals: list[float] = []
    with torch.no_grad(), mpm.cached_eval():
        for batch, ref_l in zip(dev_batches, ref_logits_cpu, strict=True):
            q_l = forward_model(mpm.model, batch)
            kl = float(_batch_mean_kl(ref_l.to(device=q_l.device), q_l, batch).item())
            kl_after_vals.append(kl)
    dev_kl_after = float(sum(kl_after_vals) / max(1, len(kl_after_vals)))

    for p in params:
        p.requires_grad_(False)

    total_weights = int(mpm.weight_footprint()["total_weights"])
    extra_bpw = (trainable_params * 16.0 / total_weights) if total_weights else 0.0

    return DistillationReport(
        target_modules=targets,
        rank=rank,
        alpha=alpha,
        steps=steps,
        lr=lr,
        trainable_params=trainable_params,
        total_managed_weights=total_weights,
        extra_bpw=round(extra_bpw, 4),
        dev_kl_before=round(dev_kl_before, 6),
        dev_kl_after=round(dev_kl_after, 6),
        loss_history=loss_history,
    )
