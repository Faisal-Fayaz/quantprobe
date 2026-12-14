"""Integer weight quantization, bit-packing, and switchable mixed-precision wrappers."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

QuantMethod = Literal["rtn", "awq"]
PrecisionMode = Literal["ref", "quant"]


@dataclass(frozen=True)
class QuantConfig:
    """Configuration for uniform or activation-aware integer weight quantization."""

    bits: int = 4
    group_size: int = 64
    symmetric: bool = True
    method: QuantMethod = "rtn"
    clip_percentile: float | None = None
    awq_alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

    def __post_init__(self) -> None:
        if self.bits not in (2, 3, 4, 8):
            raise ValueError(f"bits must be one of (2, 3, 4, 8), got {self.bits}")
        if self.group_size < -1:
            raise ValueError(f"group_size must be >= -1, got {self.group_size}")
        if self.method not in ("rtn", "awq"):
            raise ValueError(f"method must be 'rtn' or 'awq', got {self.method}")
        if self.clip_percentile is not None and not (0.5 <= self.clip_percentile <= 1.0):
            raise ValueError(f"clip_percentile must be in [0.5, 1.0], got {self.clip_percentile}")

    def label(self) -> str:
        sym = "sym" if self.symmetric else "asym"
        grp = (
            "per-tensor"
            if self.group_size == 0
            else ("per-chan" if self.group_size == -1 else f"g{self.group_size}")
        )
        return f"{self.method}-int{self.bits}-{grp}-{sym}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _qrange(bits: int, symmetric: bool) -> tuple[int, int]:
    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        return -qmax, qmax
    return 0, (1 << bits) - 1


def pack_codes(codes: torch.Tensor, bits: int) -> tuple[torch.Tensor, int]:
    """Bit-pack unsigned integer codes in [0, 2^bits - 1] into uint8 bytes.

    Returns `(packed_tensor, original_last_dim)`.
    """
    orig_cols = codes.shape[-1]
    flat = codes.reshape(-1, orig_cols).to(torch.int32)
    rows = flat.shape[0]

    if bits == 8:
        return flat.to(torch.uint8).contiguous(), orig_cols

    if bits == 4:
        pad = orig_cols % 2
        if pad:
            flat = F.pad(flat, (0, pad))
        pairs = flat.reshape(rows, -1, 2)
        packed = (pairs[..., 0] & 0x0F) | ((pairs[..., 1] & 0x0F) << 4)
        return packed.to(torch.uint8).contiguous(), orig_cols

    if bits == 2:
        pad = (4 - (orig_cols % 4)) % 4
        if pad:
            flat = F.pad(flat, (0, pad))
        quads = flat.reshape(rows, -1, 4)
        packed = (
            (quads[..., 0] & 0x03)
            | ((quads[..., 1] & 0x03) << 2)
            | ((quads[..., 2] & 0x03) << 4)
            | ((quads[..., 3] & 0x03) << 6)
        )
        return packed.to(torch.uint8).contiguous(), orig_cols

    if bits == 3:
        pad = (8 - (orig_cols % 8)) % 8
        if pad:
            flat = F.pad(flat, (0, pad))
        octs = flat.reshape(rows, -1, 8)
        b0 = (octs[..., 0] & 0x07) | ((octs[..., 1] & 0x07) << 3) | ((octs[..., 2] & 0x03) << 6)
        b1 = (
            ((octs[..., 2] >> 2) & 0x01)
            | ((octs[..., 3] & 0x07) << 1)
            | ((octs[..., 4] & 0x07) << 4)
            | ((octs[..., 5] & 0x01) << 7)
        )
        b2 = (
            ((octs[..., 5] >> 1) & 0x03)
            | ((octs[..., 6] & 0x07) << 2)
            | ((octs[..., 7] & 0x07) << 5)
        )
        packed = torch.stack((b0, b1, b2), dim=-1).reshape(rows, -1)
        return packed.to(torch.uint8).contiguous(), orig_cols

    raise ValueError(f"Unsupported bit width: {bits}")


def unpack_codes(
    packed: torch.Tensor, bits: int, orig_cols: int, shape_prefix: tuple[int, ...]
) -> torch.Tensor:
    """Unpack uint8 bit-packed tensor back to unsigned int32 codes."""
    rows = packed.shape[0]
    p = packed.to(torch.int32)

    if bits == 8:
        out = p[:, :orig_cols]
    elif bits == 4:
        low = p & 0x0F
        high = (p >> 4) & 0x0F
        out = torch.stack((low, high), dim=-1).reshape(rows, -1)[:, :orig_cols]
    elif bits == 2:
        c0 = p & 0x03
        c1 = (p >> 2) & 0x03
        c2 = (p >> 4) & 0x03
        c3 = (p >> 6) & 0x03
        out = torch.stack((c0, c1, c2, c3), dim=-1).reshape(rows, -1)[:, :orig_cols]
    elif bits == 3:
        triples = p.reshape(rows, -1, 3)
        b0, b1, b2 = triples[..., 0], triples[..., 1], triples[..., 2]
        u0 = b0 & 0x07
        u1 = (b0 >> 3) & 0x07
        u2 = ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)
        u3 = (b1 >> 1) & 0x07
        u4 = (b1 >> 4) & 0x07
        u5 = ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)
        u6 = (b2 >> 2) & 0x07
        u7 = (b2 >> 5) & 0x07
        out = torch.stack((u0, u1, u2, u3, u4, u5, u6, u7), dim=-1).reshape(rows, -1)[:, :orig_cols]
    else:
        raise ValueError(f"Unsupported bit width: {bits}")

    return out.reshape(*shape_prefix, orig_cols)


@dataclass
class QuantizedWeightState:
    """Bit-packed representation and quantization metadata for a linear weight matrix."""

    packed_codes: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor | None
    input_scale: torch.Tensor | None
    out_features: int
    in_features: int
    padded_in_features: int
    group_size: int
    bits: int
    symmetric: bool
    weight_mse: float
    weight_rel_l2: float
    weight_sqnr_db: float

    def dequantize(
        self, dtype: torch.dtype = torch.float32, device: torch.device | None = None
    ) -> torch.Tensor:
        target_dev = device if device is not None else self.packed_codes.device
        packed = self.packed_codes.to(target_dev)
        scales = self.scales.to(device=target_dev, dtype=dtype)
        qmin, _ = _qrange(self.bits, self.symmetric)

        if self.group_size == 0:
            # Per-tensor: packed has shape (out_features, ceil_packed)
            codes = unpack_codes(packed, self.bits, self.in_features, (self.out_features,))
            q = codes.to(dtype) + qmin
            if self.zeros is not None:
                zeros = self.zeros.to(device=target_dev, dtype=dtype)
                w = (q - zeros) * scales
            else:
                w = q * scales
            return w.contiguous()

        eff_group = self.in_features if self.group_size == -1 else self.group_size
        n_groups = self.padded_in_features // eff_group
        codes = unpack_codes(packed, self.bits, eff_group, (self.out_features, n_groups))
        q = codes.to(dtype) + qmin
        if self.zeros is not None:
            zeros = self.zeros.to(device=target_dev, dtype=dtype)
            w_grp = (q - zeros) * scales
        else:
            w_grp = q * scales
        return w_grp.reshape(self.out_features, self.padded_in_features)[
            :, : self.in_features
        ].contiguous()

    def dequantize_effective(
        self,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Dequantize and fold input salience scale back into effective weight matrix."""
        w = self.dequantize(dtype=dtype, device=device)
        if self.input_scale is not None:
            s = self.input_scale.to(device=w.device, dtype=dtype)
            w = w / s.unsqueeze(0)
        return w

    def storage_bytes(self) -> int:
        total = int(self.packed_codes.numel() * self.packed_codes.element_size())
        total += int(self.scales.numel() * self.scales.element_size())
        if self.zeros is not None:
            total += int(self.zeros.numel() * self.zeros.element_size())
        if self.input_scale is not None:
            total += int(self.input_scale.numel() * self.input_scale.element_size())
        return total


@torch.no_grad()
def quantize_weight_matrix(
    weight: torch.Tensor,
    cfg: QuantConfig,
    input_scale: torch.Tensor | None = None,
) -> QuantizedWeightState:
    """Quantize a 2D weight tensor `(out_features, in_features)` and bit-pack it."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")

    out_f, in_f = weight.shape
    w_fp32 = weight.detach().to(torch.float32)
    if input_scale is not None:
        s_in = input_scale.detach().to(device=w_fp32.device, dtype=torch.float32)
        w_scaled = w_fp32 * s_in.unsqueeze(0)
    else:
        s_in = None
        w_scaled = w_fp32

    qmin, qmax = _qrange(cfg.bits, cfg.symmetric)

    if cfg.group_size == 0:
        w_work = w_scaled
        if cfg.clip_percentile is not None and cfg.clip_percentile < 1.0:
            cap = torch.quantile(w_work.abs().reshape(-1), cfg.clip_percentile)
            w_work = w_work.clamp(-cap, cap)
        if cfg.symmetric:
            max_abs = w_work.abs().amax().clamp(min=1e-8)
            scale = (max_abs / qmax).reshape(1, 1)
            zeros = None
            q = torch.clamp(torch.round(w_work / scale), qmin, qmax)
        else:
            w_min = w_work.amin().reshape(1, 1)
            w_max = w_work.amax().reshape(1, 1)
            scale = ((w_max - w_min) / (qmax - qmin)).clamp(min=1e-8)
            zeros = torch.clamp(torch.round(-w_min / scale), qmin, qmax)
            q = torch.clamp(torch.round(w_work / scale) + zeros, qmin, qmax)
        codes = (q - qmin).to(torch.int32)
        packed, _ = pack_codes(codes, cfg.bits)
        padded_in = in_f
    else:
        eff_group = in_f if cfg.group_size == -1 else cfg.group_size
        pad = (eff_group - (in_f % eff_group)) % eff_group
        padded_in = in_f + pad
        w_pad = F.pad(w_scaled, (0, pad)) if pad else w_scaled
        n_groups = padded_in // eff_group
        w_grp = w_pad.reshape(out_f, n_groups, eff_group)

        if cfg.clip_percentile is not None and cfg.clip_percentile < 1.0:
            cap = torch.quantile(w_grp.abs(), cfg.clip_percentile, dim=-1, keepdim=True)
            w_grp = w_grp.clamp(-cap, cap)

        if cfg.symmetric:
            max_abs = w_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = max_abs / qmax
            zeros = None
            q = torch.clamp(torch.round(w_grp / scale), qmin, qmax)
        else:
            w_min = w_grp.amin(dim=-1, keepdim=True)
            w_max = w_grp.amax(dim=-1, keepdim=True)
            scale = ((w_max - w_min) / (qmax - qmin)).clamp(min=1e-8)
            zeros = torch.clamp(torch.round(-w_min / scale), qmin, qmax)
            q = torch.clamp(torch.round(w_grp / scale) + zeros, qmin, qmax)

        codes = (q - qmin).to(torch.int32)
        packed, _ = pack_codes(codes, cfg.bits)

    scale_fp16 = scale.to(torch.float16).contiguous()
    zeros_fp16 = zeros.to(torch.float16).contiguous() if zeros is not None else None
    s_in_fp16 = s_in.to(torch.float16).contiguous() if s_in is not None else None

    state = QuantizedWeightState(
        packed_codes=packed,
        scales=scale_fp16,
        zeros=zeros_fp16,
        input_scale=s_in_fp16,
        out_features=out_f,
        in_features=in_f,
        padded_in_features=padded_in,
        group_size=cfg.group_size,
        bits=cfg.bits,
        symmetric=cfg.symmetric,
        weight_mse=0.0,
        weight_rel_l2=0.0,
        weight_sqnr_db=0.0,
    )
    w_hat = state.dequantize_effective(dtype=torch.float32, device=w_fp32.device)
    diff = w_fp32 - w_hat
    mse = float(diff.pow(2).mean().item())
    sig_pow = float(w_fp32.pow(2).mean().item())
    err_pow = max(mse, 1e-12)
    rel_l2 = float(diff.norm().item() / max(w_fp32.norm().item(), 1e-12))
    sqnr = 10.0 * math.log10(max(sig_pow, 1e-12) / err_pow)
    state.weight_mse = mse
    state.weight_rel_l2 = rel_l2
    state.weight_sqnr_db = sqnr
    return state


@torch.no_grad()
def search_awq_scale(
    weight: torch.Tensor,
    act_abs_mean: torch.Tensor,
    sample_inputs: torch.Tensor | None,
    cfg: QuantConfig,
) -> torch.Tensor:
    """Find per-input-channel salience scale minimizing quantized layer output error."""
    w_fp32 = weight.detach().to(torch.float32)
    raw_act = act_abs_mean.detach().to(device=w_fp32.device, dtype=torch.float32)
    act_floor = max(float(raw_act.median().item()) * 1e-3, 1e-4)
    act = raw_act.clamp(min=act_floor)

    if sample_inputs is None or sample_inputs.numel() == 0:
        s = act.pow(0.5)
        s = s / (s.max() * s.min()).sqrt().clamp(min=1e-4)
        return s.clamp(0.05, 20.0).contiguous()

    x = sample_inputs.detach().to(device=w_fp32.device, dtype=torch.float32)
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if x.shape[0] > 256:
        x = x[:256]

    y_ref = x @ w_fp32.t()
    best_err = float("inf")
    best_scale = torch.ones_like(act)

    for alpha in cfg.awq_alphas:
        s = act.pow(alpha)
        s = s / (s.max() * s.min()).sqrt().clamp(min=1e-4)
        s = s.clamp(0.05, 20.0)
        state = quantize_weight_matrix(w_fp32, cfg, input_scale=s)
        w_eff = state.dequantize_effective(dtype=torch.float32, device=w_fp32.device)
        y_q = x @ w_eff.t()
        err = float((y_ref - y_q).pow(2).mean().item())
        if err < best_err:
            best_err = err
            best_scale = s

    return best_scale.contiguous()


class SwitchableQuantLinear(nn.Module):
    """Drop-in replacement for nn.Linear supporting instant ref <-> quant switching.

    Keeping reference weights untouched (optionally CPU-offloaded) and bit-packed
    quantized weights side-by-side makes per-module ablation sweeps instantaneous.
    """

    def __init__(
        self,
        module_name: str,
        ref_linear: nn.Linear,
        cfg: QuantConfig,
        input_scale: torch.Tensor | None = None,
        offload_ref_to_cpu: bool = False,
    ) -> None:
        super().__init__()
        self.module_name = module_name
        self.in_features = ref_linear.in_features
        self.out_features = ref_linear.out_features
        self.cfg = cfg
        self.offload_ref_to_cpu = offload_ref_to_cpu
        self.base_tier: str = f"int{cfg.bits}"
        self.mode: PrecisionMode = "quant"
        self.active_tier: str = self.base_tier
        self._eval_cache_enabled: bool = False
        self._cached_q_weight: torch.Tensor | None = None
        self._cached_q_tier: str | None = None

        w_ref = ref_linear.weight.detach()
        self.ref_dtype = w_ref.dtype
        self.ref_device = w_ref.device
        self.ref_storage_bytes = int(w_ref.numel() * w_ref.element_size())

        if offload_ref_to_cpu and w_ref.device.type != "cpu":
            self.register_buffer("ref_weight", w_ref.to("cpu"), persistent=False)
        else:
            self.register_buffer("ref_weight", w_ref, persistent=False)

        if ref_linear.bias is not None:
            self.register_buffer("bias_buf", ref_linear.bias.detach(), persistent=False)
        else:
            self.bias_buf = None

        self.quant_state = quantize_weight_matrix(w_ref, cfg, input_scale=input_scale)
        self.tier_states: dict[str, QuantizedWeightState] = {self.base_tier: self.quant_state}
        # Keep packed buffers registered so .to(device) moves them automatically
        self.register_buffer("_packed_codes", self.quant_state.packed_codes, persistent=False)
        self.register_buffer("_scales", self.quant_state.scales, persistent=False)
        if self.quant_state.zeros is not None:
            self.register_buffer("_zeros", self.quant_state.zeros, persistent=False)
        else:
            self._zeros = None
        if self.quant_state.input_scale is not None:
            self.register_buffer("_input_scale", self.quant_state.input_scale, persistent=False)
        else:
            self._input_scale = None

    def set_mode(self, mode: PrecisionMode) -> None:
        self.mode = mode
        self.active_tier = "ref" if mode == "ref" else self.base_tier

    def get_or_create_tier_state(self, tier: str) -> QuantizedWeightState:
        """Return (or lazily pack) a QuantizedWeightState for `int2`/`int3`/`int4`/`int8`."""
        norm_tier = self.base_tier if tier == "quant" else tier
        if norm_tier in self.tier_states:
            return self.tier_states[norm_tier]
        if not norm_tier.startswith("int"):
            raise ValueError(f"Unsupported tier '{tier}'; expected 'ref', 'quant', or 'int<bits>'")
        bits = int(norm_tier.removeprefix("int"))
        tier_cfg = QuantConfig(
            bits=bits,
            group_size=self.cfg.group_size,
            symmetric=self.cfg.symmetric,
            method="rtn",
            clip_percentile=self.cfg.clip_percentile,
        )
        target_dev = self._packed_codes.device
        w_src = self.ref_weight
        if w_src.device != target_dev and target_dev.type == "cuda":
            w_src = w_src.to(target_dev)
        state = quantize_weight_matrix(w_src, tier_cfg, input_scale=self._input_scale)
        if state.packed_codes.device != target_dev:
            state.packed_codes = state.packed_codes.to(target_dev)
            state.scales = state.scales.to(target_dev)
            if state.zeros is not None:
                state.zeros = state.zeros.to(target_dev)
            if state.input_scale is not None:
                state.input_scale = state.input_scale.to(target_dev)
        self.tier_states[norm_tier] = state
        return state

    def set_tier(self, tier: str) -> None:
        if tier == "ref":
            self.mode = "ref"
            self.active_tier = "ref"
            return
        norm_tier = self.base_tier if tier == "quant" else tier
        self.get_or_create_tier_state(norm_tier)
        self.mode = "quant"
        self.active_tier = norm_tier

    def tier_storage_bytes(self, tier: str) -> int:
        if tier == "ref":
            return self.ref_storage_bytes
        return self.get_or_create_tier_state(tier).storage_bytes()

    def tier_weight_mse(self, tier: str) -> float:
        if tier == "ref":
            return 0.0
        return self.get_or_create_tier_state(tier).weight_mse

    def set_eval_cache(self, enabled: bool) -> None:
        self._eval_cache_enabled = enabled
        if not enabled:
            self._cached_q_weight = None
            self._cached_q_tier = None

    def active_weight_bytes(self) -> int:
        if self.mode == "ref" or self.active_tier == "ref":
            return self.ref_storage_bytes
        return self.get_or_create_tier_state(self.active_tier).storage_bytes()

    def extra_fp16_bytes(self) -> int:
        """Additional weight bytes incurred if kept in reference precision instead of quantized."""
        return max(0, self.ref_storage_bytes - self.quant_state.storage_bytes())

    def num_weights(self) -> int:
        return self.in_features * self.out_features

    def _sync_quant_state_refs(self) -> None:
        self.quant_state.packed_codes = self._packed_codes
        self.quant_state.scales = self._scales
        self.quant_state.zeros = self._zeros
        self.quant_state.input_scale = self._input_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.bias_buf
        if bias is not None and (bias.device != x.device or bias.dtype != x.dtype):
            bias = bias.to(device=x.device, dtype=x.dtype)

        if self.mode == "ref":
            if (
                self._eval_cache_enabled
                and self._cached_q_weight is not None
                and self._cached_q_tier == "ref"
                and (
                    self._cached_q_weight.device == x.device
                    and self._cached_q_weight.dtype == x.dtype
                )
            ):
                return F.linear(x, self._cached_q_weight, bias)
            w = self.ref_weight
            if w.device != x.device or w.dtype != x.dtype:
                w = w.to(device=x.device, dtype=x.dtype)
                if self._eval_cache_enabled:
                    self._cached_q_weight = w
                    self._cached_q_tier = "ref"
            return F.linear(x, w, bias)

        if (
            self._eval_cache_enabled
            and self._cached_q_weight is not None
            and self._cached_q_tier == self.active_tier
            and (
                self._cached_q_weight.device == x.device and self._cached_q_weight.dtype == x.dtype
            )
        ):
            w_q = self._cached_q_weight
        else:
            self._sync_quant_state_refs()
            active_state = self.get_or_create_tier_state(self.active_tier)
            w_q = active_state.dequantize(dtype=x.dtype, device=x.device)
            if self._eval_cache_enabled:
                self._cached_q_weight = w_q
                self._cached_q_tier = self.active_tier

        if self._input_scale is not None:
            s = self._input_scale.to(device=x.device, dtype=x.dtype)
            return F.linear(x / s, w_q, bias)

        return F.linear(x, w_q, bias)


def _get_parent_and_attr(root: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def iter_target_linears(
    model: nn.Module,
    include_lm_head: bool = False,
    name_filter: tuple[str, ...] | None = None,
) -> list[tuple[str, nn.Linear]]:
    """Return `(dotted_name, nn.Linear)` pairs eligible for quantization."""
    results: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if not include_lm_head and name.split(".")[-1] == "lm_head":
            continue
        if name_filter is not None and not any(tok in name for tok in name_filter):
            continue
        results.append((name, mod))
    return results


@torch.no_grad()
def collect_awq_activation_stats(
    model: nn.Module,
    calibration_batches: list[dict[str, torch.Tensor] | torch.Tensor],
    target_names: set[str],
    max_samples_per_module: int = 256,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Collect per-input-channel `mean(|x|)` and bounded activation samples for AWQ search."""
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    samples: dict[str, list[torch.Tensor]] = {n: [] for n in target_names}
    hooks = []

    def make_hook(mod_name: str):
        def _hook(_mod: nn.Module, inputs: tuple[Any, ...], _output: Any) -> None:
            if not inputs:
                return
            x = inputs[0]
            if not isinstance(x, torch.Tensor):
                return
            flat = x.detach().to(torch.float32).reshape(-1, x.shape[-1])
            batch_sum = flat.abs().sum(dim=0).cpu()
            if mod_name not in sums:
                sums[mod_name] = batch_sum
                counts[mod_name] = flat.shape[0]
            else:
                sums[mod_name] += batch_sum
                counts[mod_name] += flat.shape[0]
            cur_total = sum(t.shape[0] for t in samples[mod_name])
            if cur_total < max_samples_per_module:
                need = max_samples_per_module - cur_total
                samples[mod_name].append(flat[:need].cpu())

        return _hook

    for name, mod in model.named_modules():
        if name in target_names:
            hooks.append(mod.register_forward_hook(make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        for batch in calibration_batches:
            if isinstance(batch, dict):
                model(**batch)
            else:
                model(batch)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    act_means = {name: (sums[name] / max(1, counts[name])) for name in sums}
    act_samples = {
        name: torch.cat(chunks, dim=0) if chunks else torch.empty(0)
        for name, chunks in samples.items()
    }
    return act_means, act_samples


class MixedPrecisionModel:
    """Manages switchable reference/quantized linear layers in a PyTorch or HF model."""

    def __init__(
        self,
        model: nn.Module,
        cfg: QuantConfig,
        include_lm_head: bool = False,
        offload_ref_to_cpu: bool = False,
        calibration_batches: list[dict[str, torch.Tensor] | torch.Tensor] | None = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.include_lm_head = include_lm_head
        self.offload_ref_to_cpu = offload_ref_to_cpu
        self.modules: dict[str, SwitchableQuantLinear] = {}
        self._eval_cache_depth: int = 0

        if any(isinstance(m, SwitchableQuantLinear) for m in model.modules()):
            raise ValueError(
                "Model already contains SwitchableQuantLinear modules; pass an unwrapped model."
            )

        targets = iter_target_linears(model, include_lm_head=include_lm_head)
        target_names = {name for name, _ in targets}

        act_means: dict[str, torch.Tensor] = {}
        act_samples: dict[str, torch.Tensor] = {}
        if cfg.method == "awq":
            if not calibration_batches:
                raise ValueError("AWQ method requires non-empty calibration_batches")
            act_means, act_samples = collect_awq_activation_stats(
                model, calibration_batches, target_names
            )

        # Detect tied weights (e.g. embed_tokens.weight is lm_head.weight)
        seen_weight_ptrs: set[int] = set()
        self._tied_ref_modules: set[str] = set()
        for _name, mod in model.named_modules():
            if isinstance(mod, nn.Embedding):
                seen_weight_ptrs.add(mod.weight.data_ptr())

        for name, mod in targets:
            if mod.weight.data_ptr() in seen_weight_ptrs:
                self._tied_ref_modules.add(name)
            in_scale = None
            if cfg.method == "awq" and name in act_means:
                in_scale = search_awq_scale(mod.weight, act_means[name], act_samples.get(name), cfg)
            wrapper = SwitchableQuantLinear(
                module_name=name,
                ref_linear=mod,
                cfg=cfg,
                input_scale=in_scale,
                offload_ref_to_cpu=offload_ref_to_cpu,
            )
            parent, attr = _get_parent_and_attr(model, name)
            setattr(parent, attr, wrapper)
            self.modules[name] = wrapper

    def set_all_mode(self, mode: PrecisionMode) -> None:
        for mod in self.modules.values():
            mod.set_mode(mode)

    def set_ref_modules(self, ref_names: set[str] | list[str]) -> None:
        ref_set = set(ref_names)
        for name, mod in self.modules.items():
            mod.set_mode("ref" if name in ref_set else "quant")

    def set_only_quantized(self, quant_names: set[str] | list[str]) -> None:
        q_set = set(quant_names)
        for name, mod in self.modules.items():
            mod.set_mode("quant" if name in q_set else "ref")

    def prepare_tiers(self, tiers: tuple[str, ...] | list[str]) -> None:
        """Pre-pack alternate precision tiers (e.g. ('int3', 'int4', 'int8')) for all modules."""
        for mod in self.modules.values():
            for t in tiers:
                if t != "ref":
                    mod.get_or_create_tier_state(t)

    def set_precision_map(self, tier_map: dict[str, str], default_tier: str | None = None) -> None:
        """Apply per-module precision tiers (`'ref'`, `'int8'`, `'int4'`, `'int3'`, `'int2'`)."""
        fallback = default_tier if default_tier is not None else f"int{self.cfg.bits}"
        for name, mod in self.modules.items():
            mod.set_tier(tier_map.get(name, fallback))

    def active_tier_map(self) -> dict[str, str]:
        return {name: mod.active_tier for name, mod in self.modules.items()}

    def tier_breakdown(self) -> dict[str, dict[str, float]]:
        counts: dict[str, int] = {}
        weights_by_tier: dict[str, int] = {}
        total_w = 0
        for mod in self.modules.values():
            t = mod.active_tier
            w = mod.num_weights()
            total_w += w
            counts[t] = counts.get(t, 0) + 1
            weights_by_tier[t] = weights_by_tier.get(t, 0) + w
        return {
            t: {
                "num_modules": float(counts[t]),
                "weight_fraction": weights_by_tier[t] / max(1, total_w),
            }
            for t in sorted(counts)
        }

    @contextmanager
    def cached_eval(self) -> Iterator[None]:
        """Cache dequantized weights across repeated eval steps for the current configuration."""
        self._eval_cache_depth += 1
        if self._eval_cache_depth == 1:
            for mod in self.modules.values():
                mod.set_eval_cache(True)
        try:
            yield
        finally:
            self._eval_cache_depth -= 1
            if self._eval_cache_depth == 0:
                for mod in self.modules.values():
                    mod.set_eval_cache(False)

    def active_ref_modules(self) -> list[str]:
        return [name for name, mod in self.modules.items() if mod.mode == "ref"]

    def weight_footprint(self) -> dict[str, float]:
        """Return exact byte footprint and effective bits-per-weight of managed linears."""
        ref_bytes = 0
        active_bytes = 0
        quant_bytes = 0
        total_weights = 0
        ref_weights = 0
        for _name, mod in self.modules.items():
            n_w = mod.num_weights()
            total_weights += n_w
            # Note: if a tied module is in 'ref' mode, its ref weight shares embed memory;
            # we track both physical managed linear bytes and tied-adjusted incremental bytes.
            ref_bytes += mod.ref_storage_bytes
            quant_bytes += mod.quant_state.storage_bytes()
            active_bytes += mod.active_weight_bytes()
            if mod.mode == "ref":
                ref_weights += n_w

        eff_bpw = (active_bytes * 8.0 / total_weights) if total_weights else 0.0
        ref_fraction = (ref_weights / total_weights) if total_weights else 0.0
        return {
            "total_weights": float(total_weights),
            "ref_weights": float(ref_weights),
            "ref_weight_fraction": ref_fraction,
            "ref_bytes": float(ref_bytes),
            "quant_bytes": float(quant_bytes),
            "active_bytes": float(active_bytes),
            "active_mb": active_bytes / (1024.0 * 1024.0),
            "ref_mb": ref_bytes / (1024.0 * 1024.0),
            "quant_mb": quant_bytes / (1024.0 * 1024.0),
            "effective_bpw": eff_bpw,
            "compression_ratio": (ref_bytes / active_bytes) if active_bytes else 1.0,
        }

    def module_inventory(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for name, mod in self.modules.items():
            rows.append(
                {
                    "name": name,
                    "in_features": mod.in_features,
                    "out_features": mod.out_features,
                    "num_weights": mod.num_weights(),
                    "ref_bytes": mod.ref_storage_bytes,
                    "quant_bytes": mod.quant_state.storage_bytes(),
                    "extra_fp16_bytes": mod.extra_fp16_bytes(),
                    "weight_mse": mod.quant_state.weight_mse,
                    "weight_rel_l2": mod.quant_state.weight_rel_l2,
                    "weight_sqnr_db": mod.quant_state.weight_sqnr_db,
                    "is_tied": name in self._tied_ref_modules,
                    "mode": mod.mode,
                    "active_tier": mod.active_tier,
                }
            )
        return rows


def quantize_model(
    model: nn.Module,
    cfg: QuantConfig,
    include_lm_head: bool = False,
    offload_ref_to_cpu: bool = False,
    calibration_batches: list[dict[str, torch.Tensor] | torch.Tensor] | None = None,
) -> MixedPrecisionModel:
    """Wrap all eligible `nn.Linear` modules in `model` in switchable quantized wrappers."""
    return MixedPrecisionModel(
        model=model,
        cfg=cfg,
        include_lm_head=include_lm_head,
        offload_ref_to_cpu=offload_ref_to_cpu,
        calibration_batches=calibration_batches,
    )
