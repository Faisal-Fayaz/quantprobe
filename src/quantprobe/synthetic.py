"""Self-contained synthetic Transformer testbed and planted-fault validation scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .calibration import audit_calibration_shift
from .localize import localize_faults
from .optimize import optimize_mixed_precision
from .quantizers import QuantConfig, quantize_model
from .trace import trace_divergence

# Token vocabulary layout (vocab_size = 64):
# 0..31: "prose" tokens (smooth narrative token space)
# 32: '{', 33: '}', 34: ':', 35: ',', 36..47: structured keys/values, 48..63: digits 0..15
TOK_LBRACE = 32
TOK_RBRACE = 33
TOK_COLON = 34
TOK_COMMA = 35
VOCAB_SIZE = 64


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class TinyAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(merged)


class TinySwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = TinyAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = TinySwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TinyTransformerLM(nn.Module):
    """Compact decoder-only Transformer matching Llama/Qwen block topology for offline testing."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 6,
        d_ff: int = 128,
        max_seq_len: int = 64,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TinyBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.norm_f(h))


def _make_prose_batches(
    num_batches: int, batch_size: int, seq_len: int, seed: int, device: torch.device
) -> list[dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(num_batches):
        # Smooth repeating Markov-like prose transitions over tokens 0..31
        rows = []
        for _b in range(batch_size):
            start = int(torch.randint(0, 32, (1,), generator=g).item())
            seq = [
                (start + 3 * t + int(torch.randint(0, 3, (1,), generator=g).item())) % 32
                for t in range(seq_len)
            ]
            rows.append(seq)
        ids = torch.tensor(rows, dtype=torch.long, device=device)
        batches.append({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
    return batches


def _make_structured_batches(
    num_batches: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    """Build deterministic JSON/arithmetic structured sequences with `target_mask` on predicted answer tokens.

    Sequence format (len = 12):
      [TOK_LBRACE, key_a, TOK_COLON, val_a, TOK_COMMA, key_b, TOK_COLON, val_b, TOK_RBRACE, op_tok, ans_hi, ans_lo]
    where:
      val_a in 48..55 (0..7), val_b in 48..55 (0..7),
      ans_hi = 48 + ((val_a - 48) + (val_b - 48)) // 8,
      ans_lo = 48 + ((val_a - 48) + (val_b - 48)) % 8.
    Also closing brace `TOK_RBRACE` at pos 8 and `ans_hi, ans_lo` at pos 10, 11 require exact syntax & arithmetic.
    """
    g = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(num_batches):
        rows = []
        masks = []
        for _b in range(batch_size):
            ka = 36 + int(torch.randint(0, 6, (1,), generator=g).item())
            kb = 42 + int(torch.randint(0, 6, (1,), generator=g).item())
            a = int(torch.randint(0, 8, (1,), generator=g).item())
            b = int(torch.randint(0, 8, (1,), generator=g).item())
            s = a + b
            seq = [
                TOK_LBRACE,
                ka,
                TOK_COLON,
                48 + a,
                TOK_COMMA,
                kb,
                TOK_COLON,
                48 + b,
                TOK_RBRACE,
                46,  # sum-query token
                48 + (s // 8),
                48 + (s % 8),
            ]
            # Evaluate logits at positions 7 (predicts '}'), 9 (predicts ans_hi), 10 (predicts ans_lo)
            mask = [False] * len(seq)
            mask[7] = True
            mask[9] = True
            mask[10] = True
            rows.append(seq)
            masks.append(mask)
        ids = torch.tensor(rows, dtype=torch.long, device=device)
        tmask = torch.tensor(masks, dtype=torch.bool, device=device)
        batches.append(
            {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "target_mask": tmask,
            }
        )
    return batches


@torch.no_grad()
def evaluate_synthetic_task_accuracy(
    model: nn.Module,
    batches: list[dict[str, torch.Tensor]],
) -> float:
    """Measure exact next-token accuracy on the masked structured syntax & arithmetic positions."""
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    try:
        for batch in batches:
            logits = model(batch["input_ids"])
            preds = logits[:, :-1, :].argmax(dim=-1)
            targets = batch["input_ids"][:, 1:]
            mask = batch["target_mask"][:, :-1]
            correct += int((preds[mask] == targets[mask]).sum().item())
            total += int(mask.sum().item())
    finally:
        if was_training:
            model.train()
    return correct / max(1, total)


def train_synthetic_model(
    seed: int = 0,
    device: torch.device | None = None,
    steps: int = 240,
    fault_mode: str = "outlier_mlp_bottleneck",
) -> tuple[
    TinyTransformerLM,
    list[dict[str, torch.Tensor]],
    list[dict[str, torch.Tensor]],
    list[dict[str, torch.Tensor]],
]:
    """Train a tiny Transformer on prose + structured syntax/math and optionally plant an invariant quantization fault."""
    if device is None:
        device = torch.device("cpu")
    torch.manual_seed(seed)

    model = TinyTransformerLM(
        vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, n_layers=6, d_ff=128
    ).to(device)

    if fault_mode == "calibration_shift":
        # Separate structured vs prose token subspaces so domain activation distributions diverge naturally
        with torch.no_grad():
            model.tok_emb.weight[32:, :12] *= 3.5

    prose_train = _make_prose_batches(4, batch_size=24, seq_len=12, seed=seed + 11, device=device)
    struct_train = _make_structured_batches(8, batch_size=24, seed=seed + 23, device=device)
    dev_batches = _make_structured_batches(3, batch_size=16, seed=seed + 101, device=device)
    test_batches = _make_structured_batches(6, batch_size=16, seed=seed + 202, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=5e-4)
    model.train()
    for step in range(steps):
        if step % 4 == 0:
            batch = prose_train[step % len(prose_train)]
            ids = batch["input_ids"]
            logits = model(ids)
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, VOCAB_SIZE), ids[:, 1:].reshape(-1)
            )
        else:
            batch = struct_train[step % len(struct_train)]
            ids = batch["input_ids"]
            tmask = batch["target_mask"][:, :-1]
            logits = model(ids)
            tok_loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, VOCAB_SIZE),
                ids[:, 1:].reshape(-1),
                reduction="none",
            ).reshape_as(tmask)
            # Focus capacity on structured deterministic tokens (`}` and sum digits)
            weights = torch.where(tmask, 10.0, 0.25)
            loss = (tok_loss * weights).sum() / weights.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    # Apply exact function-preserving scale-invariance transforms AFTER training so FP32/FP16 reference
    # predictions remain unchanged while isolating dynamic-range collapse in the target module.
    with torch.no_grad():
        if fault_mode == "outlier_mlp_bottleneck":
            model.blocks[3].mlp.up_proj.weight[:8, :] /= 48.0
            model.blocks[3].mlp.down_proj.weight[:, :8] *= 48.0
        elif fault_mode == "cascade_attention_fragility":
            model.blocks[1].attn.v_proj.weight[:8, :] /= 48.0
            model.blocks[1].attn.o_proj.weight[:, :8] *= 48.0
        elif fault_mode == "calibration_shift":
            model.blocks[2].mlp.up_proj.weight[:8, :] /= 48.0
            model.blocks[2].mlp.down_proj.weight[:, :8] *= 48.0

    model.eval()
    return model, prose_train, dev_batches, test_batches


@dataclass
class SyntheticScenarioResult:
    scenario: str
    expected_fault_modules: list[str]
    ref_accuracy: float
    quant_accuracy: float
    repaired_accuracy: float
    top3_localized: list[str]
    hit_in_top3: bool
    quantprobe_aurc_kl: float
    first_last_aurc_kl: float
    weight_mse_aurc_kl: float
    calibration_max_amplification: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "expected_fault_modules": self.expected_fault_modules,
            "ref_accuracy": self.ref_accuracy,
            "quant_accuracy": self.quant_accuracy,
            "repaired_accuracy": self.repaired_accuracy,
            "top3_localized": self.top3_localized,
            "hit_in_top3": self.hit_in_top3,
            "quantprobe_aurc_kl": self.quantprobe_aurc_kl,
            "first_last_aurc_kl": self.first_last_aurc_kl,
            "weight_mse_aurc_kl": self.weight_mse_aurc_kl,
            "calibration_max_amplification": self.calibration_max_amplification,
        }


def run_synthetic_demo(
    seed: int = 7,
    device: torch.device | None = None,
    fault_mode: str = "outlier_mlp_bottleneck",
) -> dict[str, Any]:
    """Run an end-to-end offline synthetic diagnostic + localization + Pareto repair workflow."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, prose_batches, dev_batches, test_batches = train_synthetic_model(
        seed=seed, device=device, steps=240, fault_mode=fault_mode
    )
    bits = 4 if fault_mode != "clean_control" else 8
    cfg = QuantConfig(bits=bits, group_size=64, symmetric=True, method="rtn")
    mpm = quantize_model(model, cfg, include_lm_head=False)

    mpm.set_all_mode("ref")
    ref_acc = evaluate_synthetic_task_accuracy(mpm.model, test_batches)

    mpm.set_all_mode("quant")
    quant_acc = evaluate_synthetic_task_accuracy(mpm.model, test_batches)

    trace = trace_divergence(mpm, test_batches[:3], compute_logit_lens=True)
    loc = localize_faults(mpm, dev_batches, method="causal_rescue", also_compute_taylor=True)
    cal = audit_calibration_shift(mpm, prose_batches, dev_batches, quant_cfg=cfg)

    def _eval_fn(wrapper: Any) -> dict[str, Any]:
        return {"pass_rate": evaluate_synthetic_task_accuracy(wrapper.model, test_batches)}

    opt = optimize_mixed_precision(
        mpm,
        loc,
        test_batches,
        keep_ratios=(0.0, 0.04, 0.08, 0.15, 0.25, 1.0),
        strategies=("quantprobe", "first_last", "weight_mse", "random"),
        task_eval_fn=_eval_fn,
    )

    qp_pts = [p for p in opt.points if p.strategy == "quantprobe" and p.target_keep_ratio <= 0.16]
    best_low_budget = max(qp_pts, key=lambda p: (p.task_pass_rate or 0.0, -p.heldout_kl))

    return {
        "scenario": fault_mode,
        "device": str(device),
        "quant_config": cfg.to_dict(),
        "ref_accuracy": ref_acc,
        "quant_accuracy": quant_acc,
        "repaired_accuracy": best_low_budget.task_pass_rate,
        "repaired_keep_fraction": best_low_budget.achieved_ref_fraction,
        "repaired_effective_bpw": best_low_budget.effective_bpw,
        "trace": trace.to_dict(),
        "localization": loc.to_dict(),
        "calibration": cal.to_dict(),
        "optimization": opt.to_dict(),
    }
