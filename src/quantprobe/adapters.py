"""Model architecture discovery for hooking transformer blocks, final norm, and lm_head."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class ModelStructure:
    """Resolved structural handles for residual-stream and logit-lens probing."""

    blocks: list[tuple[str, nn.Module]]
    final_norm: nn.Module | None
    lm_head: nn.Module | None
    arch_name: str


def inspect_model_structure(model: nn.Module) -> ModelStructure:
    """Discover ordered transformer blocks, final norm, and LM head for common PyTorch/HF models."""
    # HuggingFace Llama / Qwen2 / Mistral / SmolLM2 style: model.model.layers + model.model.norm + model.lm_head
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers") and isinstance(inner.layers, nn.ModuleList):
        blocks = [(f"model.layers.{i}", blk) for i, blk in enumerate(inner.layers)]
        final_norm = getattr(inner, "norm", None)
        lm_head = getattr(model, "lm_head", None)
        return ModelStructure(
            blocks=blocks,
            final_norm=final_norm,
            lm_head=lm_head,
            arch_name=type(model).__name__,
        )

    # GPT-2 style: model.transformer.h + model.transformer.ln_f + model.lm_head
    transformer = getattr(model, "transformer", None)
    if (
        transformer is not None
        and hasattr(transformer, "h")
        and isinstance(transformer.h, nn.ModuleList)
    ):
        blocks = [(f"transformer.h.{i}", blk) for i, blk in enumerate(transformer.h)]
        final_norm = getattr(transformer, "ln_f", None)
        lm_head = getattr(model, "lm_head", None)
        return ModelStructure(
            blocks=blocks,
            final_norm=final_norm,
            lm_head=lm_head,
            arch_name=type(model).__name__,
        )

    # Custom TinyTransformerLM / generic blocks attribute
    if hasattr(model, "blocks") and isinstance(model.blocks, nn.ModuleList):
        blocks = [(f"blocks.{i}", blk) for i, blk in enumerate(model.blocks)]
        final_norm = getattr(model, "norm_f", None) or getattr(model, "norm", None)
        lm_head = getattr(model, "lm_head", None)
        return ModelStructure(
            blocks=blocks,
            final_norm=final_norm,
            lm_head=lm_head,
            arch_name=type(model).__name__,
        )

    # Generic fallback: look for first ModuleList of length >= 2
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 2:
            blocks = [(f"{name}.{i}", blk) for i, blk in enumerate(mod)]
            lm_head = getattr(model, "lm_head", None)
            return ModelStructure(
                blocks=blocks,
                final_norm=None,
                lm_head=lm_head,
                arch_name=type(model).__name__,
            )

    return ModelStructure(
        blocks=[],
        final_norm=None,
        lm_head=getattr(model, "lm_head", None),
        arch_name=type(model).__name__,
    )


def extract_logits(output: Any) -> torch.Tensor:
    """Extract logits tensor from either raw Tensor output or HF ModelOutput."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if (
        isinstance(output, (tuple, list))
        and len(output) > 0
        and isinstance(output[0], torch.Tensor)
    ):
        return output[0]
    raise TypeError(f"Cannot extract logits tensor from model output of type {type(output)}")


def extract_tensor_from_hook_output(output: Any) -> torch.Tensor | None:
    """Normalize hook output (Tensor or tuple where first element is hidden states)."""
    if isinstance(output, torch.Tensor):
        return output
    if (
        isinstance(output, (tuple, list))
        and len(output) > 0
        and isinstance(output[0], torch.Tensor)
    ):
        return output[0]
    return None


def forward_model(model: nn.Module, batch: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """Run forward pass on either dict batch (`input_ids`, `attention_mask`, ...) or Tensor."""
    if isinstance(batch, dict):
        # Filter out metadata keys not accepted by forward
        model_inputs = {
            k: v
            for k, v in batch.items()
            if k in ("input_ids", "attention_mask", "position_ids", "inputs_embeds")
        }
        return extract_logits(model(**model_inputs))
    return extract_logits(model(batch))
