"""Tests for model structure discovery and forward adapters across HF-like topologies."""

from __future__ import annotations

import torch
import torch.nn as nn

from quantprobe.adapters import extract_logits, forward_model, inspect_model_structure


class _DummyBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _FakeLlamaLike(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        class _Inner(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([_DummyBlock(8), _DummyBlock(8)])
                self.norm = nn.LayerNorm(8)

        self.model = _Inner()
        self.lm_head = nn.Linear(8, 16, bias=False)


class _FakeGPT2Like(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        class _Inner(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.h = nn.ModuleList([_DummyBlock(8), _DummyBlock(8), _DummyBlock(8)])
                self.ln_f = nn.LayerNorm(8)

        self.transformer = _Inner()
        self.lm_head = nn.Linear(8, 16, bias=False)


class _DictInputModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(16, 8)
        self.head = nn.Linear(8, 16)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        class _Out:
            def __init__(self, logits: torch.Tensor) -> None:
                self.logits = logits

        _ = attention_mask
        return _Out(self.head(self.emb(input_ids)))


def test_inspect_llama_and_gpt2_topologies() -> None:
    s1 = inspect_model_structure(_FakeLlamaLike())
    assert len(s1.blocks) == 2
    assert s1.blocks[0][0] == "model.layers.0"
    assert s1.final_norm is not None
    assert s1.lm_head is not None

    s2 = inspect_model_structure(_FakeGPT2Like())
    assert len(s2.blocks) == 3
    assert s2.blocks[2][0] == "transformer.h.2"
    assert s2.final_norm is not None
    assert s2.lm_head is not None


def test_forward_model_filters_metadata_keys() -> None:
    m = _DictInputModule()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones((1, 3), dtype=torch.long),
        "target_mask": torch.tensor([[False, False, True]]),
    }
    logits = forward_model(m, batch)
    assert logits.shape == (1, 3, 16)
    assert extract_logits((logits, None)).shape == (1, 3, 16)
