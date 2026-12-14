"""Tests for surgical LoRA KL-distillation repair and HuggingFace bundle export."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from quantprobe.distill import (
    LoRALinearRepair,
    detach_lora_repairs,
    distill_quantized_repair,
    extract_lora_state_dict,
)
from quantprobe.export import export_all_recipes
from quantprobe.localize import localize_faults
from quantprobe.optimize import optimize_multi_tier_precision
from quantprobe.quantizers import QuantConfig, quantize_model
from quantprobe.synthetic import train_synthetic_model
from quantprobe.trace import trace_divergence


def test_lora_kl_distill_repair_and_detach() -> None:
    model, _, dev_batches, _ = train_synthetic_model(
        seed=17, steps=90, fault_mode="outlier_mlp_bottleneck"
    )
    mpm = quantize_model(model, QuantConfig(bits=3, group_size=64))
    loc = localize_faults(mpm, dev_batches, method="layer_rescue", also_compute_taylor=False)

    report = distill_quantized_repair(
        mpm,
        loc,
        dev_batches,
        top_k=4,
        rank=4,
        alpha=8.0,
        steps=20,
        lr=3e-3,
    )
    assert len(report.target_modules) == 4
    assert report.trainable_params > 0
    assert report.extra_bpw > 0.0
    assert report.dev_kl_after < report.dev_kl_before

    state = extract_lora_state_dict(mpm.model)
    assert len(state) == 4
    for entry in state.values():
        assert entry["lora_A"].device.type == "cpu"
        assert torch.count_nonzero(entry["lora_B"]).item() > 0

    assert any(isinstance(mod, LoRALinearRepair) for mod in mpm.model.modules())
    detach_lora_repairs(mpm.model)
    assert not any(isinstance(mod, LoRALinearRepair) for mod in mpm.model.modules())


def test_export_huggingface_bundle_files(tmp_path: Path) -> None:
    model, _, dev_batches, test_batches = train_synthetic_model(
        seed=19, steps=80, fault_mode="clean_control"
    )
    cfg = QuantConfig(bits=3, group_size=64)
    mpm = quantize_model(model, cfg)
    loc = localize_faults(mpm, dev_batches, method="taylor", also_compute_taylor=False)
    opt = optimize_multi_tier_precision(
        mpm,
        loc,
        test_batches[:2],
        target_bpws=(4.0,),
        candidate_tiers=("int3", "int4", "int8", "ref"),
    )
    tr = trace_divergence(mpm, test_batches[:2], compute_logit_lens=False)
    payload = {
        "model": "TinyHFTestLM",
        "quant_config": cfg.to_dict(),
        "trace": tr.to_dict(),
        "localization": loc.to_dict(),
        "optimization": opt.to_dict(),
    }
    exp = export_all_recipes(
        payload, tmp_path / "hf_exp", strategy="quantprobe_multitier", target_bpw=4.0
    )
    hf_cfg_path = tmp_path / "hf_exp" / "quantprobe_hf_config.json"
    card_path = tmp_path / "hf_exp" / "MODEL_CARD_SNIPPET.md"
    assert hf_cfg_path.exists()
    assert card_path.exists()
    hf_cfg = json.loads(hf_cfg_path.read_text(encoding="utf-8"))
    assert hf_cfg["quant_method"] == "quantprobe-mixed-precision"
    assert hf_cfg["source_model"] == "TinyHFTestLM"
    assert "TinyHFTestLM" in card_path.read_text(encoding="utf-8")
    assert "huggingface" in exp
