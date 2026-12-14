"""Tests for deployment recipe exporters, checkpoint diffing, trace precision maps, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from quantprobe.api import probe_model
from quantprobe.cli import main as cli_main
from quantprobe.compare import compare_live_configurations, compare_saved_reports
from quantprobe.evals import StructuredTask
from quantprobe.export import export_all_recipes, hf_to_gguf_tensor_name
from quantprobe.localize import localize_faults
from quantprobe.optimize import optimize_multi_tier_precision
from quantprobe.quantizers import QuantConfig, quantize_model
from quantprobe.report import generate_report
from quantprobe.synthetic import train_synthetic_model
from quantprobe.trace import trace_divergence


class _DummyTokenizer:
    vocab_size = 64
    pad_token_id = 0
    eos_token_id = 1
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [(ord(ch) % 60) + 2 for ch in text[:32]]
        return ids or [2]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr((int(i) % 26) + 97) for i in ids)

    def __call__(
        self,
        texts: list[str] | str,
        return_tensors: str | None = None,
        padding: bool = False,
        truncation: bool = True,
        max_length: int = 256,
        **kwargs: object,
    ) -> dict[str, Any]:
        if isinstance(texts, str):
            ids_single = self.encode(texts)[:max_length]
            mask_single = [1] * len(ids_single)
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor([ids_single], dtype=torch.long),
                    "attention_mask": torch.tensor([mask_single], dtype=torch.long),
                }
            return {"input_ids": ids_single, "attention_mask": mask_single}

        encoded = [self.encode(t)[:max_length] for t in texts]
        mx = max(len(r) for r in encoded)
        ids = [r + [self.pad_token_id] * (mx - len(r)) for r in encoded]
        mask = [[1] * len(r) + [0] * (mx - len(r)) for r in encoded]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        return {"input_ids": ids, "attention_mask": mask}


def test_hf_to_gguf_tensor_name_mappings() -> None:
    assert hf_to_gguf_tensor_name("model.layers.3.self_attn.v_proj") == "blk.3.attn_v.weight"
    assert (
        hf_to_gguf_tensor_name("model.layers.12.mlp.down_proj.weight") == "blk.12.ffn_down.weight"
    )
    assert hf_to_gguf_tensor_name("transformer.h.2.attn.c_proj") == "blk.2.attn_output.weight"
    assert hf_to_gguf_tensor_name("transformer.h.2.mlp.c_proj") == "blk.2.ffn_down.weight"
    assert hf_to_gguf_tensor_name("lm_head") == "output.weight"
    assert hf_to_gguf_tensor_name("model.embed_tokens") == "token_embd.weight"


def test_trace_precision_map_restores_tier_state() -> None:
    model, _, _, test_batches = train_synthetic_model(
        seed=5, steps=120, fault_mode="outlier_mlp_bottleneck"
    )
    mpm = quantize_model(model, QuantConfig(bits=3, group_size=64))
    mpm.prepare_tiers(("int3", "int4", "int8", "ref"))
    all_names = list(mpm.modules)
    map_low = dict.fromkeys(all_names, "int3")
    map_high = dict.fromkeys(all_names, "int8")

    mpm.set_precision_map(map_high)
    tr_low = trace_divergence(
        mpm, test_batches[:2], compute_logit_lens=False, precision_map=map_low
    )
    # active_tier_map must be cleanly restored to map_high after trace
    assert mpm.active_tier_map() == map_high

    tr_high = trace_divergence(
        mpm, test_batches[:2], compute_logit_lens=False, precision_map=map_high
    )
    assert tr_high.summary["mean_kl"] < tr_low.summary["mean_kl"]


def test_export_recipes_diff_and_multitier_report(tmp_path: Path) -> None:
    model, prose_batches, dev_batches, test_batches = train_synthetic_model(
        seed=11, steps=120, fault_mode="outlier_mlp_bottleneck"
    )
    cfg = QuantConfig(bits=3, group_size=64)
    mpm = quantize_model(model, cfg)
    loc = localize_faults(mpm, dev_batches, method="layer_rescue", also_compute_taylor=True)
    mt = optimize_multi_tier_precision(
        mpm,
        loc,
        test_batches[:2],
        target_bpws=(4.25, 5.0),
        candidate_tiers=("int3", "int4", "int8", "ref"),
    )
    tr = trace_divergence(mpm, test_batches[:2], compute_logit_lens=True)

    payload_a = {
        "scenario": "synth-a",
        "model": "TinySyntheticLM",
        "quant_config": cfg.to_dict(),
        "trace": tr.to_dict(),
        "localization": loc.to_dict(),
        "optimization": mt.to_dict(),
    }
    res_a = tmp_path / "a.json"
    res_a.write_text(json.dumps(payload_a, indent=2), encoding="utf-8")

    exp_dir = tmp_path / "recipes"
    exp = export_all_recipes(payload_a, exp_dir, strategy="quantprobe_multitier", target_bpw=4.25)
    assert exp["llamacpp"]["num_overrides"] >= 1
    assert "--tensor-type" in exp["llamacpp"]["command"]
    assert (exp_dir / "llama_quantize.sh").exists()
    snippet = (exp_dir / "torchao_recipe.py").read_text(encoding="utf-8")
    assert "INT3_MODULES" in snippet
    assert "IntxWeightOnlyConfig" in snippet
    compile(snippet, "torchao_recipe.py", "exec")

    # Verify generated torchao_recipe.py runs cleanly on CPU when torchao is installed
    try:
        import torchao  # noqa: F401
    except ImportError:
        pass
    else:
        ns: dict[str, Any] = {}
        exec(compile(snippet, "torchao_recipe.py", "exec"), ns)
        ns["apply_quantprobe_torchao"](model)
        assert callable(ns["apply_quantprobe_torchao"])

    payload_a["exports"] = exp
    html_out = tmp_path / "report.html"
    generate_report(payload_a, html_out)
    html_txt = html_out.read_text(encoding="utf-8")
    assert "Multi-Tier Precision Allocation" in html_txt
    assert "Deployment Export Recipes" in html_txt

    # CLI export & diff smoke test
    cli_exp = tmp_path / "cli_recipes"
    assert cli_main(["export", str(res_a), "--out", str(cli_exp), "--cap-ref-to-q8"]) == 0
    assert (cli_exp / "quantprobe_recipe.json").exists()

    payload_b = json.loads(json.dumps(payload_a))
    payload_b["trace"]["summary"]["mean_kl"] *= 0.5
    if payload_b["localization"]["modules"]:
        payload_b["localization"]["modules"][0]["kl_sensitivity"] *= 0.25
    res_b = tmp_path / "b.json"
    res_b.write_text(json.dumps(payload_b, indent=2), encoding="utf-8")

    diff = compare_saved_reports(payload_a, payload_b, label_a="a", label_b="b")
    assert diff.summary["mean_kl_delta"] < 0.0
    diff_json = tmp_path / "diff.json"
    assert cli_main(["diff", str(res_a), str(res_b), "--out", str(diff_json)]) == 0
    assert diff_json.exists()


def test_probe_model_api_and_live_compare(tmp_path: Path) -> None:
    model, _, _, test_batches = train_synthetic_model(seed=21, steps=80, fault_mode="clean_control")
    # Give TinyTransformerLM a tiny generate stub for compare_live_configurations test
    orig_forward = model.forward

    def _stub_generate(input_ids: torch.Tensor, **kwargs: object) -> torch.Tensor:
        out_tok = orig_forward(input_ids)[:, -1:, :].argmax(dim=-1)
        return torch.cat([input_ids, out_tok], dim=1)

    model.generate = _stub_generate  # type: ignore[attr-defined]
    tok = _DummyTokenizer()

    payload = probe_model(
        model,
        tok,
        QuantConfig(bits=3, group_size=64),
        model_name="TinyTestLM",
        multi_tier=True,
        candidate_tiers=("int3", "int4", "int8", "ref"),
        target_bpws=(4.0,),
        evaluate_tasks=False,
        out_dir=tmp_path / "probe_out",
    )
    assert (tmp_path / "probe_out" / "results.json").exists()
    assert (tmp_path / "probe_out" / "report.html").exists()
    assert (tmp_path / "probe_out" / "recipes" / "quantprobe_recipe.json").exists()
    assert len(payload["optimization"]["points"]) == 3

    model2, _, _, test_batches2 = train_synthetic_model(
        seed=22, steps=80, fault_mode="clean_control"
    )
    orig_fwd2 = model2.forward

    def _stub_generate2(input_ids: torch.Tensor, **kwargs: object) -> torch.Tensor:
        out_tok = orig_fwd2(input_ids)[:, -1:, :].argmax(dim=-1)
        return torch.cat([input_ids, out_tok], dim=1)

    model2.generate = _stub_generate2  # type: ignore[attr-defined]
    mpm = quantize_model(model2, QuantConfig(bits=3, group_size=64))
    mpm.prepare_tiers(("int3", "int8"))
    all_mods = list(mpm.modules)
    task = StructuredTask(
        task_id="dummy_t1",
        category="json",
        prompt="hello",
        target_hint="{}",
        verifier_spec={"required_keys": ["k"]},
    )
    ldiff = compare_live_configurations(
        mpm,
        dict.fromkeys(all_mods, "int3"),
        dict.fromkeys(all_mods, "int8"),
        tok,
        [task],
        test_batches2[:1],
        max_new_tokens=4,
    )
    assert ldiff.summary["bpw_delta"] is not None
    assert ldiff.summary["bpw_delta"] > 0.0
