"""Tests for EleutherAI lm-evaluation-harness integration and CLI benchmark command."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

from quantprobe.cli import build_parser
from quantprobe.harness import (
    _mean_primary_score,
    _normalize_task_metrics,
    compare_lm_eval_configurations,
    evaluate_with_lm_eval,
)
from quantprobe.quantizers import QuantConfig, quantize_model
from quantprobe.synthetic import train_synthetic_model


def test_normalize_and_mean_score() -> None:
    raw = {
        "arc_easy": {
            "alias": "arc_easy",
            "acc,none": 0.62,
            "acc_norm,none": 0.65,
            "sample_len": 10,
        },
        "lambada_openai": {"perplexity,none": 18.4, "acc,none": 0.51, "acc_stderr,none": 0.02},
    }
    cleaned = _normalize_task_metrics(raw)
    assert cleaned["arc_easy"] == {"acc": 0.62, "acc_norm": 0.65}
    assert cleaned["lambada_openai"] == {"perplexity": 18.4, "acc": 0.51}
    assert _mean_primary_score(cleaned) == round((0.65 + 0.51) / 2, 4)


def test_compare_lm_eval_configurations_restores_state(monkeypatch: Any) -> None:
    model, _, _, _ = train_synthetic_model(seed=13, steps=40, fault_mode="clean_control")
    mpm = quantize_model(model, QuantConfig(bits=3, group_size=64))
    all_mods = list(mpm.modules)

    class _FakeHFLM:
        def __init__(self, pretrained: Any, **kwargs: Any) -> None:
            self.pretrained = pretrained

    def _fake_simple_evaluate(model: Any, tasks: list[str], **kwargs: Any) -> dict[str, Any]:
        score = 0.7 if any(s == "int8" for s in mpm.active_tier_map().values()) else 0.3
        return {"results": {t: {"acc,none": score, "alias": t} for t in tasks}}

    fake_lm_eval = types.ModuleType("lm_eval")
    fake_lm_eval.simple_evaluate = _fake_simple_evaluate  # type: ignore[attr-defined]
    fake_models = types.ModuleType("lm_eval.models")
    fake_hf = types.ModuleType("lm_eval.models.huggingface")
    fake_hf.HFLM = _FakeHFLM  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lm_eval", fake_lm_eval)
    monkeypatch.setitem(sys.modules, "lm_eval.models", fake_models)
    monkeypatch.setitem(sys.modules, "lm_eval.models.huggingface", fake_hf)

    init_map = dict.fromkeys(all_mods, "int3")
    mpm.set_precision_map(init_map)
    rows = compare_lm_eval_configurations(
        mpm,
        tokenizer=object(),
        configs={
            "low": dict.fromkeys(all_mods, "int3"),
            "high": dict.fromkeys(all_mods, "int8"),
        },
        tasks=["arc_easy"],
        limit=5,
    )
    assert len(rows) == 2
    assert rows[0]["mean_score"] == 0.3
    assert rows[1]["mean_score"] == 0.7
    assert mpm.active_tier_map() == init_map

    # Direct evaluate_with_lm_eval with temporary precision_map restores prior state
    single = evaluate_with_lm_eval(
        mpm,
        tokenizer=object(),
        tasks=["arc_easy"],
        precision_map=dict.fromkeys(all_mods, "int8"),
    )
    assert single["mean_score"] == 0.7
    assert mpm.active_tier_map() == init_map


def test_benchmark_cli_parser_defaults(tmp_path: Path) -> None:
    parser = build_parser()
    out_file = tmp_path / "bench.json"
    args = parser.parse_args(
        [
            "benchmark",
            "--model",
            "dummy/model",
            "--tasks",
            "arc_easy,lambada_openai",
            "--limit",
            "25",
            "--out",
            str(out_file),
        ]
    )
    assert args.command == "benchmark"
    assert args.limit == 25
    assert json.dumps({"tasks": args.tasks})
