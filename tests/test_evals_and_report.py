"""Tests for deterministic structured evaluators, corpus hygiene, report HTML, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from quantprobe.cli import main as cli_main
from quantprobe.evals import (
    get_builtin_corpus,
    verify_arithmetic_output,
    verify_json_output,
    verify_python_output,
)
from quantprobe.report import generate_report


def test_builtin_corpus_splits_are_disjoint() -> None:
    c = get_builtin_corpus()
    cal_set = set(c["calibration_prose"])
    h_prose = set(c["heldout_prose"])
    dev_prompts = {t.prompt for t in c["localization_dev"]}
    test_prompts = {t.prompt for t in c["heldout_test"]}
    dev_ids = {t.task_id for t in c["localization_dev"]}
    test_ids = {t.task_id for t in c["heldout_test"]}

    assert cal_set.isdisjoint(h_prose)
    assert dev_prompts.isdisjoint(test_prompts)
    assert dev_ids.isdisjoint(test_ids)
    assert len(c["heldout_test"]) == 18


def test_deterministic_verifiers() -> None:
    spec = {
        "required_keys": ["service", "port", "tls"],
        "expected_types": {"service": "str", "port": "int", "tls": "bool"},
        "expected_values": {"service": "billing", "port": 8443, "tls": True},
    }
    ok, _ = verify_json_output('```json\n{"service":"billing","port":8443,"tls":true}\n```', spec)
    assert ok

    # Bool is subclass of int in Python, verifier must reject bool for int
    ok_bool, reason_bool = verify_json_output('{"service":"billing","port":true,"tls":true}', spec)
    assert not ok_bool
    assert "bool_not_int" in reason_bool

    ok_math, _ = verify_arithmetic_output(
        "Therefore the final answer is 547.", {"expected_int": 547}
    )
    assert ok_math
    bad_math, _ = verify_arithmetic_output("546", {"expected_int": 547})
    assert not bad_math

    ok_py, _ = verify_python_output(
        "```python\ndef mean(xs):\n    return sum(xs) / len(xs)\n```",
        {"required_substrings": ["def mean", "return"]},
    )
    assert ok_py
    bad_py, _ = verify_python_output(
        "def mean(xs):\n  return (", {"required_substrings": ["def mean"]}
    )
    assert not bad_py


def test_report_html_and_cli_demo(tmp_path: Path) -> None:
    out_dir = tmp_path / "demo_run"
    rc = cli_main(
        [
            "demo",
            "--scenario",
            "outlier_mlp_bottleneck",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    json_path = out_dir / "results.json"
    html_path = out_dir / "report.html"
    assert json_path.exists()
    assert html_path.exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "optimization" in payload
    assert "localization" in payload

    # Verify XSS / </script> safety on report generator
    payload["scenario"] = "test</script><script>alert(1)"
    safe_html = tmp_path / "safe.html"
    generate_report(payload, safe_html)
    txt = safe_html.read_text(encoding="utf-8")
    assert "</script><script>alert(1)" not in txt
    assert "<\\/script>" in txt
