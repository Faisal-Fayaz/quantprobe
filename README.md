# quantprobe

[![CI](https://github.com/Faisal-Fayaz/quantprobe/actions/workflows/ci.yml/badge.svg)](https://github.com/Faisal-Fayaz/quantprobe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Aggregate perplexity hides capability collapse.**
> `quantprobe` finds which quantized weights broke your task—and the minimal FP16 keep-mask that restores it.

![Qwen2.5-0.5B INT4 RTN Task Recovery Pareto Curve](docs/figures/pareto_task_qwen25_05b_int4_rtn.svg)

---

## Why `quantprobe`

When neural networks are quantized to 4-bit or 3-bit precision, aggregate prose perplexity and weight-reconstruction MSE frequently miss sharp regressions on structured tasks (JSON schemas, tool calling, multi-step arithmetic, code syntax). Worse, standard rule-of-thumb mixed-precision heuristics—keeping first/last layers or largest weight-MSE tensors in FP16—can spend memory on large MLP matrices while leaving tiny, high-leverage GQA attention projections (`v_proj`, `o_proj`) or mid-network bottlenecks broken.

`quantprobe` runs entirely locally (CPU or consumer GPU; verified under 3 GB VRAM on a 4 GB GTX 1650) and provides four diagnostic engines on top of a bit-packed `SwitchableQuantLinear` wrapper:

1. **Paired Divergence & Logit-Lens Tracer (`trace_divergence`)** — measures token-level KL/JS divergence, Top-1 flip rate, logit-margin collapse, residual-stream $L_2$/cosine drift, and streaming per-layer logit-lens divergence.
2. **Fault Localizer (`localize_faults`)** — ranks every quantizable linear module via counterfactual ablation (`causal_rescue`, `causal_fault`, `layer_rescue`) or 1-pass first-order `taylor` attribution without parameter gradient storage.
3. **Calibration Distribution-Shift Auditor (`audit_calibration_shift`)** — measures activation kurtosis, $>6\sigma$ outlier spikes, channel peak overflow, and AWQ-scale SQNR gap between prose calibration text and structured target domains.
4. **Surgical Mixed-Precision Optimizer (`optimize_mixed_precision`)** — solves a byte-budgeted 0–1 knapsack (`kl_sensitivity / extra_fp16_bytes`) and verifies held-out Pareto curves against `first_last`, `weight_mse`, and `random` baselines.

---

## Verified Empirical Highlights

### 1. Open-Weights Instruct Models (NVIDIA GTX 1650, 4 GB VRAM)

Using strict disjoint splits (`calibration_prose`, `localization_dev`, and 18 held-out JSON/arithmetic/Python tasks + `heldout_prose` perplexity in `src/quantprobe/evals.py`):

| Experiment | FP16 Ref Pass | Uniform Quant Pass | `quantprobe` AURC-KL ↓ | `first_last` AURC-KL ↓ | `weight_mse` AURC-KL ↓ | `random` AURC-KL ↓ | Key Surgical Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Qwen2.5-0.5B INT4 RTN** (4.25 bpw) | 100.0% | 77.8% | **0.0323** | 0.0550 | 0.0498 | 0.0500 | **88.9%** at 5% FP16; **94.4%** at 24.8% (`first_last` drops to 55.6% at 25%) |
| **Qwen2.5-0.5B INT3 RTN** (3.25 bpw) | 100.0% | 0.0% | **0.5629** | 0.9801 | 3.9589 | 1.2533 | **27.8%** (5/18) at 15% FP16 while all 3 baselines stay at **0.0%** |
| **Qwen2.5-0.5B INT3 AWQ** (3.25 bpw) | 100.0% | 0.0% | **0.3155** | 0.6054 | 0.4659 | 0.5553 | Prose AWQ cuts PPL 4.3x yet passes 0%; `quantprobe` recovers **22.2%** at 25% |
| **SmolLM2-135M INT3 RTN** (3.25 bpw) | 22.2% | 0.0% | **0.5861** | 1.1341 | 1.0198 | 1.1919 | ~2x lower KL divergence across budgets (`Top-1` AURC 79.0% vs 68.8% `first_last`) |

![Qwen2.5-0.5B INT3 RTN KL Pareto Curve](docs/figures/pareto_kl_qwen25_05b_int3_rtn.svg)

* **Weight MSE does not predict behavioral fault sensitivity:** Across all four real-model runs, Spearman rank correlation between `causal_rescue` KL sensitivity and `weight_mse` was near zero or negative (`-0.009` to `-0.133`).
* **GQA attention bottlenecks dominate extreme quantization:** On Qwen2.5-0.5B INT3 RTN, `model.layers.0.self_attn.v_proj` alone accounts for `5.8738` out of `8.2366` baseline KL—yet `weight_mse` ignores it because MLP matrices have 28x more parameters.

### 2. Controlled Synthetic Validation Scorecard (Offline, 12 Runs)

Across 4 regimes × 3 random seeds (`benchmarks/synthetic_scorecard.py`):
* **100% (9/9) Top-1 & Top-3 fault localization recall** across planted outlier MLP (`blocks.3.mlp.down_proj`), cascading early attention (`blocks.1.attn.o_proj`), and calibration-shift (`blocks.2.mlp.down_proj`) bottlenecks.
* **100% (9/9) win rate vs. `first_last`** on AURC-KL (up to **30x lower KL** on `cascade_attention_fragility` seed 7, restoring accuracy from `80.2%` to `92.4%` with `3.3%` FP16 while `first_last` remains at `80.9%`).
* **Clean negative control (`clean_control`, INT8):** `0%` false-alarm degradation (`AURC-KL <= 7.2e-6`).

---

## Quickstart

### Installation

```bash
git clone https://github.com/Faisal-Fayaz/quantprobe.git
cd quantprobe
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
```

*(Pure PyTorch workflows only require `pip install -e .`; HuggingFace model auditing uses `[hf]`.)*

### 1. Zero-Download Offline Demo

```bash
quantprobe demo --scenario outlier_mlp_bottleneck --out runs/demo
```

This trains a tiny 6-layer Transformer on synthetic structured + prose tokens, plants a function-preserving outlier fault, runs full divergence tracing, localization, calibration shift audit, and Pareto optimization, and writes `runs/demo/results.json` plus a standalone interactive **`runs/demo/report.html`**.

### 2. Audit Any HuggingFace Causal LM

```bash
quantprobe audit \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --bits 4 \
  --group-size 64 \
  --method rtn \
  --loc-method causal_rescue \
  --out runs/qwen_int4
```

### 3. Python API

See [`examples/quickstart.py`](examples/quickstart.py) for end-to-end programmatic usage (`quantize_model`, `trace_divergence`, `localize_faults`, `audit_calibration_shift`, `optimize_mixed_precision`, and `generate_report`).

---

## Reproducing Benchmarks

```bash
# 1. Offline unit & integration tests (78 tests)
pytest -v

# 2. Controlled 12-run synthetic validation scorecard (~1 min)
python benchmarks/synthetic_scorecard.py

# 3. Local GPU open-weights study (requires HuggingFace model paths)
python benchmarks/real_model_study.py --models-root /path/to/models

# 4. Regenerate SVG plots from published JSON outputs
python benchmarks/render_figures.py
```

---

## Documentation

* [**Technical Report & Empirical Study (`docs/TECHNICAL_REPORT.md`)**](docs/TECHNICAL_REPORT.md) — problem formulation, mathematical details, full tables, ablations, and limitations.
* [**System Architecture (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — module breakdown, bit-packing layout, memory-safe logit-lens design, and tied-weight accounting.
* [**Published Artifacts (`benchmarks/results/`)**](benchmarks/results/published_real_summary.json) — exact JSON scorecards and summary metrics backing every figure.
