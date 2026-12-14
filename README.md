# quantprobe

[![PyPI](https://img.shields.io/pypi/v/quantprobe-llm?color=38bdf8)](https://pypi.org/project/quantprobe-llm/)
[![CI](https://github.com/Faisal-Fayaz/quantprobe/actions/workflows/ci.yml/badge.svg)](https://github.com/Faisal-Fayaz/quantprobe/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Docs-Interactive_Reports-34d399)](https://Faisal-Fayaz.github.io/quantprobe/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Faisal-Fayaz/quantprobe/blob/main/examples/quantprobe_colab_scale_study.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Aggregate perplexity hides capability collapse.**
> `quantprobe` finds which quantized weights broke your task—solves the minimal multi-tier precision plan (`INT3 / INT4 / INT8 / FP16`) that restores it—and exports ready-to-run `llama.cpp`, `torchao`, and `llm-compressor` recipes.

![Qwen2.5-0.5B Multi-Tier ISO-BPW Pareto Curve](docs/figures/pareto_task_qwen25_05b_multitier_ablation.svg)

---

## Why `quantprobe` Stands Apart

Most quantization toolkits either allocate bitwidths using **local layer reconstruction MSE** (`ExLlamaV2`, `llm-compressor` HIGGS), ship static curated profiles (`Unsloth Dynamic GGUF`), or optimize blind prose perplexity (`AWQ` without domain checks). Across open-weights instruct models (`Qwen2.5-0.5B-Instruct`, `SmolLM2-135M-Instruct`), we show that **local weight MSE correlates negatively (`ρ ∈ [-0.133, -0.009]`) with downstream task sensitivity**: large MLP layers dominate weight-MSE budgets while tiny GQA attention projections (`v_proj`, `o_proj`) silently break structured JSON, math, and code synthesis.

| Capability | Local-MSE Allocators (`EXL2` / `HIGGS`) | Static Mixed GGUF (`Unsloth`) | Calibration Scalers (`AWQ` / `GPTQ`) | **`quantprobe` v0.3** |
| --- | --- | --- | --- | --- |
| Causal output KL localization & 1-pass Taylor | ✗ (layer MSE only) | Offline only | ✗ | ✓ (`causal_rescue`, `layer_rescue`, `taylor`) |
| Streaming logit-lens & margin-collapse tracer | ✗ | ✗ | ✗ | ✓ (`trace_divergence`) |
| Prose → structured domain shift audit | ✗ | ✗ | ✗ | ✓ (`audit_calibration_shift`) |
| Floor-aware Multi-Tier MCKP (`INT2..INT8 + FP16`) | Layer-MSE objective | Fixed per-repo | Uniform precision | ✓ (`optimize_multi_tier_precision`) |
| Coupled greedy dev refinement (anti-dip) | ✗ | Manual | ✗ | ✓ (`select_greedy_dev_refined`) |
| Surgical LoRA KL-distillation repair | ✗ | ✗ | ✗ | ✓ (`distill_quantized_repair`, `+0.012 bpw`) |
| Verified runtime exporters & `lm-eval` harness | Internal / single | Pre-built binary only | Config only | ✓ (`torchao` live, `llama.cpp`, `lm-eval`, HF card) |
| Task-transition checkpoint diffing | ✗ | ✗ | ✗ | ✓ (`quantprobe diff`) |

---

## Verified Empirical Highlights (NVIDIA GTX 1650, 4 GB VRAM)

All open-weights runs use strictly disjoint splits (`calibration_prose`, `localization_dev`, and 18 held-out generative tasks across JSON schemas, multi-step arithmetic, and Python synthesis + `heldout_prose` perplexity in [`src/quantprobe/evals.py`](src/quantprobe/evals.py)). Reference FP16 `Qwen2.5-0.5B-Instruct` passes **100.0% (18/18)** at `123.8` PPL; peak VRAM stayed **2,340–2,986 MiB** on 0.5B and **1,052 MiB** on 135M.

### 1. Multi-Tier ISO-BPW Study (`Qwen2.5-0.5B-Instruct`, `{INT3, INT4, INT8, FP16}`)

Floor-aware Multi-Tier MCKP with empirical dev-KL tier recovery (`quantprobe_multitier`) beats both **local-MSE multi-tier** (`EXL2`/`HIGGS`-style objective) and **binary `{INT3, FP16}`** at **every bit budget (`3.50`–`4.75 bpw`)**:

| Strategy | 3.50 bpw Pass / KL | 4.00 bpw Pass / KL | 4.25 bpw Pass / KL | 4.75 bpw Pass / KL | AURC-KL ↓ | AURC-Task ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`quantprobe_multitier`** | **16.7%** / **0.9178** | **33.3%** / **0.3741** | **77.8%** / **0.1059** | **88.9%** / 0.0821 | **0.3440** | **54.4%** |
| `mse_multitier` (local MSE) | 0.0% / 6.2723 | 0.0% / 3.8689 | 0.0% / 2.8128 | 83.3% / **0.0703** | 3.2732 | 16.7% |
| `quantprobe_binary` (`INT3+FP16`) | 0.0% / 1.5375 | 0.0% / 1.2210 | 0.0% / 0.8705 | 5.6% / 0.7945 | 1.0952 | 1.1% |

* **Iso-BPW live task diff (`4.00 bpw`, smaller than uniform INT4):** `quantprobe_multitier` cuts KL by **10.3×** (`3.8689 → 0.3741`) and recovers **6/18 (33.3%)** held-out JSON/arithmetic tasks (`test_json_03`, `test_json_04`, `test_math_01`, `test_math_02`, `test_math_06`, `test_py_02`, 0 regressions) while local-MSE loops coherency garbage at `0.0%`.
* **Lower prose PPL does not mean working tasks:** At `4.25 bpw`, `mse_multitier` reaches `210.7` prose PPL (`1.5%` INT3 / `98.1%` INT4 / `0.4%` INT8) yet fails **18/18 (0.0%)** structured tasks by leaving critical small attention layers at INT3. At `4.75 bpw`, floor-aware `quantprobe_multitier` outperforms Uniform INT4 (`77.8%`) and `mse_multitier` (`83.3%`) cleanly (**88.9%**, 16/18).

![Multi-Tier Bitwidth Allocation](docs/figures/tiers_qwen25_05b_multitier_ablation.svg)

### 2. Domain-Matched AWQ + Multi-Tier Repair (`Qwen2.5-0.5B-Instruct`, INT3 AWQ)

| Condition | Target BPW | Max Channel Amp | AWQ SQNR Gap | Held-Out KL ↓ | Prose PPL ↓ | Task Pass ↑ | Tier Mix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prose-only AWQ (uniform INT3) | 3.25 | 140.26× | — | 1.4972 | 674.6 | 0.0% | `100% int3` |
| **Mixed-domain AWQ (uniform INT3)** | 3.26 | **1.00×** | **0.065 dB** | 1.2469 | 942.0 | **5.6%** | `100% int3` |
| **+ `quantprobe_multitier`** | **3.75** | 1.00× | 0.065 dB | **0.2409** | **359.1** | **55.6%** | `55.8% int3 / 43.0% int4 / 1.2% int8` |
| **+ `quantprobe_multitier`** | **4.25** | 1.00× | 0.065 dB | **0.1545** | **203.3** | **77.8%** | `14.4% int3 / 82.4% int4 / 3.1% int8 / 0.1% ref` |

Mixing just 2 structured dev batches into AWQ calibration eliminates outlier peak overflow (`140.26× → 1.00×`), and protecting only **1.2%** of parameters at INT8 alongside 43.0% at INT4 achieves **55.6% (10/18)** accuracy at **3.75 bpw**—0.5 bpw smaller than Uniform INT4!

### 3. Coupled Greedy Dev Refinement Solves Additive Over-Keeping (`Qwen2.5-0.5B` INT4)

On `Qwen2.5-0.5B INT4 RTN`, additive knapsack (`quantprobe`) dips from **88.9%** (at 5% FP16, `4.84 bpw`) down to **66.7%** (at 15% FP16, `6.00 bpw`). `quantprobe_greedy` (`select_greedy_dev_refined`) refuses harmful coupled promotions and **self-terminates at 4.72 bpw (4.0% FP16)**, preserving **88.9% (+22.2 percentage points)** while saving **-1.28 bpw**:

![Qwen2.5-0.5B INT4 Greedy Dev Refinement](docs/figures/pareto_task_qwen25_05b_int4_greedy_refinement.svg)

### 4. End-to-End `torchao` Kernel Execution, EleutherAI `lm-eval`, Cross-Architecture & LoRA KL Repair (`v0.3`)

* **Real `torchao` kernel execution (`published_torchao_e2e.json`, `torchao 0.12.0`):** Executing generated `torchao_recipe.py` scripts via portable `IntxWeightOnlyConfig` + `PerGroup(64)` on `Qwen2.5-0.5B-Instruct` achieves **94.4% (17/18)** at **4.75 bpw** (`168.73` PPL) vs **77.8% (14/18)** for Uniform INT4 (`182.47` PPL) and **5.6% (1/18)** for Uniform INT3 (`1763.42` PPL). At `4.00 bpw`, `quantprobe_multitier` cuts PPL (`273.08` vs `324.76`) while `torchao`'s asymmetric container mitigates `mse_multitier`'s collapse under simulated symmetric RTN (`61.1%` vs `44.4%`).
* **EleutherAI `lm-evaluation-harness` & Cross-Architecture (`LlamaForCausalLM`, `published_lm_eval_cross_arch.json`):**
  * **`Qwen2.5-0.5B-Instruct` (`arc_easy`, `winogrande`, `lambada_openai`, `limit=75`):** At **4.00 bpw**, `quantprobe_multitier` scores **54.7%** (`arc_easy` **62.7%**, `winogrande` **65.3%**, `lambada` **36.0%**, PPL `39.79`) vs **`mse_multitier` 45.3% (+9.4 pp)** — nearly matching Uniform INT4 (`55.6%`) in a smaller footprint — and reaches **56.0% at 4.75 bpw** (vs `56.9%` FP16).
  * **`SmolLM2-135M-Instruct` (`LlamaForCausalLM`, `published_smollm2_135m_multitier.json`):** Top-4 causal faults again concentrate in attention projections (`L0.k_proj`, `L29.v_proj`, `L0.q_proj`, `L29.o_proj`; weight-MSE $\rho = 0.340$). `quantprobe_multitier` cuts `AURC-KL` **0.4523** vs `0.5724` `mse_multitier` vs `1.9217` binary (`33.3% vs 22.2%` at `4.25 bpw`) and reaches **36.7%** `lm-eval` mean score at `4.75 bpw` (`34.7%` Uniform INT4, `41.3%` FP16).
* **Surgical LoRA KL-distillation repair (`published_qwen25_05b_lora_kl_repair.json`):** Adding `+0.012 bpw` (`241K` rank-8 FP32 LoRA parameters strictly on the top-16 `quantprobe` bottlenecks, distilled on `mixed(8 prose + 6 dev)`) on top of `quantprobe_multitier @ 4.00 bpw` halves held-out KL (**0.3743 → 0.1723**), cuts prose PPL (`306.28 → 279.47`), and lifts held-out task accuracy **33.3% (6/18) → 50.0% (9/18)** at **4.012 bpw**.

### 5. Baseline Open-Weights & 12-Run Synthetic Validation Scorecard

* **Open-weights binary sweeps (`published_real_summary.json`):** `quantprobe` leads `AURC-KL` in **4/4** runs (`0.0323` vs `0.0550` first/last at Qwen INT4; `0.5629` vs `3.9589` weight-MSE at Qwen INT3 RTN; `0.3155` vs `0.6054` first/last at Qwen INT3 AWQ; `0.5861` vs `1.1341` first/last at SmolLM2-135M INT3 RTN).
* **Controlled 12-run synthetic scorecard (`benchmarks/synthetic_scorecard.py`):** **100% (9/9)** planted-fault Top-1 & Top-3 recall across outlier MLP, cascading attention, and calibration-shift regimes; **100% (9/9)** AURC-KL win rate over `first_last` (up to **30.9× lower KL**); **0%** false alarms on clean INT8 control (`AURC-KL <= 7.2e-6`).

---

## Quickstart

### Installation

```bash
pip install quantprobe-llm
# With optional HuggingFace, EleutherAI lm-eval, and torchao runtimes:
pip install "quantprobe-llm[hf,eval,export]"
```

*(PyPI package name is `quantprobe-llm` to avoid colliding with an existing unrelated PyPI project; Python imports remain `import quantprobe` and the CLI remains `quantprobe`. From source: `pip install -e ".[all]"`.)*

### 1. Zero-Download Offline Demo & Interactive Dashboard

```bash
quantprobe demo --scenario outlier_mlp_bottleneck --out runs/demo
```

Writes `runs/demo/results.json` and a self-contained dark-mode **`runs/demo/report.html`** featuring Pareto curves, layer depth residual/logit-lens drift, a Layer × Projection heatmap, diverging token inspection, calibration shift tables, multi-tier bars, and copy-ready deployment export recipes.

### 2. Audit, Repair & Export Recipes for Any HuggingFace Causal LM

```bash
quantprobe audit \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --bits 3 --method awq --calibration-domain mixed \
  --loc-method layer_rescue --multi-tier \
  --target-bpws 3.5,3.75,4.0,4.25 \
  --out runs/qwen_mt \
  --export-dir runs/qwen_mt/recipes
```

You can also export directly from any saved report, diff two saved runs, benchmark with EleutherAI `lm-eval`, or run surgical LoRA KL repair:

```bash
quantprobe export runs/qwen_mt/results.json --target-bpw 4.0 --out runs/export
quantprobe diff benchmarks/results/published_qwen25_05b_int3_awq.json runs/qwen_mt/results.json
quantprobe benchmark --model Qwen/Qwen2.5-0.5B-Instruct --recipe-json runs/qwen_mt/results.json --tasks arc_easy,winogrande,lambada_openai --limit 100
quantprobe repair-lora --model Qwen/Qwen2.5-0.5B-Instruct --bits 3 --top-k 16 --steps 56 --out runs/lora_repair
```

Sample auto-generated output in [`benchmarks/results/recipes/qwen25_05b_multitier_400bpw/llama_quantize.sh`](benchmarks/results/recipes/qwen25_05b_multitier_400bpw/llama_quantize.sh):

```bash
llama-quantize \
  --tensor-type blk.0.attn_q.weight=q8_0 \
  --tensor-type blk.0.attn_k.weight=q8_0 \
  --tensor-type blk.0.attn_v.weight=q8_0 \
  --tensor-type blk.0.ffn_gate.weight=q4_k \
  ...
  Qwen2.5-0.5B-Instruct-f16.gguf \
  Qwen2.5-0.5B-Instruct-quantprobe-q3_k_m.gguf \
  Q3_K_M
```

### 3. One-Liner Python API

```python
import quantprobe

report = quantprobe.probe_model(
    model,
    tokenizer,
    quantprobe.QuantConfig(bits=3, group_size=64, method="awq"),
    calibration_domain="mixed",
    multi_tier=True,
    target_bpws=(3.5, 4.0, 4.25, 4.75),
    out_dir="runs/qwen_api",
)
```

See [`examples/quickstart.py`](examples/quickstart.py) for an offline PyTorch walkthrough.

---

## Reproducing Everything & Documentation

```bash
# 1. Offline unit & integration tests (90 tests)
pytest -v

# 2. Controlled 12-run synthetic validation scorecard (~1 min)
python benchmarks/synthetic_scorecard.py

# 3. Real-model v0.1 + flagship v0.2 GPU ablations (requires local/HF weights)
python benchmarks/real_model_study.py --models-root /path/to/models
python benchmarks/flagship_ablation_study.py --model /path/to/Qwen2.5-0.5B-Instruct

# 4. Regenerate SVG plots from published JSON outputs
python benchmarks/render_figures.py
```

* [**Interactive Showcase (`docs/index.html`)**](docs/index.html) — GitHub Pages landing portal with embedded interactive HTML diagnostic reports (`report_multitier.html`, `report_domain_awq.html`, `report_int4_greedy.html`, `report_int3_rtn.html`).
* [**LaTeX Preprint (`docs/paper/main.tex`)**](docs/paper/main.tex) — arXiv-ready paper + BibTeX (`docs/paper/references.bib`) and citation metadata ([`CITATION.cff`](CITATION.cff)).
* [**Cloud Scale Study (`benchmarks/scale_benchmark.py`)**](benchmarks/scale_benchmark.py) — 1.5B–7B T4/L4 scale runner (optional GSM8K subset) and [`examples/quantprobe_colab_scale_study.ipynb`](examples/quantprobe_colab_scale_study.ipynb).
* [**Technical Report (`docs/TECHNICAL_REPORT.md`)**](docs/TECHNICAL_REPORT.md) — mathematical formulations, full multi-tier / domain-AWQ / greedy-refinement tables, and limitations.
* [**System Architecture (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — module breakdown, multi-tier bit-packing, streaming logit-lens, exporters, and diffing.
* [**Published Artifacts (`benchmarks/results/`)**](benchmarks/results/published_flagship_ablation_summary.json) — exact JSON scorecards, summary metrics, and exported recipes backing every table and SVG.
