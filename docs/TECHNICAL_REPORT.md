# Mechanistic Quantization Fault Localization and Surgical Mixed-Precision Repair

**Technical Report — `quantprobe` v0.1.0**  
*Faisal Fayaz · December 2026*

---

## Abstract

Post-training quantization (PTQ) routinely degrades structured downstream tasks—JSON tool calling, multi-step arithmetic, and code synthesis—while leaving aggregate language-modeling perplexity and weight reconstruction MSE nearly unchanged. Common mixed-precision fallbacks either preserve outer boundary blocks (`first/last` layers) or retain modules with the largest Frobenius weight quantization error (`weight_mse`). Across controlled synthetic fault regimes and local open-weights instruction-tuned models (`Qwen2.5-0.5B-Instruct` and `SmolLM2-135M-Instruct` evaluated on a 4 GB NVIDIA GTX 1650), we show that naive weight MSE exhibits near-zero or negative Spearman rank correlation with true output KL sensitivity ($\rho \in [-0.133, -0.009]$), and that retaining boundary blocks can actually *underperform* uniform quantization on 4-bit tasks (`55.6%` vs `77.8%` at 25% FP16).

We introduce **`quantprobe`**, a local diagnostic and surgical mixed-precision repair toolkit built on bit-packed switchable linear wrappers (`SwitchableQuantLinear`), counterfactual and first-order Taylor KL localization, domain-shift activation auditing, and a byte-budgeted 0–1 knapsack solver. On `Qwen2.5-0.5B-Instruct`, `quantprobe` reduces Area Under the KL Recovery Curve (`AURC-KL`) across all evaluated regimes (`0.0323` vs `0.0550` first/last at 4-bit RTN; `0.5629` vs `3.9589` weight-MSE at 3-bit RTN; `0.3155` vs `0.6054` first/last on 3-bit prose-calibrated AWQ), restoring `94.4%` structured task accuracy at 24.8% FP16 overhead in 4-bit RTN where all baselines fail to reach 90% below full precision.

---

## 1. Introduction & Motivation

Deploying quantized open-weights language models on edge and consumer hardware (e.g., 4 GB VRAM laptops) depends on aggressive 3-bit and 4-bit compression. However, quantization loss is highly non-uniform:

1. **Perplexity–Capability Decoupling:** A modest perplexity increase can hide catastrophic syntax or reasoning breaks concentrated in a small fraction of tokens and projections.
2. **Structural Size Asymmetry (GQA):** In Grouped-Query Attention models such as Qwen2.5-0.5B (14 query heads, 2 KV heads), `k_proj` and `v_proj` hold only $1/28$th the weights of an MLP matrix (`896 × 128` vs `896 × 4864`). Weight-MSE ranking weighted by parameter count allocates almost the entire FP16 budget to MLP blocks while leaving tiny, high-leverage `v_proj` layers broken.
3. **Domain-Shifted Calibration Outliers:** Calibrating activation-aware scales (e.g., AWQ) on generic prose under-estimates channel peaks triggered by structured syntax, JSON delimiters, and numeric tokens.

`quantprobe` treats quantization debugging as an empirical localization-and-repair loop rather than a blind hyperparameter sweep.

---

## 2. System Design & Mathematical Formulation

### 2.1 Bit-Packed Switchable Representation & Exact Memory Accounting

Every targeted `nn.Linear` layer is wrapped in `SwitchableQuantLinear` (`src/quantprobe/quantizers.py`), storing unmodified reference weights alongside bit-packed integer codes (`uint8` packing for 2, 3, 4, and 8 bits) and `fp16` group scales/zero-points (`group_size=64` by default).

Unlike idealized bit-width reporting, `MixedPrecisionModel.weight_footprint()` reports exact physical bytes including scale/zero metadata:
$$\text{BPW}_{\text{eff}} = \frac{8 \sum_{m} \text{active\_bytes}(m)}{\sum_{m} \text{num\_weights}(m)}$$

For `group_size = 64` symmetric quantization with `fp16` scales:
* **4-bit (`INT4-g64-sym`):** $4.0 + \frac{16}{64} = 4.25\text{ bpw}$.
* **3-bit (`INT3-g64-sym`):** $3.0 + \frac{16}{64} = 3.25\text{ bpw}$.

Weight-tied embeddings (`lm_head.weight is embed_tokens.weight`, true in both Qwen2.5 and SmolLM2) are detected via tensor `data_ptr()` so `embed_tokens` is never mutated in place.

### 2.2 Paired Divergence & Streaming Logit-Lens Tracing

`trace_divergence()` (`src/quantprobe/trace.py`) executes aligned `"ref"` and `"quant"` passes over evaluation sequences and records:
* Token-level $D_{\text{KL}}(P_{\text{ref}} \| P_q)$, Jensen–Shannon divergence, Top-1 flip rate, Top-5 recall, and **margin collapse rate** (fraction of confident reference tokens with margin $m_{\text{ref}} > 0.5$ whose quantized margin falls below $0.25\, m_{\text{ref}}$).
* Per-block residual cosine distance, relative $L_2$ drift, SQNR (dB), and layer error amplification.
* **Streaming Logit-Lens:** intermediate hidden states are projected through `final_norm + lm_head` in 32-token slices one layer at a time to bound peak VRAM on large-vocabulary models ($V = 151{,}936$ in Qwen2.5).

### 2.3 Fault Localization Signals

`localize_faults()` (`src/quantprobe/localize.py`) implements four localization signals:
1. **`causal_rescue`** (counterfactual restoration): keep only module $m$ in reference precision while all others stay quantized; score $\max(0, \text{KL}_{\text{all-quant}} - \text{KL}_{\text{rescue}(m)})$.
2. **`causal_fault`** (counterfactual injection): quantize only module $m$; score $\text{KL}_{\text{fault}(m)}$.
3. **`layer_rescue`**: block-level restoration across $L$ blocks, distributing block KL reduction across constituent linear modules.
4. **`taylor`** ($O(1)$ 1-pass attribution): enable activation autograd with all model parameters frozen (`requires_grad=False`) and evaluate first-order directional sensitivity:
   $$s_m = \left\langle -\nabla_{y_m} D_{\text{KL}},\, x_q (W_{\text{ref},m} - W_{q,m})^\top \right\rangle$$

### 2.4 Calibration Distribution-Shift Audit

`audit_calibration_shift()` (`src/quantprobe/calibration.py`) compares activation statistics on `calibration_prose` vs `localization_dev` structured tasks: excess fourth standardized moment (kurtosis), $>6\sigma$ outlier fraction, per-channel peak overflow rate (target activations exceeding calibration channel maxima), salience cosine similarity, and the output SQNR gap (dB) between calibration-tuned and target-tuned AWQ salience scales.

### 2.5 Surgical Mixed-Precision Knapsack & Baseline Protocol

Given a byte budget $B = r \sum_m \Delta\text{bytes}_m$ for keep ratio $r \in [0, 1]$, `optimize_mixed_precision()` (`src/quantprobe/optimize.py`) solves a scaled 0–1 knapsack maximizing $\sum_{m \in S} s_m$ subject to $\sum_{m \in S} \Delta\text{bytes}_m \le B$, and evaluates every point on disjoint held-out tasks against:
* **`first_last`**: outer transformer layers ($0, L-1, 1, L-2, \dots$) kept in FP16 within budget $B$.
* **`weight_mse`**: 0–1 knapsack maximizing $\sum_{m \in S} \|W_m - Q(W_m)\|_F^2$ within budget $B$.
* **`random`**: seeded random selection within budget $B$.

---

## 3. Controlled Synthetic Validation Scorecard

To verify localization accuracy against known ground-truth failure mechanisms without external model downloads, `benchmarks/synthetic_scorecard.py` trains a 6-layer `TinyTransformerLM` (`d_model=64`, 4 heads, SwiGLU MLP) on interleaved prose and deterministic JSON/arithmetic sequences, then applies **exact function-preserving scale-invariance transforms** ($W_{\text{up}}[c,:] /= \alpha$, $W_{\text{down}}[:,c] *= \alpha$ for MLPs; $W_V[c,:] /= \alpha$, $W_O[:,c] *= \alpha$ for attention) after training so reference predictions remain unchanged while isolating dynamic-range collapse inside the planted bottleneck.

Aggregate metrics across **12 runs** (4 scenarios × 3 seeds `7, 19, 42`, CUDA GTX 1650, `68.75s` total in `benchmarks/results/published_synthetic_scorecard.json`):

| Metric | Result |
| --- | ---: |
| **Planted-fault Top-1 & Top-3 Localization Hit Rate** | **9 / 9 (100.0%)** |
| **Mean Spearman $\rho$ (`causal_rescue` vs 1-pass `taylor`)** | **0.335** |
| **Mean Spearman $\rho$ (`causal_rescue` vs `weight_mse`)** | **0.116** |
| **Win rate vs `first_last` on `AURC-KL`** | **9 / 9 (100.0%)** |
| **Win rate vs `weight_mse` on `AURC-KL`** | **6 / 9 (66.7%)** |
| **Negative control (`clean_control`, INT8) min accuracy / max AURC-KL** | **88.5% (matches ref) / 7.2e-6** |

On `cascade_attention_fragility` (seed 7), quantizing to 4-bit drops accuracy from `92.0%` to `80.2%`. Keeping outer layers (`first_last`, $\le 16\%$ FP16) yields `80.9%` (`AURC-KL = 0.3141`), whereas `quantprobe` identifies `blocks.1.attn.o_proj` at Rank #1 and restores accuracy to **`92.4%` at `3.3%` FP16 (`AURC-KL = 0.0102`, a 30.9× KL reduction)**.

---

## 4. Empirical Study on Open-Weights Instruct Models

We evaluate `Qwen2.5-0.5B-Instruct` (24 layers, GQA `14/2`, `vocab_size = 151,936`, 168 target linears) and `SmolLM2-135M-Instruct` (30 layers, GQA `9/3`, `vocab_size = 49,152`, 210 target linears) on a single 4 GB GTX 1650 (`torch 2.8.0+cu128`, `fp16` reference). Splits are strictly disjoint: 16 prose calibration paragraphs, 6 localization dev tasks, and 18 held-out generative tasks (8 JSON/tool schemas, 6 arithmetic expressions, 4 Python functions) plus 8 held-out prose perplexity passages. Peak VRAM remained **2,985.9 MiB** on 0.5B and **1,052.3 MiB** on 135M.

### 4.1 Summary Comparison Across Models and Quantizers

| Run Tag | Ref Pass / PPL | Q0 Pass / PPL / KL | `quantprobe` AURC-KL | `first_last` AURC-KL | `weight_mse` AURC-KL | `random` AURC-KL | `quantprobe` Best $\le 25\%$ Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen25_05b_int4_rtn` | 100.0% / 123.8 | 77.8% / 201.7 / 0.1059 | **0.0323** | 0.0550 | 0.0498 | 0.0500 | **94.4%** at 24.8% (88.9% at 5%) |
| `qwen25_05b_int3_rtn` | 100.0% / 123.8 | 0.0% / 2871.2 / 8.2366 | **0.5629** | 0.9801 | 3.9589 | 1.2533 | **27.8%** at 15% (baselines 0.0%) |
| `qwen25_05b_int3_awq` | 100.0% / 123.8 | 0.0% / 674.6 / 1.4972 | **0.3155** | 0.6054 | 0.4659 | 0.5553 | **22.2%** at 25% (baselines $\le 5.6\%$) |
| `smollm2_135m_int3_rtn` | 22.2% / 222.2 | 0.0% / 7678.2 / 2.9054 | **0.5861** | 1.1341 | 1.0198 | 1.1919 | Top-1 AURC **79.0%** vs 68.8% `first_last` |

### 4.2 Key Mechanistic Findings

1. **Weight MSE Does Not Predict Output Sensitivity:**  
   Spearman rank correlations between `causal_rescue` KL sensitivity and `weight_mse` are near zero or negative across every model: `-0.048` (`qwen25_05b_int4_rtn`), `-0.133` (`qwen25_05b_int3_rtn`), `-0.085` (`qwen25_05b_int3_awq`), and `-0.009` (`smollm2_135m_int3_rtn`).

2. **GQA `v_proj` / `o_proj` Collapse Under 3-Bit Quantization:**  
   In `qwen25_05b_int3_rtn`, `model.layers.0.self_attn.v_proj` alone exhibits causal KL sensitivity **`5.8738`** out of `8.2366` baseline KL, followed by attention `o_proj` and `v_proj` layers (`mean_kl_sensitivity`: `v_proj = 0.3687`, `o_proj = 0.2491` vs `up_proj = 0.0701`). Because `weight_mse` prioritizes large MLP matrices, it achieves **`AURC-KL = 3.9589`** (7× worse than `quantprobe`'s `0.5629`) and fails every task up to 25% FP16.

   ![Qwen2.5-0.5B INT3 RTN Layer Sensitivity](docs/figures/layers_qwen25_05b_int3_rtn.svg)

3. **Outer-Layer Heuristics Fail When Faults Sit Mid-Network:**  
   In `qwen25_05b_int4_rtn`, attention survives 4-bit well (`Top-1 = 94.5%`), shifting bottlenecks to mid-depth MLPs and attention projections (`layers 11, 10, 3, 14`). Keeping 5% FP16 via `quantprobe` lifts task pass rate from `77.8%` to `88.9%` (`16/18`), reaching `94.4%` (`17/18`) at `24.8%` FP16 (`7.16 bpw`). By contrast, `first_last` degrades monotonically from `77.8%` to **`55.6%`** at 25% FP16 (`AURC-task = 0.753` vs `0.935` for `quantprobe`).

4. **Domain-Shift Amplification Persists After Prose-Calibrated AWQ:**  
   Auditing `calibration_prose` against structured `localization_dev` reveals mean activation kurtosis jumping from `2,635.7` to `6,002.4` on Qwen2.5-0.5B (`140.3×` max channel amplification; `871.8 -> 1,724.5` and `191.0×` on SmolLM2-135M), with outlier-channel overlap around `0.56–0.57`. Applying prose-calibrated AWQ at 3 bits dramatically reduces uniform KL (`8.2366 -> 1.4972`) and perplexity (`2871.2 -> 674.6`), yet uniform task pass rate remains `0.0%`. Crucially, AWQ shifts the residual sensitivity profile away from `layers.0.v_proj` toward `layers.0/1.o_proj` (`0.7821`, `0.7262`) and `gate_proj` (`0.6523`)—demonstrating that mixed-precision keep-masks must be co-adapted to the active quantizer rather than fixed statically.

   ![Qwen2.5-0.5B INT3 AWQ KL Pareto Curve](docs/figures/pareto_kl_qwen25_05b_int3_awq.svg)

---

## 5. Limitations & Future Work

* **Additive Approximation vs. Multi-Module Coupling:** In `qwen25_05b_int4_rtn`, `quantprobe` peaks at `88.9%` (5% and 10% FP16), dips to `66.7%` at 15%, and reaches `94.4%` at 25%. This non-monotonic step reflects pairwise module interactions not captured by single-module `causal_rescue`; iterative greedy dev-set refinement would resolve coupled blocks at higher search cost.
* **First-Order Taylor Approximation Quality:** 1-pass `taylor` consistently outperforms `weight_mse` (`Spearman 0.260 vs -0.009` on SmolLM2; `0.096 vs -0.048` on Qwen2.5 INT4), yet remains noisy under severe 3-bit distortion (`0.086`), motivating block-wise or Hessian-weighted extensions for 7B+ models.
* **Runtime Execution:** `SwitchableQuantLinear` proves exact bit-packed memory savings (`uint8` packing + scale metadata) and runs evaluation sweeps cleanly via transient `cached_eval()` dequantization, rather than fused mixed-precision INT4/FP16 CUDA kernels (a natural next integration target with runtimes like `ferrule` or Marlin).
* **Evaluation Scale:** Real-model experiments cover 0.135B–0.5B parameter models and 18 deterministic held-out tasks sized to verify end-to-end Pareto sweeps locally within 4 GB VRAM; scaling to 3B–8B models and larger task suites (HumanEval, GSM8K, BFCL) using `--offload-ref` and `--loc-method layer_rescue` or `taylor` is supported directly by the CLI.

---

## 6. Reproducibility

All artifacts are committed under `benchmarks/results/`:
* [`published_synthetic_scorecard.json`](../benchmarks/results/published_synthetic_scorecard.json)
* [`published_real_summary.json`](../benchmarks/results/published_real_summary.json)
* [`published_qwen25_05b_int4_rtn.json`](../benchmarks/results/published_qwen25_05b_int4_rtn.json)
* [`published_qwen25_05b_int3_rtn.json`](../benchmarks/results/published_qwen25_05b_int3_rtn.json)
* [`published_qwen25_05b_int3_awq.json`](../benchmarks/results/published_qwen25_05b_int3_awq.json)
* [`published_smollm2_135m_int3_rtn.json`](../benchmarks/results/published_smollm2_135m_int3_rtn.json)
