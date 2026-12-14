# Mechanistic Quantization Fault Localization and Surgical Mixed-Precision Repair

**Technical Report — `quantprobe` v0.3.0**  
*Faisal Fayaz · December 2026*

---

## Abstract

Post-training quantization (PTQ) routinely degrades structured downstream tasks—JSON tool calling, multi-step arithmetic, and code synthesis—while leaving aggregate language-modeling perplexity and weight reconstruction MSE misleadingly benign. Existing mixed-precision toolchains suffer from three complementary blind spots: (1) local-MSE bit allocators (`ExLlamaV2`, `llm-compressor` HIGGS) weight modules by local reconstruction error rather than downstream causal sensitivity; (2) uniform or prose-calibrated Activation-Aware Quantization (`AWQ`) misses structured-syntax channel spikes; and (3) additive knapsack recovery can over-allocate precision across coupled blocks (`88.9% → 66.7%` non-monotonic dip at 15% FP16 on `Qwen2.5-0.5B INT4`).

We present **`quantprobe` v0.2.0**, extending switchable bit-packed fault localization with: (a) **Floor-Aware Multi-Tier Multiple-Choice Knapsack (`INT3 / INT4 / INT8 / FP16`)** calibrated via empirical dev-KL tier attenuation; (b) **Coupled Greedy Dev Refinement (`quantprobe_greedy`)** that self-terminates when additional promotions raise dev KL; (c) **Prose-vs-Structured AWQ Shift Auditing** and co-adapted domain mixing; and (d) **Cross-Runtime Exporters & Task Diffing** (`llama.cpp --tensor-type`, `torchao`, `llm-compressor`, `quantprobe diff`). Evaluated locally on `Qwen2.5-0.5B-Instruct` and `SmolLM2-135M-Instruct` (4 GB NVIDIA GTX 1650):
- Multi-tier `quantprobe_multitier` cuts `AURC-KL` **9.5×** relative to local-MSE multi-tier (`0.3440` vs. `3.2732`) and **3.2×** vs. binary INT3+FP16 (`1.0952`), sweeping **16.7% → 33.3% → 77.8% → 88.9%** across `3.50–4.75 bpw`. At iso-`4.00 bpw`, it recovers **6/18 (33.3%)** tasks while local-MSE stays at **0.0%** despite similar perplexity (`306.3` vs. `372.3`).
- Domain-matched AWQ eliminates prose-to-code outlier amplification (`140.26× → 1.00×`) and reaches **55.6% (10/18)** held-out pass rate at just **3.75 bpw**.
- Coupled greedy refinement resolves the `Qwen2.5-0.5B` INT4 15% dip (**66.7% → 88.9%**), self-stopping at **4.72 bpw** (`-1.28 bpw` smaller).

---

## 1. Introduction & Ecosystem Gaps

Deploying compressed causal LMs on edge and consumer GPUs requires extreme 3-bit to 4-bit storage while preserving brittle structured capabilities:

1. **Perplexity–Capability Decoupling:** At `4.25 bpw` on `Qwen2.5-0.5B-Instruct`, an MSE-optimized `{INT3, INT4, INT8}` allocation achieves **`210.7` prose PPL** (`1.5%` INT3, `98.1%` INT4, `0.4%` INT8) yet fails **18/18 (0.0%)** held-out JSON, arithmetic, and Python tasks because that tiny `1.5%` residual INT3 fraction concentrates on critical attention projections.
2. **Structural Size Asymmetry (GQA):** In Grouped-Query Attention models (`Qwen2.5-0.5B`: 14 query heads, 2 KV heads), `k_proj` and `v_proj` hold $1/28$th the weights of an MLP gate/up/down matrix (`896 × 128` vs. `896 × 4864`). Objective functions proportional to Frobenius weight error $\|W - Q(W)\|_F^2$ spend bitwidth almost exclusively on MLPs while leaving `v_proj` and `o_proj` degraded.
3. **Domain-Shifted Calibration Peaks:** Prose-calibrated AWQ under-scales input channels activated by brackets, quotes, indentation, and digits (`140.26×` channel peak overflow on Qwen2.5-0.5B).
4. **From Diagnosis to Deployment:** Profiling inside a research script helps little if practitioners cannot emit native `llama-quantize --tensor-type` flags or `torchao` filter sets for deployment.

---

## 2. System Design & Mathematical Formulation

### 2.1 Multi-Tier Bit-Packed Wrapper & Exact Memory Accounting

Every targeted `nn.Linear` module is replaced by `SwitchableQuantLinear` (`src/quantprobe/quantizers.py`), which lazily packs and caches integer weight states across arbitrary tiers (`"int2"`, `"int3"`, `"int4"`, `"int8"`, `"ref"`). `MixedPrecisionModel.weight_footprint()` reports exact packed storage including `fp16` group scales and zero-points (`group_size=64` by default):

$$\text{BPW}_{\text{eff}} = \frac{8 \sum_{m} \text{active\_bytes}(m)}{\sum_{m} \text{num\_weights}(m)}$$

For symmetric `group_size=64`: **INT3** consumes $3.25\text{ bpw}$, **INT4** consumes $4.25\text{ bpw}$, and **INT8** consumes $8.25\text{ bpw}$. Tied `lm_head` weights (`lm_head.weight is embed_tokens.weight`) are detected by `data_ptr()` so embeddings remain unmutated. Inside `cached_eval()`, offloaded `"ref"` weights are cached on GPU only when `ref_weight.device != target_device`, avoiding cache eviction when `ref_weight` already resides on GPU.

### 2.2 Paired Divergence, Streaming Logit-Lens, and Localization Signals

`trace_divergence()` (`src/quantprobe/trace.py`) records token-level $D_{\text{KL}}(P_{\text{ref}} \| P_q)$, Top-1 flip rate, margin collapse rate ($m_{\text{ref}} > 0.5$ falling below $0.25\,m_{\text{ref}}$), per-block residual drift, and chunked (32-token) **streaming logit-lens** projections to keep VRAM bounded across 151k vocabularies. Accepts an explicit `precision_map` to trace multi-tier configurations cleanly and restores `active_tier_map()` on exit.

`localize_faults()` (`src/quantprobe/localize.py`) implements four sensitivity estimators:
1. **`causal_rescue`**: $\max(0, \text{KL}_{\text{all-quant}} - \text{KL}_{\text{rescue}(m)})$.
2. **`causal_fault`**: $\text{KL}_{\text{fault}(m)}$.
3. **`layer_rescue`**: $O(L)$ block restoration distributed across module projections.
4. **`taylor`**: $O(1)$ activation-autograd attribution $|\langle -\nabla_{y_m} D_{\text{KL}},\, x_q (W_{\text{ref},m} - W_{q,m})^\top \rangle|$ without weight gradients.

### 2.3 Floor-Aware Multi-Tier MCKP (`quantprobe_multitier`)

Given candidate ordered tiers $\mathcal{T} = (t_0, t_1, \dots, t_K)$ and byte budget $B$, `select_multi_tier_mckp()` (`src/quantprobe/optimize.py`) solves a Multiple-Choice Knapsack DP maximizing recovered causal sensitivity:

$$\max_{\{t(m) \in \mathcal{T}\}} \sum_m s_m \cdot \alpha(t(m)) \qquad \text{s.t.} \qquad \sum_m \text{bytes}(m, t(m)) \le B$$

Two empirical discoveries govern its design:
1. **Empirical Dev-KL Tier Recovery ($\alpha_t$):** A linear MSE ratio $\alpha_t = 1 - \text{MSE}_t / \text{MSE}_{\text{base}}$ assigns ~75–80% credit to `int4` vs. `~99.8%` to `int8`. Empirically on Qwen2.5-0.5B (`dev_batches`), however, moving uniformly from `int3` (`8.24` KL) to `int4` (`0.106` KL) recovers **98.06% of total KL** (`tier_kl_recovery_dev = {'int3': 0.0, 'int4': 0.9806, 'int8': 1.0}`). Calibrating $\alpha_t$ via two `dev_batches` passes (`estimate_tier_kl_recovery`, <0.3s) jumped sub-INT4 pass rates from **5.6% → 16.7%** at `3.50 bpw` and **11.1% → 33.3%** at `4.00 bpw`.
2. **Automatic Floor Raising (`auto_floor=True`):** Above `4.25 bpw`, leaving *any* downstream blocks in catastrophic `int3` triggers non-linear generation loops (`44.4%` vs `83.3%` at `4.75 bpw`). Automatically raising the base tier $t_{\text{floor}}$ to the highest tier fitting uniformly inside $B$ (e.g., `int4` at `>= 4.25 bpw`) and allocating remaining headroom via KL MCKP eliminates straggler `int3` layers (`77.8%` at `4.25 bpw`, `88.9%` at `4.75 bpw`).

### 2.4 Coupled Greedy Dev Refinement (`quantprobe_greedy`)

When module perturbations couple non-additively, 0–1 knapsack can pick modules that help individually under uniform quantization yet interact destructively in combination. `select_greedy_dev_refined()` (`src/quantprobe/optimize.py`) greedily evaluates the top-$k$ sensitivity/MB remaining candidates on `dev_batches` at each step, halting immediately if no candidate produces strictly positive dev KL reduction ($\Delta\text{KL} / \Delta\text{MB} > 0$).

### 2.5 Deployment Exporters, Harness Integration, & LoRA KL Repair

- **`src/quantprobe/export.py`**: Translates HF (`model.layers.i.self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`, `lm_head`) and GPT-2 names to GGUF (`blk.i.attn_v.weight`, `blk.i.ffn_down.weight`, `output.weight`) via `hf_to_gguf_tensor_name()`, emitting `llama_quantize.sh` (`--tensor-type`), portable multi-tier `torchao_recipe.py` (`IntxWeightOnlyConfig` across `INT2/INT3/INT4/INT8/FP16` with `PerGroup`/`PerAxis` fallback + `apply_torchao_precision_map()`), `quantprobe_recipe.json` (`llm-compressor` ignore/scheme overrides), and HuggingFace deployment metadata (`quantprobe_hf_config.json` + `MODEL_CARD_SNIPPET.md`).
- **`src/quantprobe/harness.py`**: Wraps in-memory quantized or mixed-precision models directly into EleutherAI `lm_eval` (`evaluate_with_lm_eval`, `compare_lm_eval_configurations`, CLI `quantprobe benchmark`) using `cached_eval()` without reloading checkpoints.
- **`src/quantprobe/distill.py`**: Installs frozen-base FP32 low-rank adapters (`LoRALinearRepair`) strictly on the top-$k$ localized bottlenecks (`distill_quantized_repair`, CLI `quantprobe repair-lora`), caching teacher logits on CPU to train within 4 GB VRAM using mixed prose+dev KL distillation.
- **`src/quantprobe/compare.py`**: `compare_saved_reports()` and `compare_live_configurations()` quantify KL, perplexity, BPW, Spearman rank shifts, and exact task-by-task `recovered` / `regressed` transitions.

---

## 3. Controlled Synthetic Validation Scorecard (12 Runs)

Using 6-layer `TinyTransformerLM` models with post-training function-preserving outlier transforms (4 scenarios × 3 seeds `7, 19, 42`, `benchmarks/results/published_synthetic_scorecard.json`):

| Metric | Result |
| --- | ---: |
| **Planted-fault Top-1 & Top-3 Localization Recall** | **9 / 9 (100.0%)** |
| **Mean Spearman $\rho$ (`causal_rescue` vs 1-pass `taylor`)** | **0.335** |
| **Mean Spearman $\rho$ (`causal_rescue` vs `weight_mse`)** | **0.116** |
| **Win rate vs `first_last` on `AURC-KL`** | **9 / 9 (100.0%)** |
| **Negative control (`clean_control`, INT8) AURC-KL** | **$\le 7.2 \times 10^{-6}$ (88.5% matches ref)** |

---

## 4. Open-Weights Baseline Study (`v0.1` Binary Sweeps)

Evaluated on `Qwen2.5-0.5B-Instruct` (24 layers, `14/2` GQA, `V=151,936`) and `SmolLM2-135M-Instruct` (30 layers, `9/3` GQA, `V=49,152`) over disjoint splits (`calibration_prose`, `localization_dev`, 18 `heldout_test` tasks, `heldout_prose` PPL):

| Run Tag | Ref Pass / PPL | Q0 Pass / PPL / KL | `quantprobe` AURC-KL | `first_last` AURC-KL | `weight_mse` AURC-KL | `random` AURC-KL | Key Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen25_05b_int4_rtn` | 100.0% / 123.8 | 77.8% / 201.7 / 0.1059 | **0.0323** | 0.0550 | 0.0498 | 0.0500 | **88.9%** at 5% FP16; **94.4%** at 24.8% (`first_last` 55.6%) |
| `qwen25_05b_int3_rtn` | 100.0% / 123.8 | 0.0% / 2871.2 / 8.2366 | **0.5629** | 0.9801 | 3.9589 | 1.2533 | **27.8%** at 15% FP16; all 3 baselines **0.0%** |
| `qwen25_05b_int3_awq` | 100.0% / 123.8 | 0.0% / 674.6 / 1.4972 | **0.3155** | 0.6054 | 0.4659 | 0.5553 | **22.2%** at 25% FP16 (`L0.v_proj` shifts to `o_proj`/`gate_proj`) |
| `smollm2_135m_int3_rtn` | 22.2% / 222.2 | 0.0% / 7678.2 / 2.9054 | **0.5861** | 1.1341 | 1.0198 | 1.1919 | Top-1 AURC **79.0%** vs 68.8% `first_last` |

Spearman correlation between causal KL sensitivity and `weight_mse` was consistently negative (`-0.048`, `-0.133`, `-0.085`, `-0.009`), confirming why `weight_mse` fails on GQA models (`layers.0.self_attn.v_proj` accounts for `5.8738 / 8.2366` baseline KL on Qwen2.5-0.5B INT3).

![Qwen2.5-0.5B INT3 RTN Layer Sensitivity](figures/layers_qwen25_05b_int3_rtn.svg)

---

## 5. Flagship Ablations (`v0.2`)

All three ablations executed on NVIDIA GeForce GTX 1650 (4 GB VRAM) via [`benchmarks/flagship_ablation_study.py`](../benchmarks/flagship_ablation_study.py).

### 5.1 Experiment A — Multi-Tier MCKP vs. Local-MSE Multi-Tier vs. Binary (`qwen25_05b_multitier_ablation`)

Runtime `626.1s`, peak VRAM **2,340.2 MiB**, `tier_kl_recovery_dev = {'int3': 0.0, 'int4': 0.9806, 'int8': 1.0, 'ref': 1.0}`:

| Budget | Strategy | Effective BPW | Tier Breakdown (`int3 / int4 / int8 / ref`) | Held-Out KL ↓ | Top-1 Agree ↑ | Prose PPL ↓ | Task Pass ↑ |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **3.50 bpw** | **`quantprobe_multitier`** | **3.50** | `75.8% / 24.0% / 0.2% / 0%` | **0.9178** | **76.7%** | **836.7** | **16.7%** (3/18) |
| 3.50 bpw | `mse_multitier` | 3.50 | `75.0% / 25.0% / 0% / 0%` | 6.2723 | 16.6% | 1211.9 | 0.0% |
| 3.50 bpw | `quantprobe_binary` | 3.50 | `98.0% / 0% / 0% / 2.0%` | 1.5375 | 61.7% | 1745.6 | 0.0% |
| **4.00 bpw** | **`quantprobe_multitier`** | **4.00** | `31.0% / 67.5% / 1.5% / 0%` | **0.3741** | **87.7%** | **306.3** | **33.3%** (6/18) |
| 4.00 bpw | `mse_multitier` | 4.00 | `25.1% / 74.8% / 0.0% / 0%` | 3.8689 | 28.9% | 372.3 | 0.0% |
| 4.00 bpw | `quantprobe_binary` | 4.00 | `94.1% / 0% / 0% / 5.9%` | 1.2210 | 67.2% | 1286.7 | 0.0% |
| **4.25 bpw** | **`quantprobe_multitier`** | **4.25** | `0% / 100.0% / 0% / 0%` | **0.1059** | **94.5%** | **201.7** | **77.8%** (14/18) |
| 4.25 bpw | `mse_multitier` | 4.25 | `1.5% / 98.1% / 0.4% / 0%` | 2.8128 | 48.2% | 210.7 | 0.0% |
| 4.25 bpw | `quantprobe_binary` | 4.23 | `92.3% / 0% / 0% / 7.7%` | 0.8705 | 74.7% | 1040.5 | 0.0% |
| **4.75 bpw** | **`quantprobe_multitier`** | **4.75** | `0% / 87.5% / 12.5% / 0%` | 0.0821 | **95.3%** | 181.7 | **88.9%** (16/18) |
| 4.75 bpw | `mse_multitier` | 4.75 | `0% / 87.6% / 12.4% / 0%` | **0.0703** | 94.1% | **171.9** | 83.3% (15/18) |
| 4.75 bpw | `quantprobe_binary` | 4.73 | `88.4% / 0% / 0% / 11.6%` | 0.7945 | 80.2% | 971.9 | 5.6% (1/18) |

* **Aggregate strategy AURCs (`3.50–4.75 bpw`):**
  - `quantprobe_multitier`: `AURC-KL = 0.3440`, `AURC-Top1 = 89.1%`, `AURC-Pass = 54.4%`
  - `mse_multitier`: `AURC-KL = 3.2732`, `AURC-Top1 = 45.3%`, `AURC-Pass = 16.7%`
  - `quantprobe_binary`: `AURC-KL = 1.0952`, `AURC-Top1 = 70.9%`, `AURC-Pass = 1.1%`
* **Live task-transition diff at iso-`4.00 bpw`:** `quantprobe_multitier` protects GQA `attn_k` / `attn_v` at `INT8` (`1.5%` weights) and sensitive blocks at `INT4`, recovering **`test_json_03`, `test_json_04`, `test_math_01`, `test_math_02`, `test_math_06`, `test_py_02`** with **0 regressions** while `mse_multitier` degenerates into token repetition loops (`0/18`).

![Multi-Tier KL Pareto Curve](figures/pareto_kl_qwen25_05b_multitier_ablation.svg)

### 5.2 Experiment B — Domain-Matched AWQ + Multi-Tier MCKP (`qwen25_05b_domain_awq`)

Mixing `localization_dev[:2]` batches with `calibration_prose` during AWQ search (`203.9s`, peak VRAM **2,339.6 MiB**) aligns channel salience (`salience_cosine_sim = 0.980`, `top_outlier_channel_overlap = 0.734`) and drops peak channel overflow amplification from **`140.26×` → `1.00×`** (`mean_awq_sqnr_gap_db = 0.065 dB`):

| Target BPW | Effective BPW | Held-Out KL ↓ | Top-1 Agree ↑ | Prose PPL ↓ | Task Pass ↑ | Tier Allocation (`int3 / int4 / int8 / ref`) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (`3.25`) | 3.26 | 1.2469 | 68.4% | 942.0 | **5.6%** (vs 0.0% prose-AWQ) | `100.0% / 0% / 0% / 0%` |
| **`3.75`** | **3.75** | **0.2409** | **90.5%** | **359.1** | **55.6%** (10/18) | `55.8% / 43.0% / 1.2% / 0%` |
| **`4.25`** | **4.25** | **0.1545** | **91.3%** | **203.3** | **77.8%** (14/18) | `14.4% / 82.4% / 3.1% / 0.1%` |

![Domain-Matched AWQ Tier Breakdown](figures/tiers_qwen25_05b_domain_awq.svg)

### 5.3 Experiment C — Coupled Greedy Dev Refinement (`qwen25_05b_int4_greedy`)

Evaluated on `Qwen2.5-0.5B-Instruct` INT4 RTN (`1091.4s`, peak VRAM **2,510.3 MiB**):

| Keep Ceiling | Additive Knapsack (`quantprobe`) | Coupled Greedy (`quantprobe_greedy`) | Live Diff Summary (at 15% cap) |
| ---: | --- | --- | --- |
| 0.0% | `4.25 bpw`, KL `0.1059`, **77.8%** | `4.25 bpw`, KL `0.1059`, **77.8%** | — |
| 5.0% | `4.84 bpw`, KL `0.0689`, **88.9%** (`195.9` PPL) | **`4.75 bpw`**, KL `0.0629`, **88.9%** (`193.7` PPL) | Same accuracy, lower KL & BPW |
| **15.0%** | `6.00 bpw`, KL `0.0588`, **66.7%** (dip!) | **`4.72 bpw`** (`4.0%` FP16), KL `0.0646`, **88.9%** | **+22.2% pass** (`-1.28 bpw`), recovers 4 tasks |
| 25.0% | `7.16 bpw`, KL `0.0450`, **94.4%** | **`4.72 bpw`** (early-stopped), **88.9%** | — |

At 15% FP16 (`6.00 bpw`), additive knapsack recovers enough mid-ranked modules to disturb error cancellation between quantized blocks, losing 4 previously passing tasks. `quantprobe_greedy` stops adding FP16 weights once residual dev-KL decreases turn negative (`4.72 bpw`, 4.0% FP16), cleanly recovering **`test_json_05`, `test_json_06`, `test_math_01`, `test_math_06`** (`0` regressions). Note that keeping non-greedy knapsack remains preferable when higher bit budgets (`25%` -> `94.4%`) are acceptable.

![Greedy Dev Refinement vs Additive Knapsack](figures/pareto_task_qwen25_05b_int4_greedy_refinement.svg)

---

### 5.4 Cross-Runtime Verification, Standardized `lm-eval`, and LoRA KL Repair (`v0.3`)

#### Real `torchao` Kernel Execution (`published_torchao_e2e.json`)
Executed directly from `quantprobe`-generated `torchao_recipe.py` scripts via `torchao 0.12.0` (`IntxWeightOnlyConfig`, `PerGroup(64)`) on `Qwen2.5-0.5B-Instruct` (NVIDIA GTX 1650 CUDA, `float16`):

| Condition | Target BPW | Task Pass Rate ↑ | Held-Out Prose PPL ↓ | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: |
| `fp16_reference` | 16.00 | 100.0% (18/18) | 123.81 | 1144.9 |
| `torchao_uniform_int3` | 3.25 | 5.6% (1/18) | 1763.42 | 973.6 |
| `torchao_mse_multitier_4.00` | 4.00 | 61.1% (11/18) | 324.76 | 974.5 |
| `torchao_quantprobe_multitier_4.00` | 4.00 | 44.4% (8/18) | **273.08** | **969.7** |
| `torchao_uniform_int4` | 4.25 | 77.8% (14/18) | 182.47 | 973.6 |
| **`torchao_quantprobe_multitier_4.75`** | **4.75** | **94.4% (17/18)** | **168.73** | **973.6** |

Notably, `torchao_quantprobe_multitier_4.75` (`87.5% int4 / 12.5% int8`) recovers **17/18 (94.4%)** tasks using real `torchao` kernels (+16.6 pp over Uniform INT4 at `168.73` vs `182.47` PPL). At `4.00 bpw`, `quantprobe_multitier` achieves lower held-out PPL (`273.08` vs `324.76`) while `torchao`'s asymmetric `QDQLayout` container avoids the repetition loops seen under strict symmetric simulated RTN on `mse_multitier_4.00`.

#### Cross-Architecture Study & EleutherAI `lm-evaluation-harness` (`published_smollm2_135m_multitier.json`, `published_lm_eval_cross_arch.json`)
- **Cross-architecture structured sweep (`SmolLM2-135M-Instruct`, `LlamaForCausalLM`):** Top-4 causal faults are again attention projections (`L0.k_proj`, `L29.v_proj`, `L0.q_proj`, `L29.o_proj`; weight-MSE Spearman $\rho = 0.340$). Across `3.50–4.75 bpw`, `quantprobe_multitier` reduces `AURC-KL` cleanly (`0.4523` vs `0.5724` `mse_multitier` vs `1.9217` `quantprobe_binary`) and leads task recovery at `4.25 bpw` (**33.3% vs 22.2%**) and `4.75 bpw` (**27.8% vs 22.2%**).
- **EleutherAI `lm-eval` (`arc_easy`, `winogrande`, `lambada_openai`; `limit=75` on Qwen2.5-0.5B, `limit=100` on SmolLM2-135M):** On `Qwen2.5-0.5B-Instruct` at **`4.00 bpw`**, `quantprobe_multitier` achieves **54.7% mean score** (`arc_easy` `62.7%`, `winogrande` `65.3%`, `lambada` `36.0%`, PPL `39.79`) vs **`45.3%` for `mse_multitier`** (**+9.4 pp**), nearly matching Uniform INT4 (`55.6%`) while smaller, and reaches **`56.0%` at `4.75 bpw`** (vs `56.9%` FP16). On `SmolLM2-135M-Instruct`, `quantprobe_multitier @ 4.75 bpw` scores **36.7%** (vs `34.7%` Uniform INT4, `41.3%` FP16; `lambada` PPL `74.24` vs `118.16`), whereas at `4.00 bpw` `arc_easy` favors `quantprobe_multitier` (`36.0% vs 33.0%`) while `lambada_openai` favors `mse_multitier` (`19.0% vs 11.0%`, mean `36.0% vs 33.3%`).

#### Surgical LoRA KL-Distillation Repair (`published_qwen25_05b_lora_kl_repair.json`)
Distilling rank-8 FP32 adapters over `mixed(8 prose + 6 dev)` inputs on `Qwen2.5-0.5B-Instruct` (56 steps, zero held-out data):

| Condition | Base BPW | Extra BPW | Effective BPW | Held-Out KL ↓ | Prose PPL ↓ | Task Pass ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_int3_baseline` | 3.250 | 0.0000 | 3.250 | 8.2349 | 2871.17 | 0.0% (0/18) |
| `int3_lora_kl_top16_mse` | 3.250 | +0.0067 | 3.257 | 5.2700 | 1444.63 | 0.0% (0/18) |
| `int3_lora_kl_top16_quantprobe` | 3.250 | +0.0119 | 3.262 | **3.4851** | **1319.51** | 0.0% (0/18) |
| `quantprobe_multitier_4.00_base` | 4.000 | 0.0000 | 4.000 | 0.3743 | 306.28 | 33.3% (6/18) |
| **`quantprobe_multitier_4.00_plus_lora`** | **4.000** | **+0.0119** | **4.012** | **0.1723** | **279.47** | **50.0% (9/18)** |

Adding just `+0.012 bpw` (`241K` params) over `quantprobe_multitier @ 4.00 bpw` halves held-out KL (`0.3743 -> 0.1723`) and lifts task accuracy **+16.7 pp (`33.3% -> 50.0%`)** while staying under Uniform INT4 (`4.250 bpw`). On bare Uniform INT3, targeting `quantprobe` modules outperforms targeting highest weight-MSE modules (`3.4851 vs 5.2700` KL), while showing that catastrophic INT3 layers still benefit from multi-tier structural allocation prior to LoRA refinement.

---

## 6. Limitations & Reproducibility

* **Execution & Kernels:** `SwitchableQuantLinear` verifies exact bit-packed memory footprints (`uint8` codes + `fp16` group metadata) and runs fast cached evals; live execution verification is provided for portable `torchao` kernels (`apply_torchao_precision_map`), while `llama.cpp` GGUF and `llm-compressor` vLLM artifacts export runnable flags/configs.
* **Dev Set Requirements for Lookahead, AWQ Mixing & LoRA KL Repair:** Domain-matched AWQ, greedy refinement, and mixed-batch LoRA distillation assume a small representative calibration/dev split strictly disjoint from `heldout_test`.
* **Model & Benchmark Scale:** Experiments focus on locally verifiable 0.135B–0.5B instruct models within a 4 GB consumer GPU ceiling; scaling to 3B–7B checkpoints via `benchmarks/scale_benchmark.py` and `--offload-ref` uses the same API and CLI flags.

### Reproducibility Manifest

- [`published_torchao_e2e.json`](../benchmarks/results/published_torchao_e2e.json)
- [`published_lm_eval_cross_arch.json`](../benchmarks/results/published_lm_eval_cross_arch.json)
- [`published_smollm2_135m_multitier.json`](../benchmarks/results/published_smollm2_135m_multitier.json)
- [`published_qwen25_05b_lora_kl_repair.json`](../benchmarks/results/published_qwen25_05b_lora_kl_repair.json)
- [`published_flagship_ablation_summary.json`](../benchmarks/results/published_flagship_ablation_summary.json)
- [`published_qwen25_05b_multitier_ablation.json`](../benchmarks/results/published_qwen25_05b_multitier_ablation.json)
- [`published_qwen25_05b_domain_awq.json`](../benchmarks/results/published_qwen25_05b_domain_awq.json)
- [`published_qwen25_05b_int4_greedy.json`](../benchmarks/results/published_qwen25_05b_int4_greedy.json)
- [`recipes/qwen25_05b_multitier_400bpw/`](../benchmarks/results/recipes/qwen25_05b_multitier_400bpw/quantprobe_recipe.json)
- [`published_real_summary.json`](../benchmarks/results/published_real_summary.json)
- [`published_synthetic_scorecard.json`](../benchmarks/results/published_synthetic_scorecard.json)
