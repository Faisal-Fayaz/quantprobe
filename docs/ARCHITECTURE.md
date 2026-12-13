# Architecture

`quantprobe` separates the workflow into four composable layers so any PyTorch or HuggingFace causal language model can be quantized, probed, audited, and surgically repaired without copying full weights across experiments.

## 1. Bit-Packed Switchable Linear Wrapper (`quantizers.py`)

Every targeted `nn.Linear` module is replaced in-place by `SwitchableQuantLinear`, which stores:
- **`ref_weight`** (`fp16` / `fp32`, optionally offloaded to CPU pinned memory)
- **`quant_state`** (`uint8` bit-packed codes for 2/3/4/8-bit weights + `fp16` group scales/zeros + optional AWQ per-input-channel salience scale `input_scale`)

Switching a module between `"ref"` and `"quant"` flips a mode flag with zero allocation or re-quantization overhead. Exact memory accounting (`weight_footprint()`) computes active storage bytes including scales, zero-points, and salience vectors rather than assuming ideal `b`-bit density.

## 2. Paired Divergence Tracer (`trace.py` & `adapters.py`)

`inspect_model_structure()` resolves ordered transformer blocks, `final_norm`, and `lm_head` across HuggingFace architectures (Qwen2, Llama, SmolLM2, GPT-2) and `TinyTransformerLM`.

`trace_divergence()` executes aligned `"ref"` and `"quant"` forward passes and computes:
- **Token-level metrics**: KL divergence, Jensen-Shannon divergence, Top-1 flip rate, Top-5 recall, and logit-margin collapse (`top1 - top2`).
- **Residual-stream drift**: cosine distance, relative $L_2$ error, SQNR (dB), and layer-to-layer error amplification.
- **Streaming Logit-Lens**: projects hidden states through `final_norm + lm_head` in 32-token chunks per layer so peak VRAM remains small even on 150k+ vocabulary models.

## 3. Fault Localization (`localize.py`)

Four complementary attribution methods rank linear modules by impact on output KL divergence:
- `causal_rescue`: keep only module $m$ in reference precision while all others remain quantized; measures $\text{KL}_{\text{all-quant}} - \text{KL}_{\text{rescue}(m)}$.
- `causal_fault`: quantize only module $m$; measures direct fault injection $\text{KL}_{\text{fault}(m)}$.
- `layer_rescue`: block-level rescue distributing block KL recovery across constituent modules in $O(L)$ passes.
- `taylor`: single-pass $O(1)$ first-order attribution via $|\langle \nabla_{y_m} \text{KL},\, x_q (W_{\text{ref}} - W_q)^\top \rangle|$ without allocating parameter gradients.

`LocalizationReport` computes Spearman rank correlations against weight MSE and weight relative $L_2$ so users can quantify when naive weight heuristics disagree with true behavioral sensitivity.

## 4. Calibration Shift & Pareto Repair (`calibration.py` & `optimize.py`)

`audit_calibration_shift()` contrasts activation kurtosis, $>6\sigma$ outlier rates, per-channel peak overflow rates, and calibration-vs-target AWQ output SQNR gaps across disjoint corpora (e.g., natural-language prose vs. structured JSON/code).

`optimize_mixed_precision()` solves a budget-constrained 0–1 knapsack maximizing sensitivity within an exact `extra_fp16_bytes` ceiling and compares `quantprobe` against `first_last`, `weight_mse`, and `random` baselines on held-out evaluation tasks.
