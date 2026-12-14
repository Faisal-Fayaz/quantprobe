# Architecture

`quantprobe` separates quantization diagnosis and mixed-precision repair into six modular components so any PyTorch or HuggingFace causal language model can be quantized, probed across precision tiers, exported to external runtimes, and compared cleanly without duplicating weight tensors.

## 1. Multi-Tier Bit-Packed Wrapper (`quantizers.py`)

Every targeted `nn.Linear` module is replaced in-place by `SwitchableQuantLinear`, storing:
- **`ref_weight`** (`fp16` / `fp32`, optionally offloaded to CPU via `offload_ref_to_cpu=True`)
- **`quant_state` & `tier_states`** (`uint8` bit-packed codes for `int2`, `int3`, `int4`, `int8` + `fp16` group scales/zeros + optional AWQ per-input-channel salience scale `input_scale`)

Switching precision (`set_mode`, `set_precision_map`, `prepare_tiers`) toggles active tiers without re-allocating model topology. Inside `cached_eval()`, dequantized matrices are cached cleanly per `(device, dtype, active_tier)` without evicting quantized buffers when GPU-resident reference weights run. `weight_footprint()` accounts for packed codes plus scale/zero metadata, and tied `embed_tokens`/`lm_head` pointers are detected via `data_ptr()`.

## 2. Paired Divergence Tracer (`trace.py` & `adapters.py`)

`inspect_model_structure()` resolves ordered transformer blocks, `final_norm`, and `lm_head` across HuggingFace causal LMs (Qwen2, Llama, SmolLM2, GPT-2) and `TinyTransformerLM`.

`trace_divergence()` aligns `"ref"` and candidate passes (supporting both binary `ref_override_names` and full multi-tier `precision_map`, restoring active module state on exit) and records token KL/JS, Top-1 flips, margin collapse, residual drift, and chunked (32-token) streaming logit-lens divergence.

## 3. Fault Localization & Calibration Shift (`localize.py` & `calibration.py`)

- **`localize_faults()`** implements counterfactual `causal_rescue`, `causal_fault`, $O(L)$ `layer_rescue`, and single-pass parameter-gradient-free `taylor` attribution, alongside Spearman correlations against `weight_mse` and `weight_rel_l2`.
- **`audit_calibration_shift()`** compares activation kurtosis, $>6\sigma$ outlier spikes, channel peak overflow rates, salience cosine similarity, and AWQ output SQNR gaps across prose vs. structured tasks (evaluating AWQ math directly on the device of `_packed_codes` even when `ref_weight` is offloaded).

## 4. Surgical Precision Optimizers (`optimize.py`)

- **Binary Knapsack & Baselines (`optimize_mixed_precision`):** solves exact `extra_fp16_bytes` 0–1 knapsack vs. `first_last`, `weight_mse`, and `random`.
- **Coupled Greedy Refinement (`select_greedy_dev_refined`):** iteratively evaluates top remaining sensitivity/MB candidates on `dev_batches` and stops early when no candidate produces positive dev-KL drop.
- **Floor-Aware Multi-Tier MCKP (`select_multi_tier_mckp`, `optimize_multi_tier_precision`):** raises uniform tier floor (`auto_floor=True`) once budget exceeds a higher uniform tier, calibrates per-tier causal recovery on dev batches (`estimate_tier_kl_recovery`), and solves Multiple-Choice Knapsack DP across `{int3, int4, int8, ref}` vs. `mse_multitier` and `quantprobe_binary`.

## 5. Deployment Exporters, EleutherAI Harness & LoRA KL Repair (`export.py`, `harness.py`, `distill.py`, `compare.py`)

- **`export.py`**: converts HF/GPT-2 module paths into GGUF tensor names (`hf_to_gguf_tensor_name`) and emits `llama_quantize.sh` (`--tensor-type` overrides), portable `torchao_recipe.py` (`IntxWeightOnlyConfig` across `int2`/`int3`/`int4`/`int8` + live `apply_torchao_precision_map()`), `quantprobe_recipe.json` (`llm-compressor` ignore/scheme overrides), and HuggingFace bundle metadata (`quantprobe_hf_config.json`, `MODEL_CARD_SNIPPET.md`).
- **`harness.py`**: wraps `MixedPrecisionModel` or live `torchao`-quantized PyTorch modules into EleutherAI `lm-evaluation-harness` (`evaluate_with_lm_eval`, `compare_lm_eval_configurations`) inside `cached_eval()` without reloading base weights.
- **`distill.py`**: attaches frozen-base FP32 low-rank adapters (`LoRALinearRepair`) strictly on top-$k$ `quantprobe`-localized modules and runs CPU-cached teacher KL distillation (`distill_quantized_repair`) within 4 GB VRAM.
- **`compare.py`**: diffs saved JSON reports (`compare_saved_reports`) or live tier configurations (`compare_live_configurations`) to surface Spearman sensitivity shifts and task-level `recovered` / `regressed` transitions.

## 6. High-Level API, CLI & Interactive Report (`api.py`, `cli.py`, `report.py`)

`probe_model()` orchestrates end-to-end quantization, tracing, localization, domain-shift audit, binary or multi-tier optimization, and recipe export in one call, powering `quantprobe audit`. The CLI additionally provides offline `demo`, `export`, `diff`, `report`, `benchmark` (`lm-eval`), and `repair-lora` subcommands, rendering a zero-dependency interactive dark-mode `report.html` with stacked multi-tier allocation bars and copy-ready deployment snippets.
