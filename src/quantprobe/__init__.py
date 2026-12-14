"""quantprobe: Mechanistic quantization fault localization & surgical mixed-precision repair."""

from .api import probe_model
from .calibration import CalibrationAuditReport, ModuleCalibrationShift, audit_calibration_shift
from .compare import (
    CheckpointDiff,
    compare_live_configurations,
    compare_saved_reports,
    load_json_report,
)
from .distill import (
    DistillationReport,
    LoRALinearRepair,
    attach_lora_repairs,
    detach_lora_repairs,
    distill_quantized_repair,
    extract_lora_state_dict,
)
from .evals import (
    StructuredTask,
    evaluate_perplexity,
    evaluate_structured_tasks,
    get_builtin_corpus,
)
from .export import (
    apply_torchao_precision_map,
    export_all_recipes,
    export_huggingface_bundle,
    export_llama_cpp_recipe,
    export_llm_compressor_recipe,
    export_torchao_recipe,
    hf_to_gguf_tensor_name,
    resolve_precision_map_from_payload,
)
from .harness import compare_lm_eval_configurations, evaluate_with_lm_eval
from .localize import LocalizationReport, ModuleSensitivity, localize_faults
from .optimize import (
    OptimizationResult,
    ParetoPoint,
    optimize_mixed_precision,
    optimize_multi_tier_precision,
    select_greedy_dev_refined,
    select_multi_tier_mckp,
)
from .quantizers import (
    MixedPrecisionModel,
    QuantConfig,
    QuantizedWeightState,
    SwitchableQuantLinear,
    quantize_model,
    quantize_weight_matrix,
)
from .report import generate_report
from .synthetic import TinyTransformerLM, run_synthetic_demo
from .trace import DivergenceTrace, LayerDivergence, ModuleDivergence, trace_divergence

__all__ = [
    "CalibrationAuditReport",
    "CheckpointDiff",
    "DistillationReport",
    "DivergenceTrace",
    "LayerDivergence",
    "LoRALinearRepair",
    "LocalizationReport",
    "MixedPrecisionModel",
    "ModuleCalibrationShift",
    "ModuleDivergence",
    "ModuleSensitivity",
    "OptimizationResult",
    "ParetoPoint",
    "QuantConfig",
    "QuantizedWeightState",
    "StructuredTask",
    "SwitchableQuantLinear",
    "TinyTransformerLM",
    "apply_torchao_precision_map",
    "attach_lora_repairs",
    "audit_calibration_shift",
    "compare_live_configurations",
    "compare_lm_eval_configurations",
    "compare_saved_reports",
    "detach_lora_repairs",
    "distill_quantized_repair",
    "evaluate_perplexity",
    "evaluate_structured_tasks",
    "evaluate_with_lm_eval",
    "export_all_recipes",
    "export_huggingface_bundle",
    "export_llama_cpp_recipe",
    "export_llm_compressor_recipe",
    "export_torchao_recipe",
    "extract_lora_state_dict",
    "generate_report",
    "get_builtin_corpus",
    "hf_to_gguf_tensor_name",
    "load_json_report",
    "localize_faults",
    "optimize_mixed_precision",
    "optimize_multi_tier_precision",
    "probe_model",
    "quantize_model",
    "quantize_weight_matrix",
    "resolve_precision_map_from_payload",
    "run_synthetic_demo",
    "select_greedy_dev_refined",
    "select_multi_tier_mckp",
    "trace_divergence",
]

__version__ = "0.3.0"
