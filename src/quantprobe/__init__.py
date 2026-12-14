"""quantprobe: Mechanistic quantization fault localization & surgical mixed-precision repair."""

from .api import probe_model
from .calibration import CalibrationAuditReport, ModuleCalibrationShift, audit_calibration_shift
from .compare import (
    CheckpointDiff,
    compare_live_configurations,
    compare_saved_reports,
    load_json_report,
)
from .evals import (
    StructuredTask,
    evaluate_perplexity,
    evaluate_structured_tasks,
    get_builtin_corpus,
)
from .export import (
    export_all_recipes,
    export_llama_cpp_recipe,
    export_llm_compressor_recipe,
    export_torchao_recipe,
    hf_to_gguf_tensor_name,
    resolve_precision_map_from_payload,
)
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
    "DivergenceTrace",
    "LayerDivergence",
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
    "audit_calibration_shift",
    "compare_live_configurations",
    "compare_saved_reports",
    "evaluate_perplexity",
    "evaluate_structured_tasks",
    "export_all_recipes",
    "export_llama_cpp_recipe",
    "export_llm_compressor_recipe",
    "export_torchao_recipe",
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

__version__ = "0.2.0"
