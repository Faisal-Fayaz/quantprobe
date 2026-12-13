"""quantprobe: Mechanistic quantization fault localization & surgical mixed-precision repair."""

from .calibration import CalibrationAuditReport, ModuleCalibrationShift, audit_calibration_shift
from .evals import (
    StructuredTask,
    evaluate_perplexity,
    evaluate_structured_tasks,
    get_builtin_corpus,
)
from .localize import LocalizationReport, ModuleSensitivity, localize_faults
from .optimize import OptimizationResult, ParetoPoint, optimize_mixed_precision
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
    "evaluate_perplexity",
    "evaluate_structured_tasks",
    "generate_report",
    "get_builtin_corpus",
    "localize_faults",
    "optimize_mixed_precision",
    "quantize_model",
    "quantize_weight_matrix",
    "run_synthetic_demo",
    "trace_divergence",
]

__version__ = "0.1.0"
