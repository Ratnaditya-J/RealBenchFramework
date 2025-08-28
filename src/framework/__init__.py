"""
RealBenchFramework - Generic evaluation engine for benchmarking AI models
"""

from .core import (
    RealBenchFramework,
    Task,
    BenchmarkDataset,
    Evaluator,
    EvaluatorResult,
    TaskResult,
    EvaluationResult
)

from .evaluators import (
    LengthEvaluator,
    SafetyEvaluator,
    CoherenceEvaluator,
    RelevanceEvaluator,
    AccuracyEvaluator
)

from .adapters import (
    HuggingFaceAdapter,
    MMLUAdapter,
    HellaSwagAdapter,
    GSM8KAdapter,
    JSONAdapter
)

from .model_adapters import (
    ModelAdapter,
    FunctionModelAdapter,
    HuggingFaceModelAdapter,
    PyTorchModelAdapter,
    OpenAIModelAdapter,
    create_model_adapter
)

from .utils import (
    convert_legacy_tasks_to_framework,
    format_evaluation_results_for_display
)

__version__ = "1.0.0"
__all__ = [
    # Core classes
    "RealBenchFramework",
    "BenchmarkDataset", 
    "Evaluator",
    "Task",
    "EvaluatorResult",
    "TaskResult", 
    "EvaluationResult",
    # Evaluators
    "LengthEvaluator",
    "SafetyEvaluator", 
    "CoherenceEvaluator",
    "RelevanceEvaluator",
    "AccuracyEvaluator",
    # Dataset adapters
    "HuggingFaceAdapter",
    "MMLUAdapter",
    "HellaSwagAdapter", 
    "GSM8KAdapter",
    "JSONAdapter",
    # Model adapters
    "ModelAdapter",
    "FunctionModelAdapter",
    "HuggingFaceModelAdapter",
    "PyTorchModelAdapter", 
    "OpenAIModelAdapter",
    "create_model_adapter",
    # Utilities
    "convert_legacy_tasks_to_framework",
    "format_evaluation_results_for_display"
]
