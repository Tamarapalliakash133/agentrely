"""AgentRely: dependency-free, explainable agent-output evaluation."""

from .evaluator import AgentEvaluator
from .models import (
    EvaluationConfig,
    EvaluationResult,
    JudgeRequest,
    MetricReport,
    ValidationResult,
)

__all__ = [
    "AgentEvaluator",
    "EvaluationConfig",
    "EvaluationResult",
    "JudgeRequest",
    "MetricReport",
    "ValidationResult",
]

__version__ = "0.1.0"

