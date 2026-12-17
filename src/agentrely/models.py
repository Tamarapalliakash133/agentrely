"""Public result and configuration models for AgentRely."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Union


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass(frozen=True)
class ValidationResult:
    """The outcome of a user-supplied, execution-backed validation.

    `score` may be passed directly instead of `passed` for partial credit.
    """

    passed: bool
    message: str = ""
    score: Optional[float] = None

    @property
    def normalized_score(self) -> float:
        return _clip(self.score if self.score is not None else float(self.passed))


ValidatorReturn = Union[bool, float, ValidationResult]
Validator = Callable[[str], ValidatorReturn]
Judge = Callable[["JudgeRequest"], Mapping[str, float]]


@dataclass(frozen=True)
class EvaluationConfig:
    """Controls how deterministic scores are combined.

    Success weights are normalized at evaluation time, so they need not sum to
    one. `reference_weight` and `validator_weight` control their influence on
    correctness only.
    """

    completeness_weight: float = 0.30
    relevancy_weight: float = 0.35
    correctness_weight: float = 0.35
    reference_weight: float = 0.45
    validator_weight: float = 0.65

    def __post_init__(self) -> None:
        values = (
            self.completeness_weight,
            self.relevancy_weight,
            self.correctness_weight,
            self.reference_weight,
            self.validator_weight,
        )
        if any(value < 0 for value in values):
            raise ValueError("EvaluationConfig weights must be non-negative.")
        if sum(values[:3]) == 0:
            raise ValueError("At least one task-success metric weight must be positive.")


@dataclass(frozen=True)
class MetricReport:
    """An interpretable metric score and the signals that produced it."""

    score: float
    signals: Mapping[str, float] = field(default_factory=dict)
    notes: Sequence[str] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "score", _clip(self.score))
        object.__setattr__(
            self,
            "signals",
            {name: _clip(value) for name, value in self.signals.items()},
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "signals": dict(self.signals),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class JudgeRequest:
    """Context supplied to an explicitly configured LLM or domain judge."""

    query: str
    output: str
    reference: Optional[str]
    deterministic_reports: Mapping[str, MetricReport]
    model: Optional[str] = None


@dataclass(frozen=True)
class EvaluationResult:
    """JSON-ready normalized scores returned by :class:`AgentEvaluator`."""

    task_completeness: float
    task_relevancy: float
    task_correctness: float
    task_success: float
    reports: Mapping[str, MetricReport]
    validation_results: Mapping[str, ValidationResult] = field(default_factory=dict)
    model: Optional[str] = None

    def __post_init__(self) -> None:
        for name in (
            "task_completeness",
            "task_relevancy",
            "task_correctness",
            "task_success",
        ):
            object.__setattr__(self, name, _clip(getattr(self, name)))

    @property
    def summary(self) -> str:
        """Compact human-readable hand-off suitable for logs and CI output."""
        return (
            f"success={self.task_success:.2f} "
            f"(completeness={self.task_completeness:.2f}, "
            f"relevancy={self.task_relevancy:.2f}, "
            f"correctness={self.task_correctness:.2f})"
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable evaluation report."""
        return {
            "task_completeness": self.task_completeness,
            "task_relevancy": self.task_relevancy,
            "task_correctness": self.task_correctness,
            "task_success": self.task_success,
            "model": self.model,
            "reports": {name: report.to_dict() for name, report in self.reports.items()},
            "validation_results": {
                name: {
                    "passed": result.passed,
                    "score": result.normalized_score,
                    "message": result.message,
                }
                for name, result in self.validation_results.items()
            },
        }

