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
    task_type: Optional[str] = None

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
        scores = self.formatted_scores
        return (
            f"success={scores['task_success']} "
            f"(completeness={scores['task_completeness']}, "
            f"relevancy={scores['task_relevancy']}, "
            f"correctness={scores['task_correctness']})"
        )

    @property
    def formatted_scores(self) -> Dict[str, str]:
        """Return human-readable percentage scores rounded to two decimals.

        The metric attributes remain normalized floats for comparisons,
        thresholds, and machine-readable integrations.
        """
        return {
            "task_completeness": f"{self.task_completeness:.2%}",
            "task_relevancy": f"{self.task_relevancy:.2%}",
            "task_correctness": f"{self.task_correctness:.2%}",
            "task_success": f"{self.task_success:.2%}",
        }

    def to_markdown_table(self, low_score_threshold: float = 0.70) -> str:
        """Render scores, detected causes, and improvement guidance as a table.

        A metric below ``low_score_threshold`` receives targeted guidance based
        on the deterministic signals collected during evaluation. This is a
        display helper; the normalized metric values are unchanged.
        """
        if not 0.0 <= low_score_threshold <= 1.0:
            raise ValueError("low_score_threshold must be between 0 and 1.")

        metrics = (
            ("Task completeness", "task_completeness", self.task_completeness),
            ("Task relevancy", "task_relevancy", self.task_relevancy),
            ("Task correctness", "task_correctness", self.task_correctness),
            ("Task success", "task_success", self.task_success),
        )
        lines = [
            "| Metric | Score | Status | Improvement |",
            "| --- | ---: | --- | --- |",
        ]
        for label, metric, score in metrics:
            is_low = score < low_score_threshold
            status = "Improve" if is_low else "Good"
            guidance = self._improvement_guidance(metric, low_score_threshold) if is_low else "-"
            lines.append(
                f"| {label} | {score:.2%} | {status} | {guidance} |"
            )
        return "\n".join(lines)

    def _improvement_guidance(self, metric: str, threshold: float) -> str:
        report = self.reports.get(metric)
        signals = report.signals if report else {}

        if metric == "task_completeness":
            improvements = []
            if signals.get("non_empty", 1.0) == 0.0:
                improvements.append("Provide the requested output")
            if signals.get("not_refusal", 1.0) == 0.0:
                improvements.append("Fulfill the request instead of refusing")
            if signals.get("not_truncated", 1.0) == 0.0:
                improvements.append("Finish the response and close code fences")
            if signals.get("placeholder_free", 1.0) == 0.0:
                improvements.append("Replace placeholders")
            if signals.get("constraint_adherence", 1.0) < 1.0:
                improvements.append("Satisfy explicit count, length, or format constraints")
            if signals.get("structural_completeness", 1.0) < 1.0:
                improvements.append("Fix invalid or incomplete output structure")
            if signals.get("content_depth", 1.0) < 0.70:
                improvements.append("Include the remaining requested parts")
            return "; ".join(improvements) or "Complete the requested output"

        if metric == "task_relevancy":
            improvements = []
            if signals.get("intent_coverage", 1.0) < 0.50:
                improvements.append("Address the requested task")
            if signals.get("query_term_coverage", 1.0) < 0.25:
                improvements.append("Cover key query requirements")
            if signals.get("bigram_coverage", 1.0) < 0.20:
                improvements.append("Address key multi-word concepts from the query")
            return "; ".join(improvements) or "Align more closely with the request"

        if metric == "task_correctness":
            improvements = []
            if signals.get("structural_validity", 1.0) < 1.0:
                improvements.append("Fix syntax or structure")
            if (
                signals.get("domain_requirement_check_applied", 0.0) == 1.0
                and signals.get("detected_requirement_coverage", 1.0) < 1.0
            ):
                improvements.append("Add missing required elements")
            if signals.get("numeric_fact_match", 1.0) < 0.80:
                improvements.append("Match key numbers and facts from the reference")
            if signals.get("reference_similarity", 1.0) < 0.70:
                improvements.append("Align with the reference answer")
            failed_validators = [
                name for name, result in self.validation_results.items() if not result.passed
            ]
            if failed_validators:
                improvements.append("Fix: " + ", ".join(failed_validators))
            return "; ".join(improvements) or "Add a reference answer or validator"

        low_metrics = [
            label.lower()
            for label, score in (
                ("completeness", self.task_completeness),
                ("relevancy", self.task_relevancy),
                ("correctness", self.task_correctness),
            )
            if score < threshold
        ]
        if low_metrics:
            return "Raise: " + ", ".join(low_metrics)
        return "Raise the lowest contributing metric"

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable evaluation report."""
        return {
            "task_completeness": self.task_completeness,
            "task_relevancy": self.task_relevancy,
            "task_correctness": self.task_correctness,
            "task_success": self.task_success,
            "formatted_scores": self.formatted_scores,
            "model": self.model,
            "task_type": self.task_type,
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

