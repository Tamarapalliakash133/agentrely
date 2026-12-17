"""Deterministic, dependency-free reliability evaluation."""

from __future__ import annotations

import ast
import html.parser
import json
import math
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .models import (
    EvaluationConfig,
    EvaluationResult,
    Judge,
    JudgeRequest,
    MetricReport,
    ValidationResult,
    Validator,
)

_WORD = re.compile(r"[a-zA-Z][a-zA-Z0-9_+-]*")
_FENCE = re.compile(r"```(?:[\w+-]+)?\s*\n?(.*?)```", re.DOTALL)
_PLACEHOLDER = re.compile(
    r"\b(todo|fixme|tbd|coming soon|your (?:code|implementation|content) here|"
    r"implement (?:this|me)|\.\.\.\s*(?:#|//|$))\b",
    re.IGNORECASE,
)
_TRUNCATED = re.compile(
    r"(?:\.\.\.|…|\b(?:continued|truncated|unfinished)\b)\s*$", re.IGNORECASE
)
_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "generate",
        "create",
        "give",
        "how",
        "i",
        "in",
        "is",
        "it",
        "make",
        "me",
        "of",
        "on",
        "or",
        "please",
        "provide",
        "show",
        "that",
        "the",
        "this",
        "to",
        "using",
        "with",
        "write",
        "you",
    }
)
_VOID_HTML_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _blend(original: float, additional: float, weight: float) -> float:
    """Blend two normalized values, with a zero-weight fast path."""
    return _clip((1.0 - weight) * original + weight * additional)


def _stem(token: str) -> str:
    """A deliberately small stemmer avoids adding a runtime NLP dependency."""
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]
    return token


def _terms(text: str) -> List[str]:
    return [_stem(word.lower()) for word in _WORD.findall(text) if word.lower() not in _STOP_WORDS]


def _extract_code(text: str) -> str:
    """Use the largest fenced block when a response has explanatory prose."""
    blocks = _FENCE.findall(text)
    return max(blocks, key=len).strip() if blocks else text.strip()


def _cosine_similarity(left: Sequence[str], right: Sequence[str]) -> float:
    if not left or not right:
        return 0.0
    left_counts, right_counts = Counter(left), Counter(right)
    dot = sum(left_counts[token] * right_counts.get(token, 0) for token in left_counts)
    left_norm = math.sqrt(sum(count * count for count in left_counts.values()))
    right_norm = math.sqrt(sum(count * count for count in right_counts.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def _f1_similarity(left: Sequence[str], right: Sequence[str]) -> float:
    if not left or not right:
        return 0.0
    overlap = sum((Counter(left) & Counter(right)).values())
    precision, recall = overlap / len(right), overlap / len(left)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


class _HTMLBalanceParser(html.parser.HTMLParser):
    """Enough HTML validation for a fast structural signal, not a full validator."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: List[str] = []
        self.errors: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag not in _VOID_HTML_TAGS:
            self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        return None

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID_HTML_TAGS:
            return
        if not self.stack:
            self.errors.append(f"unexpected closing </{tag}>")
        elif self.stack[-1] == tag:
            self.stack.pop()
        elif tag in self.stack:
            self.errors.append(f"misnested closing </{tag}>")
            self.stack.remove(tag)
        else:
            self.errors.append(f"unexpected closing </{tag}>")


def _looks_like_html(text: str, query: str) -> bool:
    return bool(re.search(r"</?[a-z][^>]*>", text, re.IGNORECASE)) or "html" in _terms(query)


def _looks_like_json(text: str, query: str) -> bool:
    stripped = _extract_code(text).lstrip()
    return "json" in _terms(query) or stripped.startswith(("{", "["))


def _looks_like_python(text: str, query: str) -> bool:
    code = _extract_code(text)
    return (
        "python" in _terms(query)
        or bool(re.search(r"(^|\n)\s*(def|class|import|from)\s+", code))
        or "```python" in text.lower()
    )


def _structural_report(query: str, output: str) -> MetricReport:
    """Check syntax where format detection is reliable; return neutral otherwise."""
    code = _extract_code(output)
    signals: Dict[str, float] = {}
    notes: List[str] = []
    checks: List[float] = []

    if _looks_like_json(output, query):
        try:
            json.loads(code)
            checks.append(1.0)
            signals["json_parse"] = 1.0
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            checks.append(0.0)
            signals["json_parse"] = 0.0
            notes.append(f"JSON could not be parsed: {exc.msg if isinstance(exc, json.JSONDecodeError) else exc}")

    if _looks_like_python(output, query):
        try:
            ast.parse(code)
            checks.append(1.0)
            signals["python_parse"] = 1.0
        except SyntaxError as exc:
            checks.append(0.0)
            signals["python_parse"] = 0.0
            notes.append(f"Python could not be parsed: {exc.msg}")

    if _looks_like_html(output, query):
        parser = _HTMLBalanceParser()
        parser.feed(code)
        parser.close()
        balanced = not parser.stack and not parser.errors
        checks.append(float(balanced))
        signals["html_balance"] = float(balanced)
        if parser.errors:
            notes.extend(parser.errors)
        if parser.stack:
            notes.append("unclosed HTML tags: " + ", ".join(parser.stack))

    if not checks:
        return MetricReport(
            score=0.75,
            signals={"format_detected": 0.0},
            notes=("No structured format detected; structural validity is neutral.",),
        )
    return MetricReport(score=sum(checks) / len(checks), signals=signals, notes=tuple(notes))


def _intent_coverage(query: str, output: str) -> Tuple[float, Tuple[str, ...]]:
    """Match a small set of high-value task intents missed by word overlap."""
    query_lower, output_lower = query.lower(), output.lower()
    requested: List[Tuple[str, Tuple[str, ...]]] = []
    if "html" in query_lower:
        requested.append(("HTML", ("<html", "<!doctype", "<form", "<div", "<input", "</")))
    if any(term in query_lower for term in ("registration", "register", "sign up", "signup")):
        requested.append(("registration", ("registration", "register", "sign up", "signup", "email", "password", "username")))
    if "form" in query_lower:
        requested.append(("form", ("<form", "<input", "<label", "<button", " form")))
    if "json" in query_lower:
        requested.append(("JSON", ("{", "[")))
    if "python" in query_lower:
        requested.append(("Python", ("def ", "class ", "import ", "```python")))
    if any(term in query_lower for term in ("sort", "sorting")):
        requested.append(("sorting", ("sort", "sorted", "quicksort", "mergesort", "bubblesort")))
    if any(term in query_lower for term in ("test", "unit test")):
        requested.append(("tests", ("assert", "pytest", "unittest", "test_")))

    if not requested:
        return 0.0, ()
    matched = [name for name, evidence in requested if any(item in output_lower for item in evidence)]
    return len(matched) / len(requested), tuple(matched)


def _completeness_report(query: str, output: str, structural: MetricReport) -> MetricReport:
    stripped = output.strip()
    if not stripped:
        return MetricReport(
            score=0.0,
            signals={"non_empty": 0.0, "content_depth": 0.0},
            notes=("Output is empty.",),
        )

    content_depth = min(len(stripped) / 100.0, 1.0)
    placeholder_free = not bool(_PLACEHOLDER.search(stripped))
    truncated = bool(_TRUNCATED.search(stripped)) or (stripped.count("```") % 2 == 1)
    score = (
        0.20
        + 0.30 * content_depth
        + 0.20 * float(not truncated)
        + 0.30 * structural.score
    )
    if not placeholder_free:
        score *= 0.55

    notes: List[str] = []
    if truncated:
        notes.append("Output appears truncated or has an unclosed code fence.")
    if not placeholder_free:
        notes.append("Output contains a placeholder or unfinished-work marker.")
    if structural.score < 1:
        notes.append("A detected structured format is incomplete or invalid.")
    return MetricReport(
        score=score,
        signals={
            "non_empty": 1.0,
            "content_depth": content_depth,
            "not_truncated": float(not truncated),
            "placeholder_free": float(placeholder_free),
            "structural_completeness": structural.score,
        },
        notes=tuple(notes),
    )


def _relevancy_report(query: str, output: str) -> MetricReport:
    query_terms, output_terms = _terms(query), _terms(output)
    if not query_terms or not output_terms:
        return MetricReport(
            score=0.0,
            signals={"query_term_coverage": 0.0, "term_f1": 0.0, "intent_coverage": 0.0},
            notes=("Query or output has no meaningful terms to compare.",),
        )

    query_set, output_set = set(query_terms), set(output_terms)
    term_coverage = len(query_set & output_set) / len(query_set)
    term_f1 = _f1_similarity(query_terms, output_terms)
    cosine = _cosine_similarity(query_terms, output_terms)
    intent, matched_intents = _intent_coverage(query, output)
    has_intent = bool(matched_intents) or any(
        word in query.lower()
        for word in ("html", "json", "python", "registration", "register", "form", "sort", "test")
    )

    if has_intent:
        score = 0.10 + 0.28 * term_coverage + 0.12 * term_f1 + 0.50 * intent
    else:
        score = 0.10 + 0.55 * term_coverage + 0.20 * term_f1 + 0.15 * cosine

    notes: List[str] = []
    if matched_intents:
        notes.append("Detected requested intent evidence: " + ", ".join(matched_intents) + ".")
    if term_coverage < 0.25:
        notes.append("Few meaningful query terms occur in the output.")
    return MetricReport(
        score=score,
        signals={
            "query_term_coverage": term_coverage,
            "term_f1": term_f1,
            "cosine_similarity": cosine,
            "intent_coverage": intent,
        },
        notes=tuple(notes),
    )


def _domain_requirements(
    query: str, output: str, structural: MetricReport
) -> Tuple[float, Tuple[str, ...], bool]:
    """Score only concrete requirements that can be checked without guessing."""
    query_lower, output_lower = query.lower(), output.lower()
    checks: List[Tuple[str, bool]] = []
    if "html" in query_lower and "form" in query_lower:
        checks.extend(
            (
                ("form element", "<form" in output_lower),
                ("email field", "email" in output_lower),
                ("password field", "password" in output_lower),
                ("submit control", "submit" in output_lower or "<button" in output_lower),
            )
        )
    elif "json" in query_lower:
        checks.append(("valid JSON", structural.signals.get("json_parse", 0.0) == 1.0))
    elif "python" in query_lower:
        checks.append(("valid Python", structural.signals.get("python_parse", 0.0) == 1.0))

    if not checks:
        return 0.50, ("No domain-specific requirement checker applied.",), False
    passed = [name for name, did_pass in checks if did_pass]
    missing = [name for name, did_pass in checks if not did_pass]
    notes: List[str] = []
    if passed:
        notes.append("Detected: " + ", ".join(passed) + ".")
    if missing:
        notes.append("Missing or not detected: " + ", ".join(missing) + ".")
    return len(passed) / len(checks), tuple(notes), True


def _reference_similarity(reference: str, output: str) -> float:
    reference_terms, output_terms = _terms(reference), _terms(output)
    token_score = 0.55 * _f1_similarity(reference_terms, output_terms) + 0.45 * _cosine_similarity(reference_terms, output_terms)
    character_score = SequenceMatcher(None, reference.strip().lower(), output.strip().lower()).ratio()
    return 0.70 * token_score + 0.30 * character_score


def _correctness_report(
    query: str,
    output: str,
    structural: MetricReport,
    relevancy: MetricReport,
    reference: Optional[str],
    config: EvaluationConfig,
    validation_results: Mapping[str, ValidationResult],
) -> MetricReport:
    requirement_score, requirement_notes, requirement_check_applied = _domain_requirements(
        query, output, structural
    )
    score = 0.25 + 0.35 * structural.score + 0.30 * requirement_score + 0.10 * relevancy.score
    signals: Dict[str, float] = {
        "structural_validity": structural.score,
        "detected_requirement_coverage": requirement_score,
        "domain_requirement_check_applied": float(requirement_check_applied),
        "relevancy_support": relevancy.score,
    }
    notes = list(requirement_notes)

    if reference is not None:
        reference_score = _reference_similarity(reference, output)
        score = _blend(score, reference_score, config.reference_weight)
        signals["reference_similarity"] = reference_score
        notes.append("Correctness was blended with reference-answer similarity.")
    else:
        notes.append("Without a reference or validator, correctness is a structural proxy, not proof of truth.")

    if validation_results:
        validation_score = sum(item.normalized_score for item in validation_results.values()) / len(validation_results)
        score = _blend(score, validation_score, config.validator_weight)
        signals["validator_score"] = validation_score
        notes.append("Correctness was blended with supplied validator results.")
    return MetricReport(score=score, signals=signals, notes=tuple(notes))


class AgentEvaluator:
    """Evaluate a generated agent output using transparent reliability signals.

    The default path is fully local and deterministic. A remote model is used
    only when the caller explicitly supplies a `judge` callable.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        config: Optional[EvaluationConfig] = None,
        judge: Optional[Judge] = None,
        judge_weight: float = 0.5,
    ) -> None:
        if not 0.0 <= judge_weight <= 1.0:
            raise ValueError("judge_weight must be between 0 and 1.")
        self.model = model
        self.config = config or EvaluationConfig()
        self.judge = judge
        self.judge_weight = judge_weight

    def evaluate(
        self,
        query: str,
        output: str,
        *,
        reference: Optional[str] = None,
        validators: Optional[Union[Sequence[Validator], Mapping[str, Validator]]] = None,
    ) -> EvaluationResult:
        """Evaluate one response.

        `validators` receive the output and may return a bool, a normalized
        score, or :class:`ValidationResult`. Validator exceptions are captured
        as failed validations so one flaky check does not break an evaluation
        pipeline.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if not isinstance(output, str):
            raise TypeError("output must be a string.")
        if reference is not None and not isinstance(reference, str):
            raise TypeError("reference must be a string when supplied.")

        structural = _structural_report(query, output)
        completeness = _completeness_report(query, output, structural)
        relevancy = _relevancy_report(query, output)
        validation_results = self._run_validators(output, validators)
        correctness = _correctness_report(
            query,
            output,
            structural,
            relevancy,
            reference,
            self.config,
            validation_results,
        )
        reports: Dict[str, MetricReport] = {
            "task_completeness": completeness,
            "task_relevancy": relevancy,
            "task_correctness": correctness,
            "structural_validity": structural,
        }
        reports = self._apply_judge(query, output, reference, reports)

        task_completeness = reports["task_completeness"].score
        task_relevancy = reports["task_relevancy"].score
        task_correctness = reports["task_correctness"].score
        success_weights = (
            self.config.completeness_weight,
            self.config.relevancy_weight,
            self.config.correctness_weight,
        )
        task_success = sum(
            score * weight
            for score, weight in zip(
                (task_completeness, task_relevancy, task_correctness), success_weights
            )
        ) / sum(success_weights)
        reports["task_success"] = MetricReport(
            score=task_success,
            signals={
                "task_completeness": task_completeness,
                "task_relevancy": task_relevancy,
                "task_correctness": task_correctness,
            },
            notes=("Weighted aggregate of completeness, relevancy, and correctness.",),
        )
        return EvaluationResult(
            task_completeness=task_completeness,
            task_relevancy=task_relevancy,
            task_correctness=task_correctness,
            task_success=task_success,
            reports=reports,
            validation_results=validation_results,
            model=self.model,
        )

    def _run_validators(
        self,
        output: str,
        validators: Optional[Union[Sequence[Validator], Mapping[str, Validator]]],
    ) -> Mapping[str, ValidationResult]:
        if not validators:
            return {}
        entries: Iterable[Tuple[str, Validator]]
        if isinstance(validators, Mapping):
            entries = validators.items()
        else:
            entries = ((getattr(validator, "__name__", f"validator_{index}"), validator) for index, validator in enumerate(validators, 1))

        results: Dict[str, ValidationResult] = {}
        for name, validator in entries:
            try:
                result = validator(output)
                results[str(name)] = self._coerce_validation_result(result)
            except Exception as exc:  # Validation is user code; preserve evaluation availability.
                results[str(name)] = ValidationResult(False, f"Validator raised {type(exc).__name__}: {exc}")
        return results

    @staticmethod
    def _coerce_validation_result(result: object) -> ValidationResult:
        if isinstance(result, ValidationResult):
            return result
        if isinstance(result, bool):
            return ValidationResult(result)
        if isinstance(result, (int, float)) and not isinstance(result, bool):
            score = _clip(float(result))
            return ValidationResult(score >= 0.5, score=score)
        raise TypeError("Validators must return bool, float, or ValidationResult.")

    def _apply_judge(
        self,
        query: str,
        output: str,
        reference: Optional[str],
        reports: Mapping[str, MetricReport],
    ) -> Dict[str, MetricReport]:
        updated = dict(reports)
        if self.judge is None:
            return updated
        request = JudgeRequest(
            query=query,
            output=output,
            reference=reference,
            deterministic_reports=reports,
            model=self.model,
        )
        try:
            judged_scores = self.judge(request)
            if not isinstance(judged_scores, Mapping):
                raise TypeError("Judge must return a mapping of metric scores.")
            accepted = {"task_completeness", "task_relevancy", "task_correctness"}
            for metric, judge_score in judged_scores.items():
                if metric not in accepted:
                    continue
                if not isinstance(judge_score, (int, float)) or isinstance(judge_score, bool):
                    raise TypeError(f"Judge score for {metric} must be numeric.")
                original = updated[metric]
                updated[metric] = MetricReport(
                    score=_blend(original.score, float(judge_score), self.judge_weight),
                    signals={**original.signals, "judge_score": _clip(float(judge_score))},
                    notes=tuple(original.notes) + ("Blended with explicitly supplied judge score.",),
                )
        except Exception as exc:  # A judge outage should not suppress local evaluation.
            metric = "task_correctness"
            original = updated[metric]
            updated[metric] = MetricReport(
                score=original.score,
                signals=original.signals,
                notes=tuple(original.notes) + (f"Judge was ignored after {type(exc).__name__}: {exc}",),
            )
        return updated

