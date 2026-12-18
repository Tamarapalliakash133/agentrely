"""Deterministic, dependency-free reliability evaluation for AI agents."""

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

SUPPORTED_TASK_TYPES = frozenset({"coding", "research", "planning", "extraction", "qa"})

_WORD = re.compile(r"[a-zA-Z][a-zA-Z0-9_+-]*")
_NUMBER = re.compile(r"(?<![a-zA-Z0-9_])[$€£¥]?\d+(?:[.,]\d+)?%?(?![a-zA-Z0-9_])")
_FENCE = re.compile(r"```(?:[\w+-]+)?\s*\n?(.*?)```", re.DOTALL)
_URL_OR_CITATION = re.compile(
    r"(?:https?://\S+|\[[^\]]+\]\(https?://[^)]+\)|\[\d+\]|"
    r"\b(?:according to|source:|sources:|reference:|references:|et al\.)\b)",
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(
    r"\b(todo|fixme|tbd|coming soon|your (?:code|implementation|content) here|"
    r"implement (?:this|me)|citation needed|insert .+ here|\.\.\.\s*(?:#|//|$))\b",
    re.IGNORECASE,
)
_TRUNCATED = re.compile(
    r"(?:\.\.\.|…|\b(?:continued|truncated|unfinished)\b)\s*$", re.IGNORECASE
)
_REFUSAL = re.compile(
    r"\b(i (?:cannot|can't|am unable to|do not have access|don't have access)|"
    r"as an ai(?: language model)?|cannot fulfill this request|"
    r"i(?:'m| am) sorry,?\s+(?:but )?i (?:cannot|can't))\b",
    re.IGNORECASE,
)
_LIST_ITEM = re.compile(r"^\s*(?:[-*•+]|\d+[.)]|-\s*\[[ xX]\])\s+\S+", re.MULTILINE)
_NUMBERED_STEP = re.compile(r"^\s*(?:\d+[.)]|step\s+\d+[:.)]?)\s+\S+", re.MULTILINE | re.IGNORECASE)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+\S+", re.MULTILINE)
_SENTENCE_SPLIT = re.compile(r"[.!?]+(?:\s+|$)")

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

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


_INSTRUCTION_WORDS = frozenset(
    {
        "analyze",
        "analyse",
        "brief",
        "bullet",
        "bullets",
        "cite",
        "citation",
        "citations",
        "compare",
        "comparison",
        "concise",
        "explain",
        "extract",
        "format",
        "list",
        "markdown",
        "overview",
        "plan",
        "research",
        "roadmap",
        "short",
        "source",
        "sources",
        "step",
        "steps",
        "summarize",
        "summary",
        "table",
    }
)


def _has_word(text_lower: str, word: str) -> bool:
    return bool(re.search(rf"\b{re.escape(word)}\b", text_lower))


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


def _bigrams(tokens: Sequence[str]) -> List[Tuple[str, str]]:
    if len(tokens) < 2:
        return []
    return [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]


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


def _detect_task_type(query: str, output: str, explicit: Optional[str]) -> str:
    """Classify the agent task type deterministically or validate an explicit type."""
    if explicit is not None and explicit != "auto":
        normalized = explicit.strip().lower()
        if normalized not in SUPPORTED_TASK_TYPES:
            supported = ", ".join(sorted(SUPPORTED_TASK_TYPES))
            raise ValueError(f"Unsupported task_type {explicit!r}. Expected one of: {supported}, auto.")
        return normalized

    q = query.lower()
    if any(
        kw in q
        for kw in (
            "research",
            "analyze",
            "analyse",
            "analysis",
            "compare",
            "comparison",
            " vs ",
            "versus",
            "pros and cons",
            "trade-off",
            "tradeoff",
            "literature",
            "market",
            "trend",
            "survey",
            "findings",
            "evidence",
            "cite",
            "citation",
            "sources",
            "report",
            "overview",
            "benchmark",
        )
    ):
        return "research"
    if any(
        kw in q
        for kw in (
            "plan",
            "roadmap",
            "workflow",
            "step-by-step",
            "steps",
            "checklist",
            "runbook",
            "strategy",
            "schedule",
            "action items",
            "architecture",
        )
    ):
        return "planning"
    if any(
        kw in q
        for kw in (
            "extract",
            "parse",
            "markdown table",
            "table",
            "csv",
            "classify",
            "categorize",
            "key-value",
            "schema",
        )
    ):
        return "extraction"
    if any(
        kw in q
        for kw in (
            "html",
            "python",
            "json",
            "sql",
            "javascript",
            "typescript",
            "code",
            "function",
            "class",
            "script",
            "unit test",
            "regex",
            "css",
            "sort",
        )
    ) or bool(_FENCE.search(output)):
        return "coding"
    return "qa"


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


def _looks_like_sql(text: str, query: str) -> bool:
    q = query.lower()
    code = _extract_code(text)
    return "sql" in _terms(query) or "```sql" in text.lower() or (
        "query" in q and bool(re.search(r"\b(select|insert|update|delete|create table)\b", code, re.IGNORECASE))
    )


def _check_markdown_table(text: str) -> Optional[float]:
    lines = [line.strip() for line in text.splitlines() if "|" in line]
    if len(lines) < 2:
        return None
    sep_idx = next(
        (i for i, line in enumerate(lines) if re.match(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$", line)),
        None,
    )
    if sep_idx is None or sep_idx == 0:
        return 0.0
    col_counts = [len([c for c in line.strip("|").split("|")]) for line in lines]
    header_cols = col_counts[sep_idx - 1]
    if header_cols < 2:
        return 0.0
    consistent = sum(1 for c in col_counts if c == header_cols)
    return consistent / len(col_counts)


def _check_csv(text: str) -> float:
    code = _extract_code(text)
    lines = [line.strip() for line in code.splitlines() if line.strip()]
    if len(lines) < 2:
        return 0.0
    counts = [len(line.split(",")) for line in lines]
    if counts[0] < 2:
        return 0.0
    consistent = sum(1 for c in counts if c == counts[0])
    return consistent / len(counts)


def _prose_coherence(text: str) -> float:
    """Assess basic structural sanity of plain-text responses without coding bias."""
    stripped = text.strip()
    if not stripped:
        return 0.0
    words = _WORD.findall(stripped)
    if len(words) < 3:
        return 0.35
    unique_ratio = len({w.lower() for w in words}) / len(words)
    if len(words) >= 12 and unique_ratio < 0.25:
        return 0.30
    paren_ok = abs(stripped.count("(") - stripped.count(")")) <= 1
    bracket_ok = abs(stripped.count("[") - stripped.count("]")) <= 1
    quote_ok = stripped.count('"') % 2 == 0
    balance_score = (float(paren_ok) + float(bracket_ok) + float(quote_ok)) / 3.0
    return _clip(0.55 + 0.30 * balance_score + 0.15 * min(unique_ratio / 0.5, 1.0))


def _structural_report(query: str, output: str) -> MetricReport:
    """Check syntax and structural integrity across coding and non-coding formats."""
    code = _extract_code(output)
    q_lower = query.lower()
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

    if _looks_like_sql(output, query):
        has_sql = bool(re.search(r"\b(select\s+.+?\s+from|insert\s+into|update\s+\w+\s+set|delete\s+from|create\s+table)\b", code, re.IGNORECASE | re.DOTALL))
        checks.append(float(has_sql))
        signals["sql_structure"] = float(has_sql)
        if not has_sql:
            notes.append("Expected valid SQL statement structure.")

    table_score = _check_markdown_table(output)
    if "table" in q_lower or table_score is not None:
        resolved_table = 0.0 if table_score is None else table_score
        checks.append(resolved_table)
        signals["markdown_table"] = resolved_table
        if resolved_table < 1.0:
            notes.append("Markdown table is missing or has inconsistent columns.")

    if "csv" in q_lower:
        csv_score = _check_csv(output)
        checks.append(csv_score)
        signals["csv_structure"] = csv_score
        if csv_score < 1.0:
            notes.append("CSV output is missing or has inconsistent column counts.")

    if any(term in q_lower for term in ("bullet", "numbered list", "checklist", "step-by-step", "steps")):
        items = _LIST_ITEM.findall(output) or _NUMBERED_STEP.findall(output)
        list_score = 1.0 if len(items) >= 2 else (0.5 if len(items) == 1 else 0.0)
        checks.append(list_score)
        signals["list_structure"] = list_score
        if list_score < 1.0:
            notes.append("Expected a structured list or steps.")

    if not checks:
        prose_score = _prose_coherence(output)
        return MetricReport(
            score=prose_score,
            signals={"format_detected": 0.0, "prose_coherence": prose_score},
            notes=("Evaluated plain-text structural coherence (no strict code/table format requested).",),
        )
    return MetricReport(score=sum(checks) / len(checks), signals=signals, notes=tuple(notes))


def _parse_count_target(query_lower: str) -> Optional[Tuple[int, bool]]:
    """Extract explicit item count constraints like '3 bullet points' or 'at least 5 steps'."""
    pattern = re.compile(
        r"\b(?P<at_least>at least\s+|minimum\s+)?(?P<num>\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(?:bullet(?:\s+point)?s?|points?|items?|steps?|reasons?|examples?|risks?|findings?|options?|recommendations?|takeaways?|ways?)\b"
    )
    match = pattern.search(query_lower)
    if not match:
        top_match = re.search(r"\btop\s+(\d+|two|three|four|five|six|seven|eight|nine|ten)\b", query_lower)
        if not top_match:
            return None
        raw = top_match.group(1)
        val = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
        return val, False
    raw = match.group("num")
    val = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
    return val, bool(match.group("at_least"))


def _constraint_report(query: str, output: str) -> Tuple[float, bool, Dict[str, float], Tuple[str, ...]]:
    """Check explicit count, length, and citation/comparison constraints in the query."""
    q_lower = query.lower()
    stripped = output.strip()
    checks: List[float] = []
    signals: Dict[str, float] = {}
    notes: List[str] = []

    count_target = _parse_count_target(q_lower)
    if count_target is not None:
        target, at_least = count_target
        items = _LIST_ITEM.findall(stripped)
        if not items:
            items = _NUMBERED_STEP.findall(stripped)
        actual = len(items)
        if actual == 0 and target > 0:
            paragraphs = [p for p in re.split(r"\n\s*\n", stripped) if p.strip()]
            actual = len(paragraphs) if len(paragraphs) > 1 else 0
        if at_least:
            c_score = 1.0 if actual >= target else actual / max(target, 1)
        else:
            c_score = 1.0 if actual == target else (min(actual, target) / max(actual, target) if actual > 0 else 0.0)
        checks.append(c_score)
        signals["count_constraint"] = c_score
        if c_score < 1.0:
            notes.append(f"Expected {'>=' if at_least else ''}{target} items, found {actual}.")

    word_limit = re.search(r"\b(?:under|max|maximum|at most|within)\s+(\d+)\s+words?\b", q_lower)
    if word_limit:
        max_words = int(word_limit.group(1))
        actual_words = len(_WORD.findall(stripped))
        w_score = 1.0 if actual_words <= max_words else max(0.0, 1.0 - (actual_words - max_words) / max(max_words, 1))
        checks.append(w_score)
        signals["word_limit_constraint"] = w_score
        if w_score < 1.0:
            notes.append(f"Exceeded word limit ({actual_words}/{max_words} words).")

    if "in one sentence" in q_lower or "single sentence" in q_lower:
        sentences = [s for s in _SENTENCE_SPLIT.split(stripped) if s.strip()]
        s_score = 1.0 if len(sentences) == 1 else (0.5 if len(sentences) == 2 else 0.0)
        checks.append(s_score)
        signals["sentence_limit_constraint"] = s_score
        if s_score < 1.0:
            notes.append(f"Expected 1 sentence, found {len(sentences)}.")

    if any(term in q_lower for term in ("cite", "citation", "sources", "with links", "include url", "references")):
        has_citation = bool(_URL_OR_CITATION.search(stripped))
        checks.append(float(has_citation))
        signals["citation_constraint"] = float(has_citation)
        if not has_citation:
            notes.append("Requested citations or sources were not detected.")

    if "pros and cons" in q_lower or "advantages and disadvantages" in q_lower:
        out_lower = stripped.lower()
        has_pros = any(k in out_lower for k in ("pros", "advantage", "benefit", "strength"))
        has_cons = any(k in out_lower for k in ("cons", "disadvantage", "drawback", "risk", "limitation"))
        pc_score = (float(has_pros) + float(has_cons)) / 2.0
        checks.append(pc_score)
        signals["pros_cons_constraint"] = pc_score
        if pc_score < 1.0:
            notes.append("Missing either pros or cons section.")

    if not checks:
        return 1.0, False, signals, ()
    return sum(checks) / len(checks), True, signals, tuple(notes)


def _intent_coverage(query: str, output: str, task_type: str) -> Tuple[float, Tuple[str, ...], bool]:
    """Match cross-domain task intents across coding, research, planning, extraction, and QA."""
    query_lower, output_lower = query.lower(), output.lower()
    requested: List[Tuple[str, Tuple[str, ...]]] = []

    # Coding intents
    if _has_word(query_lower, "html"):
        requested.append(("HTML", ("<html", "<!doctype", "<form", "<div", "<input", "</")))
    if any(_has_word(query_lower, term) for term in ("registration", "register", "sign up", "signup")):
        requested.append(("registration", ("registration", "register", "sign up", "signup", "email", "password", "username")))
    if _has_word(query_lower, "form"):
        requested.append(("form", ("<form", "<input", "<label", "<button", " form")))
    if _has_word(query_lower, "json"):
        requested.append(("JSON", ("{", "[")))
    if _has_word(query_lower, "python"):
        requested.append(("Python", ("def ", "class ", "import ", "```python")))
    if _has_word(query_lower, "sql"):
        requested.append(("SQL", ("select ", "from ", "where ", "insert ", "update ", "create table")))
    if any(term in query_lower for term in ("sort", "sorting")):
        requested.append(("sorting", ("sort", "sorted", "quicksort", "mergesort", "bubblesort")))
    if any(term in query_lower for term in ("test", "unit test")):
        requested.append(("tests", ("assert", "pytest", "unittest", "test_")))

    # Research & analysis intents
    if any(term in query_lower for term in ("compare", "comparison", " vs ", "versus", "difference")):
        requested.append(("comparison", ("vs", "versus", "whereas", "however", "compared to", "difference", "advantage", "disadvantage", "|")))
    if any(term in query_lower for term in ("cite", "citation", "sources", "evidence", "references")):
        requested.append(("citations", ("http://", "https://", "[1]", "according to", "source:", "et al.")))
    if any(term in query_lower for term in ("summarize", "summary", "overview", "key findings", "takeaways")):
        requested.append(("summary", ("summary", "overview", "key", "finding", "takeaway", "conclusion", "- ", "* ", "1.")))

    # Planning & workflow intents
    if any(term in query_lower for term in ("plan", "roadmap", "step-by-step", "steps", "checklist", "runbook", "workflow")):
        requested.append(("action_steps", ("1.", "step 1", "phase", "milestone", "- [ ]", "first", "next")))

    # Extraction & structured data intents
    if "table" in query_lower:
        requested.append(("table", ("|", "---")))
    if "csv" in query_lower:
        requested.append(("CSV", (",", "\n")))

    if not requested:
        # Domain-level baseline intent when no specific keyword triggered
        if task_type == "research":
            has_substance = len(_WORD.findall(output)) >= 25
            return (1.0 if has_substance else 0.4), (("research_substance",) if has_substance else ()), False
        return 0.0, (), False

    matched = [name for name, evidence in requested if any(item in output_lower for item in evidence)]
    return len(matched) / len(requested), tuple(matched), True


def _completeness_report(
    query: str, output: str, structural: MetricReport, task_type: str
) -> MetricReport:
    stripped = output.strip()
    if not stripped:
        return MetricReport(
            score=0.0,
            signals={"non_empty": 0.0, "content_depth": 0.0, "not_refusal": 0.0},
            notes=("Output is empty.",),
        )

    words = _WORD.findall(stripped)
    unique_ratio = (len({w.lower() for w in words}) / len(words)) if words else 0.0
    is_brief_request = any(
        term in query.lower()
        for term in ("brief", "short", "one sentence", "single sentence", "concise", "yes or no")
    ) or bool(re.search(r"\bunder\s+\d+\s+words\b", query.lower()))

    if is_brief_request:
        target_chars = 40.0
    elif task_type == "research":
        target_chars = 240.0
    elif task_type in ("planning", "qa"):
        target_chars = 150.0
    else:
        target_chars = 100.0

    raw_depth = min(len(stripped) / target_chars, 1.0)
    if len(words) >= 12 and unique_ratio < 0.30:
        raw_depth *= max(0.20, unique_ratio / 0.30)
    content_depth = _clip(raw_depth)

    placeholder_free = not bool(_PLACEHOLDER.search(stripped))
    truncated = bool(_TRUNCATED.search(stripped)) or (stripped.count("```") % 2 == 1)
    is_refusal = bool(_REFUSAL.search(stripped)) and len(stripped) < 280 and not _FENCE.search(stripped)
    not_refusal = not is_refusal

    constraint_score, constraint_applied, constraint_signals, constraint_notes = _constraint_report(query, stripped)

    # No free 0.20 floor: every point must be earned by signals.
    fourth_component = constraint_score if constraint_applied else float(placeholder_free)
    score = (
        0.35 * content_depth
        + 0.20 * float(not truncated)
        + 0.25 * structural.score
        + 0.20 * fourth_component
    )
    if not placeholder_free:
        score *= 0.45
    if constraint_applied and constraint_score == 0.0:
        score = min(score, 0.40)
    if truncated:
        score = min(score, 0.65)
    if not not_refusal:
        score = min(score, 0.20)

    notes: List[str] = list(constraint_notes)
    if not not_refusal:
        notes.append("Output appears to be a refusal without fulfilling the request.")
    if truncated:
        notes.append("Output appears truncated or has an unclosed code fence.")
    if not placeholder_free:
        notes.append("Output contains a placeholder or unfinished-work marker.")
    if structural.score < 1.0:
        notes.append("Detected output structure is incomplete or invalid.")

    signals: Dict[str, float] = {
        "non_empty": 1.0,
        "not_refusal": float(not_refusal),
        "content_depth": content_depth,
        "not_truncated": float(not truncated),
        "placeholder_free": float(placeholder_free),
        "structural_completeness": structural.score,
        "constraint_adherence": constraint_score,
    }
    signals.update(constraint_signals)
    return MetricReport(score=score, signals=signals, notes=tuple(notes))


def _relevancy_report(query: str, output: str, task_type: str) -> MetricReport:
    query_terms, output_terms = _terms(query), _terms(output)
    if not query_terms or not output_terms:
        return MetricReport(
            score=0.0,
            signals={
                "query_term_coverage": 0.0,
                "bigram_coverage": 0.0,
                "term_f1": 0.0,
                "intent_coverage": 0.0,
            },
            notes=("Query or output has no meaningful terms to compare.",),
        )

    query_set = {t for t in query_terms if t not in _INSTRUCTION_WORDS} or set(query_terms)
    output_set = set(output_terms)
    term_coverage = len(query_set & output_set) / len(query_set)

    q_bigrams = set(_bigrams(query_terms))
    o_bigrams = set(_bigrams(output_terms))
    bigram_coverage = (len(q_bigrams & o_bigrams) / len(q_bigrams)) if q_bigrams else term_coverage

    term_f1 = _f1_similarity(query_terms, output_terms)
    cosine = _cosine_similarity(query_terms, output_terms)
    intent, matched_intents, has_intent = _intent_coverage(query, output, task_type)

    if has_intent:
        phrase_support = max(bigram_coverage, term_coverage * 0.5)
        score = (
            0.30 * term_coverage
            + 0.10 * phrase_support
            + 0.10 * term_f1
            + 0.50 * intent
        )
    else:
        score = (
            0.45 * term_coverage
            + 0.20 * bigram_coverage
            + 0.20 * term_f1
            + 0.15 * cosine
        )

    if term_coverage < 0.15 and intent == 0.0:
        score = min(score, 0.25)

    notes: List[str] = []
    if matched_intents:
        notes.append("Detected requested intent evidence: " + ", ".join(matched_intents) + ".")
    if term_coverage < 0.25:
        notes.append("Few meaningful query terms occur in the output.")
    return MetricReport(
        score=score,
        signals={
            "query_term_coverage": term_coverage,
            "bigram_coverage": bigram_coverage,
            "term_f1": term_f1,
            "cosine_similarity": cosine,
            "intent_coverage": intent,
        },
        notes=tuple(notes),
    )


def _domain_requirements(
    query: str, output: str, structural: MetricReport, task_type: str
) -> Tuple[float, Tuple[str, ...], bool]:
    """Score concrete, verifiable requirements across agent domains."""
    query_lower, output_lower = query.lower(), output.lower()
    checks: List[Tuple[str, bool]] = []

    if _has_word(query_lower, "html") and _has_word(query_lower, "form"):
        checks.extend(
            (
                ("form element", "<form" in output_lower),
                ("email field", "email" in output_lower),
                ("password field", "password" in output_lower),
                ("submit control", "submit" in output_lower or "<button" in output_lower),
            )
        )
    elif _has_word(query_lower, "json"):
        checks.append(("valid JSON", structural.signals.get("json_parse", 0.0) == 1.0))
    elif _has_word(query_lower, "python"):
        checks.append(("valid Python", structural.signals.get("python_parse", 0.0) == 1.0))
    elif _has_word(query_lower, "sql"):
        checks.append(("valid SQL structure", structural.signals.get("sql_structure", 0.0) == 1.0))

    if task_type == "research":
        if any(term in query_lower for term in ("cite", "citation", "sources", "references", "evidence")):
            checks.append(("citations/sources", bool(_URL_OR_CITATION.search(output))))
        if any(term in query_lower for term in ("compare", "comparison", " vs ", "versus")):
            checks.append(
                (
                    "comparative analysis",
                    any(m in output_lower for m in ("vs", "versus", "whereas", "however", "compared", "difference", "|")),
                )
            )
        if "pros and cons" in query_lower:
            checks.append(("pros", any(k in output_lower for k in ("pros", "advantage", "benefit"))))
            checks.append(("cons", any(k in output_lower for k in ("cons", "disadvantage", "drawback", "risk"))))
        if not checks:
            has_structured_points = len(_LIST_ITEM.findall(output)) >= 2 or len(_HEADING.findall(output)) >= 2 or len(_WORD.findall(output)) >= 40
            checks.append(("substantive research findings", has_structured_points))
    elif task_type == "planning":
        has_steps = len(_NUMBERED_STEP.findall(output)) >= 2 or len(_LIST_ITEM.findall(output)) >= 2
        checks.append(("actionable ordered steps", has_steps))
    elif task_type == "extraction":
        if "table" in query_lower:
            checks.append(("valid markdown table", structural.signals.get("markdown_table", 0.0) >= 0.8))
        elif "csv" in query_lower:
            checks.append(("valid CSV", structural.signals.get("csv_structure", 0.0) >= 0.8))
        elif not checks:
            checks.append(("structured extraction", len(_LIST_ITEM.findall(output)) >= 1 or "{" in output))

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


def _numeric_fact_match(reference: str, output: str) -> Optional[float]:
    """Compare numeric values/percentages/years between reference and output."""
    ref_nums = _NUMBER.findall(reference.replace(",", ""))
    if not ref_nums:
        return None
    out_norm = output.replace(",", "")
    out_nums = set(_NUMBER.findall(out_norm))
    matched = sum(1 for num in ref_nums if num in out_nums)
    return matched / len(ref_nums)


def _reference_similarity(reference: str, output: str) -> Tuple[float, Optional[float]]:
    reference_terms, output_terms = _terms(reference), _terms(output)
    unigram_f1 = _f1_similarity(reference_terms, output_terms)
    cosine = _cosine_similarity(reference_terms, output_terms)
    bigram_f1 = _f1_similarity(_bigrams(reference_terms), _bigrams(output_terms)) if len(reference_terms) >= 2 else unigram_f1
    character_score = SequenceMatcher(None, reference.strip().lower(), output.strip().lower()).ratio()
    text_sim = 0.40 * unigram_f1 + 0.25 * cosine + 0.15 * bigram_f1 + 0.20 * character_score
    num_match = _numeric_fact_match(reference, output)
    if num_match is not None:
        return _clip(0.75 * text_sim + 0.25 * num_match), num_match
    return _clip(text_sim), None


def _correctness_report(
    query: str,
    output: str,
    structural: MetricReport,
    relevancy: MetricReport,
    reference: Optional[str],
    config: EvaluationConfig,
    validation_results: Mapping[str, ValidationResult],
    task_type: str,
) -> MetricReport:
    requirement_score, requirement_notes, requirement_check_applied = _domain_requirements(
        query, output, structural, task_type
    )
    # No free 0.25 floor: score is earned from structural validity, domain checks, and relevancy.
    score = 0.40 * structural.score + 0.40 * requirement_score + 0.20 * relevancy.score
    if structural.score == 0.0:
        score = min(score, 0.35)

    signals: Dict[str, float] = {
        "structural_validity": structural.score,
        "detected_requirement_coverage": requirement_score,
        "domain_requirement_check_applied": float(requirement_check_applied),
        "relevancy_support": relevancy.score,
    }
    notes = list(requirement_notes)

    if reference is not None:
        reference_score, num_match = _reference_similarity(reference, output)
        score = _blend(score, reference_score, config.reference_weight)
        signals["reference_similarity"] = reference_score
        if num_match is not None:
            signals["numeric_fact_match"] = num_match
            if num_match < 1.0:
                notes.append("Some numbers or quantities in the reference did not match the output.")
        notes.append("Correctness was blended with reference-answer similarity.")
    else:
        notes.append("Without a reference or validator, correctness is a structural and requirement proxy, not proof of truth.")

    if validation_results:
        validation_score = sum(item.normalized_score for item in validation_results.values()) / len(validation_results)
        score = _blend(score, validation_score, config.validator_weight)
        if any(not item.passed for item in validation_results.values()):
            score = min(score, 0.50 + 0.30 * validation_score)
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
        task_type: Optional[str] = None,
    ) -> EvaluationResult:
        """Evaluate one response.

        `task_type` may be `"coding"`, `"research"`, `"planning"`, `"extraction"`,
        `"qa"`, or `"auto"`/`None` to auto-detect from the query and output.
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

        resolved_task_type = _detect_task_type(query, output, task_type)
        structural = _structural_report(query, output)
        completeness = _completeness_report(query, output, structural, resolved_task_type)
        relevancy = _relevancy_report(query, output, resolved_task_type)
        validation_results = self._run_validators(output, validators)
        correctness = _correctness_report(
            query,
            output,
            structural,
            relevancy,
            reference,
            self.config,
            validation_results,
            resolved_task_type,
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
        total_weight = sum(success_weights)
        dims = (task_completeness, task_relevancy, task_correctness)
        weighted_avg = sum(s * w for s, w in zip(dims, success_weights)) / total_weight
        if any(s <= 0.0 for s, w in zip(dims, success_weights) if w > 0):
            weighted_geom = 0.0
        else:
            weighted_geom = math.exp(
                sum(w * math.log(s) for s, w in zip(dims, success_weights) if w > 0) / total_weight
            )
        task_success = 0.70 * weighted_avg + 0.30 * weighted_geom
        min_dim = min(s for s, w in zip(dims, success_weights) if w > 0)
        if min_dim < 0.35:
            task_success = min(task_success, min_dim + 0.25)

        reports["task_success"] = MetricReport(
            score=task_success,
            signals={
                "task_completeness": task_completeness,
                "task_relevancy": task_relevancy,
                "task_correctness": task_correctness,
                "min_dimension": min_dim,
            },
            notes=("Tightened weighted aggregate with minimum-dimension gating.",),
        )
        return EvaluationResult(
            task_completeness=task_completeness,
            task_relevancy=task_relevancy,
            task_correctness=task_correctness,
            task_success=task_success,
            reports=reports,
            validation_results=validation_results,
            model=self.model,
            task_type=resolved_task_type,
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
            entries = (
                (getattr(validator, "__name__", f"validator_{index}"), validator)
                for index, validator in enumerate(validators, 1)
            )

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
