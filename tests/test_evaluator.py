from __future__ import annotations

import json

import pytest

from agentrely import AgentEvaluator, EvaluationConfig, ValidationResult


REGISTRATION_FORM = """<!doctype html>
<html>
  <body>
    <form method="post">
      <label>Email <input type="email" name="email" required></label>
      <label>Password <input type="password" name="password" required></label>
      <button type="submit">Register</button>
    </form>
  </body>
</html>"""


def test_evaluates_complete_relevant_registration_form() -> None:
    result = AgentEvaluator(model="gpt-4.1-mini").evaluate(
        query="Generate an HTML registration form", output=REGISTRATION_FORM
    )

    assert result.model == "gpt-4.1-mini"
    assert result.task_completeness > 0.95
    assert result.task_relevancy > 0.70
    assert result.task_correctness > 0.90
    assert result.task_success > 0.85
    assert result.reports["structural_validity"].signals["html_balance"] == 1.0
    assert result.formatted_scores["task_success"].endswith("%")
    assert result.formatted_scores["task_success"].count(".") == 1
    assert "success=" in result.summary and "%" in result.summary
    table = result.to_markdown_table()
    assert "| Metric | Score | Status | Improvement |" in table
    assert "| Task success |" in table
    assert json.dumps(result.to_dict())


def test_incomplete_output_is_penalized() -> None:
    result = AgentEvaluator().evaluate(
        query="Generate an HTML registration form",
        output="<form><input type='email'> TODO...",
    )

    assert result.task_completeness < 0.50
    assert result.task_correctness < 0.60
    assert result.reports["task_completeness"].signals["placeholder_free"] == 0.0
    table = result.to_markdown_table()
    assert "Improve" in table
    assert "Replace placeholders" in table


def test_irrelevant_output_scores_lower_than_relevant_output() -> None:
    evaluator = AgentEvaluator()
    relevant = evaluator.evaluate("Generate an HTML registration form", REGISTRATION_FORM)
    irrelevant = evaluator.evaluate(
        "Generate an HTML registration form",
        "<nav><a href='/'>Home</a><a href='/about'>About</a></nav>",
    )

    assert irrelevant.task_relevancy < relevant.task_relevancy
    assert irrelevant.task_relevancy < 0.45


def test_json_syntax_is_checked() -> None:
    result = AgentEvaluator().evaluate("Return JSON with a status field", '{"status": "ok"}')
    assert result.reports["structural_validity"].signals["json_parse"] == 1.0

    malformed = AgentEvaluator().evaluate("Return JSON with a status field", '{"status": }')
    assert malformed.reports["structural_validity"].signals["json_parse"] == 0.0
    assert malformed.task_correctness < result.task_correctness


def test_reference_and_validators_are_included_in_correctness() -> None:
    result = AgentEvaluator().evaluate(
        "Return JSON with a status field",
        '{"status": "ok"}',
        reference='{"status": "ok"}',
        validators={
            "status": lambda output: ValidationResult("status" in output, "status key expected"),
            "not_empty": lambda output: bool(output),
        },
    )

    assert result.validation_results["status"].passed
    assert result.reports["task_correctness"].signals["validator_score"] == 1.0
    assert result.reports["task_correctness"].signals["reference_similarity"] > 0.9


def test_judge_is_opt_in_and_blended() -> None:
    calls = []

    def judge(request):
        calls.append(request.model)
        return {"task_correctness": 1.0}

    without_judge = AgentEvaluator().evaluate("Write a Python function", "def add(a, b):\n    return a + b")
    with_judge = AgentEvaluator(model="local-judge", judge=judge, judge_weight=1.0).evaluate(
        "Write a Python function", "def add(a, b):\n    return a + b"
    )

    assert calls == ["local-judge"]
    assert with_judge.task_correctness == 1.0
    assert with_judge.task_correctness > without_judge.task_correctness


def test_input_and_configuration_errors_are_clear() -> None:
    with pytest.raises(ValueError, match="query"):
        AgentEvaluator().evaluate("", "something")
    with pytest.raises(TypeError, match="output"):
        AgentEvaluator().evaluate("query", 42)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        EvaluationConfig(completeness_weight=0, relevancy_weight=0, correctness_weight=0)

