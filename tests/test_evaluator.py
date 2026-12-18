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
    with pytest.raises(ValueError, match="task_type"):
        AgentEvaluator().evaluate("query", "something", task_type="unknown_type")


def test_research_agent_with_citations_and_comparison() -> None:
    query = "Research and compare PostgreSQL vs SQLite for AI agent state with pros and cons and cite sources"
    good_output = """PostgreSQL vs SQLite Comparison for AI Agent State:
- Pros of PostgreSQL: Supports concurrent multi-worker writes, row-level locking, and transactional durability under load (https://www.postgresql.org/docs/).
- Cons of PostgreSQL: Requires running a separate server process and operational tuning.
- Pros of SQLite: Zero-configuration embedded file storage, ideal for local single-node prototypes (https://www.sqlite.org/whentouse.html).
- Cons of SQLite: Single-writer lock limits high-concurrency worker fleets.
According to the official documentation [1], PostgreSQL is preferred for distributed workers whereas SQLite fits local workflows."""
    weak_output = "PostgreSQL is good. SQLite is also good."

    good = AgentEvaluator().evaluate(query, good_output)
    weak = AgentEvaluator().evaluate(query, weak_output)

    assert good.task_type == "research"
    assert good.task_completeness > 0.85
    assert good.task_relevancy > 0.70
    assert good.task_correctness > 0.80
    assert good.task_success > 0.78
    assert weak.task_completeness < 0.45
    assert weak.task_correctness < 0.45
    assert weak.task_success < 0.45


def test_planning_agent_and_exact_count_constraint() -> None:
    query = "Create a 3 steps migration plan to move from SQLite to Postgres"
    exact_plan = (
        "1. Provision a PostgreSQL instance and verify connection pooling.\n"
        "2. Export the SQLite schema and backfill existing rows into Postgres.\n"
        "3. Switch worker connection strings and run smoke tests."
    )
    under_plan = "1. Provision Postgres."

    exact = AgentEvaluator().evaluate(query, exact_plan)
    under = AgentEvaluator().evaluate(query, under_plan)

    assert exact.task_type == "planning"
    assert exact.reports["task_completeness"].signals["count_constraint"] == 1.0
    assert exact.task_success > 0.75
    assert under.reports["task_completeness"].signals["count_constraint"] < 0.50
    assert under.task_completeness < exact.task_completeness


def test_extraction_agent_markdown_table_validation() -> None:
    query = "Extract the vendor pricing into a markdown table"
    valid_table = (
        "| Vendor | Plan | Price |\n"
        "| --- | --- | --- |\n"
        "| Acme | Pro | $20 |\n"
        "| Beta | Team | $50 |"
    )
    broken_table = "| Vendor | Plan |\n| Acme | Pro | $20 |"

    valid = AgentEvaluator().evaluate(query, valid_table)
    broken = AgentEvaluator().evaluate(query, broken_table)

    assert valid.task_type == "extraction"
    assert valid.reports["structural_validity"].signals["markdown_table"] == 1.0
    assert broken.reports["structural_validity"].signals["markdown_table"] == 0.0
    assert broken.task_correctness <= 0.35


def test_refusal_and_repetitive_fluff_are_tightly_penalized() -> None:
    refusal = AgentEvaluator().evaluate(
        "Analyze the Q3 churn drivers in our enterprise segment",
        "I am sorry, as an AI I cannot access your Q3 enterprise churn data.",
    )
    fluff = AgentEvaluator().evaluate(
        "Analyze the Q3 churn drivers in our enterprise segment",
        "churn " * 40,
    )

    assert refusal.reports["task_completeness"].signals["not_refusal"] == 0.0
    assert refusal.task_completeness <= 0.20
    assert refusal.task_success < 0.40
    assert fluff.task_completeness < 0.65
    assert fluff.task_relevancy < 0.40


def test_numeric_fact_matching_and_validator_gating() -> None:
    query = "What was the Q4 revenue and growth rate?"
    reference = "Q4 revenue was $42.5M with 18% year-over-year growth in 2025."
    accurate = "In 2025, Q4 revenue reached $42.5M, representing 18% year-over-year growth."
    wrong_nums = "In 2024, Q4 revenue reached $12.0M, representing 5% year-over-year growth."

    acc_res = AgentEvaluator().evaluate(query, accurate, reference=reference)
    bad_res = AgentEvaluator().evaluate(query, wrong_nums, reference=reference)

    assert acc_res.reports["task_correctness"].signals["numeric_fact_match"] == 1.0
    assert bad_res.reports["task_correctness"].signals["numeric_fact_match"] == 0.0
    assert bad_res.task_correctness < acc_res.task_correctness

    failed_val = AgentEvaluator().evaluate(
        "Return JSON with a status field",
        '{"status": "ok"}',
        validators={"required_schema": lambda _: ValidationResult(False, "missing version field")},
    )
    assert failed_val.task_correctness <= 0.50


