# AgentRely

AgentRely is a lightweight, framework-independent Python package for assessing whether an AI agent completed a task, addressed the request, and produced structurally plausible output.

It returns four normalized, explainable scores:

- `task_completeness` — is the deliverable present, untruncated, and structurally complete?
- `task_relevancy` — does it address the request?
- `task_correctness` — is it syntactically valid and does it meet detectable task-specific requirements?
- `task_success` — weighted aggregate of the three scores.

The default evaluator is deterministic, local, and has no runtime dependencies. It does **not** claim to prove factual correctness from text alone. For domain truth, use a reference answer, a validator, or a custom judge.

## Installation

```bash
pip install agentrely
```

For local development:

```bash
pip install -e ".[dev]"
```

## Quick start

```python
from agentrely import AgentEvaluator

evaluator = AgentEvaluator(model="gpt-4.1-mini")

result = evaluator.evaluate(
    query="Generate an HTML registration form",
    output=agent_response,
)

print(result.task_completeness)
print(result.task_relevancy)
print(result.task_correctness)
print(result.task_success)
print(result.formatted_scores)
# {'task_completeness': '100.00%', 'task_relevancy': '100.00%', ...}
print(result.summary)
print(result.to_markdown_table())  # score table with low-score guidance
```

`model` is recorded as evaluation metadata only; AgentRely will never silently send prompts, outputs, or API keys to a provider. Supply a `judge` callable explicitly if you want LLM-as-a-judge scoring.

## References, validators, and custom judges

Reference answers strengthen correctness scoring:

```python
result = evaluator.evaluate(
    query="Return JSON with a status field",
    output='{"status": "ok"}',
    reference='{"status": "ok"}',
)
```

Validators can check behavior that cannot be inferred from text. A validator receives the generated output and returns `True`/`False`, a normalized float, or `ValidationResult`.

```python
from agentrely import AgentEvaluator, ValidationResult

def contains_email_field(output: str) -> ValidationResult:
    ok = 'type="email"' in output.lower()
    return ValidationResult(ok, "registration form contains an email field")

result = AgentEvaluator().evaluate(
    query="Generate an HTML registration form",
    output=agent_response,
    validators={"email_field": contains_email_field},
)
```

For semantic or domain-specific evaluation, pass a judge callable. It receives `JudgeRequest` and returns a mapping containing any of `task_completeness`, `task_relevancy`, and `task_correctness`; supplied scores are blended with deterministic scores.

```python
from agentrely import AgentEvaluator

def domain_judge(request):
    # Call a provider of your choice here. Keep credentials in environment variables.
    return {"task_correctness": 0.95}

evaluator = AgentEvaluator(judge=domain_judge, judge_weight=0.5)
```

## Design notes

- Scores are always clipped to `[0, 1]`.
- Built-in structural checks handle JSON, Python, HTML, and common truncation/placeholder signals.
- HTML-form requests receive checks for a form, common registration fields, and a submit control.
- No network calls or code execution occur unless application code performs them in a supplied validator or judge.
- `EvaluationResult.to_dict()` produces JSON-ready reports for CI, dashboards, or test artifacts.

## Running tests

```bash
python -m pytest
```

## Contributing

Contributions are welcome for metric formulations, structural analyzers, benchmark datasets, framework integrations, documentation, and tests. Please keep the core dependency-light and ensure a metric’s limitations are visible in its report.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and contribution guidelines.

## License

MIT

