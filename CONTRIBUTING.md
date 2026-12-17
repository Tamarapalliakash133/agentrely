# Contributing to AgentRely

Thanks for helping improve AgentRely. Contributions to metrics, structural checks, framework integrations, benchmarks, tests, and documentation are welcome.

## Getting started

1. Fork the repository and create a focused branch.
2. Create and activate a virtual environment.
3. Install the package and development dependencies:

   ```bash
   python -m pip install -e ".[dev]"
   ```

4. Run the test suite:

   ```bash
   python -m pytest
   ```

## Project principles

- Keep the core package lightweight and dependency-free where practical.
- Keep default evaluation deterministic, local, and explainable.
- Do not make implicit network or LLM calls. Remote judges must be explicitly supplied by the user.
- Preserve normalized metric values between `0` and `1`.
- Describe metric limitations clearly; reference-free correctness is a proxy, not proof of factual truth.

## Making a change

- Add or update tests for every behavior change.
- Keep public API changes backward compatible when possible.
- Use descriptive names and short docstrings for public objects.
- Update the README when installation, public APIs, or behavior changes.
- Do not commit API keys, `.env` files, build artifacts, or cache directories.

## Pull requests

Before opening a pull request, ensure that:

- `python -m pytest` passes.
- The change is focused and includes a clear description of its purpose.
- New metrics document their inputs, scoring approach, and known limitations.
- New optional integrations do not become required runtime dependencies.

For substantial metric or architecture changes, please open an issue first so the approach can be discussed before implementation.

## Reporting issues

Include the Python version, AgentRely version, a minimal reproducible example, expected behavior, actual behavior, and any relevant evaluation report (with sensitive data removed).

