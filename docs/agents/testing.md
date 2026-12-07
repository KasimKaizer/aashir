# Testing

## Verification

- After a code change or at roadmap phase exit, run the three checks named **Check lint**, **Check types**, and **Check type coverage** in the [CI quality job](../../.github/workflows/ci.yml). Run them from the repository root and omit CI's `--locked` and lint output-format options. Fix every finding.
- After a code change, run the affected tests and check observable results, protocol behavior, failure cases, and side effects. At roadmap phase exit, run the full suite with `uv run pytest`.
- Report any required check you could not run.

## Writing tests

- Structure every test with explicit Given, When, and Then sections (`# Given`, `# When`, `# Then`): set up preconditions, perform one action under test, and assert its observable outcome. Split a test that needs more than one When action.
- Mock or patch only where the task or this guide calls for it. A focused test may use a fail-fast replacement at a side-effect boundary to prove that the boundary is never reached.
- For provider tests, use a deterministic mocked HTTP stream at the client transport boundary and synthetic credentials. Keep real provider calls, real credentials, and paid tokens out of tests.
- Set process inputs such as the working directory or environment with pytest fixtures. For CLI tests, pass arguments and configuration through their normal entry points. Prefer real filesystem behavior with `tmp_path`.
- For `pytest.mark.parametrize`, pass a tuple as the first argument and a list of cases as the second.
- Prefer a direct assertion for a simple one-off call. Name the result when that improves clarity, reuse, failure diagnostics, or a multi-part assertion.
- After editing a test file, run `uv run pytest path/to/test_file.py` from the repository root and iterate until it passes.
