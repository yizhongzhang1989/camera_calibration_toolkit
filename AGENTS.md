# Contributor guidance

## README policy

- Change root or nested README files only to correct existing content that is
  inconsistent with the actual implementation.
- Make only the minimum correction needed; leave already accurate content alone.
- Do not automatically add minor change summaries, CI details, troubleshooting
  notes, test results, or progress updates to READMEs. Use commit messages, pull
  requests, or task summaries for routine change notes instead.

## Validation

- Run `python test_runner.py --all` from the repository root for full validation:
  environment checks, unit tests, and examples.
- Report any checks not run. Do not present partial validation as a full pass.

## Compatibility

- Respect the supported Python range declared by `python_requires` in
  [setup.py](setup.py).
- Preserve public APIs, result fields, and serialization compatibility unless a
  breaking change is explicitly requested.

## Calibration correctness

- Add focused regression tests for algorithm fixes.
- Do not relax error thresholds, skip failing tests, or alter sample data merely
  to make checks pass. Fix the underlying cause.
