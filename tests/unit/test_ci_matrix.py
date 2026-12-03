"""Verify the matrix actually emitted by the workflow for each trigger."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize(
    "event,full_matrix,expected_count",
    [
        ("push", False, 6),
        ("pull_request", False, 6),
        ("workflow_dispatch", False, 6),
        ("workflow_dispatch", True, 25),
        ("schedule", False, 25),
    ],
)
def test_workflow_emits_expected_matrix(tmp_path, event, full_matrix, expected_count):
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root / ".github/workflows/test.yml").read_text(encoding="utf-8"))
    step = next(step for step in workflow["jobs"]["prepare"]["steps"] if step.get("id") == "matrix")
    output = tmp_path / "github-output"
    subprocess.run(
        [sys.executable, "-c", step["run"]],
        env={
            **os.environ,
            "EVENT_NAME": event,
            "FULL_MATRIX": json.dumps(full_matrix),
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    name, value = output.read_text(encoding="utf-8").strip().split("=", 1)
    assert name == "matrix"
    matrix = json.loads(value)
    assert set(matrix) == {"include"}
    rows = matrix["include"]
    assert all(set(row) == {"os", "python-version", "arch"} for row in rows)
    cases = {(row["os"], row["python-version"], row["arch"]) for row in rows}
    assert len(rows) == len(cases) == expected_count

    if expected_count == 6:
        expected = {
            ("ubuntu-22.04", "3.8", "x64"),
            ("ubuntu-latest", "3.12", "x64"),
            ("ubuntu-latest", "3.15", "x64"),
            ("windows-latest", "3.15", "x64"),
            ("ubuntu-24.04-arm", "3.15", "arm64"),
            ("macos-15", "3.15", "arm64"),
        }
    else:
        expected = {
            ("ubuntu-22.04", "3.8", "x64"),
            ("ubuntu-22.04", "3.9", "x64"),
            ("ubuntu-latest", "3.10", "x64"),
            ("ubuntu-latest", "3.11", "x64"),
            ("windows-latest", "3.9", "x64"),
            ("windows-latest", "3.11", "x64"),
            ("ubuntu-24.04-arm", "3.9", "arm64"),
            ("ubuntu-24.04-arm", "3.11", "arm64"),
            ("macos-15", "3.11", "arm64"),
        }
        expected.update(
            (runner, version, arch)
            for runner, arch in (
                ("ubuntu-latest", "x64"),
                ("windows-latest", "x64"),
                ("ubuntu-24.04-arm", "arm64"),
                ("macos-15", "arm64"),
            )
            for version in ("3.12", "3.13", "3.14", "3.15")
        )
    assert cases == expected
