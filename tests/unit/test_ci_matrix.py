"""Verify the matrix actually emitted by the workflow for each trigger."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text(encoding="utf-8"))


def emit_matrix(tmp_path, profile):
    step = next(step for step in WORKFLOW["jobs"]["prepare"]["steps"] if step.get("id") == "matrix")
    output = tmp_path / "github-output"
    subprocess.run(
        [sys.executable, "-c", step["run"]],
        env={**os.environ, "TEST_PROFILE": profile, "GITHUB_OUTPUT": str(output)},
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    name, value = output.read_text(encoding="utf-8").strip().split("=", 1)
    assert name == "matrix"
    matrix = json.loads(value)
    assert set(matrix) == {"include"}
    return matrix["include"]


def test_all_triggers_share_one_profile():
    # PyYAML's YAML 1.1 loader treats an unquoted "on" key as True.
    triggers = WORKFLOW.get("on", WORKFLOW.get(True))
    assert set(triggers) == {"push", "pull_request", "schedule", "workflow_dispatch"}
    assert WORKFLOW["env"]["TEST_PROFILE"] in {"full", "quick"}
    assert not triggers["workflow_dispatch"]
    prepare = WORKFLOW["jobs"]["prepare"]
    assert "TEST_PROFILE" not in prepare.get("env", {})
    assert all("TEST_PROFILE" not in step.get("env", {}) for step in prepare["steps"])


def test_invalid_profile_is_not_silently_downgraded(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as error:
        emit_matrix(tmp_path, "ful")
    assert "Invalid TEST_PROFILE" in error.value.stderr


@pytest.mark.parametrize("profile,expected_count", [("full", 25), ("quick", 6)])
def test_workflow_emits_expected_matrix(tmp_path, profile, expected_count):
    rows = emit_matrix(tmp_path, profile)
    # A runner allocation can execute several versions, but each original
    # OS/architecture/version combination must still run exactly once.
    assert len(rows) == (6 if expected_count == 6 else 21)
    mac_jobs = [row for row in rows if row["os"].startswith("macos-")]
    assert len(mac_jobs) == 1
    assert all(len(row["python-version"].splitlines()) == 1 for row in rows if row not in mac_jobs)
    cases = [
        (row["os"], version, row["arch"])
        for row in rows
        for version in row["python-version"].splitlines()
    ]
    assert len(cases) == len(set(cases)) == expected_count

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
    assert set(cases) == expected


def test_grouped_checks_continue_after_failure(monkeypatch, capsys):
    """A failed interpreter must not skip its siblings or turn the job green."""
    runner = runpy.run_path(str(ROOT / ".github/run_checks.py"))
    monkeypatch.setenv("CI_PYTHON_VERSIONS", "3.11\n3.12\n3.13")
    monkeypatch.setenv("CI_ARCH", "arm64")
    versions = {}
    tested = []

    def run(command, check):
        assert check
        if command[1:3] == ["-m", "venv"]:
            versions[str(Path(command[-1]) / "bin/python")] = command[0]
        elif command[1:] == ["test_runner.py", "--all"]:
            tested.append(versions[command[0]])
            if tested[-1] == "python3.12":
                raise subprocess.CalledProcessError(1, command)

    def check_output(command, text):
        return versions[command[0]][6:] + ".1 arm64"

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", check_output)
    monkeypatch.chdir(ROOT)
    with pytest.raises(SystemExit, match="Failed Python versions: 3.12"):
        runner["main"]()
    assert tested == ["python3.11", "python3.12", "python3.13"]
    assert "::error::Python 3.12" in capsys.readouterr().out
