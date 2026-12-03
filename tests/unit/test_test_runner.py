"""The CLI runner must execute both pytest and unittest tests, not just imports."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

import test_runner


@pytest.mark.parametrize(
    "source,success,expected_output",
    [
        (
            "def test_fixture(tmp_path):\n"
            "    assert tmp_path.is_dir()\n",
            True,
            "1 passed in",
        ),
        (
            "import unittest\n"
            "class TestResult(unittest.TestCase):\n"
            "    def test_success(self):\n"
            "        self.assertTrue(True)\n",
            True,
            "1 passed in",
        ),
        (
            "def test_failure():\n"
            "    assert False, 'intentional pytest failure'\n",
            False,
            "intentional pytest failure",
        ),
        (
            "import unittest\n"
            "class TestResult(unittest.TestCase):\n"
            "    def test_failure(self):\n"
            "        self.fail('intentional unittest failure')\n",
            False,
            "intentional unittest failure",
        ),
        ("VALUE = 1\n", False, "no tests ran"),
    ],
)
def test_unit_test_runner_executes_tests(
    tmp_path, monkeypatch, capsys, source, success, expected_output
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    (tmp_path / "test_sample.py").write_text(source, encoding="utf-8")

    assert test_runner.run_unit_tests() is success
    assert expected_output in capsys.readouterr().out


@pytest.mark.parametrize("option", ["--tests", "--examples"])
def test_cli_preserves_unicode_failure_details_with_legacy_console(tmp_path, option):
    source = "raise AssertionError('robot \\U0001f916')\n"
    if option == "--tests":
        path = tmp_path / "test_failure.py"
        source = "def test_failure():\n    " + source
    else:
        path = tmp_path / "examples" / "failure.py"
        path.parent.mkdir()
    path.write_text(source, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(Path(test_runner.__file__).resolve()), option],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONIOENCODING": "cp1252",
            "PYTHONUTF8": "0",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )

    assert result.returncode == 1
    assert "AssertionError: robot \U0001f916" in result.stdout
    assert "codec can't encode" not in result.stdout
