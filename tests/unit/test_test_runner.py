"""The CLI runner must execute both pytest and unittest tests, not just imports."""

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
