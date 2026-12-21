"""Run the CI checks for every interpreter provisioned on this runner."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check_version(version, arch, grouped):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        python = sys.executable
        if grouped:
            # Only macOS groups versions. Never install into the default
            # interpreter for a different minor version.
            subprocess.run([f"python{version}", "-m", "venv", str(work / "venv")], check=True)
            python = str(work / "venv/bin/python")

        actual = subprocess.check_output(
            [python, "-c", "import platform; print(platform.python_version(), platform.machine())"],
            text=True,
        )
        print(actual.strip(), flush=True)
        release, machine = actual.lower().split()
        aliases = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}
        if not release.startswith(version + ".") or aliases.get(machine, machine) != arch:
            raise RuntimeError(f"Expected Python {version} {arch}, got {release} {machine}")

        def run(*args):
            subprocess.run([python, *args], check=True)

        deps = work / "requirements.txt"
        deps.write_text(
            Path("requirements.txt")
            .read_text(encoding="utf-8")
            .replace("opencv-contrib-python>=", "opencv-contrib-python-headless>="),
            encoding="utf-8",
        )
        run("-m", "pip", "install", "--upgrade", "pip")
        run("-m", "pip", "install", "-r", str(deps))
        run("-m", "pip", "list")
        run("test_runner.py", "--all")


def main():
    versions = os.environ["CI_PYTHON_VERSIONS"].splitlines()
    if not versions:
        raise ValueError("No Python versions selected")
    failed = []
    for version in versions:
        print(f"::group::Python {version}", flush=True)
        try:
            check_version(version, os.environ["CI_ARCH"], len(versions) > 1)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"::error::Python {version}: {exc}", flush=True)
            failed.append(version)
        finally:
            print("::endgroup::", flush=True)
    if failed:
        raise SystemExit("Failed Python versions: " + ", ".join(failed))


if __name__ == "__main__":
    main()
