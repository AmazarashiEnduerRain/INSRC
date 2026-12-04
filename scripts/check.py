"""Run the local quality gate with the locked project toolchain."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    steps = [
        ("lock", ["-m", "uv", "lock", "--check", "--offline"]),
        ("format", ["-m", "ruff", "format", "--check", "src", "scripts", "tests"]),
        ("lint", ["-m", "ruff", "check", "src", "scripts", "tests"]),
        ("types", ["-m", "mypy"]),
        ("tests", ["-m", "pytest"]),
        ("repository", ["scripts/check_repository.py"]),
    ]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    for label, args in steps:
        print(f"\n[{label}]", flush=True)
        result = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=False)
        if result.returncode:
            return result.returncode
    print("\nAll local quality gates passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
