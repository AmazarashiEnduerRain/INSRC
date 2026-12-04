"""Check prospective Git files for runtime artifacts and likely credentials."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOTS = frozenset(
    {
        ".venv",
        "venv",
        ".cache",
        ".tmp",
        ".tox",
        ".nox",
        "build",
        "dist",
        "runs",
        "output",
        "outputs",
        "logs",
        "artifacts",
        "memory_bank",
        "models",
        "secrets",
        "test-results",
        "htmlcov",
        "xskill",
    }
)
MAX_FILE_BYTES = 10 * 1024 * 1024
REQUIRED_FILES = {
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".gitignore",
    ".gitattributes",
    ".editorconfig",
    "README.md",
    "NOTICE",
    "configs/README.md",
}
TEXT_SUFFIXES = {
    ".py",
    ".pyi",
    ".md",
    ".txt",
    ".json",
    ".jsonl",
    ".toml",
    ".yaml",
    ".yml",
    ".ini",
    ".cfg",
    ".csv",
    ".xml",
    ".lock",
    ".env",
}


def prohibited_reason(name: str) -> str | None:
    """Reject generated/secret locations even when a user force-adds them."""
    # The deployment baseline is Windows; casing must not bypass path policy.
    name = name.casefold()
    path = PurePosixPath(name)
    if path.parts[0] in RUNTIME_ROOTS or "__pycache__" in path.parts:
        return "runtime/reference directory"
    if name.startswith(("configs/local/", "data/raw/", "data/private/", "data/benchmarks/")):
        return "local configuration or unreviewed data"
    if (path.name == ".env" or path.name.startswith(".env.")) and not path.name.endswith(
        ".example"
    ):
        return "environment file"
    if path.suffix in {".pyc", ".pyo", ".pyd", ".key", ".pem"} or path.name in {
        ".gitmodules",
        ".ds_store",
        "thumbs.db",
    }:
        return "generated file, key material or submodule configuration"
    if path.name == ".coverage" or path.name.startswith(".coverage."):
        return "coverage data"
    if any(part.endswith(".egg-info") for part in path.parts):
        return "generated package metadata"
    if any(part in {".pytest_cache", ".mypy_cache", ".ruff_cache"} for part in path.parts):
        return "tool cache"
    return None


def git_output(args: list[str]) -> bytes:
    """Read this repository without modifying its index or configuration."""
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git is required for repository hygiene checks.")
    proc = subprocess.run(
        [
            git,
            "-c",
            f"safe.directory={ROOT.as_posix()}",
            "-C",
            str(ROOT),
            *args,
        ],
        check=True,
        capture_output=True,
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
    )
    return proc.stdout


def repository_files() -> list[str]:
    """Include tracked AND untracked non-ignored files; do not alter the index."""
    output = git_output(["ls-files", "--cached", "--others", "--exclude-standard", "-z"])
    return sorted(set(output.decode("utf-8").split("\0")) - {""})


def required_files() -> set[str]:
    """Detect source files hidden by project, local or global Git ignore rules."""
    required = set(REQUIRED_FILES)
    for directory in ("src", "scripts", "tests"):
        for path in (ROOT / directory).rglob("*"):
            name = path.relative_to(ROOT).as_posix()
            if (
                path.is_file()
                and not prohibited_reason(name)
                and (path.suffix in {".py", ".pyi"} or path.name == "py.typed")
            ):
                required.add(name)
    return required


def secret_findings(names: list[str], root: Path) -> list[str]:
    """Use offline detectors and return locations, never secret values."""
    findings: list[str] = []
    # detect-secrets silently skips some non-UTF-8 files. Fail closed for text
    # instead of reporting an unscanned UTF-16 PowerShell config as clean.
    for name in names:
        path = root / name
        data = path.read_bytes()
        if data.startswith((b"\xff\xfe", b"\xfe\xff", b"\x00\x00\xfe\xff")):
            findings.append(f"{name}: unsupported text encoding; use UTF-8")
        elif path.suffix.casefold() in TEXT_SUFFIXES or path.name.casefold().startswith(".env"):
            try:
                text = data.decode("utf-8-sig")
                if "\0" in text:
                    findings.append(f"{name}: NUL in text; use UTF-8")
            except UnicodeDecodeError:
                findings.append(f"{name}: invalid UTF-8 text")
    if findings:
        return findings
    for start in range(0, len(names), 40):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "detect_secrets",
                "scan",
                "--all-files",
                "--no-verify",
                "--disable-plugin",
                "HexHighEntropyString",
                "--disable-plugin",
                "Base64HighEntropyString",
                "--",
                *names[start : start + 40],
            ],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        result = json.loads(proc.stdout)
        for filename, entries in result["results"].items():
            findings.extend(
                f"{filename}:{entry['line_number']} ({entry['type']})" for entry in entries
            )
    return findings


def staged_findings() -> list[str]:
    """Inspect staged blobs, including secrets removed only from the working tree."""
    changed = set(
        git_output(
            [
                "diff",
                "--cached",
                "--name-only",
                "--diff-filter=ACMRT",
                "-z",
            ]
        )
        .decode("utf-8")
        .split("\0")
    ) - {""}
    if not changed:
        return []
    entries = git_output(["ls-files", "--stage", "-z"]).decode("utf-8").split("\0")
    problems: list[str] = []
    temporary_root = ROOT / ".tmp"
    if not temporary_root.resolve().is_relative_to(ROOT.resolve()):
        raise RuntimeError("Index scan temporary directory must stay within this checkout.")
    temporary_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="index-scan-", dir=temporary_root) as directory:
        snapshot = Path(directory).resolve()
        names: list[str] = []
        for entry in filter(None, entries):
            metadata, name = entry.split("\t", 1)
            mode, object_id, stage = metadata.split()
            if name not in changed:
                continue
            reason = prohibited_reason(name)
            if stage != "0" or mode not in {"100644", "100755"}:
                problems.append(f"{name}: unmerged or non-regular index entry")
                continue
            size = int(git_output(["cat-file", "-s", object_id]))
            if reason or size > MAX_FILE_BYTES:
                problems.append(f"{name}: {reason or 'file larger than 10 MiB'}")
                continue
            destination = snapshot / name
            if not destination.resolve().is_relative_to(snapshot):
                raise RuntimeError("Index path escapes the scan directory.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(git_output(["cat-file", "blob", object_id]))
            names.append(name)
        if not problems:
            problems.extend(secret_findings(names, snapshot))
    return [f"index:{problem}" for problem in problems]


def main() -> int:
    names = repository_files()
    required = required_files()
    missing = required - set(names) | {name for name in required if not (ROOT / name).is_file()}
    problems = [f"{name}: required file missing or ignored by Git" for name in sorted(missing)]
    files: list[str] = []
    for name in names:
        path = ROOT / name
        reason = prohibited_reason(name)
        if reason:
            problems.append(f"{name}: {reason}")
        elif path.is_symlink():
            problems.append(f"{name}: symbolic links require a reviewed packaging boundary")
        elif path.is_file():
            if path.stat().st_size > MAX_FILE_BYTES:
                problems.append(f"{name}: file larger than 10 MiB needs an artifact location")
            else:
                files.append(name)
    if problems:
        print("Repository hygiene failed:\n" + "\n".join(problems), file=sys.stderr)
        return 1
    findings = secret_findings(files, ROOT) + staged_findings()
    if findings:
        print(
            "Repository content check failed (locations only):\n" + "\n".join(findings),
            file=sys.stderr,
        )
        return 1
    print(f"Repository hygiene passed: {len(files)} files checked; secret verification is offline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
