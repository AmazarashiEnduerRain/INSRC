"""Exercise the failure path of the repository gate with synthetic inputs."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def hygiene_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts/check_repository.py"
    spec = importlib.util.spec_from_file_location("repository_hygiene", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name",
    [
        ".env.local",
        "configs/local/provider.json",
        "runs/r/event.jsonl",
        "src/insrc/__pycache__/cli.pyc",
        "models/weights.bin",
        ".coverage",
        "htmlcov/index.html",
        "src/insrc.egg-info/PKG-INFO",
        "src/native.pyd",
        "RUNS/run1/events.jsonl",
        ".ENV.local",
    ],
)
def test_forced_tracking_of_private_or_generated_files_is_rejected(name: str) -> None:
    assert hygiene_module().prohibited_reason(name) is not None


@pytest.mark.parametrize(
    "name",
    [
        ".env.example",
        "tests/fixtures/image.png",
        "uv.lock",
        "docs/stages/2.1/evidence/verification.json",
    ],
)
def test_examples_fixtures_and_evidence_remain_eligible(name: str) -> None:
    assert hygiene_module().prohibited_reason(name) is None


@pytest.mark.parametrize("filename", ["unsafe.txt", "--local.txt"])
def test_secret_detection_reports_location_without_value(tmp_path: Path, filename: str) -> None:
    marker = "gh" + "p_" + "Ab3Cd4Ef5Gh6Ij7Kl8Mn9Op0Qr1St2Uv3Wx4"
    (tmp_path / filename).write_text(f"github_token = '{marker}'\n", encoding="utf-8")
    findings = hygiene_module().secret_findings([filename], tmp_path)
    assert findings
    assert all(f"{filename}:" in item and marker not in item for item in findings)


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-32"])
def test_unscannable_text_fails_closed(tmp_path: Path, encoding: str) -> None:
    (tmp_path / "config.txt").write_text("ordinary local configuration", encoding=encoding)
    findings = hygiene_module().secret_findings(["config.txt"], tmp_path)
    assert len(findings) == 1
    assert "config.txt:" in findings[0] and "UTF-8" in findings[0]


@pytest.mark.parametrize("filename", ["tests/test_example.py", "src/insrc/py.typed"])
def test_ignored_source_prevents_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    filename: str,
) -> None:
    module = hygiene_module()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    for name in [*module.REQUIRED_FILES, filename]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    # A Git ignore rule omits a real source file from the candidate list.
    monkeypatch.setattr(module, "repository_files", lambda: sorted(module.REQUIRED_FILES))
    assert module.main() == 1
    assert f"{filename}: required file missing or ignored" in capsys.readouterr().err


@pytest.mark.parametrize("staged_secret", [False, True])
def test_index_content_checked_independently_of_working_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    staged_secret: bool,
) -> None:
    module = hygiene_module()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "config.txt").write_text("clean working tree\n", encoding="utf-8")
    marker = "gh" + "p_" + "Ab3Cd4Ef5Gh6Ij7Kl8Mn9Op0Qr1St2Uv3Wx4"
    content = (f"github_token = '{marker}'\n" if staged_secret else "public settings\n").encode()
    object_id = "a" * 40

    def fake_git_output(args: list[str]) -> bytes:
        if args[0] == "diff":
            return b"config.txt\0"
        if args[0] == "ls-files":
            return f"100644 {object_id} 0\tconfig.txt\0".encode()
        if args == ["cat-file", "-s", object_id]:
            return str(len(content)).encode()
        assert args == ["cat-file", "blob", object_id]
        return content

    monkeypatch.setattr(module, "git_output", fake_git_output)
    findings = module.staged_findings()
    assert bool(findings) is staged_secret
    assert all("index:config.txt:" in item and marker not in item for item in findings)
    assert not list((tmp_path / ".tmp").iterdir())
