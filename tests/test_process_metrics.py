"""Current POSIX RSS is measured separately from the lifetime high-water mark."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from insrc import process_metrics


def _posix_resource(monkeypatch: pytest.MonkeyPatch, platform: str, peak: int) -> None:
    fake = ModuleType("resource")
    monkeypatch.setattr(fake, "RUSAGE_SELF", 0, raising=False)
    monkeypatch.setattr(fake, "getrusage", lambda _: SimpleNamespace(ru_maxrss=peak), raising=False)
    monkeypatch.setitem(sys.modules, "resource", fake)
    monkeypatch.setattr(sys, "platform", platform)


def test_linux_current_rss_tracks_release_independently_of_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmHWM:\t1024 kB\nVmRSS:\t512 kB\n", encoding="ascii")
    monkeypatch.setattr(process_metrics, "_LINUX_STATUS_PATH", status)
    with monkeypatch.context() as platform:
        _posix_resource(platform, "linux", 1024)
        first = process_metrics.process_memory_bytes()
        status.write_text("VmHWM:\t1024 kB\nVmRSS:\t128 kB\n", encoding="ascii")
        second = process_metrics.process_memory_bytes()
        assert first == {"current_rss_bytes": 512 * 1024, "peak_rss_bytes": 1024 * 1024}
        assert second == {"current_rss_bytes": 128 * 1024, "peak_rss_bytes": 1024 * 1024}
        assert process_metrics.process_peak_rss_bytes() == 1024 * 1024


@pytest.mark.parametrize("body", [None, "VmHWM:\t1024 kB\n", "VmRSS: bad kB", "VmRSS: 12 B"])
def test_linux_unavailable_current_is_none_not_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str | None
) -> None:
    status = tmp_path / "missing-or-invalid-status"
    if body is not None:
        status.write_text(body, encoding="ascii")
    monkeypatch.setattr(process_metrics, "_LINUX_STATUS_PATH", status)
    with monkeypatch.context() as platform:
        _posix_resource(platform, "linux", 4096)
        assert process_metrics.process_memory_bytes() == {
            "current_rss_bytes": None,
            "peak_rss_bytes": 4096 * 1024,
        }


@pytest.mark.parametrize("platform,expected_peak", [("darwin", 4096), ("freebsd", 4096 * 1024)])
def test_unsupported_current_rss_is_explicit_while_peak_retains_platform_units(
    monkeypatch: pytest.MonkeyPatch, platform: str, expected_peak: int
) -> None:
    with monkeypatch.context() as patched:
        _posix_resource(patched, platform, 4096)
        assert process_metrics.process_memory_bytes() == {
            "current_rss_bytes": None,
            "peak_rss_bytes": expected_peak,
        }
        assert process_metrics.process_peak_rss_bytes() == expected_peak
