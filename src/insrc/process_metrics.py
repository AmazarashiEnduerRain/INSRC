"""Cross-platform stdlib process memory (RSS) metrics for baseline and scale reporting."""

import ctypes
import sys
from ctypes import wintypes
from pathlib import Path
from typing import TypedDict

_LINUX_STATUS_PATH = Path("/proc/self/status")


class ProcessMemoryBytes(TypedDict):
    current_rss_bytes: int | None
    peak_rss_bytes: int


def _linux_current_rss_bytes() -> int | None:
    try:
        with _LINUX_STATUS_PATH.open(encoding="ascii") as source:
            status = source.read(65536)
        for line in status.splitlines():
            fields = line.split()
            if fields and fields[0] == "VmRSS:":
                if len(fields) != 3 or fields[2] != "kB":
                    return None
                kib = int(fields[1])
                return kib * 1024 if kib >= 0 else None
    except (OSError, UnicodeError, ValueError):
        pass
    return None


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory_bytes() -> ProcessMemoryBytes:
    """Return current and peak RSS bytes; current is None if unsupported or unavailable.

    Windows supplies both working-set counters. Linux current RSS comes from procfs;
    other POSIX platforms expose only the high-water mark through this helper.
    """
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.argtypes = []
        get_current_process.restype = wintypes.HANDLE
        get_process_memory_info = psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        get_process_memory_info.restype = wintypes.BOOL
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not get_process_memory_info(get_current_process(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return {
            "current_rss_bytes": int(counters.WorkingSetSize),
            "peak_rss_bytes": int(counters.PeakWorkingSetSize),
        }
    else:
        import resource

        current = _linux_current_rss_bytes() if sys.platform.startswith("linux") else None
        usage = resource.getrusage(resource.RUSAGE_SELF)
        peak = int(usage.ru_maxrss)
        if sys.platform != "darwin":
            peak *= 1024
        return {
            "current_rss_bytes": current,
            "peak_rss_bytes": peak,
        }


def process_peak_rss_bytes() -> int:
    """Return peak working set / resident set size in bytes for this process."""
    return process_memory_bytes()["peak_rss_bytes"]
