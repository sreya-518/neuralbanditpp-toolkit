"""Track 5 process memory and selector diagnostics."""

import os
from pathlib import Path
import sys

import numpy as np

from neuralbandit.nonstationary.variants import selector_list


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    _get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    _get_memory.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD
    ]
    _get_memory.restype = wintypes.BOOL
    _get_process = ctypes.windll.kernel32.GetCurrentProcess
    _get_process.restype = wintypes.HANDLE


def process_rss():
    """Use current process RSS where available, otherwise its lifetime high-water mark."""
    if sys.platform == "win32":
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if _get_memory(_get_process(), ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
        return None
    if sys.platform == "linux":
        try:
            return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except OSError:
            return None
    if sys.platform == "darwin":
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return None


def selector_entropy(core, base):
    """Mean normalized entropy of the configuration probabilities before action selection."""
    entropies = []
    for selector in selector_list(core, base):
        p = selector.probabilities()
        positive = p[p > 0]
        entropies.append(float(-(positive * np.log(positive)).sum() / np.log(len(p))) if len(p) > 1 else 0.0)
    return float(np.mean(entropies)) if entropies else -1.0
