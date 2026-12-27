"""Peak-RSS sampling of the model server process while a request is in flight."""
from __future__ import annotations
import threading
import time

import psutil


def find_server_pid(name_hint: str = "llama-server") -> int | None:
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if name_hint in (p.info["name"] or "") or any(name_hint in c for c in (p.info["cmdline"] or [])):
                return p.info["pid"]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


class PeakRSS:
    """Context manager: samples RSS of `pid` every `interval` s, exposes peak in MB."""

    def __init__(self, pid: int | None, interval: float = 0.02):
        self.pid, self.interval = pid, interval
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self, proc: psutil.Process) -> None:
        while not self._stop.is_set():
            try:
                self.peak_mb = max(self.peak_mb, proc.memory_info().rss / 1e6)
            except psutil.Error:
                return
            time.sleep(self.interval)

    def __enter__(self):
        if self.pid is not None:
            try:
                proc = psutil.Process(self.pid)
                self.peak_mb = proc.memory_info().rss / 1e6
                self._thread = threading.Thread(target=self._sample, args=(proc,), daemon=True)
                self._thread.start()
            except psutil.Error:
                pass
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)


# ---- GPU memory (NVIDIA, via NVML). With -ngl offload the weights + KV-cache live in VRAM,
# so process RSS alone would badly under-report memory. ------------------------------------
try:
    import pynvml  # provided by the `nvidia-ml-py` package
except ImportError:  # not installed -> GPU memory simply reads 0
    pynvml = None

_nvml_ok: bool | None = None


def _nvml_ready() -> bool:
    global _nvml_ok
    if _nvml_ok is None:
        try:
            pynvml.nvmlInit()
            _nvml_ok = True
        except Exception:
            _nvml_ok = False
    return bool(_nvml_ok and pynvml)


def _gpu_used_mb(pid: int | None) -> tuple[float, str]:
    """(MB, scope). scope='process' if the driver reports per-process VRAM, else 'device' (whole GPU)."""
    per_proc, device = 0.0, 0.0
    found = False
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        device = max(device, pynvml.nvmlDeviceGetMemoryInfo(h).used / 1e6)
        for fn in (pynvml.nvmlDeviceGetComputeRunningProcesses, pynvml.nvmlDeviceGetGraphicsRunningProcesses):
            try:
                for pr in fn(h):  # Vulkan processes show up as *graphics* processes
                    if pr.pid == pid and pr.usedGpuMemory is not None:
                        per_proc += pr.usedGpuMemory / 1e6
                        found = True
            except pynvml.NVMLError:
                pass
    return (per_proc, "process") if found else (device, "device")


class PeakGPU:
    """Context manager like PeakRSS but for VRAM. peak_mb stays 0.0 if NVML is unavailable."""
    last_scope = "none"

    def __init__(self, pid: int | None, interval: float = 0.05):
        self.pid, self.interval, self.peak_mb = pid, interval, 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self):
        while not self._stop.is_set():
            try:
                mb, scope = _gpu_used_mb(self.pid)
                self.peak_mb = max(self.peak_mb, mb)
                PeakGPU.last_scope = scope
            except Exception:
                return
            time.sleep(self.interval)

    def __enter__(self):
        if _nvml_ready():
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
