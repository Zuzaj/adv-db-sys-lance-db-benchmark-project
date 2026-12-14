"""Resource meter of the db container for `db test` (used by the server: POST /measure/start and /measure/stop).

CPU time [ms]: CPU used by the whole db container during the step, summed over all cores, from the container's cgroup
               (`cpu.stat` usage_usec, the counter `docker stats` shows). Outside a cgroup (native run) the CPU time of the
               server process and its finished children is used instead.
RAM peak [MB]: highest memory use sampled every 50 ms during the step: the container's `memory.current` (private memory plus
               the cache that holds data), or the summed RSS of the server process tree outside a cgroup. Memory reserved
               earlier and no longer used is not counted, because the peak is taken only from samples inside the step.
"""
import threading
from pathlib import Path

import psutil

SAMPLE_S = 0.05


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text()
    except OSError:
        return None


def cgroup_cpu_ms() -> float | None:
    text = _read("/sys/fs/cgroup/cpu.stat")  # cgroup v2
    if text:
        for line in text.splitlines():
            if line.startswith("usage_usec"):
                return int(line.split()[1]) / 1000
    text = _read("/sys/fs/cgroup/cpuacct/cpuacct.usage")  # cgroup v1, nanoseconds
    return int(text) / 1e6 if text else None


def cgroup_mem_bytes() -> int | None:
    for path in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        text = _read(path)
        if text:
            return int(text)
    return None


def process_cpu_ms() -> float:
    t = psutil.Process().cpu_times()
    return (t.user + t.system + t.children_user + t.children_system) * 1000


def process_mem_bytes() -> int:
    proc = psutil.Process()
    total = 0
    for p in [proc, *proc.children(recursive=True)]:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total


class Meter:
    """start() ... stop() -> {"cpu_ms", "ram_peak_mb", "source"}. One measurement at a time."""

    def __init__(self) -> None:
        self.source = "cgroup" if cgroup_cpu_ms() is not None and cgroup_mem_bytes() is not None else "process"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cpu0 = 0.0
        self._peak = 0

    def _cpu(self) -> float:
        return cgroup_cpu_ms() if self.source == "cgroup" else process_cpu_ms()

    def _mem(self) -> int:
        return cgroup_mem_bytes() if self.source == "cgroup" else process_mem_bytes()

    def _sample(self) -> None:
        while not self._stop.wait(SAMPLE_S):
            self._peak = max(self._peak, self._mem())

    def start(self) -> None:
        if self._thread:
            self.stop()
        self._stop.clear()
        self._peak = self._mem()
        self._cpu0 = self._cpu()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        cpu_ms = self._cpu() - self._cpu0
        self._peak = max(self._peak, self._mem())
        self._stop.set()
        if self._thread:
            self._thread.join()
            self._thread = None
        return {"cpu_ms": round(cpu_ms, 1), "ram_peak_mb": round(self._peak / (1024 * 1024), 1), "source": self.source}
