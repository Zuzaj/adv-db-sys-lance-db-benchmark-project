"""Resource meter of the db container for `db test` (used by the server: POST /measure/start and /measure/stop).

CPU time [ms]: CPU used by the whole db container during the step, summed over all cores, from the container's cgroup
               (`cpu.stat` usage_usec, the counter `podman stats` shows). Outside a cgroup (native run) the CPU time of the
               server process and its finished children is used instead.
RAM peak [MB]: optional, disabled by default (`MEASURE_RAM=0`). The updated baseline replaces RAM with disk size on disk;
               set `MEASURE_RAM=1` in the db container to re-enable 50 ms sampling of cgroup `memory.current` (or process
               tree RSS outside a cgroup).
"""
import os
import threading
from pathlib import Path

import psutil

SAMPLE_S = 0.05
MEASURE_RAM = os.getenv("MEASURE_RAM", "0").lower() in ("1", "true", "yes")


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


def cgroup_limits() -> dict:
    """Active container CPU and memory limits from cgroup v2/v1, plus a short profile tag ('unrestricted' or e.g. '1cpu_2gb')."""
    cpus: float | None = None
    text = _read("/sys/fs/cgroup/cpu.max")  # cgroup v2: "<quota> <period>" or "max <period>"
    if text:
        parts = text.split()
        if len(parts) == 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                cpus = round(quota / period, 2)
    else:
        q_txt, p_txt = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q_txt and p_txt and int(q_txt) > 0 and int(p_txt) > 0:
            cpus = round(int(q_txt) / int(p_txt), 2)
    if cpus is None and hasattr(os, "sched_getaffinity"):
        allowed = len(os.sched_getaffinity(0))
        total = os.cpu_count() or allowed
        if 0 < allowed < total:
            cpus = float(allowed)

    mem_gb: float | None = None
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        m_txt = _read(path)
        if m_txt:
            val = m_txt.strip()
            if val != "max":
                raw = int(val)
                if 0 < raw < (1 << 60):  # ignore sentinel "unlimited" values in cgroup v1
                    mem_gb = round(raw / (1024 ** 3), 2)
            break

    parts = []
    if cpus is not None:
        parts.append(f"{cpus:g}cpu")
    if mem_gb is not None:
        parts.append(f"{mem_gb:g}gb")
    profile = "_".join(parts) if parts else "unrestricted"
    return {"cpus": cpus, "mem_gb": mem_gb, "profile": profile}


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

    def __init__(self, measure_ram: bool = MEASURE_RAM) -> None:
        self.measure_ram = measure_ram
        has_cpu = cgroup_cpu_ms() is not None
        has_mem = (not measure_ram) or (cgroup_mem_bytes() is not None)
        self.source = "cgroup" if has_cpu and has_mem else "process"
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
        self._cpu0 = self._cpu()
        if not self.measure_ram:
            return
        self._stop.clear()
        self._peak = self._mem()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        cpu_ms = self._cpu() - self._cpu0
        ram_peak_mb = None
        if self.measure_ram:
            self._peak = max(self._peak, self._mem())
            self._stop.set()
            if self._thread:
                self._thread.join()
                self._thread = None
            ram_peak_mb = round(self._peak / (1024 * 1024), 1)
        return {"cpu_ms": round(cpu_ms, 1), "ram_peak_mb": ram_peak_mb, "source": self.source}
