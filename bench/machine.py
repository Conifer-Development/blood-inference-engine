"""What the machine is, and what else it was doing while we measured."""

import hashlib
import os
import platform
import time

TICK = os.sysconf("SC_CLK_TCK")
FLAGS = ("avx2", "fma", "f16c", "avx_vnni", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512_bf16",
         "avx512_vbmi", "amx_int8", "asimddp", "i8mm", "sve")


def _read(path, default=""):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return default


def describe():
    cpu = {}
    for line in _read("/proc/cpuinfo").splitlines():
        key, _, value = line.partition(":")
        cpu.setdefault(key.strip(), value.strip())
    flags = cpu.get("flags", cpu.get("Features", "")).split()
    memory = _read("/proc/meminfo").split("\n")[0].split()
    return {
        "cpu": cpu.get("model name", platform.machine()),
        "cpus": os.cpu_count(),
        "simd": [f for f in FLAGS if f in flags],
        "flags": flags,
        "virtual": "hypervisor" in flags,
        "memory_gb": round(int(memory[1]) / 2**20, 1) if len(memory) > 1 else None,
        "kernel": platform.release(),
        "huge_pages": _read("/sys/kernel/mm/transparent_hugepage/enabled").strip(),
    }


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def worker(pid):
    """`bie serve` starts the server as a child, which it starts again after a crash. This is that child, or `pid` itself without one."""
    program = os.path.realpath(f"/proc/{pid}/exe")
    for child in _read(f"/proc/{pid}/task/{pid}/children").split():
        if os.path.realpath(f"/proc/{child}/exe") == program:
            return int(child)
    return pid


def process_cpu(pid):
    """CPU seconds of a live process, all threads."""
    pid = worker(pid)
    fields = _read(f"/proc/{pid}/stat").rpartition(")")[2].split()
    return (int(fields[11]) + int(fields[12])) / TICK if fields else 0.0


def memory_mb(pid):
    """Peak resident memory, and how the memory in use now splits. File pages are the mapped model: the
    kernel can drop and reread them, and they are shared with other processes."""
    values = {}
    pid = worker(pid)
    for line in _read(f"/proc/{pid}/status").splitlines():
        key, _, value = line.partition(":")
        if key in ("VmHWM", "RssAnon", "RssFile", "RssShmem"):
            values[key] = int(value.split()[0]) / 1024
    return {
        "peak_mb": values.get("VmHWM", 0.0),
        "private_mb": values.get("RssAnon", 0.0) + values.get("RssShmem", 0.0),
        "file_mb": values.get("RssFile", 0.0),
    }


class Watch:
    """Counts stolen CPU time, and CPU time used by neither side of the benchmark."""

    def __init__(self):
        self.at = time.monotonic()
        self.before = self._stat()

    @staticmethod
    def _stat():
        return [int(x) for x in _read("/proc/stat").split("\n")[0].split()[1:9]]

    def stop(self, ours):
        """`ours` is the CPU seconds the server and this process used meanwhile."""
        seconds = max(time.monotonic() - self.at, 0.01)
        user, nice, system, _, _, irq, softirq, steal = (b - a for a, b in zip(self.before, self._stat()))
        busy = (user + nice + system + irq + softirq) / TICK
        return {
            "seconds": seconds,
            "stolen_ticks": steal,
            "stolen_per_s": steal / seconds,
            "other_cpus": max(busy - ours, 0.0) / seconds,
        }
