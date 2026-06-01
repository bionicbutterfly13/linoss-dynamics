"""Performance benchmarks for runtime stepping surfaces."""

from __future__ import annotations

import gc
import statistics
import subprocess
import sys
import time
from collections.abc import Callable

import numpy as np

from benchmarks.common import BenchmarkResult
from linoss_dynamics import damped_oscillator_closed_form, linoss_scan, linoss_step

SECTION = "performance"


def _measure(name: str, func: Callable[[], None], *, repeats: int = 40) -> BenchmarkResult:
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        timings = []
        for _ in range(3):
            func()
        for _ in range(repeats):
            start = time.perf_counter()
            func()
            timings.append(time.perf_counter() - start)
    finally:
        if gc_was_enabled:
            gc.enable()
    timings.sort()
    return BenchmarkResult(
        SECTION,
        name,
        "pass",
        "measured",
        {
            "median_seconds": float(statistics.median(timings)),
            "p95_seconds": float(timings[int(0.95 * (len(timings) - 1))]),
            "repeats": repeats,
        },
    )


def _import_time() -> BenchmarkResult:
    command = [
        sys.executable,
        "-c",
        "import time; s=time.perf_counter(); import linoss_dynamics; "
        "print(time.perf_counter()-s)",
    ]
    timings = []
    for _ in range(10):
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        timings.append(float(completed.stdout.strip()))
    timings.sort()
    return BenchmarkResult(
        SECTION,
        "import_time",
        "pass",
        "measured",
        {
            "median_seconds": float(statistics.median(timings)),
            "p95_seconds": float(timings[int(0.95 * (len(timings) - 1))]),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
    )


def run() -> list[BenchmarkResult]:
    rng = np.random.default_rng(0)
    y1 = np.array([0.2])
    z1 = np.array([1.0])
    a1 = np.array([1.0])
    y128 = rng.standard_normal(128)
    z128 = rng.standard_normal(128)
    a128 = np.linspace(0.1, 2.0, 128)
    y1024 = rng.standard_normal(1024)
    z1024 = rng.standard_normal(1024)
    a1024 = np.linspace(0.1, 2.0, 1024)
    u_scan_128 = rng.standard_normal((100, 128))
    u_scan_16 = rng.standard_normal((1000, 16))
    a16 = np.linspace(0.1, 2.0, 16)

    return [
        _measure("scalar_linoss_step", lambda: linoss_step(y1, z1, a1, dt=0.1)),
        _measure("linoss_step_128", lambda: linoss_step(y128, z128, a128, dt=0.05)),
        _measure("linoss_step_1024", lambda: linoss_step(y1024, z1024, a1024, dt=0.05)),
        _measure(
            "linoss_scan_100x128",
            lambda: linoss_scan(u_scan_128, a128, dt=0.01),
            repeats=10,
        ),
        _measure(
            "linoss_scan_1000x16",
            lambda: linoss_scan(u_scan_16, a16, dt=0.01),
            repeats=10,
        ),
        _measure(
            "continuous_closed_form_scalar",
            lambda: damped_oscillator_closed_form(y1, z1, omega=1.0, gamma=0.2, dt=0.1),
        ),
        _import_time(),
    ]
