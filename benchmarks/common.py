"""Shared helpers for linoss-dynamics benchmark scripts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class BenchmarkResult:
    """One benchmark result emitted by a section runner."""

    section: str
    name: str
    status: str
    message: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "section": self.section,
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "metrics": self.metrics,
        }


class SkipBenchmark(RuntimeError):
    """Raised when a benchmark cannot run in the current environment."""


def pass_result(
    section: str,
    name: str,
    message: str = "passed",
    **metrics: Any,
) -> BenchmarkResult:
    return BenchmarkResult(section, name, "pass", message, metrics)


def fail_result(
    section: str,
    name: str,
    message: str,
    **metrics: Any,
) -> BenchmarkResult:
    return BenchmarkResult(section, name, "fail", message, metrics)


def skip_result(
    section: str,
    name: str,
    message: str,
    **metrics: Any,
) -> BenchmarkResult:
    return BenchmarkResult(section, name, "skip", message, metrics)


def warn_result(
    section: str,
    name: str,
    message: str,
    **metrics: Any,
) -> BenchmarkResult:
    return BenchmarkResult(section, name, "warn", message, metrics)


def run_case(
    section: str,
    name: str,
    func: Callable[[], dict[str, Any] | None],
) -> BenchmarkResult:
    """Run one benchmark case and convert exceptions to structured results."""
    try:
        metrics = func() or {}
    except SkipBenchmark as exc:
        return skip_result(section, name, str(exc))
    except AssertionError as exc:
        return fail_result(section, name, str(exc) or "assertion failed")
    except Exception as exc:  # pragma: no cover - benchmark diagnostics path
        return fail_result(section, name, f"{type(exc).__name__}: {exc}")
    return pass_result(section, name, **metrics)


def max_abs_error(actual: Any, expected: Any) -> float:
    actual_arr = np.asarray(actual, dtype=float)
    expected_arr = np.asarray(expected, dtype=float)
    if actual_arr.shape != expected_arr.shape:
        raise AssertionError(f"shape mismatch: {actual_arr.shape!r} != {expected_arr.shape!r}")
    return float(np.max(np.abs(actual_arr - expected_arr)))


def assert_close(actual: Any, expected: Any, *, atol: float, rtol: float = 0.0) -> float:
    err = max_abs_error(actual, expected)
    if not np.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(f"max abs error {err:.3g} exceeds atol={atol} rtol={rtol}")
    return err


def assert_finite(name: str, value: Any) -> None:
    if not np.all(np.isfinite(np.asarray(value, dtype=float))):
        raise AssertionError(f"{name} contains non-finite values")


def relative_error(actual: float, expected: float) -> float:
    denom = max(abs(float(expected)), 1e-12)
    return abs(float(actual) - float(expected)) / denom
