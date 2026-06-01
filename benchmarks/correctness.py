"""Correctness benchmarks for deterministic LinOSS stepping."""

from __future__ import annotations

import numpy as np

from benchmarks.common import assert_close, run_case
from linoss_dynamics import (
    InvalidDampingError,
    InvalidShapeError,
    LinOSSError,
    UnsupportedModeError,
    damped_linoss_step,
    linoss_scan,
    linoss_step,
)

SECTION = "correctness"


def _implicit_formula(y: np.ndarray, z: np.ndarray, a: np.ndarray, u: np.ndarray, dt: float):
    schur = 1.0 / (1.0 + dt**2 * a)
    z_next = schur * z - dt * a * schur * y + dt * schur * u
    y_next = schur * y + dt * schur * z + dt**2 * schur * u
    return y_next, z_next


def _imex_formula(y: np.ndarray, z: np.ndarray, a: np.ndarray, u: np.ndarray, dt: float):
    z_next = z - dt * a * y + dt * u
    y_next = y + dt * z_next
    return y_next, z_next


def _damped_implicit_formula(
    y: np.ndarray,
    z: np.ndarray,
    a: np.ndarray,
    g: np.ndarray,
    u: np.ndarray,
    dt: float,
):
    denom = 1.0 + dt * g + dt**2 * a
    z_next = (z - dt * a * y + dt * u) / denom
    y_next = y + dt * z_next
    return y_next, z_next


def _damped_imex_formula(
    y: np.ndarray,
    z: np.ndarray,
    a: np.ndarray,
    g: np.ndarray,
    u: np.ndarray,
    dt: float,
):
    denom = 1.0 + dt * g
    z_next = (z - dt * a * y + dt * u) / denom
    y_next = y + dt * z_next
    return y_next, z_next


def _case_implicit_formula() -> dict[str, float]:
    y = np.array([1.0, -0.5, 0.25])
    z = np.array([0.0, 0.4, -0.2])
    a = np.array([4.0, 1.5, 0.25])
    u = np.array([0.2, -0.1, 0.3])
    dt = 0.125
    actual_y, actual_z, _ = linoss_step(y, z, a, dt=dt, u=u, mode="implicit")
    expected_y, expected_z = _implicit_formula(y, z, a, u, dt)
    return {
        "y_max_abs_error": assert_close(actual_y, expected_y, atol=1e-12),
        "z_max_abs_error": assert_close(actual_z, expected_z, atol=1e-12),
    }


def _case_imex_formula() -> dict[str, float]:
    y = np.array([1.0, -0.5, 0.25])
    z = np.array([0.0, 0.4, -0.2])
    a = np.array([4.0, 1.5, 0.25])
    u = np.array([0.2, -0.1, 0.3])
    dt = 0.05
    actual_y, actual_z, _ = linoss_step(y, z, a, dt=dt, u=u, mode="implicit_explicit")
    expected_y, expected_z = _imex_formula(y, z, a, u, dt)
    return {
        "y_max_abs_error": assert_close(actual_y, expected_y, atol=1e-12),
        "z_max_abs_error": assert_close(actual_z, expected_z, atol=1e-12),
    }


def _case_damped_implicit_formula() -> dict[str, float]:
    y = np.array([1.0, -0.5, 0.25])
    z = np.array([0.0, 0.4, -0.2])
    a = np.array([4.0, 1.5, 0.25])
    g = np.array([0.5, 0.1, 0.0])
    u = np.array([0.2, -0.1, 0.3])
    dt = 0.125
    actual_y, actual_z, _ = damped_linoss_step(y, z, a, g, dt=dt, u=u, mode="implicit")
    expected_y, expected_z = _damped_implicit_formula(y, z, a, g, u, dt)
    return {
        "y_max_abs_error": assert_close(actual_y, expected_y, atol=1e-12),
        "z_max_abs_error": assert_close(actual_z, expected_z, atol=1e-12),
    }


def _case_damped_imex_formula() -> dict[str, float]:
    y = np.array([1.0, -0.5, 0.25])
    z = np.array([0.0, 0.4, -0.2])
    a = np.array([4.0, 1.5, 0.25])
    g = np.array([0.5, 0.1, 0.0])
    u = np.array([0.2, -0.1, 0.3])
    dt = 0.05
    actual_y, actual_z, _ = damped_linoss_step(
        y, z, a, g, dt=dt, u=u, mode="implicit_explicit"
    )
    expected_y, expected_z = _damped_imex_formula(y, z, a, g, u, dt)
    return {
        "y_max_abs_error": assert_close(actual_y, expected_y, atol=1e-12),
        "z_max_abs_error": assert_close(actual_z, expected_z, atol=1e-12),
    }


def _case_scan_equivalence() -> dict[str, float | int]:
    u_seq = np.array([[0.0, 0.1], [0.5, -0.2], [0.0, 0.0], [-0.1, 0.2]])
    a = np.array([2.0, 0.5])
    g = np.array([0.2, 0.0])
    dt = 0.1
    y_scan, z_scan, metrics = linoss_scan(u_seq, a, dt=dt, G=g)
    ys = [np.zeros(2)]
    zs = [np.zeros(2)]
    y_curr = ys[0]
    z_curr = zs[0]
    for u_t in u_seq:
        y_curr, z_curr, _ = linoss_step(y_curr, z_curr, a, dt=dt, u=u_t, G=g)
        ys.append(y_curr)
        zs.append(z_curr)
    return {
        "y_max_abs_error": assert_close(y_scan, np.vstack(ys), atol=1e-12),
        "z_max_abs_error": assert_close(z_scan, np.vstack(zs), atol=1e-12),
        "steps": len(metrics),
    }


def _case_determinism() -> dict[str, int]:
    y = np.array([0.2, -0.1])
    z = np.array([1.0, 0.3])
    a = np.array([1.0, 2.0])
    g = np.array([0.5, 0.25])
    first = damped_linoss_step(y, z, a, g, dt=0.1, u=np.array([0.0, 0.1]))
    second = damped_linoss_step(y, z, a, g, dt=0.1, u=np.array([0.0, 0.1]))
    if not np.array_equal(first[0], second[0]) or not np.array_equal(first[1], second[1]):
        raise AssertionError("repeated calls produced different arrays")
    return {"arrays_checked": 2}


def _case_validation() -> dict[str, int]:
    cases = [
        (LinOSSError, lambda: linoss_step([np.nan], [0.0], [1.0], dt=0.1)),
        (InvalidShapeError, lambda: linoss_step([1.0, 2.0], [0.0], [1.0], dt=0.1)),
        (InvalidDampingError, lambda: damped_linoss_step([1.0], [0.0], [1.0], [-0.1], dt=0.1)),
        (UnsupportedModeError, lambda: linoss_step([1.0], [0.0], [1.0], dt=0.1, mode="bad")),
        (InvalidShapeError, lambda: linoss_step([1.0], [0.0], [1.0], dt=0.1, B=[[1.0, 2.0]], u=[1.0])),
    ]
    for expected_error, call in cases:
        try:
            call()
        except expected_error:
            continue
        raise AssertionError(f"expected {expected_error.__name__}")
    return {"invalid_cases_checked": len(cases)}


def run() -> list:
    cases = [
        ("implicit_formula_parity", _case_implicit_formula),
        ("imex_formula_parity", _case_imex_formula),
        ("damped_implicit_formula_parity", _case_damped_implicit_formula),
        ("damped_imex_formula_parity", _case_damped_imex_formula),
        ("scan_equivalence", _case_scan_equivalence),
        ("determinism", _case_determinism),
        ("validation_errors", _case_validation),
    ]
    return [run_case(SECTION, name, func) for name, func in cases]
