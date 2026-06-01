"""Numerical dynamics benchmarks for continuous and stability helpers."""

from __future__ import annotations

import numpy as np

from benchmarks.common import SkipBenchmark, assert_close, assert_finite, run_case
from linoss_dynamics import damped_oscillator_closed_form, energy, is_stable

SECTION = "numerical"


def _osc_energy(y: np.ndarray, z: np.ndarray, omega: float) -> float:
    return float(0.5 * np.sum((omega**2) * y**2 + z**2))


def _case_undamped_energy_conservation() -> dict[str, float]:
    omega = 1.7
    y = np.array([1.0])
    z = np.array([0.2])
    initial = _osc_energy(y, z, omega)
    for _ in range(400):
        y, z = damped_oscillator_closed_form(y, z, omega=omega, gamma=0.0, dt=0.01)
    drift = abs(_osc_energy(y, z, omega) - initial) / initial
    if drift > 1e-10:
        raise AssertionError(f"relative energy drift {drift:.3g} exceeds 1e-10")
    return {"relative_energy_drift": drift}


def _case_damped_decay() -> dict[str, float]:
    omega = 2.0
    y = np.array([1.0])
    z = np.array([0.0])
    initial_energy = _osc_energy(y, z, omega)
    for _ in range(200):
        y, z = damped_oscillator_closed_form(y, z, omega=omega, gamma=0.2, dt=0.02)
    final_energy = _osc_energy(y, z, omega)
    if not final_energy < initial_energy:
        raise AssertionError("damped oscillator energy did not decay")
    return {"initial_energy": initial_energy, "final_energy": final_energy}


def _case_critical_damping_no_crossing() -> dict[str, float]:
    y = np.array([1.0])
    z = np.array([0.0])
    min_y = float(y[0])
    previous = float(y[0])
    for _ in range(200):
        y, z = damped_oscillator_closed_form(y, z, omega=1.0, gamma=1.0, dt=0.03)
        min_y = min(min_y, float(y[0]))
        if float(y[0]) > previous + 1e-12:
            raise AssertionError("critical damping position increased from rest")
        previous = float(y[0])
    if min_y < -1e-12:
        raise AssertionError(f"critical damping crossed zero: min_y={min_y}")
    return {"min_y": min_y, "final_y": float(y[0])}


def _case_strong_overdamping_finite() -> dict[str, float]:
    y, z = damped_oscillator_closed_form([1.0], [0.0], omega=1.0, gamma=1000.0, dt=1.0)
    assert_finite("y", y)
    assert_finite("z", z)
    if not 0.0 < y[0] < 1.0:
        raise AssertionError(f"expected decayed positive y, got {y[0]!r}")
    return {"y": float(y[0]), "z": float(z[0])}


def _case_variable_dt_finite() -> dict[str, float]:
    y = np.array([0.3])
    z = np.array([0.9])
    for dt in [0.01, 0.2, 0.05, 0.4, 0.03]:
        y, z = damped_oscillator_closed_form(y, z, omega=1.2, gamma=0.15, dt=dt)
    assert_finite("y", y)
    assert_finite("z", z)
    return {"final_y": float(y[0]), "final_z": float(z[0])}


def _case_closed_form_expm_parity() -> dict[str, float]:
    try:
        from scipy.linalg import expm
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SkipBenchmark("scipy unavailable for expm parity") from exc

    cases = [(1.3, 0.0, 0.2), (1.3, 0.3, 0.2), (1.3, 1.3, 0.2), (1.3, 2.0, 0.2)]
    max_err = 0.0
    for omega, gamma, dt in cases:
        y = np.array([0.7])
        z = np.array([-0.4])
        actual_y, actual_z = damped_oscillator_closed_form(y, z, omega=omega, gamma=gamma, dt=dt)
        generator = np.array([[0.0, 1.0], [-(omega**2), -2.0 * gamma]])
        expected = expm(generator * dt) @ np.array([y[0], z[0]])
        max_err = max(max_err, assert_close([actual_y[0], actual_z[0]], expected, atol=1e-10))
    return {"max_abs_error": max_err}


def _case_stability_boundary() -> dict[str, int]:
    stable, reason = is_stable(np.array([4.0]), mode="implicit_explicit", dt=0.99)
    if not stable:
        raise AssertionError(f"below boundary should be stable: {reason}")
    unstable, reason = is_stable(np.array([4.0]), mode="implicit_explicit", dt=1.0)
    if unstable:
        raise AssertionError(f"above boundary should be unstable: {reason}")
    return {"checks": 2}


def _case_energy_helper_consistency() -> dict[str, float]:
    y = np.array([1.0, 0.5])
    z = np.array([0.2, -0.1])
    a = np.array([4.0, 1.0])
    expected = 0.5 * float(np.sum(a * y**2 + z**2))
    return {"max_abs_error": assert_close(energy(y, z, a), expected, atol=1e-12)}


def run() -> list:
    cases = [
        ("undamped_energy_conservation", _case_undamped_energy_conservation),
        ("damped_decay", _case_damped_decay),
        ("critical_damping_no_crossing", _case_critical_damping_no_crossing),
        ("strong_overdamping_finite", _case_strong_overdamping_finite),
        ("variable_dt_finite", _case_variable_dt_finite),
        ("closed_form_expm_parity", _case_closed_form_expm_parity),
        ("stability_boundary", _case_stability_boundary),
        ("energy_helper_consistency", _case_energy_helper_consistency),
    ]
    return [run_case(SECTION, name, func) for name, func in cases]
