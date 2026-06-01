"""Probabilistic benchmarks for scipy-gated state-space helpers."""

from __future__ import annotations

import numpy as np

from benchmarks.common import SkipBenchmark, assert_close, assert_finite, relative_error, run_case

SECTION = "probabilistic"


def _imports():
    try:
        from linoss_dynamics import (  # noqa: PLC0415
            fit_oscillator_mle,
            kalman_filter,
            oscillator_mats,
            rts_smoother,
        )
        from linoss_dynamics.discretize import (  # noqa: PLC0415
            discretize_control,
            discretize_lti_with_noise,
        )
    except Exception as exc:  # pragma: no cover - scipy-absent environment
        raise SkipBenchmark(f"probabilistic extra unavailable: {exc}") from exc
    return (
        discretize_lti_with_noise,
        discretize_control,
        oscillator_mats,
        kalman_filter,
        rts_smoother,
        fit_oscillator_mle,
    )


def _case_discretize_psd() -> dict[str, float]:
    discretize_lti_with_noise, *_ = _imports()
    ac = np.array([[0.0, 1.0], [-1.5, -0.2]])
    l_mat = np.array([[0.0], [1.0]])
    qc = np.array([[0.3]])
    ad, qd = discretize_lti_with_noise(ac, l_mat, qc, dt=0.05)
    assert_finite("Ad", ad)
    assert_finite("Qd", qd)
    sym_err = float(np.max(np.abs(qd - qd.T)))
    eig_min = float(np.linalg.eigvalsh(qd).min())
    if sym_err > 1e-10:
        raise AssertionError(f"Qd symmetry error {sym_err:.3g} exceeds 1e-10")
    if eig_min < -1e-10:
        raise AssertionError(f"Qd min eigenvalue {eig_min:.3g} below tolerance")
    return {"symmetry_error": sym_err, "min_eigenvalue": eig_min}


def _case_small_dt_limit() -> dict[str, float]:
    discretize_lti_with_noise, *_ = _imports()
    ac = np.array([[0.0, 1.0], [-2.0, -0.3]])
    l_mat = np.array([[0.0], [1.0]])
    qc = np.array([[0.4]])
    dt = 1e-6
    ad, qd = discretize_lti_with_noise(ac, l_mat, qc, dt=dt)
    ad_err = assert_close(ad, np.eye(2) + ac * dt, atol=1e-10)
    qd_err = assert_close(qd, l_mat @ qc @ l_mat.T * dt, atol=1e-10)
    return {"ad_max_abs_error": ad_err, "qd_max_abs_error": qd_err}


def _case_control_small_dt() -> dict[str, float]:
    _, discretize_control, *_ = _imports()
    ac = np.array([[0.0, 1.0], [-2.0, -0.3]])
    b_mat = np.array([[0.0], [1.5]])
    dt = 1e-6
    _, bd = discretize_control(ac, b_mat, dt=dt)
    return {"bd_max_abs_error": assert_close(bd, b_mat * dt, atol=1e-10)}


def _case_oscillator_mats_validation() -> dict[str, int]:
    *_, oscillator_mats, _, _, _ = _imports()
    ad, qd, bd = oscillator_mats(beta=0.1, omega=2.0, sigma_proc=0.3, dt=0.05)
    assert_finite("Ad", ad)
    assert_finite("Qd", qd)
    assert_finite("Bd", bd)
    cases = [
        lambda: oscillator_mats(beta=-0.1, omega=2.0, sigma_proc=0.3, dt=0.05),
        lambda: oscillator_mats(beta=0.1, omega=0.0, sigma_proc=0.3, dt=0.05),
        lambda: oscillator_mats(beta=0.1, omega=2.0, sigma_proc=-0.3, dt=0.05),
    ]
    for call in cases:
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("invalid oscillator_mats parameters did not fail")
    return {"invalid_cases_checked": len(cases)}


def _simulate_system(beta: float, omega: float, sigma_proc: float, sigma_obs: float, *, seed: int):
    *_, oscillator_mats, _, _, _ = _imports()
    rng = np.random.default_rng(seed)
    steps = 180
    dt = 0.05
    ad, qd, bd = oscillator_mats(beta, omega, sigma_proc, dt)
    chol = np.linalg.cholesky(qd + 1e-12 * np.eye(2))
    x = np.zeros((steps, 2))
    y = np.empty(steps)
    state = np.array([1.0, 0.0])
    for idx in range(steps):
        state = ad @ state + bd[:, 0] * 0.0 + chol @ rng.standard_normal(2)
        x[idx] = state
        y[idx] = state[0] + sigma_obs * rng.standard_normal()
    return x, y, ad, qd


def _case_kalman_tracking() -> dict[str, float]:
    _, _, _, kalman_filter, _, _ = _imports()
    x, y, ad, qd = _simulate_system(0.2, 1.4, 0.2, 0.15, seed=10)
    filt = kalman_filter(
        y,
        ad,
        qd,
        np.array([[1.0, 0.0]]),
        np.array([[0.15**2]]),
        m0=np.array([1.0, 0.0]),
        P0=np.eye(2),
    )
    filter_rmse = float(np.sqrt(np.mean((filt["m_f"][:, 0] - x[:, 0]) ** 2)))
    obs_rmse = float(np.sqrt(np.mean((y - x[:, 0]) ** 2)))
    if filter_rmse >= obs_rmse:
        raise AssertionError(f"filter RMSE {filter_rmse:.3g} not below obs RMSE {obs_rmse:.3g}")
    return {"filter_rmse": filter_rmse, "observation_rmse": obs_rmse}


def _case_smoother_improvement() -> dict[str, float]:
    _, _, _, kalman_filter, rts_smoother, _ = _imports()
    x, y, ad, qd = _simulate_system(0.2, 1.4, 0.2, 0.15, seed=11)
    filt = kalman_filter(
        y,
        ad,
        qd,
        np.array([[1.0, 0.0]]),
        np.array([[0.15**2]]),
        m0=np.array([1.0, 0.0]),
        P0=np.eye(2),
    )
    smooth = rts_smoother(ad, filt)
    filter_rmse = float(np.sqrt(np.mean((filt["m_f"][:, 0] - x[:, 0]) ** 2)))
    smooth_rmse = float(np.sqrt(np.mean((smooth["m_s"][:, 0] - x[:, 0]) ** 2)))
    if smooth_rmse > filter_rmse + 1e-9:
        raise AssertionError(f"smoother RMSE {smooth_rmse:.3g} exceeds filter {filter_rmse:.3g}")
    return {"filter_rmse": filter_rmse, "smooth_rmse": smooth_rmse}


def _case_mle_recovery() -> dict[str, float]:
    _, _, _, _, _, fit_oscillator_mle = _imports()
    true_omega = 2.0
    true_sigma_obs = 0.3
    _, y, _, _ = _simulate_system(0.1, true_omega, 0.4, true_sigma_obs, seed=99)
    result = fit_oscillator_mle(y, dt=0.05)
    omega_err = relative_error(result["omega"], true_omega)
    sigma_obs_err = relative_error(result["sigma_obs"], true_sigma_obs)
    if omega_err > 0.25:
        raise AssertionError(f"omega relative error {omega_err:.3g} exceeds 25%")
    if sigma_obs_err > 0.60:
        raise AssertionError(f"sigma_obs relative error {sigma_obs_err:.3g} exceeds 60%")
    return {
        "omega_relative_error": omega_err,
        "sigma_obs_relative_error": sigma_obs_err,
        "beta": float(result["beta"]),
        "sigma_proc": float(result["sigma_proc"]),
    }


def run() -> list:
    cases = [
        ("discretize_psd", _case_discretize_psd),
        ("small_dt_limit", _case_small_dt_limit),
        ("control_small_dt", _case_control_small_dt),
        ("oscillator_mats_validation", _case_oscillator_mats_validation),
        ("kalman_tracking", _case_kalman_tracking),
        ("smoother_improvement", _case_smoother_improvement),
        ("mle_recovery", _case_mle_recovery),
    ]
    return [run_case(SECTION, name, func) for name, func in cases]
