"""Closed-form analytic step for the continuous-time damped harmonic oscillator.

Solves the second-order ODE:

    ÿ + 2γ·ẏ + ω²·y = u(t)

for a constant forcing ``u`` over an arbitrary interval ``dt`` using the exact
matrix exponential of the system's companion matrix.  Because the solution is
algebraically exact, there is no numerical integration error — only the usual
floating-point rounding.  This makes the function particularly useful for
**irregular sampling**: each call may use a different ``dt`` without any
accumulated discretisation bias.

Typical use
-----------
>>> import numpy as np
>>> from linoss_dynamics.continuous import damped_oscillator_closed_form
>>> y, z = np.array([1.0]), np.array([0.0])
>>> y1, z1 = damped_oscillator_closed_form(y, z, omega=2.0, gamma=0.1, dt=0.5)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .solver import (
    InvalidDampingError,
    InvalidShapeError,
    LinOSSError,  # noqa: F401  re-exported for convenience
    _require_finite,
)

__all__ = ["damped_oscillator_closed_form"]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_CRITICAL_DAMP_RTOL: float = 1e-10
_ZERO_STIFFNESS_RTOL: float = float(np.sqrt(np.finfo(float).eps))


def _broadcast_params(
    y: Any,
    z: Any,
    omega: Any,
    gamma: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coerce and broadcast all four oscillator-state parameters.

    Args:
        y: Position(s).
        z: Velocity(ies).
        omega: Angular frequency(ies).
        gamma: Damping coefficient(s).

    Returns:
        Tuple ``(y, z, omega, gamma)`` as 1-D float64 arrays of equal length.

    Raises:
        InvalidShapeError: If the shapes cannot be broadcast to a common 1-D
            vector.
        ValueError: If ``omega`` contains non-positive values.
        InvalidDampingError: If ``gamma`` contains negative values.
    """
    values = {"y": y, "z": z, "omega": omega, "gamma": gamma}
    arrays: dict[str, np.ndarray] = {}
    for name, value in values.items():
        arr = np.asarray(value, dtype=float)
        if arr.ndim > 1:
            raise InvalidShapeError(
                f"{name} must be scalar or 1-D, got shape {arr.shape!r}"
            )
        arrays[name] = arr.reshape(-1)

    y_a = arrays["y"]
    z_a = arrays["z"]
    omega_a = arrays["omega"]
    gamma_a = arrays["gamma"]

    # Broadcast to a common size.
    try:
        y_a, z_a, omega_a, gamma_a = np.broadcast_arrays(y_a, z_a, omega_a, gamma_a)
    except ValueError as exc:
        raise InvalidShapeError(
            f"y, z, omega, gamma must be broadcastable; got shapes "
            f"{np.asarray(y).shape}, {np.asarray(z).shape}, "
            f"{np.asarray(omega).shape}, {np.asarray(gamma).shape}"
        ) from exc

    y_a = y_a.copy().astype(float)
    z_a = z_a.copy().astype(float)
    omega_a = omega_a.copy().astype(float)
    gamma_a = gamma_a.copy().astype(float)

    _require_finite("y", y_a)
    _require_finite("z", z_a)
    _require_finite("omega", omega_a)
    _require_finite("gamma", gamma_a)

    if np.any(omega_a <= 0.0):
        raise ValueError(f"omega must be positive, got {omega_a!r}")
    if np.any(gamma_a < 0.0):
        raise InvalidDampingError(f"gamma (damping) must be non-negative, got {gamma_a!r}")

    return y_a, z_a, omega_a, gamma_a


def _matrix_exp_row(
    omega: np.ndarray,
    gamma: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the four entries of ``exp(A_c · dt)`` per oscillator.

    The companion matrix is::

        A_c = [[0, 1], [-ω², -2γ]]

    and the matrix exponential is partitioned as::

        [[m00, m01],
         [m10, m11]]

    so that ``[y_next, z_next] = exp(A_c·dt) @ [y, z]``.

    Args:
        omega: Angular frequencies, 1-D float64 array.
        gamma: Damping coefficients, matching shape.
        dt: Time interval (positive).

    Returns:
        Tuple ``(m00, m01, m10, m11)`` as 1-D float64 arrays.
    """
    n = omega.size
    m00 = np.empty(n)
    m01 = np.empty(n)
    m10 = np.empty(n)
    m11 = np.empty(n)

    scale = np.maximum(gamma, omega)
    critical = np.abs(gamma - omega) <= _CRITICAL_DAMP_RTOL * scale

    # --- underdamped mask (ω > γ, Δ < 0) ---
    ud = (gamma < omega) & ~critical
    if np.any(ud):
        g = gamma[ud]
        w = omega[ud]
        wd = np.sqrt(w - g) * np.sqrt(w) * np.sqrt(1.0 + g / w)
        edt = np.exp(-g * dt)
        phase = wd * dt
        c = np.cos(phase)
        sinc = dt * np.sinc(phase / np.pi)

        m00[ud] = edt * (c + g * sinc)
        m01[ud] = edt * sinc
        m10[ud] = -edt * w * (w * sinc)
        m11[ud] = edt * (c - g * sinc)

    # --- critically damped mask (ω ≈ γ) ---
    cd = critical
    if np.any(cd):
        g = gamma[cd]
        w = omega[cd]
        scaled_g = g * dt
        edt = np.exp(-scaled_g)

        m00[cd] = edt * (1.0 + scaled_g)
        m01[cd] = edt * dt
        m10[cd] = -edt * w * (w * dt)
        m11[cd] = edt * (1.0 - scaled_g)

    # --- overdamped mask (β > ω, Δ > 0) ---
    od = (gamma > omega) & ~critical
    if np.any(od):
        g = gamma[od]
        w = omega[od]
        wh = np.sqrt(g - w) * np.sqrt(g) * np.sqrt(1.0 + w / g)
        slow_rate = -w * (w / (g + wh))
        exp_slow = np.exp(slow_rate * dt)
        exp_fast = np.exp((-g - wh) * dt)
        cosh_scaled = 0.5 * (exp_slow + exp_fast)
        sinh_scaled = 0.5 * (exp_slow - exp_fast) / wh

        m00[od] = cosh_scaled + g * sinh_scaled
        m01[od] = sinh_scaled
        m10[od] = -w * (w * sinh_scaled)
        m11[od] = cosh_scaled - g * sinh_scaled

    return m00, m01, m10, m11


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def damped_oscillator_closed_form(
    y: Any,
    z: Any,
    omega: Any,
    gamma: Any,
    dt: float,
    *,
    forcing: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance a damped harmonic oscillator state by ``dt`` using the analytic
    closed-form solution.

    Solves the second-order ODE::

        ÿ + 2γ·ẏ + ω²·y = u

    where ``u = forcing`` is treated as a **constant** across the interval.
    When ``forcing != 0`` the trajectory is decomposed into homogeneous and
    particular parts:

    * Particular solution: ``y_p = u / ω²``, ``z_p = 0``.
    * Homogeneous solution started from ``(y - y_p, z)``.
    * Final state: ``y_p + homogeneous_y_next``, ``homogeneous_z_next``.

    The matrix exponential ``exp(A_c · dt)`` is evaluated analytically for
    each damping regime:

    * **Underdamped** (``ω > γ``): oscillatory decay via ``cos``/``sin``.
    * **Critically damped** (``ω ≈ γ``): polynomial-exponential decay.
    * **Overdamped** (``γ > ω``): two-exponential decay via ``cosh``/``sinh``.

    Args:
        y: Position(s), scalar or 1-D array.
        z: Velocity(ies), same broadcastable shape as ``y``.
        omega: Angular frequency(ies), scalar or 1-D array.  Must be strictly
            positive.
        gamma: Damping coefficient(s), scalar or 1-D array.  Must be
            non-negative.  Equivalent to ``β`` in the physics literature.
        dt: Time interval to advance (must be strictly positive).  May vary
            between calls, enabling exact stepping on irregular time grids.
        forcing: Constant scalar forcing applied across the interval.  Defaults
            to ``0.0`` (unforced / homogeneous).

    Returns:
        Tuple ``(y_next, z_next)`` at time ``t + dt``, both 1-D float64
        arrays.

    Raises:
        ValueError: If ``dt`` is non-finite/non-positive or any entry of
            ``omega`` is non-positive.
        LinOSSError: If state or parameter arrays contain non-finite values.
        InvalidDampingError: If any entry of ``gamma`` is negative.
        InvalidShapeError: If ``y``, ``z``, ``omega``, ``gamma`` cannot be
            broadcast to a common 1-D shape.

    Example:
        >>> import numpy as np
        >>> from linoss_dynamics.continuous import damped_oscillator_closed_form
        >>> y, z = np.array([1.0]), np.array([0.0])
        >>> y1, z1 = damped_oscillator_closed_form(y, z, omega=1.0, gamma=0.0, dt=np.pi)
        >>> np.allclose(y1, [[-1.0]], atol=1e-12)  # half-period of pure cosine
        True
    """
    dt_f = float(dt)
    if not np.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"dt must be strictly positive and finite, got {dt!r}")

    y_a, z_a, omega_a, gamma_a = _broadcast_params(y, z, omega, gamma)

    forcing_f = float(forcing)
    if not np.isfinite(forcing_f):
        raise LinOSSError("forcing must be finite")

    # Compute matrix exponential entries for each oscillator.
    m00, m01, m10, m11 = _matrix_exp_row(omega_a, gamma_a, dt_f)

    transition = np.stack((m00, m01, m10, m11))
    _require_finite("state transition", transition)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        y_next = m00 * y_a + m01 * z_a
        z_next = m10 * y_a + m11 * z_a

        if forcing_f != 0.0:
            scaled_omega = np.abs(omega_a * dt_f)
            scaled_gamma = np.abs(gamma_a * dt_f)
            zero_stiffness = scaled_omega <= _ZERO_STIFFNESS_RTOL * np.maximum(
                1.0, scaled_gamma
            )

            k_y = np.empty_like(omega_a)
            regular = ~zero_stiffness
            if np.any(regular):
                omega_sq = omega_a[regular] * omega_a[regular]
                k_y[regular] = (1.0 - m00[regular]) / omega_sq

            if np.any(zero_stiffness):
                x = 2.0 * gamma_a[zero_stiffness] * dt_f
                small_x = np.abs(x) < 1e-4
                phi_2 = np.empty_like(x)
                phi_2[small_x] = (
                    0.5
                    - x[small_x] / 6.0
                    + x[small_x] ** 2 / 24.0
                    - x[small_x] ** 3 / 120.0
                )
                phi_2[~small_x] = (
                    x[~small_x] + np.expm1(-x[~small_x])
                ) / x[~small_x] ** 2
                k_y[zero_stiffness] = dt_f**2 * phi_2

            y_next = y_next + forcing_f * k_y
            z_next = z_next + forcing_f * m01

    _require_finite("y_next", y_next)
    _require_finite("z_next", z_next)

    return y_next, z_next
