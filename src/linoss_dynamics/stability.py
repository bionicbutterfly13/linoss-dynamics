"""Stability analysis helpers for LinOSS oscillator systems."""

from __future__ import annotations

from typing import Any

import numpy as np

from .solver import (
    InvalidDampingError,
    InvalidShapeError,
    _diagonal_vector,
    _normalize_mode,
)

__all__ = [
    "is_stable",
    "eigvals_to_freq_damping",
    "freq_damping_to_oscillator_block",
    "period_from_omega",
    "harmonic_stack",
]


def _parameter_vector(name: str, value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise InvalidShapeError(f"{name} must contain only finite values")
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim == 1:
        return arr.astype(float, copy=True).reshape(-1)
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
        off_diag = arr - np.diag(np.diag(arr))
        if np.allclose(off_diag, 0.0):
            return np.diag(arr).astype(float, copy=True)
    raise InvalidShapeError(
        f"{name} must be scalar, vector, or diagonal square matrix"
    )


def _stability_damping_vector(G: Any, a_size: int) -> np.ndarray:
    if a_size == 1:
        return _parameter_vector("G", G)
    return _diagonal_vector("G", G, a_size)


def is_stable(
    A: Any,
    G: Any | None = None,
    dt: float | None = None,
    mode: str = "implicit",
) -> tuple[bool, str]:
    """Return (stable, reason) for the given LinOSS oscillator parameters.

    Args:
        A: Diagonal stiffness parameter(s). Scalar or array.
        G: Diagonal damping parameter(s). Scalar or array. Optional.
        dt: Time-step size. Required when mode is ``"implicit_explicit"``.
        mode: Discretization mode — ``"implicit"`` / ``"im"`` or
            ``"implicit_explicit"`` / ``"imex"``.

    Returns:
        A ``(stable, reason)`` tuple where *reason* is a human-readable string
        explaining which check passed or failed.

    Raises:
        UnsupportedModeError: If *mode* is not recognized.
        InvalidShapeError: If ``A`` or ``G`` shapes are incompatible or non-finite.
    """
    mode_name = _normalize_mode(mode)
    A_arr = _parameter_vector("A", A)

    if dt is not None:
        dt_f = float(dt)
        if not np.isfinite(dt_f) or dt_f <= 0.0:
            return False, "dt must be finite and positive for stability check"
    else:
        dt_f = None

    # Vacuously stable when A has no entries — nothing to violate any condition.
    if A_arr.size == 0:
        return True, "vacuously stable: empty A"

    if mode_name == "implicit":
        if np.any(A_arr < 0.0):
            neg_vals = A_arr[A_arr < 0.0]
            return False, f"A has negative entries {neg_vals!r}; implicit mode requires A >= 0"
        if G is not None:
            G_arr = _stability_damping_vector(G, A_arr.size)
            if np.any(G_arr < 0.0):
                neg_vals = G_arr[G_arr < 0.0]
                return False, f"G has negative entries {neg_vals!r}; implicit mode requires G >= 0"
        return True, "implicit mode: A >= 0" + (" and G >= 0" if G is not None else "")

    # mode_name == "implicit_explicit"
    if dt is None:
        return False, "dt required for IMEX stability check"

    assert dt_f is not None

    if np.any(A_arr < 0.0):
        neg_vals = A_arr[A_arr < 0.0]
        return False, f"A has negative entries {neg_vals!r}; IMEX mode requires A >= 0"

    if G is not None:
        G_arr = _stability_damping_vector(G, A_arr.size)
        if np.any(G_arr < 0.0):
            neg_vals = G_arr[G_arr < 0.0]
            return False, f"G has negative entries {neg_vals!r}; IMEX mode requires G >= 0"

    max_A = float(np.max(A_arr))
    cfl_value = dt_f**2 * max_A
    if cfl_value >= 4.0:
        return (
            False,
            f"IMEX CFL condition violated: dt^2 * max(A) = {cfl_value!r} >= 4"
            f" (dt={dt_f!r}, max(A)={max_A!r})",
        )

    return (
        True,
        f"IMEX mode: A >= 0, G >= 0 (if provided), and dt^2 * max(A) = {cfl_value!r} < 4",
    )


def eigvals_to_freq_damping(eigenvalues: Any) -> tuple[np.ndarray, np.ndarray]:
    """Map complex eigenvalues r·e^(±iθ) to (frequencies, damping_ratios).

    Frequency is computed as θ / dt (where dt = 1 by convention here, so
    frequency = angle in radians per step). Damping ratio = -ln(r) per step.

    Args:
        eigenvalues: Array of complex eigenvalues. Can be 1-D or 0-D.

    Returns:
        Tuple ``(frequencies, damping_ratios)`` as 1-D float arrays,
        both of length ``N`` where ``N = len(eigenvalues)``.
    """
    eig = np.asarray(eigenvalues, dtype=complex).reshape(-1)
    r = np.abs(eig)
    theta = np.angle(eig)
    frequencies = np.abs(theta)
    # Avoid log(0) — zero eigenvalue has infinite damping; clamp r to a tiny floor
    r_safe = np.where(r > 0.0, r, np.finfo(float).tiny)
    damping_ratios = -np.log(r_safe)
    return frequencies, damping_ratios


def freq_damping_to_oscillator_block(
    omega: float,
    gamma: float,
    dt: float = 1.0,
) -> np.ndarray:
    """Return a 2×2 real-form oscillator block for given frequency and damping.

    The block represents the discrete-time state transition for a single
    harmonic oscillator with angular frequency *omega* and damping *gamma*,
    sampled at time-step *dt*::

        [[exp(-gamma*dt)*cos(omega*dt), -exp(-gamma*dt)*sin(omega*dt)],
         [exp(-gamma*dt)*sin(omega*dt),  exp(-gamma*dt)*cos(omega*dt)]]

    Args:
        omega: Angular frequency (rad / unit time). Must be non-negative.
        gamma: Damping coefficient. May be zero (undamped).
        dt: Time-step size. Defaults to 1.0.

    Returns:
        Shape ``(2, 2)`` NumPy float array.

    Raises:
        InvalidShapeError: If *omega* is negative or non-finite.
        InvalidDampingError: If *gamma* is negative or non-finite.
        ValueError: If *dt* is non-finite.
    """
    omega_f = float(omega)
    gamma_f = float(gamma)
    dt_f = float(dt)

    if not np.isfinite(omega_f):
        raise InvalidShapeError(f"omega must be finite, got {omega!r}")
    if not np.isfinite(gamma_f):
        raise InvalidDampingError(f"gamma must be finite, got {gamma!r}")
    if not np.isfinite(dt_f):
        raise ValueError(f"dt must be finite, got {dt!r}")
    if omega_f < 0.0:
        raise InvalidShapeError(f"omega must be non-negative, got {omega!r}")
    if gamma_f < 0.0:
        raise InvalidDampingError(f"gamma must be non-negative, got {gamma!r}")

    decay = np.exp(-gamma_f * dt_f)
    c = decay * np.cos(omega_f * dt_f)
    s = decay * np.sin(omega_f * dt_f)
    return np.array([[c, -s], [s, c]], dtype=float)


def period_from_omega(omega: Any) -> np.ndarray:
    """Return 2π / omega, vectorized over array input.

    Args:
        omega: Positive angular frequency or array of frequencies.

    Returns:
        Period array of the same shape as *omega*.

    Raises:
        InvalidShapeError: If any element of *omega* is non-positive.
    """
    omega_arr = np.asarray(omega, dtype=float)
    if np.any(omega_arr <= 0.0):
        bad = omega_arr[omega_arr <= 0.0]
        raise InvalidShapeError(f"omega must be positive, got {bad!r}")
    return 2.0 * np.pi / omega_arr


def harmonic_stack(
    omegas: Any,
    dampings: Any | None = None,
    dt: float = 1.0,
) -> np.ndarray:
    """Build a block-diagonal state matrix from (omega, damping) pairs.

    Each pair produces a 2×2 oscillator block via
    :func:`freq_damping_to_oscillator_block`. The blocks are assembled into a
    ``(2N, 2N)`` block-diagonal matrix where ``N = len(omegas)``.

    Args:
        omegas: Sequence of angular frequencies. Length N.
        dampings: Sequence of damping coefficients. Length N. If ``None``,
            all dampings default to 0.0 (undamped).
        dt: Time-step size. Defaults to 1.0.

    Returns:
        Shape ``(2N, 2N)`` NumPy float array.

    Raises:
        InvalidShapeError: If *omegas* and *dampings* have different lengths,
            or if any omega is negative.
        InvalidDampingError: If any damping is negative.
    """
    omegas_arr = np.asarray(omegas, dtype=float).reshape(-1)
    n = omegas_arr.size

    if dampings is None:
        dampings_arr = np.zeros(n, dtype=float)
    else:
        dampings_arr = np.asarray(dampings, dtype=float).reshape(-1)
        if dampings_arr.size != n:
            raise InvalidShapeError(
                f"omegas and dampings must have the same length, "
                f"got {n} and {dampings_arr.size}"
            )

    size = 2 * n
    result = np.zeros((size, size), dtype=float)
    for i in range(n):
        block = freq_damping_to_oscillator_block(omegas_arr[i], dampings_arr[i], dt)
        result[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = block

    return result
