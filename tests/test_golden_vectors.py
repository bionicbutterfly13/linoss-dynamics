"""Golden step vectors: pin the solver's exact output bytes.

The formula-parity benchmarks compare the solver against reference
implementations that live in this repo, so a formula change can move both
sides together. These tests pin the raw float64 bytes of one step at fixed
inputs, committed as hex, so any change to the discretization — intentional
or not — fails loudly and must regenerate the vectors in the same commit.

Downstream consumers (e.g. Elume's adapter) pin their own copies of these
bytes; keep the two in sync when a deliberate formula change lands.
"""

from __future__ import annotations

import numpy as np

from linoss_dynamics import damped_linoss_step, linoss_step

_Y = np.array([0.25, -0.5, 1.25])
_Z = np.array([1.0, 0.125, -0.75])
_A = np.array([0.5, 2.0, 3.5])
_G = np.array([0.4, 0.0, 1.5])
_U = np.array([0.2, -0.1, 0.3])
_DT = 0.0375

_UNDAMPED_EXPECTED = {
    "implicit": (
        "04d760f1b167d23fe9601ed0bc9edfbf4d5bc5d60176f33f",
        "1c443049a208f03f0e7a56a45443c43f69a537ec9dbfecbf",
    ),
    "implicit_explicit": (
        "e3a59bc42068d23f5839b4c8769edfbf17d9cef75375f33f",
        "ec51b81e850bf03f52b81e85eb51c43fa4703d0ad7e3ecbf",
    ),
}

_DAMPED_EXPECTED = {
    "implicit": (
        "4418e6399a5ed23fe9601ed0bc9edfbf3a905e63527df33f",
        "914351590898ef3f0e7a56a45443c43ffbf3a1a18039ebbf",
    ),
    "implicit_explicit": (
        "145e0dcd055fd23f5839b4c8769edfbfeb5b9380b67cf33f",
        "089107aea29def3f52b81e85eb51c43f6584f78bfa59ebbf",
    ),
}


def _hex(arr: np.ndarray) -> str:
    return np.ascontiguousarray(arr).tobytes().hex()


def test_linoss_step_matches_stored_golden_vectors() -> None:
    for mode, (expected_y, expected_z) in _UNDAMPED_EXPECTED.items():
        y_next, z_next, _ = linoss_step(_Y, _Z, _A, dt=_DT, u=_U, mode=mode)
        assert _hex(y_next) == expected_y, f"{mode} y bytes drifted"
        assert _hex(z_next) == expected_z, f"{mode} z bytes drifted"


def test_damped_linoss_step_matches_stored_golden_vectors() -> None:
    for mode, (expected_y, expected_z) in _DAMPED_EXPECTED.items():
        y_next, z_next, _ = damped_linoss_step(_Y, _Z, _A, _G, dt=_DT, u=_U, mode=mode)
        assert _hex(y_next) == expected_y, f"damped {mode} y bytes drifted"
        assert _hex(z_next) == expected_z, f"damped {mode} z bytes drifted"


def test_zero_damping_component_matches_undamped_bytes() -> None:
    # Component 1 has G=0, so its damped bytes must equal the undamped step's.
    for mode in ("implicit", "implicit_explicit"):
        yu, zu, _ = linoss_step(_Y, _Z, _A, dt=_DT, u=_U, mode=mode)
        yd, zd, _ = damped_linoss_step(_Y, _Z, _A, _G, dt=_DT, u=_U, mode=mode)
        assert yu[1].tobytes() == yd[1].tobytes()
        assert zu[1].tobytes() == zd[1].tobytes()
