"""NumPy runtime helpers for LinOSS-style oscillator dynamics.

The package keeps the core dependency-light and separates stiffness/frequency
(`A`) from explicit damping/forgetting (`G`).
"""

from .continuous import damped_oscillator_closed_form
from .filters import kalman_filter, rts_smoother
from .solver import (
    InvalidDampingError,
    InvalidShapeError,
    LinOSSError,
    UnsupportedModeError,
    convergence_window,
    damped_linoss_step,
    delta_energy,
    energy,
    linoss_scan,
    linoss_step,
    linoss_step_impl,
)
from .stability import (
    eigvals_to_freq_damping,
    freq_damping_to_oscillator_block,
    harmonic_stack,
    is_stable,
    period_from_omega,
)

# Optional probabilistic API (scipy-gated).  The defining modules import even
# without SciPy and raise a clear install hint only when a gated function is
# called.  Lazy resolution therefore remains compatible with introspection and
# ``from linoss_dynamics import *`` on a core-only installation.

_PROBABILISTIC_SYMBOLS: dict[str, tuple[str, str]] = {
    "discretize_control": ("linoss_dynamics.discretize", "discretize_control"),
    "discretize_lti_with_noise": ("linoss_dynamics.discretize", "discretize_lti_with_noise"),
    "oscillator_mats": ("linoss_dynamics.discretize", "oscillator_mats"),
    "fit_oscillator_mle": ("linoss_dynamics.fit", "fit_oscillator_mle"),
}

def __getattr__(name: str):  # noqa: ANN201
    """Lazy-load optional symbols without importing SciPy at package import time."""
    if name in _PROBABILISTIC_SYMBOLS:
        import importlib

        module_path, symbol_name = _PROBABILISTIC_SYMBOLS[name]
        module = importlib.import_module(module_path)
        symbol = getattr(module, symbol_name)
        globals()[name] = symbol
        return symbol
    raise AttributeError(f"module 'linoss_dynamics' has no attribute {name!r}")

__all__ = [
    # Core errors
    "InvalidDampingError",
    "InvalidShapeError",
    "LinOSSError",
    "UnsupportedModeError",
    # Continuous closed-form
    "damped_oscillator_closed_form",
    # Solver
    "convergence_window",
    "damped_linoss_step",
    "delta_energy",
    "energy",
    "linoss_scan",
    "linoss_step",
    "linoss_step_impl",
    # Stability
    "eigvals_to_freq_damping",
    "freq_damping_to_oscillator_block",
    "harmonic_stack",
    "is_stable",
    "period_from_omega",
    # Filters
    "kalman_filter",
    "rts_smoother",
    # Optional probabilistic (scipy-gated)
    "discretize_control",
    "discretize_lti_with_noise",
    "fit_oscillator_mle",
    "oscillator_mats",
]
