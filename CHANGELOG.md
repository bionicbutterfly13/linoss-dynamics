# Changelog

## [Unreleased]

### Changed

- Clarified how the package relates to the upstream LinOSS and D-LinOSS code,
  corrected the PLSO citation and the v0.1.0 release note, and moved the
  walkthrough to `docs/walkthrough.md`.
- Pinned the ruff rule selection so lint results do not change with new ruff
  defaults, and added a CI job that runs the SciPy-dependent tests.

## [0.2.2] — 2026-07-16

### Fixed

- Public numerical APIs now reject non-finite values, non-positive timesteps,
  and matrix-shaped state instead of silently accepting or flattening them.
- The closed-form damped oscillator remains finite near critical damping,
  strong overdamping, and near-zero stiffness with constant forcing.
- The Kalman filter now applies the documented `y[t]` observes `x[t]` timing
  and validates covariance symmetry and positive-semidefinite domains.
- Optional probabilistic symbols remain introspectable on core-only installs
  and raise the SciPy install hint only when a gated function is called.

## [0.2.1] — 2026-06-01

### Added
- Benchmark harness and benchmark plan covering correctness, numerical dynamics, probabilistic helpers, performance, and public-surface checks.

### Fixed
- Hardened validation for damping, oscillator parameters, process-noise covariance, and MLE inputs.
- Avoided overflow/NaN in strongly overdamped closed-form oscillator steps.

## [0.2.0] — 2026-05-07

### Added
- `linoss_scan(U, A, dt, ...)` — sequence-level helper that runs `linoss_step` over a `(T, n)` input and returns the full trajectory.
- `damped_oscillator_closed_form(y, z, omega, gamma, dt)` — analytic closed-form damped harmonic oscillator step supporting variable `dt` (irregular sampling). Handles underdamped, critically damped, and overdamped regimes via exact matrix exponential.
- `stability` module: `is_stable`, `eigvals_to_freq_damping`, `freq_damping_to_oscillator_block`, `period_from_omega`, `harmonic_stack`.
- Optional `[probabilistic]` extra (requires scipy):
  - `discretize_lti_with_noise`, `discretize_control`, `oscillator_mats` — exact matrix-exponential discretization helpers (van Loan's method).
  - `kalman_filter`, `rts_smoother` — Bayesian state estimation over oscillator state-space models.
  - `fit_oscillator_mle` — MLE parameter recovery from observed time series via log-space optimization.
- `examples/` directory with 8 runnable tutorials covering single-step, forced, damped, energy, convergence, validation errors, sunspots, and phase tracking.
- `docs/api.md` — per-function API reference.
- `docs/roadmap.md` — public vision document.

### Changed
- `__init__.py` — `__all__` extended with all new public symbols (23 total). Optional scipy-gated symbols included unconditionally; modules raise `LinOSSError` at call time if scipy is missing.
- `README.md` — Public API table extended; new Vision section linking to roadmap; new Quickstart subsections for scan, Kalman filtering, and MLE fitting.
- `PROVENANCE.md` — added framing-only attribution clarification and code-provenance section.
- `docs/architecture.md` — added Lineage section with mermaid timeline diagram.

### Notes
- Core remains NumPy-only. SciPy is gated behind the `[probabilistic]` extra.
- v0.1.0 was published to PyPI on 2026-05-05 as an early alpha.

## 0.1.0.dev0 — Unreleased (pre-release work)

- Initial public-alpha split of `linoss-dynamics` as a standalone package.
- NumPy-only LinOSS-style stepping helpers.
- Explicit non-negative damping `G`.
- Energy, delta-energy, and convergence-window helpers.
- Public GitHub polish: expanded README, contribution guidance, issue templates,
  pull-request template, and security policy.
- Release-readiness polish: citation metadata, package author metadata, release
  checklist, and expanded project URLs.
