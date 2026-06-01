# Benchmark Plan

This plan defines how to measure whether `linoss-dynamics` delivers its stated functionality: deterministic NumPy runtime helpers for LinOSS-style oscillator stepping with explicit damping.

## Source Anchors

Use these repo facts as the benchmark contract:

- The README describes the package as a small NumPy runtime package for LinOSS-style oscillator stepping with explicit non-negative damping support: `README.md:8`.
- The README frames upstream `tk-rusch/linoss` as a training-time JAX/Equinox neural-network library: `README.md:17`.
- The README says this package presents oscillator stepping and IM/IMEX updates as small NumPy functions for deterministic runtime use: `README.md:22`.
- The numerical contract separates `A` as stiffness/frequency and `G` as damping/forgetting: `README.md:176`.
- The core solver exposes errors, energy helpers, `linoss_step`, `damped_linoss_step`, and `linoss_scan`: `src/linoss_dynamics/solver.py:10`, `src/linoss_dynamics/solver.py:113`, `src/linoss_dynamics/solver.py:138`, `src/linoss_dynamics/solver.py:192`, `src/linoss_dynamics/solver.py:245`.
- The continuous path exposes `damped_oscillator_closed_form`: `src/linoss_dynamics/continuous.py:186`.
- The stability path exposes `is_stable`, eigenvalue/frequency conversion, oscillator blocks, periods, and harmonic stacks: `src/linoss_dynamics/stability.py:48`, `src/linoss_dynamics/stability.py:122`, `src/linoss_dynamics/stability.py:145`, `src/linoss_dynamics/stability.py:193`, `src/linoss_dynamics/stability.py:212`.
- The optional probabilistic path exposes exact discretization, control discretization, oscillator matrices, Kalman filtering, RTS smoothing, and MLE fitting: `src/linoss_dynamics/discretize.py:73`, `src/linoss_dynamics/discretize.py:157`, `src/linoss_dynamics/discretize.py:225`, `src/linoss_dynamics/filters.py:52`, `src/linoss_dynamics/filters.py:222`, `src/linoss_dynamics/fit.py:49`.
- Public wording must not claim invention of LinOSS/D-LinOSS, state-of-the-art training performance, replacement of upstream LinOSS/Discretax, complete active-inference support, or production stability: `CLAIMS.md:14`, `CLAIMS.md:15`, `CLAIMS.md:16`, `CLAIMS.md:17`, `CLAIMS.md:18`.
- Release gates already require ruff, pytest, compileall, dry-run install, optional build/twine checks, and TestPyPI/PyPI smoke flow: `docs/release-checklist.md:16`, `docs/release-checklist.md:17`, `docs/release-checklist.md:18`, `docs/release-checklist.md:19`, `docs/release-checklist.md:31`, `docs/release-checklist.md:32`, `docs/release-checklist.md:33`, `docs/release-checklist.md:48`.

## Non-Goals

- Do not benchmark this package as a trainable sequence model or compare it on ML leaderboards like Long Range Arena. That is upstream LinOSS territory, not this runtime package.
- Do not add JAX, Equinox, graph databases, web frameworks, or host-agent dependencies to the package core.
- Do not make performance numbers the only efficacy measure. Correctness, determinism, and contract fidelity come first.

## Success Definition

The benchmark suite is useful when it can answer five questions:

1. Does one-step LinOSS-style stepping match the expected IM/IMEX formulas?
2. Does explicit `G` damping change decay without collapsing the `A` frequency/stiffness meaning?
3. Do sequence scans, continuous closed-form steps, stability helpers, and probabilistic helpers behave correctly on known cases?
4. Are invalid numerical states rejected early instead of silently producing plausible-looking output?
5. How fast is the runtime surface on repeatable scalar, medium, and large state sizes?

## Proposed Layout

Add a benchmark package that stays outside the installable runtime core:

```text
benchmarks/
  README.md
  run_benchmarks.py
  correctness.py
  numerical.py
  probabilistic.py
  performance.py
  public_surface.py
  baselines/
    local-main.json
```

Add generated outputs to `.gitignore`:

```text
benchmark-results/
```

The benchmark runner should use the standard library plus existing project dependencies. Avoid adding new runtime dependencies. If optional SciPy paths are unavailable, probabilistic benchmarks should skip with a clear status.

## Phase 1 - Scaffold the Benchmark Runner

Create `benchmarks/run_benchmarks.py` with these modes:

- `--quick`: deterministic correctness and numerical checks suitable for local pre-release use.
- `--full`: quick checks plus probabilistic and performance benchmarks.
- `--json PATH`: write structured results for comparison.
- `--compare BASELINE`: compare a new JSON result against a stored baseline.

Exit behavior:

- correctness failures exit non-zero
- numerical tolerance failures exit non-zero
- public-surface failures exit non-zero
- performance regressions warn at first, then can become gated after baselines stabilize

Verification for this phase:

```bash
uv run python benchmarks/run_benchmarks.py --quick --json benchmark-results/quick.json
uv run python benchmarks/run_benchmarks.py --full --json benchmark-results/full.json
```

## Phase 2 - Correctness Benchmarks

Implement deterministic code-based graders for the core solver.

Benchmarks:

- IM formula parity: compare `linoss_step(..., mode="implicit")` to an independently written closed formula.
- IMEX formula parity: compare `linoss_step(..., mode="implicit_explicit")` to an independently written closed formula.
- Damped IM formula parity: compare `damped_linoss_step(..., mode="implicit")` to an independent formula.
- Damped IMEX formula parity: compare `damped_linoss_step(..., mode="implicit_explicit")` to an independent formula.
- Scan equivalence: compare `linoss_scan` against a manual loop over `linoss_step`.
- Determinism: run the same scalar, vector, and matrix-shaped inputs twice and assert matching outputs.
- Validation: assert bad shapes, NaN/inf, negative damping, unsupported modes, and incompatible forcing fail with typed errors.

Suggested thresholds:

- formula parity: `max_abs_error <= 1e-12`
- scan equivalence: `max_abs_error <= 1e-12`
- determinism: exact equality for repeated NumPy outputs under identical input arrays

Verification:

```bash
uv run python benchmarks/run_benchmarks.py --quick --section correctness
uv run --extra probabilistic pytest tests/test_solver.py tests/test_stability.py -q
```

## Phase 3 - Numerical Dynamics Benchmarks

Measure the continuous and stability-facing numerical promises.

Benchmarks:

- Undamped closed-form oscillator: energy should stay approximately constant.
- Damped closed-form oscillator: amplitude should decay across repeated steps.
- Critical damping: released-from-rest path should settle without oscillatory crossing.
- Strong overdamping: large valid damping should remain finite and avoid overflow/NaN.
- Variable `dt`: irregular-step composition should remain finite and directionally consistent.
- Closed-form parity: when SciPy is available, compare `damped_oscillator_closed_form` against `scipy.linalg.expm` on small random valid systems.
- Stability grid: sweep `A` and `dt` around the IMEX stability boundary and assert pass/fail matches the documented rule.

Suggested thresholds:

- closed-form versus matrix exponential: `max_abs_error <= 1e-10`
- energy drift for undamped closed-form repeated steps: relative drift <= `1e-10` for modest step counts
- PSD and symmetry tolerances: use `-1e-10` eigenvalue floor and `1e-10` symmetry tolerance

Verification:

```bash
uv run python benchmarks/run_benchmarks.py --quick --section numerical
uv run --extra probabilistic pytest tests/test_continuous.py tests/test_stability.py -q
```

## Phase 4 - Probabilistic Benchmarks

Gate this section behind the `[probabilistic]` extra.

Benchmarks:

- `discretize_lti_with_noise`: `Qd` remains symmetric positive semi-definite.
- Small-`dt` limit: `Ad` approaches `I + A_c * dt`, and `Qd` approaches the expected first-order covariance scale.
- `discretize_control`: zero-order-hold `Bd` has expected shape and small-`dt` behavior.
- `oscillator_mats`: valid parameters produce finite `(Ad, Qd, Bd)` and invalid parameters fail early.
- Kalman filter synthetic tracking: generate a known oscillator state and assert filtered RMSE is below a fixed threshold.
- RTS smoother improvement: smoothed RMSE should be no worse than filtered RMSE plus a small tolerance.
- MLE recovery: fixed-seed synthetic data should recover `omega`, `beta`, process noise, and observation noise within broad documented tolerance.

Initial tolerances should be conservative because MLE is stochastic/numerical:

- `omega` relative error <= 15 percent
- `beta` relative error <= 35 percent
- `sigma_proc` and `sigma_obs` relative error <= 50 percent
- smoother RMSE <= filter RMSE + `1e-9`

Verification:

```bash
uv run --extra probabilistic python benchmarks/run_benchmarks.py --full --section probabilistic
uv run --extra probabilistic pytest tests/test_discretize.py tests/test_filters.py tests/test_fit.py -q
```

## Phase 5 - Performance Benchmarks

Performance benchmarks should record baselines before they become hard gates.

Cases:

- scalar one-step
- 128-dimensional one-step
- 1024-dimensional one-step
- 100-step scan with 128 dimensions
- 1000-step scan with 16 dimensions
- continuous closed-form repeated stepping
- import time for `import linoss_dynamics`

Metrics:

- median wall time over repeated runs
- p95 wall time
- allocations if lightweight measurement is available without new dependencies
- environment metadata: Python version, NumPy version, platform, CPU string when available

Initial policy:

- Record results in `benchmark-results/*.json`.
- Keep `benchmarks/baselines/local-main.json` as an example baseline, not a universal CI truth.
- Warn on >25 percent slowdown versus baseline.
- Do not fail CI on performance until the hardware/runtime environment is controlled.

Verification:

```bash
uv run python benchmarks/run_benchmarks.py --full --section performance --json benchmark-results/perf.json
uv run python benchmarks/run_benchmarks.py --full --section performance --compare benchmarks/baselines/local-main.json
```

## Phase 6 - Public Surface Benchmarks

Measure whether the package can be consumed the way the README and release checklist describe.

Benchmarks:

- README quickstart snippets execute in a clean process.
- Example scripts `01` through `08` run successfully.
- Core import does not require SciPy.
- SciPy-gated calls produce a clear install hint when SciPy is unavailable.
- `python -m pip install --dry-run .` succeeds.
- Build artifacts pass `twine check` during release preparation.
- Public wording scan flags forbidden claim patterns from `CLAIMS.md`.

Verification:

```bash
uv run python benchmarks/run_benchmarks.py --quick --section public_surface
uv run python examples/01_single_step.py
uv run python examples/02_forced.py
uv run python examples/03_damped.py
uv run python examples/04_energy.py
uv run python examples/05_convergence.py
uv run python examples/06_validation_errors.py
uv run --extra probabilistic python examples/07_sunspots.py
uv run python examples/08_phase_tracking.py
```

## Phase 7 - Reporting and Release Integration

Create a compact Markdown/JSON report format.

Report sections:

- commit SHA
- environment metadata
- correctness status
- numerical status
- probabilistic status or skip reason
- performance summary
- public-surface status
- failures with exact benchmark names and error messages

Add the benchmark command to release preparation after the existing local verification suite.

Proposed release-gate command:

```bash
uv run --extra probabilistic python benchmarks/run_benchmarks.py --full --json benchmark-results/release.json
```

Do not upload benchmark result artifacts to PyPI. Keep them local or attach them to GitHub releases only when they are useful for reviewers.

## Dependency Graph

1. Phase 1 must land first because every other phase uses the runner.
2. Phases 2, 3, and 6 can proceed in parallel after Phase 1.
3. Phase 4 depends on Phase 1 and can proceed in parallel with Phase 5 if SciPy is available.
4. Phase 5 depends on Phase 1 and should not block correctness work.
5. Phase 7 depends on Phases 2 through 6.

## Review Checklist

Before merging benchmark work:

- [ ] Benchmarks cite only actual public behavior and repo claims.
- [ ] No benchmark implies this package replaces upstream LinOSS.
- [ ] No benchmark adds dependencies to the core runtime package.
- [ ] Correctness and numerical failures exit non-zero.
- [ ] Performance results are reported separately from correctness.
- [ ] Probabilistic benchmarks skip clearly without SciPy.
- [ ] Generated benchmark outputs are ignored by git.
- [ ] `uv run --extra probabilistic pytest tests -q` still passes.
- [ ] `uv run ruff check src tests` still passes.
- [ ] `uv run python -m compileall -q src tests` still passes.
