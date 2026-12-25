# Building a Runtime Walkthrough for `linoss-dynamics`

This package is not the original LinOSS research implementation.

The original LinOSS code lives at [`tk-rusch/linoss`](https://github.com/tk-rusch/linoss). That repository is the official implementation for the LinOSS paper. It is built for training sequence models with JAX and Equinox, and its core path is sequence-level: run a learned state-space layer over an input sequence using scan-friendly IM or IMEX updates.

`linoss-dynamics` has a different job.

It takes the oscillator-stepping part of that lineage and turns it into a small NumPy runtime package. The target user is not necessarily training a neural network. The target user may be simulating memory, testing a control loop, running a replay-safe agent kernel, teaching oscillator state updates, or fitting a simple damped oscillator to observed data.

That is the main distinction:

- upstream LinOSS: trainable JAX/Equinox sequence-model code
- `linoss-dynamics`: deterministic NumPy runtime helpers for oscillator stepping

The point is not to claim invention of LinOSS or D-LinOSS. The point is to make a narrow runtime primitive easy to inspect, test, damp, drive with input, and reuse.

## The Smallest Thing the Package Does

The core file is [`src/linoss_dynamics/solver.py`](../src/linoss_dynamics/solver.py).

The smallest useful call is `linoss_step(...)`.

```python
import numpy as np
from linoss_dynamics import linoss_step

y = np.array([1.0])
z = np.array([0.0])
A = np.array([4.0])

y_next, z_next, metrics = linoss_step(y, z, A, dt=0.1)
```

In plain language:

> Given where the oscillator is now, and how fast it is moving, move it forward by one small time step.

The names are compact because the math is compact:

- `y` is the displacement-like state.
- `z` is the velocity-like state.
- `A` is stiffness or frequency pressure.
- `dt` is the amount of time to move forward.
- `metrics` tells you what happened to the oscillator's energy.

For this example, `A = 4.0` means the system has a strong pull back toward center. Starting at `y = 1.0` and `z = 0.0`, the next state moves back toward center and picks up negative velocity.

That is useful because a lot of real systems do not just store a value. They evolve.

Attention rises, dips, and recovers. A memory trace can be cued, linger, then settle. A control signal can ring before stabilizing. A sensor trace can oscillate around a baseline. `linoss_step(...)` gives you a small deterministic update rule for that kind of state.

## Why `A` and `G` Are Separate

The design decision that matters most is the boundary between `A` and `G`.

In this package:

- `A` controls stiffness, frequency, or recurrence pressure.
- `G` controls damping, dissipation, or forgetting.

That boundary is visible in `damped_linoss_step(...)` in [`src/linoss_dynamics/solver.py`](../src/linoss_dynamics/solver.py).

```python
import numpy as np
from linoss_dynamics import damped_linoss_step

y = np.array([1.0])
z = np.array([0.0])
A = np.array([4.0])
G = np.array([0.5])

y_next, z_next, metrics = damped_linoss_step(y, z, A, G, dt=0.1)
```

This answers a slightly different question:

> Where does the oscillator go next if it is also losing energy over time?

The bell analogy is useful.

`A` is the tone of the bell. A small bell rings at a different frequency than a large bell.

`G` is what happens when you touch the bell after striking it. The tone may be the same, but the ringing dies faster.

That separation gives you control. If a memory trace fades too quickly, change `G`. If it recurs at the wrong rhythm, change `A`. If those two ideas are folded into one parameter, you cannot tell whether a change came from altered rhythm or altered forgetting.

The package validates that `G` is non-negative. Negative damping would inject energy instead of dissipating it, so [`InvalidDampingError`](../src/linoss_dynamics/solver.py) is raised before the state update can pretend that bad physics is acceptable.

## Inputs Let the Outside World Push the System

An oscillator by itself follows its internal dynamics. Runtime systems usually need outside events too.

`linoss_step(...)` supports forcing through `B` and `u`. `linoss_scan(...)` runs the same idea across a whole input sequence.

```python
import numpy as np
from linoss_dynamics import linoss_scan

U = np.array([
    [0.0],   # no stimulus
    [1.0],   # cue arrives
    [0.5],   # weaker follow-up cue
    [0.0],   # no new cue
    [-0.4],  # calming or inhibitory input
])

A = np.array([2.0])

Y, Z, metrics = linoss_scan(U, A, dt=0.25)
```

One step asks:

> What happens next?

A scan asks:

> What happens across the whole timeline?

That makes the package useful for examples like:

- a notification pushing attention away from baseline
- a memory cue reactivating a trace
- a calming input reducing arousal
- repeated prompts driving a control loop
- a replayed event stream where every state transition must be deterministic

The full trajectory comes back as `Y` and `Z`, with one metrics dictionary per step.

## Energy Metrics Make the Step Inspectable

The solver does not only return the next state. It also returns diagnostics:

- `energy_before`
- `energy_after`
- `delta_energy`
- `mode`
- `damping_mode`

Those values are small, but they change the development experience.

Without energy metrics, a state update can look plausible while quietly gaining energy, ringing too long, or failing to settle. With metrics, a caller can ask direct questions:

- Did this cue activate the system?
- Did damping remove energy?
- Is the system settling?
- Is the oscillator still ringing?

The helpers `energy(...)`, `delta_energy(...)`, and `convergence_window(...)` live in [`src/linoss_dynamics/solver.py`](../src/linoss_dynamics/solver.py). They are intentionally simple because their job is not to hide the dynamics. Their job is to make the dynamics easier to inspect.

## The Runtime Surface Stays Small

The package boundary is documented in [`docs/architecture.md`](architecture.md).

The core stays NumPy-only. It does not bring in JAX, Equinox, graph databases, agent frameworks, web servers, event buses, or host-application services.

That makes the package easier to embed in places where the original training stack would be too heavy:

- deterministic simulations
- agent runtime kernels
- tests and teaching examples
- small control loops
- reference checks for ports into another framework

Optional probabilistic tools are gated behind SciPy and live outside the core solver path:

- [`src/linoss_dynamics/discretize.py`](../src/linoss_dynamics/discretize.py)
- [`src/linoss_dynamics/filters.py`](../src/linoss_dynamics/filters.py)
- [`src/linoss_dynamics/fit.py`](../src/linoss_dynamics/fit.py)

Those modules support exact discretization, Kalman filtering, RTS smoothing, and simple oscillator parameter fitting. They are useful, but they are not required for the basic NumPy runtime step.

## What Was Hardened During the Verification Pass

The verification pass found a few places where the package could silently accept inputs that should fail early.

Those fixes landed in the core runtime and optional probabilistic paths:

- [`src/linoss_dynamics/solver.py`](../src/linoss_dynamics/solver.py) now rejects non-finite state, parameter, forcing, damping, and `dt` values.
- [`src/linoss_dynamics/stability.py`](../src/linoss_dynamics/stability.py) now validates `A` and `G` shapes more strictly and rejects negative oscillator damping.
- [`src/linoss_dynamics/continuous.py`](../src/linoss_dynamics/continuous.py) avoids overflow/`NaN` in the strongly overdamped closed-form branch.
- [`src/linoss_dynamics/discretize.py`](../src/linoss_dynamics/discretize.py) validates process-noise covariance, oscillator parameters, and finite positive time steps.
- [`src/linoss_dynamics/fit.py`](../src/linoss_dynamics/fit.py) rejects invalid observations, bad forcing length, and invalid initial parameters before optimizer work starts.

The public API reference in [`docs/api.md`](api.md) and the release notes in [`CHANGELOG.md`](../CHANGELOG.md) were updated to match.

## What This Lets You Do That the Upstream Code Is Not Trying to Do

The upstream LinOSS code is for training sequence models. That is the right abstraction when the question is:

> Can this architecture learn long-sequence structure from data?

`linoss-dynamics` is for runtime stepping. It is the right abstraction when the question is:

> Given this state now, what is the next deterministic oscillator state, and did the system gain or lose energy?

That gives you a different set of practical affordances:

- run one step at a time
- keep damping separate from frequency
- inspect energy drift
- replay a sequence deterministically
- test bad inputs with typed errors
- embed the dynamics without a training framework
- teach the oscillator update without a large machine-learning stack

The short version:

> `linoss-dynamics` turns LinOSS-style oscillator dynamics into a small runtime tool: explicit state in, explicit state out, energy metrics attached, damping kept separate, and no hidden framework dependency.

## Verification

Run the checks yourself from the repository root:

```bash
python -m pip install -e ".[test,probabilistic]"
python -m pytest tests -v --tb=short
python -m ruff check src tests
```

The package is public alpha, not a production-stable system, as stated in [`README.md`](../README.md) and [`CLAIMS.md`](../CLAIMS.md).
