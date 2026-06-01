# Benchmarks

These scripts measure whether `linoss-dynamics` delivers its runtime contract:
small NumPy LinOSS-style oscillator stepping, explicit damping, numerical
stability, optional probabilistic helpers, and public packaging behavior.

Run the quick suite:

```bash
uv run python benchmarks/run_benchmarks.py --quick --json benchmark-results/quick.json
```

Run the full suite, including probabilistic and performance sections:

```bash
uv run --extra probabilistic python benchmarks/run_benchmarks.py --full --json benchmark-results/full.json
```

Run one section:

```bash
uv run python benchmarks/run_benchmarks.py --section correctness
```

Correctness, numerical, and public-surface failures exit non-zero. Performance
benchmarks report timing metrics; compare them against a local baseline only on
stable hardware.
