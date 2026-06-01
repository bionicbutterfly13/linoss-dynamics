"""Public-surface benchmarks for docs, examples, and packaging promises."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from benchmarks.common import SkipBenchmark, run_case

SECTION = "public_surface"
ROOT = Path(__file__).resolve().parents[1]


def _run_python(args: list[str], *, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _case_readme_quickstarts() -> dict[str, int]:
    snippets = [
        """
import numpy as np
from linoss_dynamics import linoss_step

y = np.array([0.2])
z = np.array([1.0])
A = np.array([1.0])
y_next, z_next, metrics = linoss_step(y, z, A, dt=0.1, mode='implicit')
assert y_next.shape == z_next.shape == (1,)
assert 'energy_after' in metrics
""",
        """
import numpy as np
from linoss_dynamics import damped_linoss_step

y = np.array([0.2])
z = np.array([1.0])
A = np.array([1.0])
G = np.array([0.5])
y_next, z_next, metrics = damped_linoss_step(y, z, A, G, dt=0.1)
assert metrics['damping_mode'] == 'explicit_g'
""",
        """
import numpy as np
from linoss_dynamics import linoss_scan

U = np.random.default_rng(0).standard_normal((10, 1))
A = np.array([1.0])
Y, Z, metrics = linoss_scan(U, A, dt=0.05)
assert Y.shape == Z.shape == (11, 1)
assert len(metrics) == 10
""",
    ]
    for idx, code in enumerate(snippets, start=1):
        completed = _run_python(["-c", code])
        if completed.returncode != 0:
            raise AssertionError(f"README snippet {idx} failed: {completed.stderr}")
    return {"snippets_checked": len(snippets)}


def _case_examples_run() -> dict[str, int]:
    examples = [
        "01_single_step.py",
        "02_forced.py",
        "03_damped.py",
        "04_energy.py",
        "05_convergence.py",
        "06_validation_errors.py",
        "08_phase_tracking.py",
    ]
    if importlib.util.find_spec("scipy") is not None:
        examples.insert(-1, "07_sunspots.py")
    for name in examples:
        completed = _run_python([str(ROOT / "examples" / name)], timeout=120)
        if completed.returncode != 0:
            raise AssertionError(f"example {name} failed: {completed.stderr}")
    return {"examples_checked": len(examples)}


def _case_core_import() -> dict[str, int]:
    completed = _run_python(["-c", "import linoss_dynamics; print(linoss_dynamics.__all__[0])"])
    if completed.returncode != 0:
        raise AssertionError(f"core import failed: {completed.stderr}")
    return {"imports_checked": 1}


def _case_scipy_absent_contract() -> dict[str, str]:
    if importlib.util.find_spec("scipy") is not None:
        raise SkipBenchmark("scipy is installed; run in a scipy-absent env for this contract")
    code = """
import linoss_dynamics
try:
    linoss_dynamics.oscillator_mats
except Exception as exc:
    assert 'probabilistic' in str(exc) or 'scipy' in str(exc).lower()
else:
    raise AssertionError('oscillator_mats resolved without scipy')
"""
    completed = _run_python(["-c", code])
    if completed.returncode != 0:
        raise AssertionError(f"scipy-absent contract failed: {completed.stderr}")
    return {"environment": "scipy_absent"}


def _case_forbidden_claim_scan() -> dict[str, int]:
    forbidden = [
        "the linoss implementation",
        "invented linoss",
        "invented d-linoss",
        "state-of-the-art sequence model",
        "replaces the official",
        "complete active-inference",
    ]
    files = [ROOT / "README.md", ROOT / "linOss-dynamics-walkthrough", ROOT / "docs" / "api.md"]
    hits = []
    for path in files:
        text = path.read_text(encoding="utf-8").lower()
        for phrase in forbidden:
            if phrase in text:
                hits.append(f"{path.relative_to(ROOT)}:{phrase}")
    if hits:
        raise AssertionError("forbidden public claim text found: " + ", ".join(hits))
    return {"files_scanned": len(files), "phrases_checked": len(forbidden)}


def _case_dry_run_install_metadata() -> dict[str, str]:
    pip_check = _run_python(["-m", "pip", "--version"], timeout=30)
    if pip_check.returncode != 0:
        raise SkipBenchmark("pip is unavailable in this Python environment")
    completed = _run_python(["-m", "pip", "install", "--dry-run", "."], timeout=120)
    if completed.returncode != 0:
        raise AssertionError(f"pip dry-run failed: {completed.stderr}")
    return {"dry_run": "passed"}


def run() -> list:
    cases = [
        ("readme_quickstarts", _case_readme_quickstarts),
        ("examples_run", _case_examples_run),
        ("core_import", _case_core_import),
        ("scipy_absent_contract", _case_scipy_absent_contract),
        ("forbidden_claim_scan", _case_forbidden_claim_scan),
        ("dry_run_install_metadata", _case_dry_run_install_metadata),
    ]
    return [run_case(SECTION, name, func) for name, func in cases]
