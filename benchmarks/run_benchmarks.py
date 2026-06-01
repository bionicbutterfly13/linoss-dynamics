"""Run linoss-dynamics benchmark sections and emit a compact report."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT, SRC):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from benchmarks.common import BenchmarkResult, warn_result  # noqa: E402

SECTION_MODULES = {
    "correctness": "benchmarks.correctness",
    "numerical": "benchmarks.numerical",
    "probabilistic": "benchmarks.probabilistic",
    "performance": "benchmarks.performance",
    "public_surface": "benchmarks.public_surface",
}
QUICK_SECTIONS = ["correctness", "numerical", "public_surface"]
FULL_SECTIONS = ["correctness", "numerical", "probabilistic", "performance", "public_surface"]


def _git_sha() -> str | None:
    import subprocess

    completed = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _environment() -> dict[str, Any]:
    import numpy as np

    return {
        "created_at": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
    }


def _load_runner(section: str):
    import importlib

    module = importlib.import_module(SECTION_MODULES[section])
    return module.run


def _run_sections(sections: list[str]) -> list[BenchmarkResult]:
    results: list[BenchmarkResult] = []
    for section in sections:
        runner = _load_runner(section)
        results.extend(runner())
    return results


def _result_key(result: dict[str, Any]) -> tuple[str, str]:
    return str(result["section"]), str(result["name"])


def _comparison_warnings(results: list[BenchmarkResult], baseline_path: Path) -> list[BenchmarkResult]:
    if not baseline_path.exists():
        return [warn_result("comparison", "baseline_missing", f"baseline not found: {baseline_path}")]
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    previous = {_result_key(item): item for item in baseline.get("results", [])}
    warnings: list[BenchmarkResult] = []
    for result in results:
        old = previous.get((result.section, result.name))
        if not old:
            continue
        for metric_name in ("median_seconds", "p95_seconds"):
            current_value = result.metrics.get(metric_name)
            old_value = old.get("metrics", {}).get(metric_name)
            if current_value is None or old_value in (None, 0):
                continue
            ratio = float(current_value) / float(old_value)
            if ratio > 1.25:
                warnings.append(
                    warn_result(
                        "comparison",
                        f"{result.section}.{result.name}.{metric_name}",
                        f"{metric_name} slowed by {ratio:.2f}x versus baseline",
                        current=float(current_value),
                        baseline=float(old_value),
                        ratio=ratio,
                    )
                )
    return warnings


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _print_summary(results: list[BenchmarkResult]) -> None:
    counts = {"pass": 0, "fail": 0, "skip": 0, "warn": 0}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
        status = result.status.upper().ljust(4)
        print(f"{status} {result.section}.{result.name} - {result.message}")
    print(
        "\nSummary: "
        f"{counts.get('pass', 0)} passed, "
        f"{counts.get('fail', 0)} failed, "
        f"{counts.get('skip', 0)} skipped, "
        f"{counts.get('warn', 0)} warnings"
    )


def _sections_from_args(args: argparse.Namespace) -> list[str]:
    if args.section:
        return [args.section]
    if args.full:
        return FULL_SECTIONS
    return QUICK_SECTIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="run quick benchmark sections")
    mode.add_argument("--full", action="store_true", help="run all benchmark sections")
    parser.add_argument("--section", choices=sorted(SECTION_MODULES), help="run one section only")
    parser.add_argument("--json", type=Path, help="write structured JSON report")
    parser.add_argument("--compare", type=Path, help="compare timing metrics to a baseline JSON report")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sections = _sections_from_args(args)
    results = _run_sections(sections)
    if args.compare:
        results.extend(_comparison_warnings(results, args.compare))

    payload = {
        "environment": _environment(),
        "sections": sections,
        "results": [result.as_dict() for result in results],
    }
    if args.json:
        _write_json(args.json, payload)

    _print_summary(results)
    return 1 if any(result.status == "fail" for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
