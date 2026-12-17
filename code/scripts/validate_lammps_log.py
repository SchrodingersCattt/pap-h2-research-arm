#!/usr/bin/env python3
"""Reject incomplete, non-finite, lost-atom, or LAMMPS-error production runs."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


BAD_PATTERNS = (
    "ERROR:",
    "Lost atoms",
    "Non-numeric",
    "Segmentation fault",
    "terminate called",
)
NONFINITE_TOKEN_PATTERN = re.compile(r"(?<![A-Za-z0-9_])(?:nan|[+-]?inf)(?![A-Za-z0-9_])", re.I)



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--expected-final-step", type=int, default=1000000)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        raise FileNotFoundError(log_path)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lowered = text.lower()
    failures = []
    for pattern in BAD_PATTERNS:
        if pattern.lower() in lowered:
            failures.append(pattern)
    if NONFINITE_TOKEN_PATTERN.search(text):
        failures.append("non-finite token")

    rows: list[list[float]] = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 10 or not re.fullmatch(r"\d+", fields[0]):
            continue
        try:
            values = [float(value) for value in fields]
        except ValueError:
            continue
        if all(math.isfinite(value) for value in values):
            rows.append(values)
        else:
            failures.append("non-finite thermo row")

    production_rows = [row for row in rows if 0 <= int(row[0]) <= args.expected_final_step]
    final_step_seen = any(int(row[0]) == args.expected_final_step for row in production_rows)
    if not final_step_seen:
        failures.append(f"missing final step {args.expected_final_step}")
    if "Total wall time:" not in text:
        failures.append("missing normal LAMMPS termination")

    summary = {
        "passed": not failures,
        "failures": sorted(set(failures)),
        "thermo_rows": len(rows),
        "final_step_expected": args.expected_final_step,
        "final_step_seen": final_step_seen,
        "last_finite_row": rows[-1] if rows else None,
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit("; ".join(summary["failures"]))


if __name__ == "__main__":
    main()
