#!/usr/bin/env python3
"""Read-only trajectory audit with exact-token NaN/Inf detection."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from postprocess_common import csv_values, discover_trajectories, write_csv


def audit_log(path: Path, expected_final_step: int) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    steps = []
    for line in text.splitlines():
        fields = line.split()
        if not fields or not re.fullmatch(r"\d+", fields[0]):
            continue
        try:
            values = [float(value) for value in fields]
        except ValueError:
            continue
        if all(math.isfinite(value) for value in values):
            steps.append(int(values[0]))
    error = bool(
        re.search(r"(^|\s)(nan|[+-]?inf)(\s|$)", text, re.IGNORECASE | re.MULTILINE)
        or re.search(r"lost atoms|segmentation fault|^ERROR:", text, re.IGNORECASE | re.MULTILINE)
    )
    return {
        "final_step_seen": expected_final_step in steps,
        "normal_termination": "Total wall time:" in text,
        "finite_thermo_rows": len(steps),
        "real_error": error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runtime/heating/zero-shot")
    parser.add_argument("--materials")
    parser.add_argument("--temperatures")
    parser.add_argument("--seeds")
    parser.add_argument("--expected-final-step", type=int, default=1000000)
    parser.add_argument("--output", default="results/trajectory_audit.csv")
    args = parser.parse_args()
    rows = []
    for trajectory in discover_trajectories(
        args.runs_root,
        materials=csv_values(args.materials),
        temperatures=csv_values(args.temperatures, int),
        seeds=csv_values(args.seeds, int),
        require_dump=False,
    ):
        status_path = trajectory.directory / "run_status.json"
        status = (
            json.loads(status_path.read_text(encoding="utf-8"))
            if status_path.exists()
            else {}
        )
        log_path = trajectory.directory / "log.lammps"
        audit = (
            audit_log(log_path, args.expected_final_step)
            if log_path.exists()
            else {
                "final_step_seen": False,
                "normal_termination": False,
                "finite_thermo_rows": 0,
                "real_error": False,
            }
        )
        complete = (
            audit["final_step_seen"]
            and audit["normal_termination"]
            and not audit["real_error"]
            and status.get("lammps_returncode") in (None, 0)
        )
        rows.append(
            {
                "material": trajectory.material,
                "temperature_K": trajectory.temperature,
                "seed": trajectory.seed,
                "state": "completed" if complete else "failed" if audit["real_error"] else "incomplete",
                **audit,
                "reported_state": status.get("status", ""),
                "reported_returncode": status.get("lammps_returncode", ""),
                "log": str(log_path),
            }
        )
    write_csv(
        args.output,
        rows,
        [
            "material", "temperature_K", "seed", "state", "final_step_seen",
            "normal_termination", "finite_thermo_rows", "real_error",
            "reported_state", "reported_returncode", "log",
        ],
    )


if __name__ == "__main__":
    main()

