#!/usr/bin/env python3
"""Collect all per-seed status files without inventing missing outcomes."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/aisi-nas/researcher/personal/pap-h2")
    args = parser.parse_args()
    root = Path(args.root)
    experiments_path = root / "manifests" / "heating_experiments.json"
    experiments = json.loads(experiments_path.read_text(encoding="utf-8"))

    trajectories = []
    for job in experiments["jobs"]:
        job_dir = root / "runtime" / "runs" / job["material"] / f"T{job['temperature_K']}"
        task_status_path = job_dir / "task_status.json"
        job["runtime_status"] = "not_started"
        if task_status_path.exists():
            task_status = json.loads(task_status_path.read_text(encoding="utf-8"))
            job["runtime_status"] = task_status["status"]
        for seed in job["seeds"]:
            status_path = job_dir / f"seed-{seed}" / "run_status.json"
            if status_path.exists():
                record = json.loads(status_path.read_text(encoding="utf-8"))
            else:
                record = {
                    "material": job["material"],
                    "temperature_K": job["temperature_K"],
                    "seed": seed,
                    "status": "not_started",
                    "message": "No status file",
                }
            record["task_id"] = job.get("task_id")
            trajectories.append(record)

    counts = {}
    for record in trajectories:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    payload = {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "counts": counts,
        "jobs": experiments["jobs"],
        "trajectories": trajectories,
    }
    atomic_json(root / "results" / "run_status.json", payload)
    experiments["updated_at"] = payload["updated_at"]
    atomic_json(experiments_path, experiments)
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
