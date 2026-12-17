#!/usr/bin/env python3
"""Submit 20 parallel ReacNet ASE species-only jobs exactly once."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

PATTERNS = (
    re.compile(r'"(?:TaskId|TaskID|task_id|id)"\s*:\s*"([^"]+)"', re.I),
    re.compile(r"(?:Task\s*ID|TaskId|TaskID|task_id)\s*[:=]\s*([A-Za-z0-9_-]+)", re.I),
    re.compile(r"\b(t-[A-Za-z0-9_-]+)\b"),
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def task_id(output: str) -> str | None:
    for pattern in PATTERNS:
        match = pattern.search(output)
        if match:
            return match.group(1)
    return None


def csv_values(value: str | None, cast=str) -> list:
    if not value:
        return []
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def initial_payload(
    config: dict,
    items: str,
    materials: list[str],
    temperatures: list[int],
    task_prefix: str,
    nproc: int,
    task_config: str,
    queue_id: str,
    flavor: str,
    project_commit: str,
) -> dict:
    jobs = []
    for material in materials:
        slug = material.lower().replace("-", "")
        for temperature in temperatures:
            jobs.append(
                {
                    "material": material,
                    "temperature_K": int(temperature),
                    "task_name": f"{task_prefix}-{slug}-t{temperature}",
                    "task_id": None,
                    "status": "planned",
                }
            )
    return {
        "schema_version": 1,
        "mode": f"reacnet-{items.replace(',', '-')}-ase-corrected",
        "configuration": {
            "materials": materials,
            "temperatures_K": temperatures,
            "nproc": nproc,
            "task_config": task_config,
            "queue_id": queue_id,
            "flavor": flavor,
            "ase_pair_cutoffs": "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0",
            "reacnet_runtime": "/aisi-nas/researcher/algorithm/reacnetgenerator-runtime/e3cfe3d4",
            "reacnet_commit": "e3cfe3d4",
            "pap_h2_cutoff_commit": "f29d9f8",
            "pap_h2_submission_commit": project_commit,
        },
        "jobs": jobs,
        "created_at": now(),
        "updated_at": now(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment_matrix.yaml")
    parser.add_argument("--task-config", default="configs/volc_task.yaml")
    parser.add_argument("--items", default="species")
    parser.add_argument("--materials")
    parser.add_argument("--temperatures")
    parser.add_argument("--nproc", type=int, default=8)
    parser.add_argument("--queue-id")
    parser.add_argument("--task-prefix")
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    requested_items = tuple(item.strip() for item in args.items.split(",") if item.strip())
    if not requested_items or set(requested_items) - {"species", "reactions"}:
        parser.error("--items must contain species and/or reactions")
    items = ",".join(requested_items)
    materials = csv_values(args.materials) or list(config["materials"])
    temperatures = csv_values(args.temperatures, int) or [
        int(value) for value in config["temperatures_K"]
    ]
    unknown_materials = set(materials) - set(config["materials"])
    unknown_temperatures = set(temperatures) - {int(value) for value in config["temperatures_K"]}
    if unknown_materials or unknown_temperatures:
        parser.error(
            f"Unknown selections: materials={sorted(unknown_materials)}, temperatures={sorted(unknown_temperatures)}"
        )
    if not 1 <= args.nproc <= 32:
        parser.error("--nproc must be from 1 to 32")
    task_config_data = yaml.safe_load(Path(args.task_config).read_text(encoding="utf-8"))
    flavor = task_config_data["TaskRoleSpecs"][0]["Flavor"]
    queue_id = args.queue_id or config["volcengine"]["queue_id"]
    task_prefix = args.task_prefix or (
        "paph2-rngrxn-corrected" if len(requested_items) == 2 else f"paph2-{requested_items[0]}-corrected"
    )
    default_output = (
        "manifests/reacnet_combined_experiments.json"
        if len(requested_items) == 2
        else f"manifests/reacnet_{requested_items[0]}_corrected_experiments.json"
    )
    output = Path(args.output or default_output)
    project_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=config["workspace"], text=True
    ).strip()
    payload = (
        json.loads(output.read_text(encoding="utf-8"))
        if output.exists()
        else initial_payload(
            config, items, materials, temperatures, task_prefix, args.nproc,
            args.task_config, queue_id, flavor, project_commit
        )
    )
    expected_jobs = len(materials) * len(temperatures)
    if len(payload["jobs"]) != expected_jobs:
        raise ValueError(f"ReacNet manifest must contain exactly {expected_jobs} jobs")
    if args.dry_run:
        print(json.dumps(payload, indent=2))
        return
    volc = "/root/.volc/bin/volc"
    environment = os.environ.copy()
    environment["PATH"] = f"/root/.volc/bin:{environment['PATH']}"
    for job in payload["jobs"]:
        if job.get("task_id"):
            print(f"Preserving {job['task_name']} {job['task_id']}")
            continue
        entrypoint = (
            "bash /aisi-vepfs/researcher/personal/pap-h2/"
            f"scripts/run_reacnet_material_temperature.sh "
            f"{job['material']} {job['temperature_K']} {items} {args.nproc}"
        )
        command = [
            volc, "ml_task", "submit", "-c", args.task_config,
            "-q", queue_id,
            "-n", job["task_name"], "-e", entrypoint,
        ]
        completed = subprocess.run(
            command,
            cwd=config["workspace"],
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        combined = completed.stdout + "\n" + completed.stderr
        job["submitted_at"] = now()
        job["submission_returncode"] = completed.returncode
        job["submission_output"] = combined.strip()
        if completed.returncode:
            job["status"] = "submission_failed"
            payload["updated_at"] = now()
            write_json(output, payload)
            raise RuntimeError(combined)
        job["task_id"] = task_id(combined)
        job["status"] = "submitted" if job["task_id"] else "submitted_unparsed"
        payload["updated_at"] = now()
        write_json(output, payload)
        if not job["task_id"]:
            raise RuntimeError("Submitted task ID could not be parsed; stopped to avoid duplicates")
        print(job["task_name"], job["task_id"])


if __name__ == "__main__":
    main()

