#!/usr/bin/env python3
"""Submit one single-A800 zero-shot NPT300 task per material exactly once."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml


TASK_ID_PATTERNS = (
    re.compile(r'"(?:TaskId|TaskID|task_id|id)"\s*:\s*"([^"]+)"', re.I),
    re.compile(r"(?:Task\s*ID|TaskId|TaskID|task_id)\s*[:=]\s*([A-Za-z0-9_-]+)", re.I),
    re.compile(r"\b(t-[A-Za-z0-9_-]+)\b"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def task_id_from(output: str) -> str | None:
    for pattern in TASK_ID_PATTERNS:
        match = pattern.search(output)
        if match:
            return match.group(1)
    return None


def build_manifest(config: dict) -> dict:
    jobs = []
    for material in config["materials"]:
        slug = material.lower().replace("-", "")
        jobs.append(
            {
                "model_id": config["model_id"],
                "material": material,
                "seeds": list(config["seeds"]),
                "task_name": f"paph2-npt300-zs-{slug}",
                "task_id": None,
                "submission_status": "planned",
                "submitted_at": None,
            }
        )
    return {
        "schema_version": 1,
        "project": config["project"],
        "model_id": config["model_id"],
        "queue_id": config["volcengine"]["queue_id"],
        "md": config["md"],
        "jobs": jobs,
        "created_at": utc_now(),
        "updated_at": utc_now(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="/aisi-nas/researcher/personal/pap-h2/configs/npt300.yaml",
    )
    parser.add_argument(
        "--task-config",
        default="/aisi-nas/researcher/personal/pap-h2/configs/volc_task_npt300.yaml",
    )
    parser.add_argument(
        "--output",
        default="/aisi-nas/researcher/personal/pap-h2/manifests/npt300_experiments.json",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output_path = Path(args.output)
    if output_path.exists():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    else:
        payload = build_manifest(config)
        atomic_json(output_path, payload)

    if len(payload["jobs"]) != 4:
        raise ValueError("NPT300 manifest must contain exactly four material jobs")
    if args.dry_run:
        print(json.dumps(payload, indent=2))
        return

    queue = config["volcengine"]["queue_id"]
    volc = "/root/.volc/bin/volc"
    environment = os.environ.copy()
    environment["PATH"] = f"/root/.volc/bin:{environment.get('PATH', '')}"
    for job in payload["jobs"]:
        if job.get("task_id") or job.get("submission_status") == "submitted_unparsed":
            print(f"Preserving existing submission for {job['task_name']}")
            continue
        entrypoint = (
            "/aisi-vepfs/researcher/personal/pap-h2/"
            f"scripts/run_npt300_material.sh {job['material']}"
        )
        command = [
            volc,
            "ml_task",
            "submit",
            "-c",
            args.task_config,
            "-q",
            queue,
            "-n",
            job["task_name"],
            "-e",
            f"bash {entrypoint}",
        ]
        completed = subprocess.run(
            command,
            text=True,
            capture_output=True,
            cwd=config["workspace"],
            env=environment,
        )
        combined = completed.stdout + "\n" + completed.stderr
        job["submission_returncode"] = completed.returncode
        job["submission_output"] = combined.strip()
        job["submitted_at"] = utc_now()
        if completed.returncode:
            job["submission_status"] = "failed"
            payload["updated_at"] = utc_now()
            atomic_json(output_path, payload)
            raise RuntimeError(f"Submission failed for {job['task_name']}: {combined}")
        job["task_id"] = task_id_from(combined)
        job["submission_status"] = (
            "submitted" if job["task_id"] else "submitted_unparsed"
        )
        payload["updated_at"] = utc_now()
        atomic_json(output_path, payload)
        if not job["task_id"]:
            raise RuntimeError(
                f"Task submitted but ID could not be parsed for {job['task_name']}; "
                "stopping to prevent duplicates"
            )
        print(f"{job['task_name']} {job['task_id']}")


if __name__ == "__main__":
    main()
