#!/usr/bin/env python3
"""Cancel queued Volc cases before submitting their prepared Bohrium replacements."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def get_task(volc: Path, task_id: str) -> dict:
    result = subprocess.run([str(volc), "ml_task", "get", "-i", task_id, "-o", "json",
                             "--format", "Id,Name,Status,LaunchTime,ExitCode"],
                            capture_output=True, text=True, check=True, timeout=30)
    records = json.loads(result.stdout)
    if len(records) != 1 or records[0].get("Id") != task_id:
        raise ValueError(f"could not uniquely identify Volc task {task_id}")
    return records[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heating-manifest", type=Path, required=True)
    parser.add_argument("--preparation-manifest", type=Path, required=True)
    parser.add_argument("--preflight-report", type=Path, required=True)
    parser.add_argument("--volc", type=Path, required=True)
    parser.add_argument("--bohrium-wrapper", type=Path, required=True)
    parser.add_argument("--max-minutes", type=int, required=True)
    args = parser.parse_args()
    config = json.loads(args.heating_manifest.read_text(encoding="utf-8"))
    preparation = json.loads(args.preparation_manifest.read_text(encoding="utf-8"))
    preflight = json.loads(args.preflight_report.read_text(encoding="utf-8"))
    if preflight.get("status") != "complete" or not preflight.get("output_hashes_verified"):
        raise ValueError("portable production and output collection were not fully verified")
    if (preflight.get("lammps_binary_sha256") != preparation.get("lammps_binary_sha256")
            or preflight.get("image") != preparation.get("image")
            or preflight.get("machine") != preparation.get("machine")):
        raise ValueError("portable production does not match its verified preflight")
    runtime = Path(config["runtime_root"])
    timeline_path = runtime / "_bohrium_production" / "switch_timeline.json"
    tasks = []
    for seed in config["seeds"]:
        name = f"paph2-1200k-200ps-seed{seed}"
        source_receipt = runtime / "_submissions" / name / "submission.json"
        receipt = json.loads(source_receipt.read_text(encoding="utf-8"))
        if receipt.get("state") != "submitted" or receipt.get("task_name") != name:
            raise ValueError(f"invalid original submission receipt for seed {seed}")
        task = get_task(args.volc, receipt["task_id"])
        if task["Name"] != name or task["Status"] != "Queue" or task.get("LaunchTime"):
            raise RuntimeError(f"original task is not safely queued: {task}")
        existing_output = runtime / config["material"] / f"T{config['temperature_K']}" / f"seed-{seed}"
        if existing_output.exists():
            raise FileExistsError(f"original task already produced output: {existing_output}")
        tasks.append({"seed": seed, "original": task})
    if {r["seed"] for r in preparation["records"]} != set(config["seeds"]):
        raise ValueError("prepared Bohrium seeds differ from the heating manifest")
    for record in preparation["records"]:
        input_dir = Path(record["input_dir"])
        manifest_path = input_dir / "job_manifest.json"
        actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if actual != record["job_manifest_sha256"]:
            raise ValueError(f"prepared job manifest changed: {manifest_path}")
        job = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in job["inputs"]:
            digest = hashlib.sha256()
            with (input_dir / entry["path"]).open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"prepared input hash changed: {entry['path']}")
    timeline = {"schema": "pap-h2.isothermal-provider-switch/v1", "state": "cancelling_volc",
                "created_utc": stamp(), "preflight_report": str(args.preflight_report.resolve()),
                "tasks": tasks, "events": []}
    with timeline_path.open("x", encoding="utf-8") as stream:
        json.dump(timeline, stream, indent=2)
    for item in tasks:
        task_id = item["original"]["Id"]
        result = subprocess.run([str(args.volc), "ml_task", "cancel", "-i", task_id],
                                capture_output=True, text=True, timeout=60)
        timeline["events"].append({"event": "cancel_requested", "id": task_id, "at_utc": stamp(),
                                   "returncode": result.returncode, "output": result.stdout.strip()})
        atomic_json(timeline_path, timeline)
        if result.returncode:
            raise RuntimeError(f"Volc cancellation not confirmed for {task_id}; no replacement submitted")
        print(f"requested cancellation of {task_id}", flush=True)
    deadline = time.monotonic() + 180
    while True:
        snapshots = [get_task(args.volc, item["original"]["Id"]) for item in tasks]
        if any(row.get("LaunchTime") for row in snapshots):
            timeline.update(state="cancellation_uncertain", last_status=snapshots)
            atomic_json(timeline_path, timeline)
            raise RuntimeError("an original job started during cancellation; no replacement submitted")
        if all(row["Status"] == "Killed" for row in snapshots):
            break
        if time.monotonic() >= deadline:
            timeline.update(state="cancellation_uncertain", last_status=snapshots)
            atomic_json(timeline_path, timeline)
            raise RuntimeError("could not verify that every original job was killed without starting")
        time.sleep(5)
    for item in tasks:
        expected = runtime / config["material"] / f"T{config['temperature_K']}" / f"seed-{item['seed']}"
        if expected.exists():
            raise RuntimeError(f"original job left output; refusing replacement: {expected}")
    timeline.update(state="submitting_bohrium", original_final=snapshots, all_volc_killed_utc=stamp())
    atomic_json(timeline_path, timeline)
    print("all original tasks killed without starting; submitting portable replacements", flush=True)
    for record in preparation["records"]:
        seed = record["seed"]
        receipt = Path(record["input_dir"]).parent / "submission.json"
        name = f"paph2-1200k-200ps-bohrium-seed{seed}"
        command = [sys.executable, str(ROOT / "scripts/submit_isothermal_heating_bohrium.py"),
                   "--wrapper", str(args.bohrium_wrapper), "--input-dir", record["input_dir"],
                   "--receipt", str(receipt), "--job-name", name,
                   "--machine", preparation["machine"], "--image", preparation["image"],
                   "--max-minutes", str(args.max_minutes)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=720)
        if result.returncode:
            timeline.update(state="bohrium_submission_uncertain", error=result.stderr[-1500:], seed=seed)
            atomic_json(timeline_path, timeline)
            raise RuntimeError(f"replacement submission for seed {seed} requires inspection before retry")
        submitted = json.loads(receipt.read_text(encoding="utf-8"))
        timeline["events"].append({"event": "bohrium_submitted", "seed": seed,
                                   "job_id": submitted["job_id"], "at_utc": stamp()})
        atomic_json(timeline_path, timeline)
        print(f"submitted seed {seed}: job {submitted['job_id']}", flush=True)
    timeline.update(state="submitted", finished_utc=stamp())
    atomic_json(timeline_path, timeline)
    print(json.dumps(timeline, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
