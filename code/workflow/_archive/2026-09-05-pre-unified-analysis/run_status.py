#!/usr/bin/env python3
"""Write and aggregate machine-readable per-seed run status records."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def set_status(args: argparse.Namespace) -> None:
    path = Path(args.path)
    payload = {}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(
        {
            "material": args.material,
            "temperature_K": args.temperature,
            "seed": args.seed,
            "status": args.status,
            "message": args.message,
            "lammps_returncode": args.returncode,
            "updated_at": timestamp(),
        }
    )
    if "created_at" not in payload:
        payload["created_at"] = payload["updated_at"]
    atomic_write(path, payload)


def get_status(args: argparse.Namespace) -> None:
    path = Path(args.path)
    if not path.exists():
        print("")
        return
    print(json.loads(path.read_text(encoding="utf-8")).get("status", ""))


def aggregate(args: argparse.Namespace) -> None:
    job_dir = Path(args.job_dir)
    records = []
    for seed in args.seeds:
        path = job_dir / f"seed-{seed}" / "run_status.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            record = {"seed": seed, "status": "missing", "message": "No status file"}
        records.append(record)
    statuses = [record["status"] for record in records]
    if all(value == "complete" for value in statuses):
        overall = "complete"
    elif any(value in {"failed", "missing"} for value in statuses):
        overall = "failed"
    else:
        overall = "partial"
    payload = {
        "material": args.material,
        "temperature_K": args.temperature,
        "status": overall,
        "seeds": records,
        "updated_at": timestamp(),
    }
    atomic_write(job_dir / "task_status.json", payload)
    print(overall)
    if overall != "complete":
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    setter = sub.add_parser("set")
    setter.add_argument("--path", required=True)
    setter.add_argument("--material", required=True)
    setter.add_argument("--temperature", required=True, type=int)
    setter.add_argument("--seed", required=True, type=int)
    setter.add_argument("--status", required=True, choices=["running", "complete", "failed"])
    setter.add_argument("--message", default="")
    setter.add_argument("--returncode", type=int)
    setter.set_defaults(func=set_status)

    getter = sub.add_parser("get")
    getter.add_argument("--path", required=True)
    getter.set_defaults(func=get_status)

    aggregator = sub.add_parser("aggregate")
    aggregator.add_argument("--job-dir", required=True)
    aggregator.add_argument("--material", required=True)
    aggregator.add_argument("--temperature", required=True, type=int)
    aggregator.add_argument("--seeds", nargs="+", required=True, type=int)
    aggregator.set_defaults(func=aggregate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
