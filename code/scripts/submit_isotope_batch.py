#!/usr/bin/env python3
"""Submit one explicitly configured isotope batch with a durable receipt."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scheduler", type=Path, required=True)
    p.add_argument("--task-config", type=Path, required=True)
    p.add_argument("--queue", required=True)
    p.add_argument("--task-name", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", args.task_name):
        raise ValueError("task name contains unsupported characters")
    config = args.task_config.resolve()
    if not args.scheduler.is_file() or not config.is_file():
        raise FileNotFoundError("scheduler or task configuration is missing")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    receipt = {"schema": "pap-h2.isotope-submission/v1", "state": "submitting",
               "created_utc": datetime.now(timezone.utc).isoformat(), "task_name": args.task_name,
               "queue": args.queue, "task_config": {"path": str(config), "sha256": sha256(config)}}
    receipt_path = out / "submission.json"
    atomic_json(receipt_path, receipt)
    command = [str(args.scheduler), "ml_task", "submit", "-c", str(config), "-q", args.queue,
               "-n", args.task_name, "-o", "json"]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=120, check=False)
        (out / "submit.stdout.log").write_text(result.stdout, encoding="utf-8")
        (out / "submit.stderr.log").write_text(result.stderr, encoding="utf-8")
        ids = sorted(set(re.findall(r"\bt-\d{14}-[a-z0-9]+\b", result.stdout + "\n" + result.stderr)))
        receipt.update({"returncode": result.returncode, "scheduler_ids_found": ids,
                        "updated_utc": datetime.now(timezone.utc).isoformat()})
        if result.returncode != 0 or len(ids) != 1:
            receipt["state"] = "uncertain"
            atomic_json(receipt_path, receipt)
            raise RuntimeError("submission outcome uncertain; query this exact task name before any retry")
        receipt.update({"state": "submitted", "task_id": ids[0]})
        atomic_json(receipt_path, receipt)
        print(json.dumps(receipt, indent=2), flush=True)
    except subprocess.TimeoutExpired as exc:
        receipt.update({"state": "uncertain", "error": str(exc),
                        "updated_utc": datetime.now(timezone.utc).isoformat()})
        atomic_json(receipt_path, receipt)
        raise RuntimeError("submission timed out; query the exact task name before any retry") from exc
    return 0


if __name__ == "__main__":
    sys.exit(main())
