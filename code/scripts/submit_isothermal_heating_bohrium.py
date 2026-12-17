#!/usr/bin/env python3
"""Submit one prepared Bohrium heating input with an exclusive durable receipt."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

BACKWARD = (
    "SUCCESS.json,run_status.json,entrypoint.log,in.lmp,input_manifest.json,log.lammps,"
    "lammps.stdout.log,validation.json,model_devi.out,dump_npt_freq-1000.lammpstrj,"
    "dump_nvt_freq-100.lammpstrj"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrapper", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--max-minutes", type=int, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", args.job_name) or args.max_minutes <= 0:
        raise ValueError("invalid job name or maximum duration")
    wrapper, inputs = args.wrapper.resolve(), args.input_dir.resolve()
    manifest = inputs / "job_manifest.json"
    if not wrapper.is_file() or not manifest.is_file():
        raise FileNotFoundError("Bohrium wrapper or prepared job manifest is missing")
    existing = subprocess.run([sys.executable, str(wrapper), "job", "list", "-n", "200", "--json"],
                              capture_output=True, text=True, check=True, timeout=120)
    first, last = existing.stdout.find("["), existing.stdout.rfind("]")
    if first < 0 or last < first:
        raise RuntimeError("could not verify existing Bohrium jobs; refusing submission")
    if any(row.get("jobName") == args.job_name for row in json.loads(existing.stdout[first:last + 1])):
        raise RuntimeError("matching Bohrium job already exists; refusing duplicate")
    receipt = args.receipt.resolve()
    receipt.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "pap-h2.bohrium-isothermal-submission/v1", "state": "submitting",
               "created_utc": datetime.now(timezone.utc).isoformat(), "job_name": args.job_name,
               "input_dir": str(inputs), "input_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
               "machine": args.machine, "image": args.image, "max_minutes": args.max_minutes}
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
    command = [sys.executable, str(wrapper), "job", "submit", "--job_name", args.job_name,
               "--command", "bash run.sh", "--log_file", "entrypoint.log", "--backward_files", BACKWARD,
               "--project_id", "{project_id}", "--machine_type", args.machine, "--image_address", args.image,
               "--max_reschedule_times", "0", "--max_run_time", str(args.max_minutes), "--input_directory", str(inputs)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        receipt.with_suffix(".stdout.log").write_text(result.stdout, encoding="utf-8")
        receipt.with_suffix(".stderr.log").write_text(result.stderr, encoding="utf-8")
        match = re.search(r'(?i)\bjob[ _-]*id\b\s*[:=]\s*"?(\d+)', result.stdout + "\n" + result.stderr)
        payload.update({"returncode": result.returncode, "job_id": int(match.group(1)) if match else None,
                        "state": "submitted" if result.returncode == 0 and match else "uncertain",
                        "updated_utc": datetime.now(timezone.utc).isoformat()})
        receipt.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
        if payload["state"] != "submitted":
            raise RuntimeError("submission outcome uncertain; inspect the exact job name before retrying")
    except BaseException as error:
        if payload["state"] == "submitting":
            payload.update({"state": "uncertain", "error": repr(error)})
            receipt.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
