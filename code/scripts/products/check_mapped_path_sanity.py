#!/usr/bin/env python3
"""Run the public MolCrysKit sanity suite on every manifest-indexed path."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mck", required=True, help="path to the public mat-crys CLI executable")
    parser.add_argument("--max-parallel", type=int, required=True)
    parser.add_argument("--timeout-seconds", type=int, required=True)
    args = parser.parse_args()
    if args.max_parallel < 1 or args.timeout_seconds < 1:
        raise SystemExit("parallelism and timeout must be positive")
    imported = json.loads(args.input_manifest.read_text(encoding="utf-8"))
    records = [r for r in imported["outputs"] if r["role"] in {"initial", "optimized"}]
    if not records:
        raise SystemExit("input manifest contains no paths")
    for record in records:
        path = ROOT / record["path"]
        if sha256(path) != record["sha256"]:
            raise SystemExit(f"source hash mismatch: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    def check(record: dict) -> dict:
        path = ROOT / record["path"]
        output = args.output_dir / f"{record['role']}-{path.stem}.json"
        command = [args.mck, "analyze", "sanity-check", str(path), "--json", "-o", str(output)]
        try:
            run = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout_seconds)
        except subprocess.TimeoutExpired:
            return {"source": record["path"], "sha256": record["sha256"], "status": "timeout", "command": command}
        if not output.is_file():
            return {"source": record["path"], "sha256": record["sha256"], "status": "no_report",
                    "returncode": run.returncode, "stderr_tail": run.stderr[-1000:], "command": command}
        data = json.loads(output.read_text(encoding="utf-8"))
        counts = collections.Counter()
        for frame in data["frames"]:
            for item in frame["results"]:
                if item.get("details", {}).get("mismatch_reason") == "no_reference":
                    state = "skipped_no_reference"
                else:
                    state = "passed" if item.get("passed") else "failed"
                counts[(item["name"], state)] += 1
        checks = [{"check": key[0], "status": key[1], "count": count} for key, count in sorted(counts.items())]
        return {"source": record["path"], "sha256": record["sha256"], "status": "completed",
                "returncode": run.returncode, "n_frames": data["n_frames"], "n_failed_frames": data["n_failed"],
                "checks": checks, "report": str(output), "report_sha256": sha256(output), "command": command}

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        future_to_record = {pool.submit(check, record): record for record in records}
        for future in concurrent.futures.as_completed(future_to_record):
            record = future_to_record[future]
            try:
                result = future.result()
            except Exception as error:  # preserve one failed path instead of dropping the batch
                result = {"source": record["path"], "sha256": record["sha256"],
                          "status": "error", "error": f"{type(error).__name__}: {error}"}
            results.append(result)
            print(f"{len(results)}/{len(records)} {result['source']} {result['status']}", flush=True)
    results.sort(key=lambda row: row["source"])
    version = subprocess.run([args.mck, "--version"], capture_output=True, text=True, check=False)
    payload = {"schema": "pap-h2.mapped-path-sanity/v1", "input_manifest": str(args.input_manifest),
               "input_sha256": sha256(args.input_manifest), "mck_version": version.stdout.strip(),
               "source_script_sha256": sha256(Path(__file__)), "results": results,
               "claim_boundary": "Sanity checks screen geometry only. Formula checks without a reference are skipped, and passing checks does not prove atom mapping, electronic state, mechanism, or barrier."}
    (args.output_dir / "analysis_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    failed = [r for r in results if r["status"] != "completed" or r.get("n_failed_frames") or r.get("returncode")]
    print(f"completed {len(results)} paths; {len(failed)} require attention", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
