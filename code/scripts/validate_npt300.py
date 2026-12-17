#!/usr/bin/env python3
"""Validate the NPT300 data contract and domain isolation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.data_dir).expanduser().resolve()
    manifest_path = root / "analysis_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("campaign") != "npt300":
        raise ValueError("NPT300 validator received a non-NPT manifest")
    records = manifest.get("records", [])
    if len(records) != 12:
        raise ValueError(f"NPT300 validation requires 12 material/seed records, got {len(records)}")
    keys = {(str(row.get("material")), int(row.get("seed"))) for row in records}
    if len(keys) != 12:
        raise ValueError("NPT300 manifest records are not unique by material/seed")
    if any("heating" in str(value).lower() or "experimental" in str(value).lower() for value in manifest.get("input_manifest", {}).values()):
        raise ValueError("NPT300 manifest refers to Heating/experimental input")
    plots = root / "plots"
    required = ["inertia.csv", "rotation.csv", "shape.csv", "contacts.csv", "sampling_convergence.csv", "block_convergence.csv", "equilibration.csv", "seed_qa.csv"]
    checked = []
    for name in required:
        path = plots / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing NPT plot-ready table: {path}")
        frame = pd.read_csv(path)
        if frame.empty:
            raise ValueError(f"empty NPT plot-ready table: {path}")
        checked.append({"file": name, "rows": len(frame)})
    validation = root / "a_site_polyhedra_validation.json"
    if validation.is_file():
        payload = json.loads(validation.read_text(encoding="utf-8"))
        if payload.get("model_id") != manifest.get("model"):
            raise ValueError("NPT polyhedra provenance model_id mismatch")
    print(json.dumps({"status": "valid", "data_dir": str(root), "tables": checked}, indent=2))


if __name__ == "__main__":
    main()
