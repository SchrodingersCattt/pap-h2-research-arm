#!/usr/bin/env python3
"""Validate Heating analysis provenance, schemas, and plot-ready contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--require", default="all")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.data_dir).expanduser().resolve()
    manifest_path = root / "analysis_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("campaign") != "heating":
        raise ValueError(f"not a Heating manifest: {manifest.get('campaign')}")
    plots = root / "plots"
    if not plots.is_dir():
        raise FileNotFoundError(plots)
    requested = {item.strip() for item in args.require.split(",") if item.strip()}
    if "all" in requested:
        requested = {"species", "persistent", "pathways", "polyhedra"}
    required = {
        "species": "species_time.csv",
        "persistent": "arrhenius.csv",
        "pathways": "pathway_branching.csv",
        "polyhedra": "polyhedra.csv",
    }
    if "all" in requested:
        identities = manifest.get("input_identity", [])
        if not isinstance(identities, list) or not identities:
            raise ValueError("full Heating validation requires input_identity records")
        if len(set(identities)) != len(identities):
            raise ValueError("full Heating validation found duplicate input identities")
        if manifest.get("records") != len(identities):
            raise ValueError("Heating record count does not match input_identity")
        if set(manifest.get("materials", [])) != {"DAP-2", "PAP-2", "PAP-H2", "PAP-H4"}:
            raise ValueError("full Heating validation requires all four materials")
    checked = []
    for item in requested:
        if item not in required:
            raise ValueError(f"unknown Heating validation item: {item}")
        path = plots / required[item]
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing plot-ready table for {item}: {path}")
        frame = pd.read_csv(path)
        if frame.empty:
            raise ValueError(f"empty plot-ready table for {item}: {path}")
        if item == "polyhedra":
            metrics = {"eligible_fraction", "ax12_distortion", "bx6_distortion", "ax12_cn12_fraction", "bx6_cn6_fraction"}
            missing = {
                metric for metric in metrics
                if metric not in frame.columns and f"{metric}_mean" not in frame.columns
            }
            if missing:
                raise ValueError(f"polyhedra table missing required columns: {sorted(missing)}")
        checked.append({"item": item, "rows": len(frame), "columns": list(frame.columns)})
    scientific = manifest.get("scientific_contract", {})
    if scientific.get("persistent_window_fs") not in (None, 500, 500.0):
        raise ValueError("Heating persistent window is not 500 fs")
    print(json.dumps({"status": "valid", "data_dir": str(root), "tables": checked}, indent=2))


if __name__ == "__main__":
    main()
