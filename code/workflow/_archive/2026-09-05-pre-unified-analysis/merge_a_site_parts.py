#!/usr/bin/env python3
"""Merge independently generated A-site analysis partitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


CSV_NAMES = [
    "a_site_static.csv",
    "a_site_npt_frames.csv",
    "a_site_npt_summary.csv",
    "a_site_contacts.csv",
    "a_site_bond_geometry.csv",
    "a_site_sampling_convergence.csv",
    "a_site_block_convergence.csv",
    "a_site_equilibration.csv",
    "a_site_rotation.csv",
]
JSON_NAME = "a_site_polyhedra_validation.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-root", required=True)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument(
        "--materials", nargs="+", default=["DAP-2", "PAP-2", "PAP-H2", "PAP-H4"]
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parts_root = Path(args.parts_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name in CSV_NAMES:
        frames = []
        for material in args.materials:
            path = parts_root / material / name
            frame = pd.read_csv(path)
            observed = set(frame["material"].dropna().unique())
            if observed != {material}:
                raise ValueError(f"{path}: expected only {material}, found {observed}")
            frames.append(frame)
        merged = pd.concat(frames, ignore_index=True)
        merged.to_csv(output_dir / name, index=False)

    records = []
    metadata = None
    for material in args.materials:
        path = parts_root / material / JSON_NAME
        payload = json.loads(path.read_text())
        if metadata is None:
            metadata = {key: value for key, value in payload.items() if key != "records"}
        records.extend(payload["records"])
    metadata = metadata or {}
    metadata["records"] = records
    (output_dir / JSON_NAME).write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"merged {len(args.materials)} materials into {output_dir}")


if __name__ == "__main__":
    main()
