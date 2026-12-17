#!/usr/bin/env python3
"""Build fixed-shell K-Cl6 support ledgers from existing Heating trajectories.

One compressed ledger is written per material/temperature/seed under
``{output-root}/T{temperature}/`` together with a per-temperature
``manifest.json`` that records the trajectory identities, the structures
manifest and the sampling contract.  Only the existing NPT/NVT dumps are read;
no MD or ReacNet step is run.  The ledgers are the tracked input of the
``event_ordering`` item of ``scripts/analyze_heating.py``.

Example (all five temperatures, in parallel)::

    python scripts/build_kcl6_geometry_ledger.py \
        --input-manifest runtime/reacnet/ft_iter7/reacnet-si01-10fs/run_manifest.json \
        --structures-manifest manifests/structures_manifest.yaml \
        --output-root data/heating/ft_iter7/reacnet-si01-10fs/kcl6_geometry \
        --temperatures 1666 1818 2000 2222 2500 --workers 45
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
for path in (SCRIPTS, ROOT / "algorithm" / "MatterVis"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from _lib import kcl6_geometry as geometry  # noqa: E402
from _lib.contracts import (  # noqa: E402
    atomic_write_json,
    file_record,
    load_records,
    repository_root,
    resolve_path,
    sha256_file,
)

DEFAULT_MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-manifest", required=True, help="ReacNet run manifest that lists the NVT trajectories.")
    parser.add_argument("--structures-manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--temperatures", type=int, nargs="+", required=True)
    parser.add_argument("--materials", nargs="+", default=list(DEFAULT_MATERIALS))
    parser.add_argument("--seeds", type=int, nargs="*", help="Restrict to these seeds (default: all in the manifest).")
    parser.add_argument("--npt-dump-name", default="dump_npt_freq-1000.lammpstrj",
                        help="NPT dump next to each NVT trajectory, used for the late-NPT baseline.")
    parser.add_argument("--nvt-frame-fs", type=float, default=10.0)
    parser.add_argument("--sample-interval-fs", type=float, default=100.0)
    parser.add_argument("--npt-frame-ps", type=float, default=0.1)
    parser.add_argument("--npt-baseline-ps", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=9)
    return parser.parse_args()


def select_records(
    manifest_path: Path, temperatures: list[int], materials: list[str], seeds: list[int] | None
) -> list[dict[str, Any]]:
    """Return one run-manifest record per requested material/temperature/seed."""
    selected = []
    for record in load_records(manifest_path):
        key = (str(record["material"]), int(record["temperature_K"]), int(record["seed"]))
        if key[0] in materials and key[1] in temperatures and (not seeds or key[2] in seeds):
            selected.append(record)
    keys = [(r["material"], int(r["temperature_K"]), int(r["seed"])) for r in selected]
    if len(set(keys)) != len(keys):
        raise ValueError("run manifest contains duplicate material/temperature/seed records")
    for temperature in temperatures:
        for material in materials:
            if not any(k[0] == material and k[1] == temperature for k in keys):
                raise ValueError(f"run manifest has no {material} record at {temperature} K")
    return sorted(selected, key=lambda r: (int(r["temperature_K"]), r["material"], int(r["seed"])))


def trajectory_identity(record: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Resolve the NVT trajectory and check it against the run-manifest identity."""
    value = record["trajectory"]
    entry = value if isinstance(value, dict) else {"path": value}
    path = resolve_path(repository_root(), entry["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    if "bytes" in entry and path.stat().st_size != int(entry["bytes"]):
        raise ValueError(f"trajectory size differs from the run manifest: {path}")
    return path, {"path": str(path), "bytes": path.stat().st_size, "sha256": entry.get("sha256")}


def build_one(task: dict[str, Any]) -> dict[str, Any]:
    """Worker: build and write one ledger, returning its manifest entry."""
    settings = geometry.LedgerSettings(**task["settings"])
    material, temperature, seed = task["material"], task["temperature_K"], task["seed"]
    nvt_path = Path(task["nvt"]["path"])
    npt_path = nvt_path.with_name(task["npt_dump_name"])
    if not npt_path.is_file():
        raise FileNotFoundError(npt_path)
    ledger = geometry.build_trajectory_ledger(
        material,
        task["structures_item"],
        npt_path,
        nvt_path,
        settings,
        resolve=lambda value: resolve_path(repository_root(), value),
    )
    output = geometry.ledger_path(Path(task["output_root"]), temperature, material, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp.npz")
    np.savez_compressed(temporary, **ledger)
    temporary.replace(output)
    print(f"finished {material} {temperature} K seed {seed}", flush=True)
    return {
        "material": material,
        "temperature_K": temperature,
        "seed": seed,
        "ledger": file_record(output, root=Path(task["output_root"])),
        "nvt_trajectory": task["nvt"],
        "npt_trajectory": {"path": str(npt_path), "bytes": npt_path.stat().st_size, "sha256": sha256_file(npt_path)},
        "sample_count": int(len(ledger["sample_frames"])),
        "k_cl_cutoff_A": float(ledger["k_cl_cutoff_A"]),
        "neighborhood_size": int(ledger["neighborhood_k_rows"].shape[1]),
    }


def main() -> None:
    args = parse_args()
    root = repository_root()
    manifest_path = resolve_path(root, args.input_manifest)
    structures_path = resolve_path(root, args.structures_manifest)
    output_root = resolve_path(root, args.output_root)
    structures = yaml.safe_load(structures_path.read_text(encoding="utf-8"))
    settings = geometry.LedgerSettings(
        nvt_frame_fs=args.nvt_frame_fs,
        sample_interval_fs=args.sample_interval_fs,
        npt_frame_ps=args.npt_frame_ps,
        npt_baseline_ps=args.npt_baseline_ps,
    )
    settings.sample_step  # validate the grid before any worker starts
    tasks = []
    for record in select_records(manifest_path, args.temperatures, args.materials, args.seeds):
        _, nvt = trajectory_identity(record)
        tasks.append({
            "material": str(record["material"]),
            "temperature_K": int(record["temperature_K"]),
            "seed": int(record["seed"]),
            "nvt": nvt,
            "npt_dump_name": args.npt_dump_name,
            "structures_item": structures["materials"][str(record["material"])],
            "settings": asdict(settings),
            "output_root": str(output_root),
        })
    print(f"building {len(tasks)} K-Cl6 ledgers with {args.workers} workers", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(build_one, task) for task in tasks]
        for future in as_completed(futures):
            results.append(future.result())
    for temperature in sorted({task["temperature_K"] for task in tasks}):
        entries = sorted(
            (row for row in results if row["temperature_K"] == temperature),
            key=lambda row: (row["material"], row["seed"]),
        )
        payload = {
            "schema": geometry.SCHEMA,
            "temperature_K": temperature,
            "command": "python scripts/build_kcl6_geometry_ledger.py " + " ".join(sys.argv[1:]),
            "input_manifest": file_record(manifest_path),
            "structures_manifest": file_record(structures_path),
            "settings": {**asdict(settings), "sample_step_frames": settings.sample_step,
                         "npt_baseline_frames": settings.npt_baseline_frames},
            "definitions": {
                "k_shell": "K atom plus six fixed Cl atoms with the smallest late-NPT median K-Cl distances",
                "complete": "all six tracked K-Cl distances <= late-NPT median d6/d7 midpoint cutoff",
                "a_site_neighborhood": "K rows whose tracked Cl atoms intersect the twelve nearest late-NPT ClO4 anchors of the A site",
                "chemical_gate": "none",
                "claim_limit": "K-Cl6 support is local coordination, not bulk framework collapse",
            },
            "arrays": list(geometry.LEDGER_ARRAYS),
            "ledgers": entries,
        }
        atomic_write_json(output_root / f"T{temperature}" / "manifest.json", payload)
    print(json.dumps({"status": "complete", "output_root": str(output_root), "ledgers": len(results)}, indent=2))


if __name__ == "__main__":
    main()
