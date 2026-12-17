#!/usr/bin/env python3
"""Run the perchlorate orientational correlation over the three-seed matrix.

The matrix covers three salts at 300 K (NPT) and 1666 K (NVT) with three seeds
each.  Every run is delegated to analyse_anion_orientation.py, which applies the
survival condition that keeps a Cl-O vector out of a lag while the pair is
broken.  This driver owns the run list, the per-run sidecars and the aggregate
manifest and summary table.

    python scripts/products/sweep_anion_orientation_matrix.py \
        --python /aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin/python \
        --jobs 6 \
        --output-dir data/heating/ft_iter7/reacnet-si01-10fs/plots/anion_orientation_matrix
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANALYSER = ROOT / "scripts" / "products" / "analyse_anion_orientation.py"

SALTS = ("DAP-2", "PAP-2", "PAP-H2")
SEEDS_300K = ("26090101", "26090102", "26090103")
SEEDS_1666K = ("26083101", "26083102", "26083103")
TRAJECTORY_TEMPLATES = {
    300: "runtime/npt300/ft_iter7/{salt}/seed-{seed}/trajectory.lammpstrj",
    1666: "runtime/heating/ft_iter7/{salt}/T1666/seed-{seed}/dump_nvt_freq-100.lammpstrj",
}
SUMMARY_FIELDS = [
    "material",
    "temperature_K",
    "seed",
    "P2_at_1ps",
    "C1_at_1ps",
    "P2_one_over_e_crossing_fs",
    "single_exponential_tau_rot_fs",
    "P2_at_tau_max",
    "surviving_fraction_at_1ps",
    "surviving_fraction_at_tau_max",
    "frames_used",
    "window_ps",
    "trajectory",
    "csv",
    "manifest",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root holding runtime/")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/heating/ft_iter7/reacnet-si01-10fs/plots/anion_orientation_matrix"),
        help="directory for the per-run CSV and JSON sidecars, relative to --root",
    )
    parser.add_argument("--python", type=Path, default=None, help="interpreter that provides mat_viewer")
    parser.add_argument("--bond-cutoff-a", type=float, default=1.9)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--frame-fs", type=float, default=10.0)
    parser.add_argument("--tau-max-frames", type=int, default=2000)
    parser.add_argument("--jobs", type=int, default=1, help="runs to execute concurrently")
    parser.add_argument("--only", nargs="*", default=None, help="label substrings to restrict the sweep")
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="rewrite the summary table and manifest from existing per-run sidecars",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run_label(salt: str, temperature: int, seed: str) -> str:
    return f"{salt}@{temperature}K seed-{seed}"


def build_runs() -> list[dict]:
    runs = []
    for salt in SALTS:
        for temperature, seeds in ((300, SEEDS_300K), (1666, SEEDS_1666K)):
            for seed in seeds:
                runs.append(
                    {
                        "material": salt,
                        "temperature_K": temperature,
                        "seed": seed,
                        "label": run_label(salt, temperature, seed),
                        "trajectory": TRAJECTORY_TEMPLATES[temperature].format(salt=salt, seed=seed),
                    }
                )
    return runs


def file_stem(entry: dict) -> str:
    return (
        f"anion_orientation_{entry['material'].replace('-', '_')}"
        f"_{entry['temperature_K']}K_seed-{entry['seed']}"
    )


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    output_dir = (root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    interpreter = str(args.python) if args.python else sys.executable

    runs = build_runs()
    if args.only:
        runs = [entry for entry in runs if any(token in entry["label"] for token in args.only)]
    if not runs:
        raise SystemExit("no runs selected")

    outputs = {
        entry["label"]: {
            "csv": output_dir / f"{file_stem(entry)}.csv",
            "json": output_dir / f"{file_stem(entry)}.json",
        }
        for entry in runs
    }

    def execute(entry: dict) -> None:
        command = [
            interpreter,
            str(ANALYSER),
            "--trajectory",
            str(root / entry["trajectory"]),
            "--label",
            entry["label"],
            "--stride",
            str(args.stride),
            "--frame-fs",
            str(args.frame_fs),
            "--tau-max-frames",
            str(args.tau_max_frames),
            "--bond-cutoff-a",
            str(args.bond_cutoff_a),
            "--output-csv",
            str(outputs[entry["label"]]["csv"]),
            "--manifest",
            str(outputs[entry["label"]]["json"]),
        ]
        print(" ".join(command), flush=True)
        if args.dry_run:
            return
        subprocess.run(command, check=True, cwd=root)

    if not args.aggregate_only:
        if args.jobs > 1:
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(execute, runs))
        else:
            for entry in runs:
                execute(entry)

    if args.dry_run:
        print(f"dry run: {len(runs)} runs")
        return 0

    summary_rows = []
    for entry in runs:
        sidecar = outputs[entry["label"]]["json"]
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        row = {
            "material": entry["material"],
            "temperature_K": entry["temperature_K"],
            "seed": entry["seed"],
            **payload["runs"][0]["results"],
            "frames_used": payload["parameters_common"]["frames_used"],
            "window_ps": payload["parameters_common"]["window_ps"],
            "trajectory": entry["trajectory"],
            "csv": str(outputs[entry["label"]]["csv"].relative_to(root)),
            "manifest": str(sidecar.relative_to(root)),
        }
        summary_rows.append(row)

    summary_path = output_dir / "anion_orientation_matrix_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)

    manifest_path = output_dir / "anion_orientation_matrix_manifest.json"
    manifest = {
        "schema": "pap-h2.anion-orientation-matrix/v1",
        "description": (
            "Three-seed perchlorate orientational correlation at 300 and 1666 K, with a 100 ps lag "
            "window from 50 fs effective sampling, restricted to Cl-O pairs that stay bonded across "
            "each lag window."
        ),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "stride_frames": args.stride,
            "frame_fs": args.frame_fs,
            "effective_frame_fs": args.frame_fs * args.stride,
            "tau_max_frames": args.tau_max_frames,
            "bond_cutoff_a": args.bond_cutoff_a,
        },
        "summary_csv": str(summary_path.relative_to(root)),
        "runs": summary_rows,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {summary_path}")
    print(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
