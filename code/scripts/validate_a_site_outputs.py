#!/usr/bin/env python3
"""Validate completeness and invariants of the production A-site analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


MATERIALS = {"DAP-2", "PAP-2", "PAP-H2", "PAP-H4"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--expected-seeds", type=int, default=3)
    parser.add_argument("--production-ps", type=float, default=200.0)
    parser.add_argument("--analysis-interval-fs", type=float, default=100.0)
    parser.add_argument(
        "--sampling-intervals-fs",
        nargs="+",
        type=float,
        default=[10.0, 20.0, 50.0, 100.0],
    )
    parser.add_argument("--max-lag-ps", type=float, default=50.0)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--equilibration-blocks", type=int, default=4)
    parser.add_argument("--require-integrated", action="store_true")
    return parser.parse_args()


def load(results: Path, name: str) -> pd.DataFrame:
    frame = pd.read_csv(results / name)
    observed = set(frame["material"].unique())
    if observed != MATERIALS:
        raise ValueError(f"{name}: materials {observed} != {MATERIALS}")
    return frame


def main() -> None:
    args = parse_args()
    results = Path(args.results_dir)
    static = load(results, "a_site_static.csv")
    frames = load(results, "a_site_npt_frames.csv")
    summary = load(results, "a_site_npt_summary.csv")
    contacts = load(results, "a_site_contacts.csv")
    bonds = load(results, "a_site_bond_geometry.csv")
    rotation = load(results, "a_site_rotation.csv")
    sampling = load(results, "a_site_sampling_convergence.csv")
    blocks = load(results, "a_site_block_convergence.csv")
    equilibration = load(results, "a_site_equilibration.csv")

    if len(static) != len(MATERIALS) or len(summary) != len(MATERIALS):
        raise ValueError("static and summary tables must contain one row per material")
    expected_frames_per_seed = (
        int(round(args.production_ps * 1000.0 / args.analysis_interval_fs)) + 1
    )
    expected_frames = len(MATERIALS) * args.expected_seeds * expected_frames_per_seed
    if len(frames) != expected_frames:
        raise ValueError(f"expected {expected_frames} descriptor frames, found {len(frames)}")
    frame_counts = frames.groupby(["material", "seed"]).size()
    if not np.all(frame_counts.to_numpy() == expected_frames_per_seed):
        raise ValueError(f"unequal frame counts: {frame_counts.to_dict()}")

    intervals = sorted(float(value) for value in args.sampling_intervals_fs)
    if sorted(rotation["sampling_interval_fs"].unique()) != intervals:
        raise ValueError("rotation sampling interval coverage is incomplete")
    for interval in intervals:
        expected_lags = int(round(args.max_lag_ps * 1000.0 / interval)) + 1
        counts = (
            rotation[np.isclose(rotation["sampling_interval_fs"], interval)]
            .groupby(["material", "seed"])
            .size()
        )
        if len(counts) != len(MATERIALS) * args.expected_seeds:
            raise ValueError(f"{interval:g} fs rotation replica coverage is incomplete")
        if not np.all(counts.to_numpy() == expected_lags):
            raise ValueError(
                f"{interval:g} fs rotation count differs from {expected_lags}"
            )
    c2_zero = rotation[np.isclose(rotation["lag_ps"], 0.0)]["c2"]
    if not np.allclose(c2_zero, 1.0, atol=1e-10):
        raise ValueError("C2(0) is not one")
    if not rotation["c2"].between(-0.5, 1.0 + 1e-10).all():
        raise ValueError("C2 lies outside its mathematical range")

    expected_sampling = (
        len(MATERIALS) * args.expected_seeds * len(args.sampling_intervals_fs)
    )
    if len(sampling) != expected_sampling:
        raise ValueError(
            f"expected {expected_sampling} sampling rows, found {len(sampling)}"
        )
    expected_blocks = len(MATERIALS) * args.expected_seeds * args.blocks
    if len(blocks) != expected_blocks:
        raise ValueError(f"expected {expected_blocks} blocks, found {len(blocks)}")
    expected_equilibration = (
        len(MATERIALS)
        * args.expected_seeds
        * (args.equilibration_blocks + 1)
    )
    if len(equilibration) != expected_equilibration:
        raise ValueError(
            f"expected {expected_equilibration} thermo windows, "
            f"found {len(equilibration)}"
        )
    phase_counts = set(equilibration["phase"])
    if phase_counts != {"equilibration", "production_reference"}:
        raise ValueError(f"unexpected thermo phases: {phase_counts}")

    if not frames["cage_d13_minus_d12_A"].gt(0).all():
        raise ValueError("nearest-12 shell is not separated from d13 in every frame")
    if not frames["cage_cn_mean"].between(0, 30).all():
        raise ValueError("hard-cutoff coordination diagnostic is outside bounds")
    if contacts.empty or bonds.empty:
        raise ValueError("contact or bond analysis is empty")

    validation = json.loads(
        (results / "a_site_polyhedra_validation.json").read_text()
    )
    records = validation["records"]
    expected_records = len(MATERIALS) * args.expected_seeds
    if len(records) != expected_records:
        raise ValueError(f"expected {expected_records} CShM records, found {len(records)}")
    if {record["material"] for record in records} != MATERIALS:
        raise ValueError("CShM material coverage is incomplete")
    for record in records:
        if record["selected_neighbor_count"] != 12:
            raise ValueError("polyhedron record does not contain 12 selected neighbors")
        if len(record["selected_neighbor_distances_A"]) != 12:
            raise ValueError("polyhedron distance inventory is incomplete")
        if record["convex_hull_volume_A3"] <= 0:
            raise ValueError("polyhedron convex hull has non-positive volume")

    if args.require_integrated:
        integrated = load(results, "a_site_integrated.csv")
        if integrated.isna().all(axis=None):
            raise ValueError("integrated A-site table is empty")

    print(
        f"validated {len(frames)} descriptor frames, {len(rotation)} C2 rows, "
        f"{len(blocks)} blocks, {len(equilibration)} thermo windows, "
        f"and {len(records)} representative A--X12 polyhedra"
    )


if __name__ == "__main__":
    main()
