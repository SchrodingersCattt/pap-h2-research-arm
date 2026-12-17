#!/usr/bin/env python3
"""Calculate DeepEMS-25 X-B collision frequency for all trajectories."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from postprocess_common import (
    csv_values,
    discover_trajectories,
    type_map,
    write_csv,
)

RADII = {"K": 1.38, "NH4": 1.40, "O": 1.40}
DEFAULT_INTERVALS = ((1, 2), (2, 4), (4, 12), (12, 28), (28, 60), (60, 124), (124, 252), (252, 508), (508, 999))


def calculate_distances(group_a, group_b):
    from MDAnalysis.lib.distances import distance_array

    return distance_array(
        group_a.positions,
        group_b.positions,
        box=group_a.universe.dimensions,
        backend="OpenMP",
    )


def identify_ammonium(universe, mapping: dict[str, int]):
    nitrogens = universe.select_atoms(f'type {mapping["N"]}')
    hydrogens = universe.select_atoms(f'type {mapping["H"]}')
    distances = calculate_distances(nitrogens, hydrogens)
    return nitrogens[np.sum(distances < 1.27, axis=1) == 4]


def collision_frequency(
    universe,
    mapping: dict[str, int],
    b_element: str,
    start: int,
    end: int,
    sampling_stride: int,
    threshold_multiplier: float,
) -> tuple[float, int, int]:
    universe.trajectory[start]
    oxygens = universe.select_atoms(f'type {mapping["O"]}')
    b_atoms = (
        identify_ammonium(universe, mapping)
        if b_element == "NH4"
        else universe.select_atoms(f'type {mapping[b_element]}')
    )
    cutoff = (RADII[b_element] + RADII["O"]) * threshold_multiplier
    simulation_time = (end - start) * universe.trajectory.dt
    previous: set[tuple[int, int]] = set()
    collision_count = 0
    for _ in universe.trajectory[start:end:sampling_stride]:
        pairs = np.argwhere(calculate_distances(oxygens, b_atoms) <= cutoff)
        current = {tuple(pair) for pair in pairs}
        collision_count += len(current - previous)
        previous = current
    frequency = collision_count / (simulation_time * len(oxygens))
    return frequency, collision_count, len(oxygens)


def process_one(payload: tuple) -> list[dict]:
    trajectory, structures_manifest, timestep_fs, dump_every, intervals, stride, multiplier = payload
    try:
        import MDAnalysis as mda
    except ImportError as error:
        raise RuntimeError("MDAnalysis is required for analyze_collisions.py") from error
    mapping = type_map(structures_manifest, trajectory.material)
    b_element = "NH4" if trajectory.material == "PAP-H4" else "K"
    dt_ps = timestep_fs * dump_every * 1.0e-3
    universe = mda.Universe(
        str(trajectory.dump),
        format="LAMMPSDUMP",
        dt=dt_ps,
        atom_style="ATOMS element id type x y z",
    )
    rows = []
    for start, end in intervals:
        if start >= len(universe.trajectory):
            continue
        end = min(end, len(universe.trajectory))
        frequency, count, n_x = collision_frequency(
            universe, mapping, b_element, start, end, stride, multiplier
        )
        rows.append(
            {
                "material": trajectory.material,
                "temperature_K": trajectory.temperature,
                "seed": trajectory.seed,
                "b_site": b_element,
                "start_frame": start,
                "end_frame": end,
                "time_ps": start * dt_ps,
                "collision_frequency_ps^-1": frequency,
                "new_collision_count": count,
                "oxygen_count": n_x,
            }
        )
    return rows


def parse_intervals(value: str | None) -> tuple[tuple[int, int], ...]:
    if not value:
        return DEFAULT_INTERVALS
    return tuple(
        tuple(map(int, interval.split(":"))) for interval in value.split(",")
    )


def plot(rows: list[dict], figures_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = pd.DataFrame(rows)
    if frame.empty:
        return
    grouped = frame.groupby(["material", "temperature_K", "time_ps"], as_index=False)["collision_frequency_ps^-1"].mean()
    fig, axis = plt.subplots(figsize=(5.5, 4.0))
    for (material, temperature), group in grouped.groupby(["material", "temperature_K"]):
        axis.plot(group["time_ps"], group["collision_frequency_ps^-1"], marker="s", label=f"{material} {temperature} K")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Time (ps)")
    axis.set_ylabel(r"C.F.$_{X-B}$ (ps$^{-1}$)")
    axis.legend(frameon=False, fontsize=7, ncols=2)
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "collisions.png", dpi=300)
    fig.savefig(figures_dir / "collisions.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runtime/heating/zero-shot")
    parser.add_argument("--structures-manifest", default="manifests/structures_manifest.yaml")
    parser.add_argument("--dump-name", default="dump_nvt_freq-100.lammpstrj")
    parser.add_argument("--materials")
    parser.add_argument("--temperatures")
    parser.add_argument("--seeds")
    parser.add_argument("--timestep-fs", type=float, default=0.1)
    parser.add_argument("--dump-every", type=int, default=100)
    parser.add_argument("--intervals", help="Comma-separated start:end frame pairs")
    parser.add_argument("--sampling-stride", type=int, default=2)
    parser.add_argument("--threshold-multiplier", type=float, default=1.2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", default="results/collisions.csv")
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()
    trajectories = discover_trajectories(
        args.runs_root,
        args.dump_name,
        csv_values(args.materials),
        csv_values(args.temperatures, int),
        csv_values(args.seeds, int),
    )
    payloads = [
        (
            trajectory, args.structures_manifest, args.timestep_fs,
            args.dump_every, parse_intervals(args.intervals),
            args.sampling_stride, args.threshold_multiplier,
        )
        for trajectory in trajectories
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(process_one, payloads):
            rows.extend(result)
    write_csv(
        args.output,
        rows,
        [
            "material", "temperature_K", "seed", "b_site", "start_frame",
            "end_frame", "time_ps", "collision_frequency_ps^-1",
            "new_collision_count", "oxygen_count",
        ],
    )
    plot(rows, Path(args.figures_dir))


if __name__ == "__main__":
    main()

