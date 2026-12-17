#!/usr/bin/env python3
"""Count small products with the unchanged DeepEMS-25 distance rules."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from postprocess_common import (
    csv_values,
    discover_trajectories,
    load_yaml,
    type_map,
    write_csv,
)

PRODUCTS = (
    "water", "hcl", "ammonia", "ammonium", "perchlorate",
    "nitrogen", "carbon_dioxide", "carbon_monoxide",
)


def distances(group_a, group_b):
    from MDAnalysis.lib.distances import distance_array

    return distance_array(
        group_a.positions,
        group_b.positions,
        box=group_a.universe.dimensions,
        backend="OpenMP",
    )


def count_products(universe, mapping: dict[str, int], stride: int, thresholds: dict) -> list[dict]:
    oxygen = universe.select_atoms(f'type {mapping["O"]}')
    hydrogen = universe.select_atoms(f'type {mapping["H"]}')
    chlorine = universe.select_atoms(f'type {mapping["Cl"]}')
    nitrogen = universe.select_atoms(f'type {mapping["N"]}')
    carbon = universe.select_atoms(f'type {mapping["C"]}')
    rows = []
    for frame in universe.trajectory[::stride]:
        oh = distances(oxygen, hydrogen)
        nh = distances(nitrogen, hydrogen)
        clh = distances(chlorine, hydrogen)
        clo = distances(chlorine, oxygen)
        co = distances(carbon, oxygen)
        cc = distances(carbon, carbon)
        ch = distances(carbon, hydrogen)
        nn = distances(nitrogen, nitrogen)
        water = int(np.sum(np.sum(oh < thresholds["O_H"], axis=1) == 2))
        hcl = int(np.sum(np.sum(clh < thresholds["Cl_H"], axis=1) == 1))
        ammonium = int(np.sum(np.sum(nh < thresholds["N_H"], axis=1) == 4))
        ammonia = int(np.sum(np.sum(nh < thresholds["N_H"], axis=1) == 3))
        perchlorate = int(np.sum(np.sum(clo < thresholds["Cl_O"], axis=1) == 4))
        n2 = int(
            np.sum(
                np.sum(
                    (nn < thresholds["N_N_max"]) & (nn > thresholds["N_N_min"]),
                    axis=1,
                )
                == 1
            )
            // 2
        )
        width = min(co.shape[1], cc.shape[1], ch.shape[1])
        co = co[:, :width]
        cc = cc[:, :width]
        ch = ch[:, :width]
        co2 = int(
            np.sum(
                np.sum(
                    (co < thresholds["C_O_CO2"])
                    & (cc > thresholds["C_C_min"])
                    & (ch > thresholds["C_H_min"]),
                    axis=1,
                )
                == 2
            )
        )
        carbon_monoxide = int(
            np.sum(
                np.sum(
                    (co < thresholds["C_O_CO"])
                    & (cc > thresholds["C_C_min"])
                    & (ch > thresholds["C_H_min"]),
                    axis=1,
                )
                == 1
            )
        )
        rows.append(
            {
                "frame": int(frame.frame),
                "water": water,
                "hcl": hcl,
                "ammonia": ammonia,
                "ammonium": ammonium,
                "perchlorate": perchlorate,
                "nitrogen": n2,
                "carbon_dioxide": co2,
                "carbon_monoxide": carbon_monoxide,
            }
        )
    return rows


def plot(rows: list[dict], figures_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = pd.DataFrame(rows)
    if frame.empty:
        return
    labels = {
        "water": "Water",
        "hcl": "Hydrogen chloride",
        "ammonia": "Ammonia",
        "ammonium": "Ammonium",
        "perchlorate": "Perchlorate",
        "nitrogen": "Nitrogen",
        "carbon_dioxide": "Carbon dioxide",
        "carbon_monoxide": "Carbon monoxide",
    }
    grouped = frame.groupby(["material", "temperature_K", "time_ps"], as_index=False)[list(PRODUCTS)].mean()
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), squeeze=False)
    for axis, product_name in zip(axes.flat, PRODUCTS):
        for (material, temperature), group in grouped.groupby(["material", "temperature_K"]):
            axis.plot(group["time_ps"], group[product_name], label=f"{material} {temperature} K")
        axis.set_xscale("log")
        axis.set_xlim(1.0e-1, 1.0e2)
        axis.set_title(labels[product_name])
        axis.set_xlabel("Time (ps)")
        axis.set_ylabel("Count")
    axes.flat[-1].legend(frameon=False, fontsize=6, ncols=2)
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "products.png", dpi=300)
    fig.savefig(figures_dir / "products.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runtime/heating/zero-shot")
    parser.add_argument("--config", default="configs/postprocess.yaml")
    parser.add_argument("--structures-manifest", default="manifests/structures_manifest.yaml")
    parser.add_argument("--dump-name", default="dump_nvt_freq-100.lammpstrj")
    parser.add_argument("--materials")
    parser.add_argument("--temperatures")
    parser.add_argument("--seeds")
    parser.add_argument("--timestep-fs", type=float, default=0.1)
    parser.add_argument("--dump-every", type=int, default=100)
    parser.add_argument("--frame-stride", type=int, default=10)
    parser.add_argument("--output", default="results/products.csv")
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()
    try:
        import MDAnalysis as mda
    except ImportError as error:
        raise SystemExit("MDAnalysis is required for analyze_products.py") from error
    config = load_yaml(args.config)
    thresholds = config["species"]["thresholds_A"]
    dt_ps = args.timestep_fs * args.dump_every * 1.0e-3
    rows = []
    for trajectory in discover_trajectories(
        args.runs_root,
        args.dump_name,
        csv_values(args.materials),
        csv_values(args.temperatures, int),
        csv_values(args.seeds, int),
    ):
        universe = mda.Universe(
            str(trajectory.dump),
            format="LAMMPSDUMP",
            dt=dt_ps,
            atom_style="ATOMS element id type x y z",
        )
        for row in count_products(
            universe,
            type_map(args.structures_manifest, trajectory.material),
            args.frame_stride,
            thresholds,
        ):
            row.update(
                {
                    "material": trajectory.material,
                    "temperature_K": trajectory.temperature,
                    "seed": trajectory.seed,
                    "time_ps": row["frame"] * dt_ps,
                }
            )
            rows.append(row)
    fields = ["material", "temperature_K", "seed", "frame", "time_ps", *PRODUCTS]
    write_csv(args.output, rows, fields)
    plot(rows, Path(args.figures_dir))


if __name__ == "__main__":
    main()

