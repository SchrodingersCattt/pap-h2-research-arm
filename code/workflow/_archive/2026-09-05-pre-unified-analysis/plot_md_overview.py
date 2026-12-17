#!/usr/bin/env python3
"""Plot an immediate 60-trajectory MD quality overview from LAMMPS thermo logs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from postprocess_common import csv_values, discover_trajectories, write_csv

THERMO_COLUMNS = (
    "step", "atoms", "temperature_K", "potential_energy_eV",
    "kinetic_energy_eV", "total_energy_eV", "pressure_bar",
    "volume_A3", "density_g_cm3", "maximum_force_eV_A",
)


def last_thermo_block(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    headers = [
        index
        for index, line in enumerate(lines)
        if re.match(r"^\s*Step\s+Atoms\s+Temp\s+PotEng", line)
    ]
    if not headers:
        return []
    rows = []
    for line in lines[headers[-1] + 1 :]:
        fields = line.split()
        if len(fields) != len(THERMO_COLUMNS) or not fields[0].isdigit():
            if rows:
                break
            continue
        try:
            values = list(map(float, fields))
        except ValueError:
            continue
        rows.append(dict(zip(THERMO_COLUMNS, values)))
    return rows


def plot(rows: list[dict], figures_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = pd.DataFrame(rows)
    materials = ["DAP-2", "PAP-H2", "PAP-2", "PAP-H4"]
    temperatures = sorted(frame["target_temperature_K"].unique())
    colors = dict(zip(temperatures, plt.cm.plasma_r([0.05, 0.28, 0.50, 0.72, 0.94])))
    fig, axes = plt.subplots(len(materials), 2, figsize=(9, 10), sharex=True)
    for row_index, material in enumerate(materials):
        subset = frame[frame["material"] == material].copy()
        subset["potential_energy_per_atom_eV"] = (
            subset["potential_energy_eV"] / subset["atoms"]
        )
        subset["potential_energy_change_eV_atom"] = subset.groupby(
            ["target_temperature_K", "seed"]
        )["potential_energy_per_atom_eV"].transform(lambda values: values - values.iloc[0])
        for target, group in subset.groupby("target_temperature_K"):
            averaged = group.groupby("time_ps").agg(
                temperature_mean=("temperature_K", "mean"),
                temperature_std=("temperature_K", "std"),
                energy_mean=("potential_energy_change_eV_atom", "mean"),
                energy_std=("potential_energy_change_eV_atom", "std"),
            )
            time = averaged.index.to_numpy()
            color = colors[target]
            axes[row_index, 0].plot(time, averaged["temperature_mean"], color=color, label=f"{int(target)} K")
            axes[row_index, 0].fill_between(
                time,
                averaged["temperature_mean"] - averaged["temperature_std"].fillna(0),
                averaged["temperature_mean"] + averaged["temperature_std"].fillna(0),
                color=color,
                alpha=0.12,
                linewidth=0,
            )
            axes[row_index, 1].plot(time, averaged["energy_mean"], color=color)
            axes[row_index, 1].fill_between(
                time,
                averaged["energy_mean"] - averaged["energy_std"].fillna(0),
                averaged["energy_mean"] + averaged["energy_std"].fillna(0),
                color=color,
                alpha=0.12,
                linewidth=0,
            )
        axes[row_index, 0].text(
            0.02, 0.95, material, transform=axes[row_index, 0].transAxes,
            ha="left", va="top", fontweight="bold",
        )
        axes[row_index, 0].set_ylabel("Temperature (K)")
        axes[row_index, 1].set_ylabel(r"$\Delta E_{pot}$ (eV atom$^{-1}$)")
    axes[0, 0].legend(frameon=False, ncols=3, fontsize=8)
    axes[-1, 0].set_xlabel("Time (ps)")
    axes[-1, 1].set_xlabel("Time (ps)")
    axes[0, 0].set_title("NVT temperature")
    axes[0, 1].set_title("Potential-energy change")
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "md_overview.png", dpi=300)
    fig.savefig(figures_dir / "md_overview.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runtime/heating/zero-shot")
    parser.add_argument("--materials")
    parser.add_argument("--temperatures")
    parser.add_argument("--seeds")
    parser.add_argument("--timestep-fs", type=float, default=0.1)
    parser.add_argument("--log-name", default="log.lammps")
    parser.add_argument("--output", default="results/thermo_timeseries.csv")
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()
    rows = []
    for trajectory in discover_trajectories(
        args.runs_root,
        materials=csv_values(args.materials),
        temperatures=csv_values(args.temperatures, int),
        seeds=csv_values(args.seeds, int),
        require_dump=False,
    ):
        log_path = trajectory.directory / args.log_name
        if not log_path.exists():
            continue
        for thermo in last_thermo_block(log_path):
            thermo.update(
                {
                    "material": trajectory.material,
                    "target_temperature_K": trajectory.temperature,
                    "seed": trajectory.seed,
                    "time_ps": thermo["step"] * args.timestep_fs * 1.0e-3,
                }
            )
            rows.append(thermo)
    fields = [
        "material", "target_temperature_K", "seed", "time_ps", *THERMO_COLUMNS
    ]
    write_csv(args.output, rows, fields)
    plot(rows, Path(args.figures_dir))


if __name__ == "__main__":
    main()

