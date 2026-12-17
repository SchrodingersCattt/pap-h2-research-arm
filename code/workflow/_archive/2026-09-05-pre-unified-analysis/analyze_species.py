#!/usr/bin/env python3
"""Summarize ReacNet .species time series in the DeepEMS-25 convention."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from postprocess_common import (
    csv_values,
    discover_trajectories,
    load_yaml,
    read_species,
    write_csv,
)


def formula_counts(smiles: str) -> Counter:
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles, sanitize=False)
    if molecule is None:
        return Counter()
    return Counter(atom.GetSymbol() for atom in molecule.GetAtoms())


def role_for(smiles: str, parent_formula: dict) -> str:
    counts = formula_counts(smiles)
    if counts == Counter(parent_formula):
        return "parent_A"
    if counts == Counter({"Cl": 1, "O": 4}):
        return "perchlorate_X"
    if counts == Counter({"N": 1, "H": 4}):
        return "ammonium_B"
    return "other"


def initial_role_map(species: dict[str, np.ndarray], parent_formula: dict) -> dict[str, str]:
    """Identify required species by their exact identity in the initial frame."""
    roles = {}
    for smiles, values in species.items():
        if len(values) and values[0] > 0:
            role = role_for(smiles, parent_formula)
            if role != "other":
                roles[smiles] = role
    return roles


def select_species(
    species: dict[str, np.ndarray], parent_formula: dict, top_species: int
) -> tuple[list[str], dict[str, str]]:
    """Keep initial reactants plus the most abundant remaining species."""
    roles = initial_role_map(species, parent_formula)
    ranked = sorted(
        species,
        key=lambda key: np.trapezoid(species[key]),
        reverse=True,
    )
    required = [smiles for smiles in ranked if smiles in roles]
    remaining = [smiles for smiles in ranked if smiles not in roles][:top_species]
    return required + remaining, roles


def plot_parent(rows: list[dict], figures_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    data = pd.DataFrame(rows)
    data = data[data["role"].isin(["parent_A", "perchlorate_X", "ammonium_B"])]
    if data.empty:
        return
    figures_dir.mkdir(parents=True, exist_ok=True)
    roles = ["parent_A", "perchlorate_X", "ammonium_B"]
    present = [role for role in roles if role in set(data["role"])]
    fig, axes = plt.subplots(1, len(present), figsize=(4.0 * len(present), 3.2), squeeze=False)
    for axis, role in zip(axes[0], present):
        subset = data[data["role"] == role]
        grouped = (
            subset.groupby(["material", "temperature_K", "time_ps"], as_index=False)["count"]
            .mean()
        )
        for (material, temperature), group in grouped.groupby(["material", "temperature_K"]):
            axis.plot(group["time_ps"], group["count"], label=f"{material} {temperature} K")
        axis.set_xscale("log")
        axis.set_xlabel("Time (ps)")
        axis.set_ylabel("Count")
        axis.set_title(role.replace("_", " "))
    axes[0, -1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(figures_dir / "species.png", dpi=300)
    fig.savefig(figures_dir / "species.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", default="runtime/heating/zero-shot")
    parser.add_argument("--config", default="configs/postprocess.yaml")
    parser.add_argument("--dump-name", default="dump_nvt_freq-100.lammpstrj")
    parser.add_argument("--sidecar-suffix", default="")
    parser.add_argument("--materials")
    parser.add_argument("--temperatures")
    parser.add_argument("--seeds")
    parser.add_argument("--timestep-fs", type=float, default=0.1)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--top-species", type=int, default=50)
    parser.add_argument("--output", default="results/species_counts.csv")
    parser.add_argument("--summary-output", default="results/species_summary.csv")
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()
    config = load_yaml(args.config)
    rows = []
    summaries = []
    for trajectory in discover_trajectories(
        args.runs_root,
        args.dump_name,
        csv_values(args.materials),
        csv_values(args.temperatures, int),
        csv_values(args.seeds, int),
    ):
        species_path = Path(f"{trajectory.dump}{args.sidecar_suffix}.species")
        if not species_path.exists():
            continue
        steps, species = read_species(species_path)
        times = (steps - steps[0]) * args.timestep_fs * 1.0e-3
        parent_formula = config["materials"][trajectory.material]["parent_formula"]
        ranking, initial_roles = select_species(
            species, parent_formula, args.top_species
        )
        for smiles in ranking:
            counts = species[smiles]
            role = initial_roles.get(smiles, "other")
            summaries.append(
                {
                    "material": trajectory.material,
                    "temperature_K": trajectory.temperature,
                    "seed": trajectory.seed,
                    "smiles": smiles,
                    "role": role,
                    "initial_count": int(counts[0]),
                    "maximum_count": int(counts.max()),
                    "terminal_count": int(counts[-1]),
                    "step_integral": float(np.trapezoid(counts, steps)),
                }
            )
            for index in range(0, len(steps), args.frame_stride):
                rows.append(
                    {
                        "material": trajectory.material,
                        "temperature_K": trajectory.temperature,
                        "seed": trajectory.seed,
                        "frame": index,
                        "step": int(steps[index]),
                        "time_ps": float(times[index]),
                        "smiles": smiles,
                        "role": role,
                        "count": int(counts[index]),
                    }
                )
    fields = ["material", "temperature_K", "seed", "frame", "step", "time_ps", "smiles", "role", "count"]
    write_csv(args.output, rows, fields)
    write_csv(
        args.summary_output,
        summaries,
        ["material", "temperature_K", "seed", "smiles", "role", "initial_count", "maximum_count", "terminal_count", "step_integral"],
    )
    plot_parent(rows, Path(args.figures_dir))


if __name__ == "__main__":
    main()

