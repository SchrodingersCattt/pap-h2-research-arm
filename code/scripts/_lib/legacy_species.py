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
