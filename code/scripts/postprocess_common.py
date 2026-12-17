#!/usr/bin/env python3
"""Shared DeepEMS-25-compatible post-processing helpers."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import ase.geometry
import ase.units
import numpy as np
import yaml


@dataclass(frozen=True)
class Trajectory:
    material: str
    temperature: int
    seed: int
    directory: Path
    dump: Path


def csv_values(value: str | None, cast=str) -> set | None:
    if not value:
        return None
    return {cast(item.strip()) for item in value.split(",") if item.strip()}


def discover_trajectories(
    runs_root: str | Path,
    dump_name: str = "dump_nvt_freq-100.lammpstrj",
    materials: set[str] | None = None,
    temperatures: set[int] | None = None,
    seeds: set[int] | None = None,
    require_dump: bool = True,
) -> list[Trajectory]:
    """Discover runs/MATERIAL/T####/seed-######## trajectories."""
    root = Path(runs_root)
    trajectories: list[Trajectory] = []
    for material_dir in sorted(root.iterdir() if root.exists() else []):
        if not material_dir.is_dir():
            continue
        if materials is not None and material_dir.name not in materials:
            continue
        for temperature_dir in sorted(material_dir.glob("T*")):
            try:
                temperature = int(temperature_dir.name[1:])
            except ValueError:
                continue
            if temperatures is not None and temperature not in temperatures:
                continue
            for seed_dir in sorted(temperature_dir.glob("seed-*")):
                try:
                    seed = int(seed_dir.name.split("-", 1)[1])
                except (IndexError, ValueError):
                    continue
                if seeds is not None and seed not in seeds:
                    continue
                dump = seed_dir / dump_name
                if require_dump and not dump.exists():
                    continue
                trajectories.append(
                    Trajectory(
                        material_dir.name, temperature, seed, seed_dir, dump
                    )
                )
    return trajectories


def load_yaml(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def type_names(structures_manifest: str | Path, material: str) -> list[str]:
    """Read MolCrysKit's compact LAMMPS type-to-element mapping."""
    manifest = load_yaml(structures_manifest)
    return list(manifest["materials"][material]["elements_by_lammps_type"])


def type_map(structures_manifest: str | Path, material: str) -> dict[str, int]:
    return {
        element: index
        for index, element in enumerate(type_names(structures_manifest, material), 1)
    }


def read_species(specfile: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read ReacNetGenerator .species output as in DeepEMS-25."""
    lines = Path(specfile).read_text(encoding="utf-8").splitlines()
    steps = np.empty(len(lines), dtype=int)
    species: dict[str, np.ndarray] = {}
    for index, line in enumerate(lines):
        fields = line.split()
        if len(fields) < 2:
            raise ValueError(f"Malformed species line {index + 1}: {line!r}")
        steps[index] = int(fields[1].strip(":"))
        for smiles, count in zip(fields[2::2], fields[3::2]):
            species.setdefault(smiles, np.zeros(len(lines), dtype=int))[index] = int(
                count
            )
    return steps, species


def read_reactions(reacfile: str | Path) -> list[tuple[int, Counter, str]]:
    """Read .reactionabcd with the DeepEMS-25 convention."""
    reactions = []
    for line in Path(reacfile).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        reaction = fields[1]
        reactants = Counter(split_reaction_side(reaction.split("->", 1)[0]))
        reactions.append((int(fields[0]), reactants, reaction))
    return reactions


def get_cell(dump_file: str | Path) -> np.ndarray:
    """Read the first orthogonal or restricted-triclinic LAMMPS box."""
    with Path(dump_file).open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("ITEM: BOX BOUNDS"):
                bounds = [list(map(float, next(handle).split())) for _ in range(3)]
                break
        else:
            raise ValueError(f"BOX BOUNDS not found in {dump_file}")
    if all(len(row) == 2 for row in bounds):
        (xlo, xhi), (ylo, yhi), (zlo, zhi) = bounds
        xy = xz = yz = 0.0
    elif all(len(row) >= 3 for row in bounds):
        xlo_b, xhi_b, xy = bounds[0][:3]
        ylo_b, yhi_b, xz = bounds[1][:3]
        zlo, zhi, yz = bounds[2][:3]
        xlo = xlo_b - min(0.0, xy, xz, xy + xz)
        xhi = xhi_b - max(0.0, xy, xz, xy + xz)
        ylo = ylo_b - min(0.0, yz)
        yhi = yhi_b - max(0.0, yz)
    else:
        raise ValueError(f"Unsupported BOX BOUNDS in {dump_file}")
    return np.array(
        [[xhi - xlo, 0.0, 0.0], [xy, yhi - ylo, 0.0], [xz, yz, zhi - zlo]]
    )


def calculate_rate(
    specfile: str | Path,
    reacfile: str | Path,
    cell: np.ndarray,
    timestep_fs: float,
    max_stat: int = 10,
) -> dict[str, tuple[float, int]]:
    """Apply the unchanged DeepEMS-25 elementary-rate expression."""
    steps, species = read_species(specfile)
    if len(steps) < 2:
        raise ValueError(f"At least two species frames are required: {specfile}")
    time_interval_s = (steps[1] - steps[0]) * timestep_fs * 1.0e-15
    volume_times_na = (
        ase.geometry.Cell(cell).volume * 1.0e-24 * ase.units.mol
    )
    rates: dict[str, tuple[float, int]] = {}
    for occurrence, reactants, reaction in read_reactions(reacfile):
        if occurrence <= max_stat or any(key not in species for key in reactants):
            continue
        counts = np.array([species[key] for key in reactants])
        powers = np.array(list(reactants.values()))[:, None]
        concentration_product = np.prod(
            np.power(counts / volume_times_na, powers), axis=0
        )
        denominator = (
            volume_times_na * time_interval_s * np.sum(concentration_product)
        )
        if denominator > 0:
            rates[reaction] = (occurrence / denominator, occurrence)
    return rates


def split_reaction_side(side: str) -> list[str]:
    """Split '+' separators without splitting formal charges in brackets."""
    pieces: list[str] = []
    start = depth = 0
    for index, character in enumerate(side):
        if character == "[":
            depth += 1
        elif character == "]":
            depth -= 1
        elif character == "+" and depth == 0:
            pieces.append(side[start:index])
            start = index + 1
    pieces.append(side[start:])
    return [piece for piece in pieces if piece]


def reaction_molecularity(reaction: str) -> int:
    return len(split_reaction_side(reaction.split("->", 1)[0]))


def rate_unit(molecularity: int) -> str:
    if molecularity == 1:
        return "s^-1"
    power = molecularity - 1
    return f"cm^{3 * power} mol^-{power} s^-1"


def write_csv(path: str | Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

