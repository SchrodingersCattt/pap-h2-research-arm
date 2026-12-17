#!/usr/bin/env python3
"""Prepare candidate CP2K cells for the reaction-path work.

Two routes are offered, because they trade cost against realism:

1. ``cell``  - the crystallographic cell of the ordered experimental structure.
   It is the physically valid periodic cell (Z = 8 formula units) and the only
   route in which the periodic lattice is not a fiction.  It is also the most
   expensive one for a plane-wave NEB.
2. ``cluster`` - a charge-neutral cluster cut from a real trajectory frame
   around the reaction site.  One A-site cation (2+) plus n_K potassium cations
   and n_K + 2 perchlorate anions is neutral by construction.  It is cheap enough
   for unrestricted Kohn-Sham and for a direct transition-state search, and it
   avoids the unphysical periodic images of a small fictitious cell.

Every structure is written with its declared charge and multiplicity, the atom
ids of the source frame, and the cut radii, so a calculation can be reproduced
or rejected explicitly.  No CP2K run is performed here and no energy is
reported.

    python scripts/prepare_cp2k_structures.py --spec configs/cp2k_structures_paph2.json \
        --output-dir data/heating/ft_iter7/reacnet-si01-10fs/cp2k-structures
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _lib import reaction_paths as rp  # noqa: E402

ELEMENT_ORDER = ["H", "C", "N", "O", "Cl", "K"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def unwrap(frame: rp.Frame, indices: list[int], anchor: int) -> np.ndarray:
    """Place every selected atom in the minimum image of the anchor atom."""

    positions = frame.positions.copy()
    for index in indices:
        if index == anchor:
            continue
        shift = rp.min_image_delta(frame.positions, frame.cell, anchor, index)
        positions[index] = frame.positions[anchor] + shift
    return positions


def cluster_selection(
    frame: rp.Frame, donor: int, n_potassium: int
) -> dict[str, object]:
    """One A-site plus a neutral set of potassium and perchlorate neighbours."""

    molecule = rp.molecule_of(frame, donor)
    n_perchlorate = n_potassium + 2

    hydrogens = [i for i in molecule if frame.symbols[i] == "H" and rp.bonded(frame.positions, frame.cell, frame.symbols, donor, i)]
    donors = [donor, *hydrogens]

    perchlorate_entries = []
    for chlorine in range(frame.n_atoms):
        if frame.symbols[chlorine] != "Cl":
            continue
        group = set()
        for other in range(frame.n_atoms):
            if other == chlorine:
                continue
            if frozenset({"Cl", frame.symbols[other]}) not in rp.BOND_CUTOFFS:
                continue
            if float(np.linalg.norm(rp.min_image_delta(frame.positions, frame.cell, chlorine, other))) <= 1.85:
                group.add(other)
        if len(group) != 4:
            continue
        atoms = sorted({chlorine, *group})
        distance = min(
            float(np.linalg.norm(rp.min_image_delta(frame.positions, frame.cell, source, atom)))
            for source in donors
            for atom in atoms
        )
        perchlorate_entries.append((distance, atoms))
    perchlorate_entries.sort(key=lambda entry: entry[0])
    chosen_perchlorate = perchlorate_entries[:n_perchlorate]

    cation_centroid = frame.positions[np.asarray(molecule, dtype=int)].mean(axis=0)
    potassium_entries = []
    for index in range(frame.n_atoms):
        if frame.symbols[index] != "K":
            continue
        distance = float(
            np.linalg.norm(
                rp.min_image_delta(
                    frame.positions,
                    frame.cell,
                    0,
                    index,
                )
                + frame.positions[0]
                - cation_centroid
            )
        )
        potassium_entries.append((distance, index))
    potassium_entries.sort()
    chosen_potassium = [index for _, index in potassium_entries[:n_potassium]]

    selected = [*molecule, *chosen_potassium]
    for _, atoms in chosen_perchlorate:
        selected.extend(atoms)
    selected = sorted(set(selected))

    anchor = donor
    unwrapped = unwrap(frame, selected, anchor)
    symbols = [frame.symbols[i] for i in selected]
    charge = 2 + len(chosen_potassium) - len(chosen_perchlorate)
    return {
        "indices": selected,
        "symbols": symbols,
        "positions": unwrapped[np.asarray(selected, dtype=int)],
        "charge": charge,
        "n_potassium": len(chosen_potassium),
        "n_perchlorate": len(chosen_perchlorate),
        "perchlorate_distances_A": [round(distance, 3) for distance, _ in chosen_perchlorate],
        "source_frame_atom_ids": [int(frame.atom_ids[i]) for i in selected],
    }


def write_xyz(path: Path, symbols, positions, comment: str) -> None:
    lines = [f"{len(symbols)}", comment]
    for symbol, (x, y, z) in zip(symbols, positions):
        lines.append(f"{symbol:2s} {x:18.10f} {y:18.10f} {z:18.10f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cp2k_cluster_input(charge: int, multiplicity: int, symbols, cell: np.ndarray) -> str:
    return f"""&GLOBAL
  PROJECT  paph2-cluster
  RUN_TYPE ENERGY_FORCE
  PRINT_LEVEL LOW
&END GLOBAL

&FORCE_EVAL
  METHOD Quickstep
  &DFT
    CHARGE {charge}
    UKS T
    MULTIPLICITY {multiplicity}
    LSD
    &MGRID
      CUTOFF 400
      REL_CUTOFF 60
    &END MGRID
    &QS
      EPS_DEFAULT 1.0E-10
    &END QS
    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-6
      MAX_SCF 200
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
      ABC {cell[0]:.6f} {cell[1]:.6f} {cell[2]:.6f}
      PERIODIC NONE
    &END CELL
    &COORD
      @INCLUDE {{{{coord_file}}}}
    &END COORD
    &POISSON
      PERIODIC NONE
      PSOLVER WAVELET
    &END POISSON
  &END SUBSYS
&END FORCE_EVAL
"""


def cp2k_cell_input(charge: int, multiplicity: int) -> str:
    return f"""&GLOBAL
  PROJECT  paph2-cell
  RUN_TYPE ENERGY_FORCE
  PRINT_LEVEL LOW
&END GLOBAL

&FORCE_EVAL
  METHOD Quickstep
  &DFT
    CHARGE {charge}
    UKS T
    MULTIPLICITY {multiplicity}
    &MGRID
      CUTOFF 500
      REL_CUTOFF 60
    &END MGRID
    &QS
      EPS_DEFAULT 1.0E-10
    &END QS
    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF 1.0E-6
      MAX_SCF 200
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
      @INCLUDE cell_parameters.inc
    &END CELL
    &COORD
      @INCLUDE coord.inc
    &END COORD
  &END SUBSYS
&END FORCE_EVAL
"""


def write_cp2k_coords(path: Path, symbols, positions, wrap_cell: np.ndarray | None = None) -> None:
    lines = []
    for index, symbol in enumerate(symbols):
        position = positions[index]
        if wrap_cell is not None:
            fractional = np.linalg.solve(np.asarray(wrap_cell, dtype=float).T, position)
            fractional -= np.floor(fractional)
            position = np.asarray(wrap_cell, dtype=float).T @ fractional
        lines.append(f"  {symbol:2s} {position[0]:18.10f} {position[1]:18.10f} {position[2]:18.10f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def unit_cell_route(spec: dict, args: argparse.Namespace, records: list[dict]) -> None:
    """Expand the experimental CIF into the full periodic cell for CP2K."""

    from molcrys_kit.structures.crystal import MolecularCrystal

    source = ROOT / spec["cell_source"]
    if not source.exists():
        source = Path(spec["cell_source"])
    crystal = MolecularCrystal.from_cif(str(source))
    atoms = crystal.to_ase()
    symbols = atoms.get_chemical_symbols()
    positions = np.asarray(atoms.get_positions(), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)

    import collections

    histogram = collections.Counter(symbols)
    molecule_formulas = collections.Counter()
    for molecule in crystal.get_unwrapped_molecules():
        counts = collections.Counter(molecule.symbols)
        molecule_formulas[
            "".join(f"{element}{counts[element]}" for element in ELEMENT_ORDER if counts[element])
        ] += 1

    target = args.output_dir / "cell"
    target.mkdir(parents=True, exist_ok=True)
    (target / "ordered.cif").write_bytes(source.read_bytes())
    write_cp2k_coords(target / "coord.inc", symbols, positions, cell)
    lengths = np.linalg.norm(cell, axis=1)
    (target / "cell_parameters.inc").write_text(
        "  A %.4f\n  B %.4f\n  C %.4f\n  ALPHA 90.0\n  BETA 90.0\n  GAMMA 90.0\n"
        % tuple(float(value) for value in lengths),
        encoding="utf-8",
    )
    (target / "paph2-cell.inp").write_text(
        cp2k_cell_input(int(spec.get("cell_charge", 0)), int(spec.get("cell_multiplicity", 1))),
        encoding="utf-8",
    )
    preview = args.output_dir / "preview_cell.png"
    render(preview, symbols, positions, cell, f"experimental unit cell: {len(symbols)} atoms")

    records.append(
        {
            "route": "unit_cell",
            "name": "experimental-Pbca-Z8",
            "n_atoms_per_cell": len(symbols),
            "element_histogram": dict(histogram),
            "molecule_formulas": dict(molecule_formulas),
            "cell_vectors_A": [[round(float(v), 5) for v in row] for row in cell],
            "cell_lengths_A": [round(float(v), 5) for v in lengths],
            "formula_charge": int(spec.get("cell_charge", 0)),
            "multiplicity": int(spec.get("cell_multiplicity", 1)),
            "cif": str((target / "ordered.cif").relative_to(args.output_dir)),
            "cif_sha256": sha256(target / "ordered.cif"),
            "cp2k_input": "cell/paph2-cell.inp",
            "cp2k_coords": "cell/coord.inc",
            "cp2k_cell_parameters": "cell/cell_parameters.inc",
            "preview": str(preview.relative_to(args.output_dir)),
            "note": (
                "Physically valid periodic cell: the experimental Pbca cell expanded by symmetry "
                "to 8 formula units. This is the only periodic cell a plane-wave calculation may "
                "use, and it is the cell the DPMD supercell was built from. Charge and multiplicity "
                "are declared, not validated by an SCF."
            ),
        }
    )


def main() -> int:
    args = parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    inputs: list[dict] = []

    cell_source = ROOT / spec["cell_source"]
    if not cell_source.exists():
        cell_source = Path(spec["cell_source"])
    unit_cell_route(spec, args, records)
    inputs.append(
        {"role": "experimental_cell", "path": spec["cell_source"], "sha256": sha256(cell_source)}
    )

    if spec.get("clusters"):
        trajectory = Path(spec["trajectory"])
        if not trajectory.exists():
            trajectory = ROOT / spec["trajectory"]
        frame = rp.read_lammps_frame(trajectory, int(spec["frame_index"]))
        donor = int(spec["donor_atom"])
        cluster_dir = args.output_dir / "cluster"
        cluster_dir.mkdir(parents=True, exist_ok=True)
        for entry in spec["clusters"]:
            selection = cluster_selection(frame, donor, int(entry["n_potassium"]))
            name = entry["name"]
            xyz = cluster_dir / f"{name}.xyz"
            comment = (
                f"{spec['material']} T={spec['temperature_K']}K frame={spec['frame_index']} "
                f"charge={selection['charge']} multiplicity={entry.get('multiplicity', 1)} "
                f"n_K={selection['n_potassium']} n_ClO4={selection['n_perchlorate']}"
            )
            write_xyz(xyz, selection["symbols"], selection["positions"], comment)
            cell = np.array([40.0, 40.0, 40.0])
            input_text = cp2k_cluster_input(
                selection["charge"], int(entry.get("multiplicity", 1)), selection["symbols"], cell
            ).replace("{{coord_file}}", xyz.name)
            (cluster_dir / f"{name}.inp").write_text(input_text, encoding="utf-8")
            preview = args.output_dir / f"preview_{name}.png"
            render(
                preview,
                selection["symbols"],
                selection["positions"],
                cell,
                f"{name}: {len(selection['symbols'])} atoms, charge {selection['charge']}",
            )
            records.append(
                {
                    "route": "cluster",
                    "name": name,
                    "n_atoms": len(selection["symbols"]),
                    "formula_charge": selection["charge"],
                    "multiplicity": int(entry.get("multiplicity", 1)),
                    "n_potassium": selection["n_potassium"],
                    "n_perchlorate": selection["n_perchlorate"],
                    "perchlorate_selection_distances_A": selection["perchlorate_distances_A"],
                    "xyz": str(xyz.relative_to(args.output_dir)),
                    "xyz_sha256": sha256(xyz),
                    "cp2k_input": str((cluster_dir / f"{name}.inp").relative_to(args.output_dir)),
                    "preview": str(preview.relative_to(args.output_dir)),
                    "note": entry.get("note", ""),
                }
            )
        inputs.append(
            {
                "role": "trajectory",
                "path": spec["trajectory"],
                "sha256": sha256(trajectory),
                "frame_index": int(spec["frame_index"]),
            }
        )

    manifest = {
        "schema": "pap-h2.cp2k-structures/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "spec": {"path": str(args.spec), "sha256": sha256(args.spec)},
        "inputs": inputs,
        "supercell_relation": spec.get("supercell_relation", ""),
        "structures": records,
        "claim_boundary": (
            "Structure preparation only. No CP2K input has been executed, no SCF has converged, and "
            "no energy or barrier is reported. Charge and multiplicity are declared, not validated by "
            "an electronic-structure calculation."
        ),
    }
    atomic_json(args.output_dir / "cp2k_structures_manifest.json", manifest)
    print(json.dumps(records, indent=2)[:3000])
    return 0


def render(path: Path, symbols, positions, cell, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"H": "#D9D9D9", "C": "#3B3B3B", "N": "#3050F8", "O": "#FF3B30", "Cl": "#2FBF71", "K": "#B565D8"}
    radii = {"H": 0.30, "C": 0.52, "N": 0.54, "O": 0.54, "Cl": 0.72, "K": 0.95}
    figure = plt.figure(figsize=(6.4, 6.0))
    axes = figure.add_subplot(111, projection="3d")
    sizes = [radii.get(symbol, 0.5) ** 2 * 300 for symbol in symbols]
    face = [colors.get(symbol, "#999999") for symbol in symbols]
    axes.scatter(positions[:, 0], positions[:, 1], positions[:, 2], s=sizes, c=face, depthshade=False, edgecolors="#404040", linewidths=0.5)
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            cutoff = rp.BOND_CUTOFFS.get(frozenset({symbols[i], symbols[j]}))
            if cutoff is None:
                continue
            delta = positions[j] - positions[i]
            if float(np.linalg.norm(delta)) <= cutoff:
                axes.plot([positions[i][0], positions[j][0]], [positions[i][1], positions[j][1]], [positions[i][2], positions[j][2]], color="#9AA0A6", linewidth=0.9)
    centre = positions.mean(axis=0)
    radius = float(np.abs(positions - centre).max()) * 1.05
    axes.set_xlim(centre[0] - radius, centre[0] + radius)
    axes.set_ylim(centre[1] - radius, centre[1] + radius)
    axes.set_zlim(centre[2] - radius, centre[2] + radius)
    axes.view_init(elev=16, azim=28)
    axes.set_axis_off()
    axes.set_title(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)



if __name__ == "__main__":
    raise SystemExit(main())
