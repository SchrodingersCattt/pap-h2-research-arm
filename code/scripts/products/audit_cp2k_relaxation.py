#!/usr/bin/env python3
"""Audit atom-mapped distances and convergence in a fixed-cell CP2K relaxation.

The CP2K XYZ trajectory has no cell. The explicit reference supplies the fixed
cell and atom order. Same-element atom identity is inherited, not independently
proved. Distances and plane heights are geometry descriptors, not bond orders,
electronic states, barriers, or transition-state assignments.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io import read, write

HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM = 51.4220674763


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--cp2k-output", type=Path, required=True)
    parser.add_argument("--restart", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--pair", nargs=3, action="append", default=[], metavar=("NAME", "I", "J"))
    parser.add_argument(
        "--plane", nargs=5, action="append", default=[],
        metavar=("NAME", "POINT", "A", "B", "C"),
    )
    parser.add_argument("--difference", nargs=3, action="append", default=[], metavar=("NAME", "LEFT", "RIGHT"))
    return parser.parse_args()


def restart_coordinates(path: Path) -> tuple[list[str], np.ndarray]:
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"(?ms)^\s*&COORD\s*\n(.*?)^\s*&END COORD\s*$", text)
    if match is None:
        raise ValueError(f"no COORD block found in {path}")
    symbols, positions = [], []
    for line in match.group(1).splitlines():
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"invalid coordinate row: {line}")
        symbols.append(fields[0])
        positions.append([float(x.replace("D", "E")) for x in fields[1:4]])
    return symbols, np.asarray(positions, dtype=float)


def last_force_block(text: str, n_atoms: int) -> tuple[np.ndarray, list[str]]:
    blocks = list(re.finditer(r"ATOMIC FORCES in \[a\.u\.\]", text))
    if not blocks:
        raise ValueError("CP2K output has no atomic-force block")
    lines = text[blocks[-1].end():].splitlines()
    forces, symbols = [], []
    for line in lines:
        fields = line.split()
        if len(fields) == 6 and fields[0].isdigit() and fields[1].isdigit():
            if int(fields[0]) != len(forces) + 1:
                raise ValueError("atomic-force order is not consecutive")
            symbols.append(fields[2])
            forces.append([float(x) for x in fields[3:6]])
            if len(forces) == n_atoms:
                break
    if len(forces) != n_atoms:
        raise ValueError(f"last force block has {len(forces)} of {n_atoms} atoms")
    return np.asarray(forces) * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM, symbols


def signed_height(atoms, point: int, a: int, b: int, c: int) -> float:
    origin = atoms.positions[point]
    vectors, _ = find_mic(atoms.positions[[a, b, c]] - origin, atoms.cell, atoms.pbc)
    normal = np.cross(vectors[1] - vectors[0], vectors[2] - vectors[0])
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        raise ValueError("plane is degenerate")
    return float(np.dot(-vectors[0], normal / norm))


def main() -> int:
    args = parse_args()
    reference = read(args.reference)
    frames = read(args.trajectory, index=":")
    if not frames:
        raise SystemExit("empty CP2K trajectory")
    symbols = reference.get_chemical_symbols()
    if not np.all(reference.pbc):
        raise SystemExit("the reference must have three-dimensional periodicity")
    pairs = [(name, int(i), int(j)) for name, i, j in args.pair]
    planes = [(name, *map(int, (point, a, b, c))) for name, point, a, b, c in args.plane]
    if len({x[0] for x in pairs + planes}) != len(pairs) + len(planes):
        raise SystemExit("measurement names must be unique")
    indices = [i for _, *values in pairs + planes for i in values]
    if any(i < 0 or i >= len(reference) for i in indices):
        raise SystemExit("measurement atom index is outside the reference")
    rows = []
    for index, atoms in enumerate(frames):
        if atoms.get_chemical_symbols() != symbols or not np.isfinite(atoms.positions).all():
            raise SystemExit(f"trajectory frame {index} has mismatched elements or non-finite coordinates")
        atoms.set_cell(reference.cell)
        atoms.set_pbc(reference.pbc)
        row = {"frame": index}
        for name, i, j in pairs:
            row[name] = float(atoms.get_distance(i, j, mic=True))
        for name, point, a, b, c in planes:
            row[name] = signed_height(atoms, point, a, b, c)
        for name, left, right in args.difference:
            row[name] = row[left] - row[right]
        rows.append(row)

    restart_symbols, restart_positions = restart_coordinates(args.restart)
    if restart_symbols != symbols:
        raise SystemExit("CP2K restart element order differs from the reference")
    restart_delta, _ = find_mic(restart_positions - frames[-1].positions, reference.cell, reference.pbc)
    restart_max_error = float(np.linalg.norm(restart_delta, axis=1).max())
    if restart_max_error > 1e-6:
        raise SystemExit(f"last trajectory and restart coordinates differ by {restart_max_error} A")

    output_text = args.cp2k_output.read_text(encoding="utf-8", errors="replace")
    forces, force_symbols = last_force_block(output_text, len(reference))
    if force_symbols != symbols:
        raise SystemExit("CP2K force order differs from the reference")
    previous_shift = None
    if len(frames) > 1:
        shift, _ = find_mic(frames[-1].positions - frames[-2].positions, reference.cell, reference.pbc)
        previous_shift = float(np.linalg.norm(shift, axis=1).max())
    gradients = re.findall(r"Max\. gradient\s*=\s*([0-9.Ee+-]+)", output_text)
    energies = re.findall(r"ENERGY\| Total FORCE_EVAL \( QS \) energy \[a\.u\.\]:\s*([0-9.Ee+-]+)", output_text)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    final_path = args.output_dir / "final.extxyz"
    write(final_path, frames[-1], format="extxyz")
    csv_path = args.output_dir / "geometry_by_optimization_step.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "schema": "pap-h2.cp2k-geometry-audit/v1",
        "job_id": args.job_id,
        "inputs": [
            {"role": role, "path": str(path), "sha256": sha256(path)}
            for role, path in [("reference", args.reference), ("trajectory", args.trajectory),
                               ("cp2k_output", args.cp2k_output), ("restart", args.restart)]
        ],
        "settings": {"n_atoms": len(reference), "pbc": list(map(bool, reference.pbc)),
                     "cell_A": np.asarray(reference.cell).tolist(), "pairs_zero_based": pairs,
                     "planes_zero_based": planes, "differences": args.difference},
        "mapping_limit": "Element order is checked against the input; independent same-element atom IDs are unavailable.",
        "n_frames": len(frames),
        "geometry_optimization_completed": "GEOMETRY OPTIMIZATION COMPLETED" in output_text,
        "last_reported_energy_hartree": float(energies[-1]) if energies else None,
        "last_reported_max_gradient_hartree_per_bohr": float(gradients[-1]) if gradients else None,
        "last_printed_force_max_atom_norm_eV_per_A": float(np.linalg.norm(forces, axis=1).max()),
        "last_printed_force_max_component_eV_per_A": float(np.abs(forces).max()),
        "force_note": "The last printed force block belongs to the last optimization step; the final energy is re-evaluated afterwards. Last-frame displacement from the preceding frame is reported separately.",
        "last_frame_max_shift_from_previous_A": previous_shift,
        "restart_vs_last_frame_max_mic_error_A": restart_max_error,
        "first": rows[0], "last": rows[-1],
        "outputs": [{"path": str(p), "sha256": sha256(p)} for p in (final_path, csv_path)],
        "claim_boundary": "Geometric optimization from one starting configuration; no transition state, minimum-energy path, free energy, or absence of other minima is established.",
    }
    (args.output_dir / "analysis_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("job_id", "n_frames", "geometry_optimization_completed", "first", "last", "last_reported_max_gradient_hartree_per_bohr", "last_printed_force_max_atom_norm_eV_per_A", "restart_vs_last_frame_max_mic_error_A")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
