#!/usr/bin/env python3
"""Create isotope-mass LAMMPS structures from an explicit input manifest.

The electronic element remains H; a seventh LAMMPS type carries D mass. The
initial labels are atom IDs, and remain attached to those atoms after transfer.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from ase.io import read
from ase.neighborlist import natural_cutoffs, neighbor_list
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def molecule_inventory(atoms, *, nh_cutoff, heavy_bond_scale, expected_formula):
    symbols = np.asarray(atoms.get_chemical_symbols())
    ids = np.asarray(atoms.arrays["id"], dtype=int)
    if len(set(ids.tolist())) != len(ids) or set(ids.tolist()) != set(range(1, len(ids) + 1)):
        raise ValueError("LAMMPS atom IDs must be unique and contiguous, starting at 1")
    i, j, distance = neighbor_list("ijd", atoms, {("N", "H"): nh_cutoff})
    pairs = [(int(ids[a]), int(ids[b]), float(d)) for a, b, d in zip(i, j, distance)
             if symbols[a] == "N" and symbols[b] == "H"]
    n_ids = set(ids[symbols == "N"].tolist())
    if len(pairs) != len(n_ids) or {p[0] for p in pairs} != n_ids or len({p[1] for p in pairs}) != len(pairs):
        raise ValueError("every nitrogen must have exactly one uniquely assigned initial N–H atom")
    nh = {n_id: h_id for n_id, h_id, _ in pairs}

    heavy_indices = np.flatnonzero(np.isin(symbols, list(expected_formula)))
    heavy = atoms[heavy_indices]
    hi, hj = neighbor_list("ij", heavy, natural_cutoffs(heavy, mult=heavy_bond_scale))
    graph = coo_matrix((np.ones(len(hi), dtype=int), (hi, hj)),
                       shape=(len(heavy), len(heavy))).tocsr()
    count, labels = connected_components(graph, directed=False)
    molecules = []
    for label in range(count):
        indices = heavy_indices[np.flatnonzero(labels == label)]
        formula = dict(Counter(symbols[indices].tolist()))
        if formula != expected_formula:
            raise ValueError(f"unexpected heavy-atom component {label}: {formula}")
        group_n = sorted(int(ids[index]) for index in indices if symbols[index] == "N")
        molecules.append({"heavy_atom_ids": sorted(int(ids[index]) for index in indices),
                          "nitrogen_atom_ids": group_n,
                          "initial_n_h_atom_ids": [nh[n] for n in group_n]})
    molecules.sort(key=lambda item: item["heavy_atom_ids"][0])
    return molecules, sorted(pairs), {
        "minimum_n_h_distance_A": min(p[2] for p in pairs),
        "maximum_n_h_distance_A": max(p[2] for p in pairs),
    }


def replace_lammps_atom_types(text: str, selected: set[int], *, d_mass: float) -> str:
    if not selected:
        raise ValueError("at least one isotope label is required")
    lines = text.splitlines(keepends=True)
    header_count = 0
    in_masses = False
    in_atoms = False
    inserted_mass = False
    changed = set()
    result = []
    for line in lines:
        if re.fullmatch(r"\s*6\s+atom types\s*\n?", line):
            line = re.sub(r"6(?=\s+atom types)", "7", line, count=1)
            header_count += 1
        stripped = line.strip()
        if stripped == "Masses":
            in_masses, in_atoms = True, False
        elif stripped.startswith("Atoms"):
            in_masses, in_atoms = False, True
        elif in_atoms and stripped and stripped[0].isalpha():
            in_atoms = False
        if in_masses and re.match(r"\s*6\s+", line):
            result.append(line)
            result.append(f"     7 {d_mass:.12g} # isotope D, electronic element H\n")
            inserted_mass = True
            continue
        if in_atoms and re.match(r"\s*\d+\s+\d+\s+", line):
            pieces = line.split()
            atom_id, atom_type = int(pieces[0]), int(pieces[1])
            if atom_id in selected:
                if atom_type != 1:
                    raise ValueError(f"selected atom {atom_id} is not original H type 1")
                line = re.sub(r"^(\s*\d+\s+)1(?=\s)", r"\g<1>7", line, count=1)
                changed.add(atom_id)
        result.append(line)
    if header_count != 1 or not inserted_mass or changed != selected:
        raise ValueError(f"LAMMPS isotope edit incomplete: header={header_count}, mass={inserted_mass}, "
                         f"changed={len(changed)}/{len(selected)}")
    return "".join(result)


def prepared_records(manifest):
    for sample in manifest["samples"]:
        sample_id = sample["sample_id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", sample_id):
            raise ValueError(f"invalid sample ID: {sample_id}")
        replicas = sample.get("replicas") or [{"trajectory_seed": None, "label_seed": sample["label_seed"]}]
        for replica in replicas:
            yield sample, replica


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.input_manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pap-h2.isotope-structure-input/v1":
        raise ValueError("unsupported isotope structure manifest schema")
    source = Path(manifest["source_lammps_data"]).resolve()
    if sha256(source) != manifest["source_lammps_data_sha256"]:
        raise ValueError("source LAMMPS data hash does not match manifest")
    elements = manifest["elements_by_lammps_type"]
    if elements != ["H", "C", "N", "O", "Cl", "K"]:
        raise ValueError("unexpected source type map; no implicit conversion is permitted")
    zmap = {1: 1, 2: 6, 3: 7, 4: 8, 5: 17, 6: 19, 7: 1}
    atoms = read(source, format="lammps-data", Z_of_type=zmap, atom_style="atomic")
    if len(atoms) != int(manifest["expected_atoms"]):
        raise ValueError("unexpected source atom count")
    molecules, pairs, distances = molecule_inventory(
        atoms, nh_cutoff=float(manifest["n_h_cutoff_A"]),
        heavy_bond_scale=float(manifest["heavy_bond_scale"]),
        expected_formula=manifest["heavy_atom_formula_per_a_site"],
    )
    if len(molecules) != int(manifest["expected_a_site_molecules"]):
        raise ValueError("unexpected number of initial A-site molecules")
    all_nh = sorted(p[1] for p in pairs)
    source_text = source.read_text(encoding="utf-8")
    output_root = args.output_root.resolve()
    plans = []
    for sample, replica in prepared_records(manifest):
        fraction = float(sample["initial_n_d_fraction"])
        if not 0 < fraction <= 1 or not math.isclose(fraction * len(all_nh), round(fraction * len(all_nh))):
            raise ValueError("fraction must select an exact nonzero number of N–H sites")
        if sample["selection"] == "all_initial_n_h" and fraction == 1:
            selected = set(all_nh)
        elif sample["selection"] == "exact_count_random_initial_n_h" and replica["label_seed"] is not None:
            rng = np.random.Generator(np.random.PCG64(int(replica["label_seed"])))
            selected = set(int(x) for x in rng.choice(all_nh, size=round(fraction * len(all_nh)), replace=False))
        else:
            raise ValueError("selection and fraction are inconsistent")
        folder = output_root / sample["sample_id"]
        if replica["trajectory_seed"] is not None:
            folder = folder / f"seed-{int(replica['trajectory_seed'])}"
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(f"refusing to overwrite existing structure output: {folder}")
        plans.append((sample, replica, selected, folder))
    if len({str(item[3]) for item in plans}) != len(plans):
        raise ValueError("duplicate isotope output directories")

    outputs = []
    for sample, replica, selected, folder in plans:
        folder.mkdir(parents=True, exist_ok=False)
        output = folder / "conf.lmp"
        output.write_text(replace_lammps_atom_types(source_text, selected,
                          d_mass=float(manifest["deuterium_mass_u"])), encoding="utf-8", newline="\n")
        candidate = read(output, format="lammps-data", Z_of_type=zmap, atom_style="atomic")
        if not (np.array_equal(candidate.arrays["id"], atoms.arrays["id"]) and
                np.array_equal(candidate.positions, atoms.positions) and
                np.array_equal(candidate.cell.array, atoms.cell.array) and
                candidate.get_chemical_symbols() == atoms.get_chemical_symbols()):
            raise RuntimeError("isotope operation changed atom IDs, electronic elements, geometry, or cell")
        source_types = np.asarray(atoms.arrays["type"])
        observed_types = np.asarray(candidate.arrays["type"])
        expected_types = source_types.copy()
        expected_types[np.isin(atoms.arrays["id"], list(selected))] = 7
        if not np.array_equal(expected_types, observed_types):
            raise RuntimeError("unexpected isotope type changes")
        counts = Counter(sum(h in selected for h in m["initial_n_h_atom_ids"]) for m in molecules)
        isotope_map = {
            "schema": "pap-h2.initial-isotope-map/v1", "model": manifest["model"],
            "chemical_material": manifest["chemical_material"], "sample_id": sample["sample_id"],
            "selection": sample["selection"], "initial_n_d_fraction": sample["initial_n_d_fraction"],
            "trajectory_seed": replica["trajectory_seed"], "label_seed": replica["label_seed"],
            "rng": "numpy.random.Generator(PCG64)", "numpy_version": np.__version__,
            "source": {"path": str(source), "sha256": sha256(source)},
            "input_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
            "output": {"path": str(output), "sha256": sha256(output)},
            "isotope_type": 7, "electronic_element": "H", "deuterium_mass_u": manifest["deuterium_mass_u"],
            "selected_atom_ids_one_based": sorted(selected), "n_h_pairs_one_based": pairs,
            "molecules": molecules, "initial_isotopologue_counts": {
                "H2": counts[0], "HD": counts[1], "D2": counts[2]},
            "geometry_and_type_validation": "passed", "nh_distance_range": distances,
            "n_h_cutoff_A": manifest["n_h_cutoff_A"], "heavy_bond_scale": manifest["heavy_bond_scale"],
            "limitations": "initial isotopic identities only; labels must follow atom IDs after exchange",
        }
        map_path = folder / "initial_isotope_map.json"
        map_path.write_text(json.dumps(isotope_map, indent=2) + "\n", encoding="utf-8")
        structure_manifest = {
            "schema_version": 1, "isotope_map": {"path": str(map_path), "sha256": sha256(map_path)},
            "materials": {manifest["chemical_material"]: {
                "material": manifest["chemical_material"], "sample_id": sample["sample_id"],
                "lammps_data": str(output), "lammps_data_sha256": sha256(output),
                "elements_by_lammps_type": elements + ["H"],
                "masses_by_lammps_type": manifest["masses_by_lammps_type_u"] + [manifest["deuterium_mass_u"]],
            }},
        }
        sm = folder / "structures_manifest.json"
        sm.write_text(json.dumps(structure_manifest, indent=2) + "\n", encoding="utf-8")
        outputs.append({"sample_id": sample["sample_id"], "trajectory_seed": replica["trajectory_seed"],
                        "directory": str(folder), "selected": len(selected), "isotopologues": dict(counts),
                        "data_sha256": sha256(output)})
    print(json.dumps({"source_atoms": len(atoms), "a_site_molecules": len(molecules),
                      "initial_n_h_sites": len(all_nh), "outputs": outputs}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
