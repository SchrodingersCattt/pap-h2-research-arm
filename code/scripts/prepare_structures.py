#!/usr/bin/env python3
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from ase.data import atomic_masses, atomic_numbers
from ase.io import write
from molcrys_kit.analysis import compute_topo_signature
from molcrys_kit.io import read_mol_crystal, write_cif
from molcrys_kit.operations import create_supercell_matrix

ROOT = Path("/aisi-nas/researcher/personal/pap-h2")
CONFIG = ROOT / "configs/experiment_matrix.yaml"
MCK_ROOT = Path("/aisi-nas/researcher/personal/pap-h2/runtime/dev/MolCrysKit")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory(crystal):
    return Counter(compute_topo_signature(mol) for mol in crystal.molecules)


config = yaml.safe_load(CONFIG.read_text())
mck_commit = subprocess.check_output(
    ["git", "-C", str(MCK_ROOT), "rev-parse", "HEAD"], text=True
).strip()
records = {}
for name, item in config["materials"].items():
    target = ROOT / "runtime" / "structures" / name
    ordered_path = target / "ordered.cif"
    primitive = read_mol_crystal(str(ordered_path))
    matrix = np.asarray(item["supercell_matrix"], dtype=int)
    determinant = int(round(np.linalg.det(matrix)))
    supercell = create_supercell_matrix(primitive, matrix)

    source_inventory = inventory(primitive)
    expected_inventory = Counter(
        {key: value * determinant for key, value in source_inventory.items()}
    )
    actual_inventory = inventory(supercell)
    if actual_inventory != expected_inventory:
        raise RuntimeError(f"{name}: MCK topology inventory mismatch")
    if len(supercell.molecules) != len(primitive.molecules) * determinant:
        raise RuntimeError(f"{name}: MCK molecule count mismatch")

    atoms = supercell.to_ase()
    atoms.pbc = True
    if len(atoms) != int(item["expected_atoms"]):
        raise RuntimeError(f"{name}: atom count {len(atoms)} != {item['expected_atoms']}")
    counts = Counter(atoms.get_chemical_symbols())
    expected_counts = Counter(
        {
            symbol: int(number) * int(item["formula_units"])
            for symbol, number in item["formula"].items()
        }
    )
    if counts != expected_counts:
        raise RuntimeError(f"{name}: composition mismatch")
    if "occupancy" in atoms.arrays and not np.allclose(atoms.arrays["occupancy"], 1.0):
        raise RuntimeError(f"{name}: unresolved partial occupancy")
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise RuntimeError(f"{name}: nonfinite geometry")
    if min(atoms.cell.lengths()) <= 12.0:
        raise RuntimeError(f"{name}: cell too short for 6 A cutoff")

    supercell_cif = target / "supercell_192fu.cif"
    data_path = target / "conf.lmp"
    write_cif(supercell, str(supercell_cif))
    elements = sorted(counts, key=lambda symbol: atomic_numbers[symbol])
    write(
        data_path,
        atoms,
        format="lammps-data",
        atom_style="atomic",
        specorder=elements,
        masses=True,
        force_skew=True,
    )
    records[name] = {
        "material": name,
        "source": item["source"],
        "ordered_cif": str(ordered_path),
        "ordered_cif_sha256": sha256(ordered_path),
        "supercell_cif": str(supercell_cif),
        "supercell_cif_sha256": sha256(supercell_cif),
        "lammps_data": str(data_path),
        "lammps_data_sha256": sha256(data_path),
        "formula_units": int(item["formula_units"]),
        "z": int(item["z"]),
        "supercell_matrix": item["supercell_matrix"],
        "determinant": determinant,
        "source_molecule_count": len(primitive.molecules),
        "supercell_molecule_count": len(supercell.molecules),
        "atom_count": len(atoms),
        "element_counts": dict(sorted(counts.items())),
        "elements_by_lammps_type": elements,
        "masses_by_lammps_type": [
            float(atomic_masses[atomic_numbers[symbol]]) for symbol in elements
        ],
        "cell_lengths_A": [float(value) for value in atoms.cell.lengths()],
        "cell_angles_deg": [float(value) for value in atoms.cell.angles()],
        "mck_topology_inventory_verified": True,
        "full_sanity_status": "pending_post_submission",
    }
    print(name, len(atoms), len(supercell.molecules), data_path, flush=True)

payload = {
    "schema_version": 1,
    "builder": "MolCrysKit create_supercell_matrix",
    "molcryskit_branch": "feat/general-supercell-matrix",
    "molcryskit_commit": mck_commit,
    "ase_role": "LAMMPS data serialization only; no CIF parsing, molecule finding, or replication",
    "materials": records,
}
runtime_manifest = ROOT / "runtime" / "structures" / "structures_manifest.json"
runtime_manifest.write_text(json.dumps(payload, indent=2) + "\n")
tracked_manifest = ROOT / "manifests" / "structures_manifest.yaml"
tracked_manifest.parent.mkdir(parents=True, exist_ok=True)
tracked_manifest.write_text(yaml.safe_dump(payload, sort_keys=False))
print("manifest", runtime_manifest, sha256(runtime_manifest), flush=True)
