#!/usr/bin/env python3
"""Test a frozen N,H,O reactant subspace; this does not predict an experimental KIE."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess

from ase.geometry import find_mic
from ase.io import read
from ase.neighborlist import neighbor_list
import numpy as np

from _lib.isotope_local_modes import central_hessian, harmonic_wavenumbers, reactant_quantum_classical_factor
from preflight_isotope_heating import environment, read_force_dump, sha256


def file_record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_case(source, models, atom_ids, displacement):
    model_paths = " ".join(item["path"] for item in models)
    probe_ids = " ".join(map(str, atom_ids))
    lines = ["units metal", "atom_style atomic", "boundary p p p", "atom_modify map yes", f"read_data {source}",
             f"pair_style deepmd {model_paths} out_freq 1000 out_file model_devi.out relative 1.0",
             "pair_coeff * * H C N O Cl K", "neighbor 2.0 bin", "neigh_modify every 1 delay 0 check yes",
             "comm_modify cutoff 8.0", "thermo 1000", f"group probe id {probe_ids}"]
    for j in range(9):
        atom_id, axis = atom_ids[j // 3], j % 3
        delta = [0.0, 0.0, 0.0]
        delta[axis] = displacement
        vector = lambda multiple: " ".join(f"{multiple * value:.12g}" for value in delta)
        lines += [f"group perturb id {atom_id}", f"displace_atoms perturb move {vector(1)} units box", "run 0 post no",
                  f"write_dump probe custom plus-{j}.lammpstrj id type x y z fx fy fz modify sort id format float %.17g",
                  f"displace_atoms perturb move {vector(-2)} units box", "run 0 post no",
                  f"write_dump probe custom minus-{j}.lammpstrj id type x y z fx fy fz modify sort id format float %.17g",
                  f"displace_atoms perturb move {vector(1)} units box", "group perturb delete"]
    return "\n".join(lines) + "\n"


def force_vector(path, ids):
    rows = read_force_dump(path)
    if len(rows) != len(ids):
        raise ValueError("local force dump has the wrong atom count")
    values = {int(row[0]): row[5:8] for row in rows}
    if set(values) != set(ids):
        raise ValueError("local force dump has unexpected atom IDs")
    return np.concatenate([values[atom_id] for atom_id in ids])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.input_manifest.resolve()
    config = json.loads(manifest_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-local-hessian-input/v1":
        raise ValueError("unsupported local Hessian input")
    receipt_path = Path(config["minimum_receipt"]).resolve()
    if sha256(receipt_path) != config["minimum_receipt_sha256"]:
        raise ValueError("minimum receipt changed")
    minimum = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (minimum.get("status") != "complete" or not minimum.get("same_initial_n_h_pairs") or
            minimum["force_max_final_eV_A"] > config["maximum_residual_force_eV_A"]):
        raise ValueError("reactant minimum does not satisfy this local diagnostic's explicit prerequisites")
    source_records = [x for x in minimum["output_files"] if Path(x["path"]).name == "reactant_minimum.lmp"]
    if len(source_records) != 1 or sha256(Path(source_records[0]["path"])) != source_records[0]["sha256"]:
        raise ValueError("reactant minimum structure changed")
    source = Path(source_records[0]["path"]).resolve()
    preflight_path = Path(minimum["input_manifest"]["path"]).resolve()
    if sha256(preflight_path) != minimum["input_manifest"]["sha256"]:
        raise ValueError("minimum input provenance changed")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    for model in minimum["models"]:
        if sha256(Path(model["path"])) != model["sha256"]:
            raise ValueError("deployed potential artifact changed")
    isotope_map_path = Path(preflight["isotope_map"]).resolve()
    structure_manifest = Path(preflight["isotope_structures_manifest"]).resolve()
    structure_data = json.loads(structure_manifest.read_text(encoding="utf-8"))
    if structure_data["isotope_map"]["sha256"] != sha256(isotope_map_path):
        raise ValueError("initial isotope map changed from the validated structure")
    isotope_map = json.loads(isotope_map_path.read_text(encoding="utf-8"))
    initial_pairs = {(int(n), int(h)) for n, h, _ in isotope_map["n_h_pairs_one_based"]}
    atoms = read(source, format="lammps-data", atom_style="atomic", Z_of_type={1: 1, 2: 6, 3: 7, 4: 8, 5: 17, 6: 19})
    ids = np.asarray(atoms.arrays["id"], dtype=int)
    symbols = np.asarray(atoms.get_chemical_symbols())
    index = {int(atom_id): i for i, atom_id in enumerate(ids)}
    ii, jj = neighbor_list("ij", atoms, {("Cl", "O"): 1.9})
    o_to_cl = {}
    for i, j in zip(ii, jj):
        if symbols[i] == "O" and symbols[j] == "Cl":
            o_to_cl.setdefault(int(ids[i]), []).append(int(ids[j]))
    geometries = []
    for site in config["sites"]:
        if not re.fullmatch(r"[A-Za-z0-9_]+", site["id"]):
            raise ValueError("invalid local-site identifier")
        ns, hs, ox = (int(site[key]) for key in ("n_atom_id", "h_atom_id", "o_atom_id"))
        if (ns, hs) not in initial_pairs or [symbols[index[x]] for x in (ns, hs, ox)] != ["N", "H", "O"] or len(o_to_cl.get(ox, [])) != 1:
            raise ValueError("site must be an initial N–H pair with a unique ClO4 oxygen")
        nh, nh_dist = find_mic(atoms.positions[index[ns]] - atoms.positions[index[hs]], atoms.cell, pbc=atoms.pbc)
        ho, ho_dist = find_mic(atoms.positions[index[ox]] - atoms.positions[index[hs]], atoms.cell, pbc=atoms.pbc)
        no, no_dist = find_mic(atoms.positions[index[ox]] - atoms.positions[index[ns]], atoms.cell, pbc=atoms.pbc)
        angle = float(np.degrees(np.arccos(np.clip(np.dot(nh, ho) / (nh_dist * ho_dist), -1, 1))))
        geometries.append({"site_id": site["id"], "n_atom_id": ns, "h_atom_id": hs, "o_atom_id": ox,
                           "cl_atom_id": o_to_cl[ox][0], "n_h_A": float(nh_dist), "h_o_A": float(ho_dist),
                           "n_o_A": float(no_dist), "n_h_o_angle_deg": angle})
    if len({site["id"] for site in config["sites"]}) != len(config["sites"]):
        raise ValueError("local site identifiers must be unique")
    steps = [float(x) for x in config["displacements_A"]]
    if len(steps) < 2 or any(x <= 0 or x > 0.05 for x in steps) or len(set(steps)) != len(steps):
        raise ValueError("at least two distinct, small displacements are required")
    output = args.output_root.resolve()
    allowed = Path(preflight["isotope_lammps_data"]).resolve().parent / "_local_hessian_feasibility"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("local Hessian output must be a new child of the isotope structure directory")
    output.mkdir(parents=True, exist_ok=False)
    status = {"schema": "pap-h2.isotope-local-hessian-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "input_manifest": file_record(manifest_path),
              "minimum_receipt": file_record(receipt_path), "minimum_structure": file_record(source),
              "isotope_map": file_record(isotope_map_path), "structures_manifest": file_record(structure_manifest),
              "models": minimum["models"],
              "software": {"driver": file_record(Path(__file__)), "modes_helper": file_record(Path(__file__).parent / "_lib/isotope_local_modes.py")},
              "geometry": geometries, "claim_boundary": config["claim_boundary"]}
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        modes_rows, factor_rows, diagnostics, outputs = [], [], [], []
        for site in config["sites"]:
            atom_ids = [int(site[k]) for k in ("n_atom_id", "h_atom_id", "o_atom_id")]
            matrices = []
            for step in steps:
                case = output / f"{site['id']}-delta-{step:.4f}"
                case.mkdir()
                input_file = case / "in.lmp"
                input_file.write_text(render_case(source, minimum["models"], atom_ids, step), encoding="utf-8")
                with (case / "lammps.stdout.log").open("x", encoding="utf-8") as log:
                    subprocess.run([preflight["lammps"], "-in", str(input_file)], cwd=case, stdout=log,
                                   stderr=subprocess.STDOUT, env=environment(Path(preflight["environment_root"])),
                                   timeout=int(config["timeout_seconds_per_case"]), check=True)
                plus = np.vstack([force_vector(case / f"plus-{j}.lammpstrj", atom_ids) for j in range(9)])
                minus = np.vstack([force_vector(case / f"minus-{j}.lammpstrj", atom_ids) for j in range(9)])
                matrix = central_hessian(plus, minus, step)
                matrices.append(matrix)
                norm = float(np.linalg.norm(matrix))
                asymmetry = float(np.linalg.norm(matrix - matrix.T) / norm) if norm else float("inf")
                h = harmonic_wavenumbers(matrix, [config["nitrogen_mass_u"], config["hydrogen_mass_u"], config["oxygen_mass_u"]])
                d = harmonic_wavenumbers(matrix, [config["nitrogen_mass_u"], config["deuterium_mass_u"], config["oxygen_mass_u"]])
                for isotope, frequencies in (("H", h), ("D", d)):
                    modes_rows.extend({"site_id": site["id"], "displacement_A": step, "isotope": isotope,
                                       "mode_index": i + 1, "signed_wavenumber_cm-1": float(value)}
                                      for i, value in enumerate(frequencies))
                for temperature in config["temperatures_K"]:
                    factor = reactant_quantum_classical_factor(h, d, float(temperature)) if (h > 0).all() and (d > 0).all() else None
                    factor_rows.append({"site_id": site["id"], "displacement_A": step, "temperature_K": int(temperature),
                        "reactant_only_constrained_factor": factor,
                        "scope": "N,H,O subspace with all other atoms frozen; not a transition-state KIE or its bound"})
                diagnostics.append({"site_id": site["id"], "displacement_A": step, "hessian_asymmetry_fraction": asymmetry,
                                    "negative_modes_H": int(np.count_nonzero(h <= 0)), "negative_modes_D": int(np.count_nonzero(d <= 0))})
                outputs.extend([file_record(input_file), file_record(case / "lammps.stdout.log")])
                outputs.extend(file_record(case / f"{sign}-{j}.lammpstrj") for sign in ("plus", "minus") for j in range(9))
            denominator = np.linalg.norm(matrices[0])
            variation = float(np.linalg.norm(matrices[1] - matrices[0]) / denominator) if denominator else float("inf")
            for row in diagnostics:
                if row["site_id"] == site["id"]:
                    row["relative_hessian_change_between_steps"] = variation
        for name, rows in (("geometry.csv", geometries), ("modes.csv", modes_rows), ("reactant_only_scenarios.csv", factor_rows),
                           ("finite_difference_diagnostics.csv", diagnostics)):
            path = output / name
            write_table(path, rows)
            outputs.append(file_record(path))
        status.update({"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "diagnostics": diagnostics, "output_files": outputs})
        (output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "complete", "output": str(output), "diagnostics": diagnostics}, indent=2))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        (output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
