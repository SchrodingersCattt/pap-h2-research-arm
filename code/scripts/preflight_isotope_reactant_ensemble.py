#!/usr/bin/env python3
"""Check a separate model's reactant minimum and frozen N,H,O vibrational subspace."""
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
from preflight_isotope_heating import environment, sha256
from preflight_isotope_local_hessian import force_vector, render_case
from prepare_isotope_structures import molecule_inventory


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-index", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-reactant-ensemble-config/v1" or args.model_index not in config["model_indices"]:
        raise ValueError("unsupported ensemble input or model index")
    local_path = Path(config["local_hessian_manifest"]).resolve()
    if sha256(local_path) != config["local_hessian_manifest_sha256"]:
        raise ValueError("local Hessian input changed")
    local = json.loads(local_path.read_text(encoding="utf-8"))
    minimum_path = Path(local["minimum_receipt"]).resolve()
    if sha256(minimum_path) != local["minimum_receipt_sha256"]:
        raise ValueError("reference minimum receipt changed")
    minimum = json.loads(minimum_path.read_text(encoding="utf-8"))
    if minimum.get("status") != "complete" or not minimum.get("same_initial_n_h_pairs"):
        raise ValueError("reference minimum or topology is not valid")
    structure = next(x for x in minimum["output_files"] if Path(x["path"]).name == "reactant_minimum.lmp")
    source = Path(structure["path"]).resolve()
    if sha256(source) != structure["sha256"]:
        raise ValueError("reference minimum structure changed")
    model = minimum["models"][args.model_index]
    if sha256(Path(model["path"])) != model["sha256"]:
        raise ValueError("selected deployed model changed")
    preflight_path = Path(minimum["input_manifest"]["path"]).resolve()
    if sha256(preflight_path) != minimum["input_manifest"]["sha256"]:
        raise ValueError("reference preflight input changed")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    zmap = {1: 1, 2: 6, 3: 7, 4: 8, 5: 17, 6: 19}
    initial = read(source, format="lammps-data", atom_style="atomic", Z_of_type=zmap)
    components, initial_pairs, _ = molecule_inventory(initial, nh_cutoff=1.224, heavy_bond_scale=1.2,
                                                      expected_formula={"C": 6, "N": 2})
    if len(components) != 192 or len(initial_pairs) != 384:
        raise ValueError("reference minimum has unexpected A-site topology")
    output = args.output_root.resolve()
    allowed = Path(preflight["isotope_lammps_data"]).resolve().parent / "_reactant_ensemble_feasibility"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("ensemble feasibility output must be a new child of the isotope structure directory")
    output.mkdir(parents=True, exist_ok=False)
    status = {"schema": "pap-h2.isotope-reactant-ensemble-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "model_index": args.model_index,
              "config": record(config_path), "local_hessian_input": record(local_path),
              "reference_minimum_receipt": record(minimum_path), "reference_structure": record(source),
              "model": model, "software": {"driver": record(Path(__file__)),
                  "local_hessian_driver": record(Path(__file__).parent / "preflight_isotope_local_hessian.py"),
                  "modes_helper": record(Path(__file__).parent / "_lib/isotope_local_modes.py")},
              "claim_boundary": config["claim_boundary"]}
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        case = output / "minimize"
        case.mkdir()
        settings = config["minimization"]
        if settings["style"] != "fire" or float(settings["energy_tolerance"]) != 0:
            raise ValueError("this explicit sensitivity preflight requires fixed-cell FIRE minimization")
        lines = ["units metal", "atom_style atomic", "boundary p p p", "atom_modify map yes", f"read_data {source}",
                 f"pair_style deepmd {model['path']} out_freq 1000 out_file model_devi.out relative 1.0",
                 "pair_coeff * * H C N O Cl K", "neighbor 2.0 bin", "neigh_modify every 1 delay 0 check yes",
                 "comm_modify cutoff 8.0", "thermo 100", "thermo_style custom step atoms pe fnorm fmax",
                 "min_style fire", f"minimize 0.0 {float(settings['force_tolerance_eV_A']):.12g} "
                 f"{int(settings['max_iterations'])} {int(settings['max_evaluations'])}",
                 "write_data reactant_minimum.lmp",
                 "write_dump all custom minimum_forces.lammpstrj id type x y z fx fy fz modify sort id format float %.17g"]
        (case / "in.lmp").write_text("\n".join(lines) + "\n", encoding="utf-8")
        with (case / "lammps.stdout.log").open("x", encoding="utf-8") as log:
            subprocess.run([preflight["lammps"], "-in", "in.lmp"], cwd=case, stdout=log, stderr=subprocess.STDOUT,
                           env=environment(Path(preflight["environment_root"])), timeout=int(config["timeout_seconds_per_command"]), check=True)
        log_text = (case / "lammps.stdout.log").read_text(encoding="utf-8", errors="replace")
        stop = re.search(r"Stopping criterion\s*=\s*(.+)", log_text)
        force = re.search(r"Force max component initial, final\s*=\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)", log_text)
        if not stop or not force:
            raise ValueError("model-specific minimization statistics are missing")
        residual = float(force.group(2))
        model_structure = case / "reactant_minimum.lmp"
        atoms = read(model_structure, format="lammps-data", atom_style="atomic", Z_of_type=zmap)
        components, pairs, _ = molecule_inventory(atoms, nh_cutoff=1.224, heavy_bond_scale=1.2, expected_formula={"C": 6, "N": 2})
        same_pairs = {(n, h) for n, h, _ in initial_pairs} == {(n, h) for n, h, _ in pairs}
        if len(components) != 192 or not same_pairs or not np.allclose(initial.cell.array, atoms.cell.array):
            raise ValueError("model-specific minimization changed the fixed-cell reactant topology")
        status.update({"minimization": settings, "stopping_criterion": stop.group(1).strip(),
                       "force_max_final_eV_A": residual, "same_initial_n_h_pairs": same_pairs,
                       "minimum_files": [record(case / name) for name in
                           ("in.lmp", "lammps.stdout.log", "reactant_minimum.lmp", "minimum_forces.lammpstrj")]})
        if residual > float(config["maximum_residual_force_eV_A_for_diagnostic"]):
            status.update({"status": "complete_residual_too_large", "finished_utc": datetime.now(timezone.utc).isoformat()})
            status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            (output / "PARTIAL.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"status": status["status"], "model_index": args.model_index, "force_max_final_eV_A": residual}))
            return
        ids = np.asarray(atoms.arrays["id"], dtype=int)
        symbols = np.asarray(atoms.get_chemical_symbols())
        atom_index = {int(atom_id): i for i, atom_id in enumerate(ids)}
        ii, jj = neighbor_list("ij", atoms, {("Cl", "O"): 1.9})
        o_to_cl = {}
        for i, j in zip(ii, jj):
            if symbols[i] == "O" and symbols[j] == "Cl":
                o_to_cl.setdefault(int(ids[i]), []).append(int(ids[j]))
        geometries, modes_rows, scenarios, diagnostics, source_files = [], [], [], [], []
        for site in local["sites"]:
            atom_ids = [int(site[k]) for k in ("n_atom_id", "h_atom_id", "o_atom_id")]
            n, h, o = atom_ids
            if (n, h) not in {(a, b) for a, b, _ in pairs} or len(o_to_cl.get(o, [])) != 1:
                raise ValueError("specified N–H···O site changed identity after model-specific minimization")
            nh, nh_d = find_mic(atoms.positions[atom_index[n]] - atoms.positions[atom_index[h]], atoms.cell, pbc=atoms.pbc)
            ho, ho_d = find_mic(atoms.positions[atom_index[o]] - atoms.positions[atom_index[h]], atoms.cell, pbc=atoms.pbc)
            _, no_d = find_mic(atoms.positions[atom_index[o]] - atoms.positions[atom_index[n]], atoms.cell, pbc=atoms.pbc)
            angle = float(np.degrees(np.arccos(np.clip(np.dot(nh, ho) / (nh_d * ho_d), -1, 1))))
            geometries.append({"model_index": args.model_index, "site_id": site["id"], "n_atom_id": n, "h_atom_id": h,
                               "o_atom_id": o, "cl_atom_id": o_to_cl[o][0], "n_h_A": float(nh_d), "h_o_A": float(ho_d),
                               "n_o_A": float(no_d), "n_h_o_angle_deg": angle})
            matrices = []
            for step in map(float, local["displacements_A"]):
                case = output / f"{site['id']}-delta-{step:.4f}"
                case.mkdir()
                input_file = case / "in.lmp"
                input_file.write_text(render_case(model_structure, [model], atom_ids, step), encoding="utf-8")
                with (case / "lammps.stdout.log").open("x", encoding="utf-8") as log:
                    subprocess.run([preflight["lammps"], "-in", str(input_file)], cwd=case, stdout=log, stderr=subprocess.STDOUT,
                                   env=environment(Path(preflight["environment_root"])), timeout=int(config["timeout_seconds_per_command"]), check=True)
                plus = np.vstack([force_vector(case / f"plus-{j}.lammpstrj", atom_ids) for j in range(9)])
                minus = np.vstack([force_vector(case / f"minus-{j}.lammpstrj", atom_ids) for j in range(9)])
                matrix = central_hessian(plus, minus, step)
                matrices.append(matrix)
                norm = float(np.linalg.norm(matrix))
                h_modes = harmonic_wavenumbers(matrix, [local["nitrogen_mass_u"], local["hydrogen_mass_u"], local["oxygen_mass_u"]])
                d_modes = harmonic_wavenumbers(matrix, [local["nitrogen_mass_u"], local["deuterium_mass_u"], local["oxygen_mass_u"]])
                for isotope, frequencies in (("H", h_modes), ("D", d_modes)):
                    modes_rows.extend({"model_index": args.model_index, "site_id": site["id"], "displacement_A": step,
                        "isotope": isotope, "mode_index": i + 1, "signed_wavenumber_cm-1": float(value)} for i, value in enumerate(frequencies))
                for temperature in local["temperatures_K"]:
                    factor = reactant_quantum_classical_factor(h_modes, d_modes, float(temperature)) if (h_modes > 0).all() and (d_modes > 0).all() else None
                    scenarios.append({"model_index": args.model_index, "site_id": site["id"], "displacement_A": step,
                        "temperature_K": int(temperature), "reactant_only_constrained_factor": factor,
                        "scope": "N,H,O subspace with all other atoms frozen; not a transition-state KIE or its bound"})
                diagnostics.append({"model_index": args.model_index, "site_id": site["id"], "displacement_A": step,
                    "hessian_asymmetry_fraction": float(np.linalg.norm(matrix - matrix.T) / norm) if norm else float("inf"),
                    "negative_modes_H": int(np.count_nonzero(h_modes <= 0)), "negative_modes_D": int(np.count_nonzero(d_modes <= 0))})
                source_files.extend([record(input_file), record(case / "lammps.stdout.log")])
                source_files.extend(record(case / f"{sign}-{j}.lammpstrj") for sign in ("plus", "minus") for j in range(9))
            variation = float(np.linalg.norm(matrices[1] - matrices[0]) / np.linalg.norm(matrices[0]))
            for row in diagnostics:
                if row["site_id"] == site["id"]:
                    row["relative_hessian_change_between_steps"] = variation
        tables = []
        for name, rows in (("geometry.csv", geometries), ("modes.csv", modes_rows), ("reactant_only_scenarios.csv", scenarios),
                           ("finite_difference_diagnostics.csv", diagnostics)):
            path = output / name
            write_csv(path, rows)
            tables.append(record(path))
        status.update({"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "diagnostics": diagnostics, "tables": tables, "hessian_source_files": source_files})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "complete", "model_index": args.model_index, "residual_force_eV_A": residual,
                          "diagnostics": diagnostics}, indent=2))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
