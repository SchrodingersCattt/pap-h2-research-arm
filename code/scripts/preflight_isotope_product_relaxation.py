#!/usr/bin/env python3
"""Relax one product-like constrained image, without claiming a reaction basin."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess

from ase.geometry import find_mic
from ase.io import read
import numpy as np

from preflight_isotope_heating import environment, read_force_dump, sha256
from preflight_isotope_transfer_scan import heavy_components
from prepare_isotope_structures import molecule_inventory


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def geometry(atoms, atom_ids, config):
    ids = np.asarray(atoms.arrays["id"], dtype=int)
    index = {int(value): i for i, value in enumerate(ids)}
    n, h, o, cl = atom_ids
    def distance(a, b):
        return float(find_mic(atoms.positions[index[b]] - atoms.positions[index[a]], atoms.cell, pbc=atoms.pbc)[1])
    nh, ho, clo = distance(n, h), distance(h, o), distance(cl, o)
    if nh < float(config["n_h_contact_cutoff_A"]) and ho >= float(config["o_h_contact_cutoff_A"]):
        classification = "reactant-like by distance"
    elif nh >= float(config["n_h_contact_cutoff_A"]) and ho < float(config["o_h_contact_cutoff_A"]):
        classification = "product-like by distance"
    else:
        classification = "ambiguous by distance"
    return {"n_h_A": nh, "h_o_A": ho, "cl_o_A": clo, "classification": classification}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--startup-check", action="store_true")
    parser.add_argument("--startup-success", type=Path)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-product-relaxation-config/v1":
        raise ValueError("unsupported product-relaxation configuration")
    prior_path = Path(config["prior_scan_success"]).resolve()
    if sha256(prior_path) != config["prior_scan_success_sha256"]:
        raise ValueError("prior constrained-scan receipt changed")
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    if prior.get("status") != "complete":
        raise ValueError("prior constrained scan is incomplete")
    image_name = f'image-{int(config["source_image_index"]):02d}'
    matches = [item for item in prior["output_files"] if Path(item["path"]).name == "relaxed_image.lmp" and Path(item["path"]).parent.name == image_name]
    if len(matches) != 1 or sha256(Path(matches[0]["path"])) != matches[0]["sha256"]:
        raise ValueError("selected product-like image is missing or changed")
    source = Path(matches[0]["path"]).resolve()
    reference = Path(prior["minimum_structure"]["path"]).resolve()
    if sha256(reference) != prior["minimum_structure"]["sha256"]:
        raise ValueError("reactant reference structure changed")
    model = prior["model"]
    if sha256(Path(model["path"])) != model["sha256"]:
        raise ValueError("selected deployed model changed")
    minimum_path = Path(prior["minimum_receipt"]["path"]).resolve()
    if sha256(minimum_path) != prior["minimum_receipt"]["sha256"]:
        raise ValueError("reference minimum receipt changed")
    minimum = json.loads(minimum_path.read_text(encoding="utf-8"))
    preflight_path = Path(minimum["input_manifest"]["path"]).resolve()
    if sha256(preflight_path) != minimum["input_manifest"]["sha256"]:
        raise ValueError("minimum preflight input changed")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if args.startup_check and args.startup_success:
        raise ValueError("startup check and full relaxation are separate modes")
    if not args.startup_check:
        if not args.startup_success:
            raise ValueError("full relaxation requires an explicit successful startup check")
        startup = json.loads(args.startup_success.read_text(encoding="utf-8"))
        if (startup.get("status") != "passed" or startup["config"]["sha256"] != sha256(config_path) or
                startup["software"]["driver"]["sha256"] != sha256(Path(__file__).resolve()) or
                startup["software"]["base_driver"]["sha256"] != sha256(Path(__file__).parent / "preflight_isotope_transfer_scan.py")):
            raise ValueError("startup check is missing, failed, or uses different inputs")
    zmap = {1: 1, 2: 6, 3: 7, 4: 8, 5: 17, 6: 19}
    initial = read(source, format="lammps-data", atom_style="atomic", Z_of_type=zmap)
    reactant = read(reference, format="lammps-data", atom_style="atomic", Z_of_type=zmap)
    components, pairs, _ = molecule_inventory(reactant, nh_cutoff=float(config["n_h_contact_cutoff_A"]),
                                              heavy_bond_scale=1.2, expected_formula={"C": 6, "N": 2})
    if len(components) != 192 or not np.allclose(initial.cell.array, reactant.cell.array):
        raise ValueError("source image does not match the reference fixed-cell crystal")
    site = prior["site"]
    atom_ids = [int(site[key]) for key in ("n_atom_id", "h_atom_id", "o_atom_id", "cl_atom_id")]
    if (atom_ids[0], atom_ids[1]) not in {(n, h) for n, h, _ in pairs}:
        raise ValueError("configured N–H was not an original reactant pair")
    output = args.output_root.resolve()
    allowed = Path(preflight["isotope_lammps_data"]).resolve().parent / "_product_relaxation_feasibility"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("product relaxation output must be a new child of the isotope structure directory")
    output.mkdir(parents=True, exist_ok=False)
    minimization = dict(config["minimization"])
    if minimization["style"] != "fire" or float(minimization["energy_tolerance"]) != 0:
        raise ValueError("product relaxation requires explicit fixed-cell FIRE settings")
    if args.startup_check:
        minimization.update({"max_iterations": 10, "max_evaluations": 100})
    commands = f'''units metal
atom_style atomic
boundary p p p
atom_modify map yes
read_data {source}
pair_style deepmd {model['path']} out_freq 1000 out_file model_devi.out relative 1.0
pair_coeff * * H C N O Cl K
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 8.0
thermo 100
thermo_style custom step atoms pe fnorm fmax
min_style fire
minimize 0.0 {float(minimization['force_tolerance_eV_A']):.12g} {int(minimization['max_iterations'])} {int(minimization['max_evaluations'])}
run 0
variable final_pe equal pe
print "FINAL_PE ${{final_pe}}"
group probe id {' '.join(map(str, atom_ids))}
write_dump probe custom probe_forces.lammpstrj id type x y z fx fy fz modify sort id format float %.17g
write_data unconstrained_relaxed.lmp
'''
    (output / "in.lmp").write_text(commands, encoding="utf-8")
    status = {"schema": "pap-h2.isotope-product-relaxation-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "startup_only": args.startup_check,
              "config": record(config_path), "prior_scan": record(prior_path), "source_image": record(source),
              "reactant_reference": record(reference), "model": model, "site": site, "minimization": minimization,
              "initial_geometry": geometry(initial, atom_ids, config),
              "software": {"driver": record(Path(__file__)), "base_driver": record(Path(__file__).parent / "preflight_isotope_transfer_scan.py")},
              "claim_boundary": config["claim_boundary"]}
    if args.startup_success:
        status["startup_success"] = record(args.startup_success)
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        with (output / "lammps.stdout.log").open("x", encoding="utf-8") as log:
            subprocess.run([preflight["lammps"], "-in", "in.lmp"], cwd=output, stdout=log,
                           stderr=subprocess.STDOUT, env=environment(Path(preflight["environment_root"])),
                           timeout=int(config["timeout_seconds"]), check=True)
        text = (output / "lammps.stdout.log").read_text(encoding="utf-8", errors="replace")
        stopping = re.search(r"Stopping criterion\s*=\s*(.+)", text)
        maximum = re.search(r"Force max component initial, final\s*=\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)", text)
        energies = re.findall(r"(?m)^\s*FINAL_PE\s+([-+0-9.eE]+)\s*$", text)
        if not stopping or not maximum or len(energies) != 1:
            raise ValueError("unconstrained minimization or energy marker missing")
        force_rows = read_force_dump(output / "probe_forces.lammpstrj")
        forces = {int(row[0]): row[5:8] for row in force_rows}
        if set(forces) != set(atom_ids):
            raise ValueError("local force dump has unexpected atom IDs")
        final = read(output / "unconstrained_relaxed.lmp", format="lammps-data", atom_style="atomic", Z_of_type=zmap)
        same_heavy = heavy_components(final) == heavy_components(reactant) and np.allclose(final.cell.array, reactant.cell.array)
        final_ids = np.asarray(final.arrays["id"], dtype=int)
        index = {int(value): i for i, value in enumerate(final_ids)}
        other_pairs = [(n, h) for n, h, _ in pairs if h != atom_ids[1]]
        vectors = np.asarray([final.positions[index[h]] - final.positions[index[n]] for n, h in other_pairs])
        _, distances = find_mic(vectors, final.cell, pbc=final.pbc)
        residual = float(maximum.group(2))
        status.update({"status": "passed" if args.startup_check else "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "stopping_criterion": stopping.group(1).strip(), "force_max_final_eV_A": residual,
                       "within_diagnostic_force_threshold": residual <= float(config["maximum_force_component_eV_A_for_diagnostic"]),
                       "h_force_norm_eV_A": float(np.linalg.norm(forces[atom_ids[1]])), "final_potential_eV": float(energies[0]),
                       "final_geometry": geometry(final, atom_ids, config), "same_heavy_components_and_cell": same_heavy,
                       "other_initial_n_h_beyond_cutoff": int(np.count_nonzero(distances > float(config["n_h_contact_cutoff_A"]))),
                       "output_files": [record(output / name) for name in ("in.lmp", "lammps.stdout.log", "probe_forces.lammpstrj", "unconstrained_relaxed.lmp")]})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: status[key] for key in ("status", "stopping_criterion", "force_max_final_eV_A", "initial_geometry", "final_geometry")}, indent=2))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
