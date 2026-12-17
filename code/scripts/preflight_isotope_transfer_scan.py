#!/usr/bin/env python3
"""Explore a constrained straight-line H-transfer scan, without claiming a TS."""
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
from ase.neighborlist import natural_cutoffs, neighbor_list
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from _lib.isotope_transfer_scan import descending_force_brackets, force_components
from preflight_isotope_heating import environment, read_force_dump, sha256
from prepare_isotope_structures import molecule_inventory


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def heavy_components(atoms):
    symbols = np.asarray(atoms.get_chemical_symbols())
    ids = np.asarray(atoms.arrays["id"], dtype=int)
    indices = np.flatnonzero(np.isin(symbols, ["C", "N"]))
    heavy = atoms[indices]
    left, right = neighbor_list("ij", heavy, natural_cutoffs(heavy, mult=1.2))
    graph = coo_matrix((np.ones(len(left)), (left, right)), shape=(len(heavy), len(heavy))).tocsr()
    count, labels = connected_components(graph, directed=False)
    return {frozenset(map(int, ids[indices[labels == label]])) for label in range(count)}


def render_image(source, model_path, atom_ids, displacement, minimization):
    h_id = atom_ids[1]
    delta = " ".join(f"{x:.12g}" for x in displacement)
    return f'''units metal
atom_style atomic
boundary p p p
atom_modify map yes
read_data {source}
pair_style deepmd {model_path} out_freq 1000 out_file model_devi.out relative 1.0
pair_coeff * * H C N O Cl K
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 8.0
thermo 100
thermo_style custom step atoms pe fnorm fmax
group transfer id {h_id}
displace_atoms transfer move {delta} units box
fix hold transfer setforce 0.0 0.0 0.0
min_style fire
minimize 0.0 {float(minimization['force_tolerance_eV_A']):.12g} {int(minimization['max_iterations'])} {int(minimization['max_evaluations'])}
unfix hold
run 0
variable scan_pe equal pe
print "SCAN_PE ${{scan_pe}}"
group probe id {' '.join(map(str, atom_ids))}
write_dump probe custom probe_forces.lammpstrj id type x y z fx fy fz modify sort id format float %.17g
write_data relaxed_image.lmp
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--startup-check", action="store_true")
    parser.add_argument("--startup-success", type=Path)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-transfer-scan-config/v1":
        raise ValueError("unsupported transfer-scan configuration")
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
    source_record = next(x for x in minimum["output_files"] if Path(x["path"]).name == "reactant_minimum.lmp")
    source = Path(source_record["path"]).resolve()
    if sha256(source) != source_record["sha256"]:
        raise ValueError("reference minimum structure changed")
    preflight_path = Path(minimum["input_manifest"]["path"]).resolve()
    if sha256(preflight_path) != minimum["input_manifest"]["sha256"]:
        raise ValueError("minimum input provenance changed")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    model = minimum["models"][int(config["model_index"])]
    if sha256(Path(model["path"])) != model["sha256"]:
        raise ValueError("selected deployed model changed")
    if args.startup_check and args.startup_success:
        raise ValueError("startup check and production scan are separate modes")
    if not args.startup_check:
        if not args.startup_success:
            raise ValueError("production scan requires an explicit successful startup check")
        startup = json.loads(args.startup_success.read_text(encoding="utf-8"))
        if (startup.get("status") != "passed" or startup["config"]["sha256"] != sha256(config_path) or
                startup["software"]["driver"]["sha256"] != sha256(Path(__file__).resolve()) or
                startup["software"]["scan_helper"]["sha256"] != sha256(Path(__file__).parent / "_lib/isotope_transfer_scan.py")):
            raise ValueError("startup check is missing, failed, or was run with different inputs")
    zmap = {1: 1, 2: 6, 3: 7, 4: 8, 5: 17, 6: 19}
    atoms = read(source, format="lammps-data", atom_style="atomic", Z_of_type=zmap)
    molecules, pairs, _ = molecule_inventory(atoms, nh_cutoff=float(config["n_h_contact_cutoff_A"]),
                                             heavy_bond_scale=1.2, expected_formula={"C": 6, "N": 2})
    if len(molecules) != 192 or len(pairs) != 384:
        raise ValueError("reference reactant topology is not the expected crystal")
    site = next(x for x in local["sites"] if x["id"] == config["site_id"])
    n_id, h_id, o_id = (int(site[key]) for key in ("n_atom_id", "h_atom_id", "o_atom_id"))
    if (n_id, h_id) not in {(n, h) for n, h, _ in pairs}:
        raise ValueError("configured donor is not an initial N–H pair")
    atom_ids = np.asarray(atoms.arrays["id"], dtype=int)
    symbols = np.asarray(atoms.get_chemical_symbols())
    index = {int(value): i for i, value in enumerate(atom_ids)}
    if [symbols[index[x]] for x in (n_id, h_id, o_id)] != ["N", "H", "O"]:
        raise ValueError("configured site elements do not match")
    left, right = neighbor_list("ij", atoms, {("Cl", "O"): float(config["cl_o_contact_cutoff_A"])})
    cl_ids = [int(atom_ids[j]) for i, j in zip(left, right) if int(atom_ids[i]) == o_id and symbols[j] == "Cl"]
    if len(cl_ids) != 1:
        raise ValueError("acceptor oxygen does not have a unique perchlorate Cl")
    cl_id = cl_ids[0]
    direction, initial_ho = find_mic(atoms.positions[index[o_id]] - atoms.positions[index[h_id]], atoms.cell, pbc=atoms.pbc)
    direction = direction / initial_ho
    path_length = float(initial_ho) - float(config["target_initial_h_o_distance_A"])
    if path_length <= 0:
        raise ValueError("target H–O distance must be shorter than the initial distance")
    output = args.output_root.resolve()
    allowed = Path(preflight["isotope_lammps_data"]).resolve().parent / "_transfer_scan_feasibility"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("scan output must be a new child of the isotope structure directory")
    output.mkdir(parents=True, exist_ok=False)
    config_min = dict(config["minimization"])
    if config_min["style"] != "fire" or float(config_min["energy_tolerance"]) != 0:
        raise ValueError("this scan requires the explicit fixed-H FIRE minimization")
    if args.startup_check:
        fractions = [0.5]
        config_min.update({"max_iterations": 10, "max_evaluations": 100})
    else:
        fractions = list(map(float, config["image_fractions"]))
        if len(fractions) < 3 or fractions != sorted(set(fractions)) or fractions[0] != 0 or fractions[-1] != 1:
            raise ValueError("scan fractions must be unique, ordered, and span 0 to 1")
    status = {"schema": "pap-h2.isotope-transfer-scan-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "startup_only": args.startup_check,
              "config": record(config_path), "local_hessian_input": record(local_path), "minimum_receipt": record(minimum_path),
              "minimum_structure": record(source), "model": model, "site": {**site, "cl_atom_id": cl_id},
              "direction": direction.tolist(), "initial_h_o_A": float(initial_ho), "path_length_A": path_length,
              "minimization": config_min, "software": {"driver": record(Path(__file__)),
                  "scan_helper": record(Path(__file__).parent / "_lib/isotope_transfer_scan.py")},
              "claim_boundary": config["claim_boundary"], "images": []}
    if args.startup_success:
        status["startup_success"] = record(args.startup_success)
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        expected_heavy = heavy_components(atoms)
        non_target_pairs = [(n, h) for n, h, _ in pairs if h != h_id]
        rows, outputs = [], []
        for image_index, fraction in enumerate(fractions):
            case = output / f"image-{image_index:02d}"
            case.mkdir()
            input_file = case / "in.lmp"
            input_file.write_text(render_image(source, model["path"], [n_id, h_id, o_id, cl_id],
                                               direction * path_length * fraction, config_min), encoding="utf-8")
            with (case / "lammps.stdout.log").open("x", encoding="utf-8") as log:
                subprocess.run([preflight["lammps"], "-in", str(input_file)], cwd=case, stdout=log,
                               stderr=subprocess.STDOUT, env=environment(Path(preflight["environment_root"])),
                               timeout=int(config["timeout_seconds_per_image"]), check=True)
            text = (case / "lammps.stdout.log").read_text(encoding="utf-8", errors="replace")
            stopping = re.search(r"Stopping criterion\s*=\s*(.+)", text)
            maximum = re.search(r"Force max component initial, final\s*=\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)", text)
            energies = re.findall(r"(?m)^\s*SCAN_PE\s+([-+0-9.eE]+)\s*$", text)
            if not stopping or not maximum or len(energies) != 1:
                raise ValueError("constrained minimization or energy marker missing")
            force_rows = read_force_dump(case / "probe_forces.lammpstrj")
            forces = {int(row[0]): row[5:8] for row in force_rows}
            if set(forces) != {n_id, h_id, o_id, cl_id}:
                raise ValueError("local force dump has unexpected atom IDs")
            parallel, perpendicular = force_components(forces[h_id], direction)
            image = read(case / "relaxed_image.lmp", format="lammps-data", atom_style="atomic", Z_of_type=zmap)
            image_ids = np.asarray(image.arrays["id"], dtype=int)
            image_index_by_id = {int(value): i for i, value in enumerate(image_ids)}
            expected_h = atoms.positions[index[h_id]] + direction * path_length * fraction
            _, fixed_h_error = find_mic(image.positions[image_index_by_id[h_id]] - expected_h, image.cell, pbc=image.pbc)
            if fixed_h_error > 1e-4:
                raise ValueError("the constrained hydrogen moved away from its prescribed image")
            def distance(a, b):
                return float(find_mic(image.positions[image_index_by_id[b]] - image.positions[image_index_by_id[a]],
                                      image.cell, pbc=image.pbc)[1])
            same_heavy = heavy_components(image) == expected_heavy and np.allclose(image.cell.array, atoms.cell.array)
            vectors = np.asarray([image.positions[image_index_by_id[h]] - image.positions[image_index_by_id[n]]
                                  for n, h in non_target_pairs])
            _, other_distances = find_mic(vectors, image.cell, pbc=image.pbc)
            other_lost = int(np.count_nonzero(other_distances > float(config["n_h_contact_cutoff_A"])))
            rows.append({"image_index": image_index, "fraction": fraction, "fixed_h_displacement_A": fraction * path_length,
                         "potential_eV": float(energies[0]), "constrained_max_force_component_eV_A": float(maximum.group(2)),
                         "stopping_criterion": stopping.group(1).strip(), "h_parallel_force_eV_A": parallel,
                         "h_perpendicular_force_eV_A": perpendicular, "n_h_A": distance(n_id, h_id),
                         "h_o_A": distance(h_id, o_id), "cl_o_A": distance(cl_id, o_id),
                         "fixed_h_position_error_A": float(fixed_h_error),
                         "same_heavy_components_and_cell": same_heavy, "other_initial_n_h_beyond_cutoff": other_lost})
            outputs.extend(record(case / name) for name in ("in.lmp", "lammps.stdout.log", "probe_forces.lammpstrj", "relaxed_image.lmp"))
            status["images"].append(rows[-1])
            status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            print(f"completed scan image {image_index + 1}/{len(fractions)}", flush=True)
        reference = rows[0]["potential_eV"]
        for row in rows:
            row["energy_relative_to_first_image_eV"] = row["potential_eV"] - reference
        table = output / "constrained_scan.csv"
        with table.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        brackets = descending_force_brackets([x["fraction"] for x in rows], [x["h_parallel_force_eV_A"] for x in rows]) if len(rows) > 1 else []
        status.update({"status": "passed" if args.startup_check else "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "images": rows, "possible_maximum_brackets": brackets, "table": record(table), "output_files": outputs})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": status["status"], "images": len(rows), "possible_maximum_brackets": brackets}, indent=2))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
