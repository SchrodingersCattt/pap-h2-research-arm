#!/usr/bin/env python3
"""Explore a fixed-z H-transfer scan with transverse relaxation, not a validated TS."""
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
import numpy as np

from _lib.isotope_transfer_scan import descending_force_brackets
from preflight_isotope_heating import environment, read_force_dump, sha256
from preflight_isotope_transfer_scan import heavy_components, render_image
from prepare_isotope_structures import molecule_inventory


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--startup-check", action="store_true")
    parser.add_argument("--startup-success", type=Path)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-transfer-axis-scan-config/v1" or config["fixed_axis"] != "z":
        raise ValueError("unsupported explicit fixed-axis scan")
    prior_path, prior_config_path = Path(config["prior_scan_success"]).resolve(), Path(config["prior_scan_config"]).resolve()
    if sha256(prior_path) != config["prior_scan_success_sha256"] or sha256(prior_config_path) != config["prior_scan_config_sha256"]:
        raise ValueError("prior constrained scan or its configuration changed")
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    prior_config = json.loads(prior_config_path.read_text(encoding="utf-8"))
    if prior.get("status") != "complete":
        raise ValueError("prior fixed-H scan did not complete")
    if args.startup_check and args.startup_success:
        raise ValueError("startup check and production scan are separate modes")
    if not args.startup_check:
        if not args.startup_success:
            raise ValueError("production scan requires an explicit successful startup check")
        startup = json.loads(args.startup_success.read_text(encoding="utf-8"))
        if (startup.get("status") != "passed" or startup["config"]["sha256"] != sha256(config_path) or
                startup["software"]["driver"]["sha256"] != sha256(Path(__file__).resolve()) or
                startup["software"]["base_driver"]["sha256"] != sha256(Path(__file__).parent / "preflight_isotope_transfer_scan.py")):
            raise ValueError("startup check is missing, failed, or uses different inputs")
    source = Path(prior["minimum_structure"]["path"]).resolve()
    if sha256(source) != prior["minimum_structure"]["sha256"]:
        raise ValueError("reference minimum structure changed")
    model = prior["model"]
    if sha256(Path(model["path"])) != model["sha256"]:
        raise ValueError("selected deployed model changed")
    minimum = json.loads(Path(prior["minimum_receipt"]["path"]).read_text(encoding="utf-8"))
    if sha256(Path(prior["minimum_receipt"]["path"])) != prior["minimum_receipt"]["sha256"]:
        raise ValueError("reference minimum receipt changed")
    preflight_path = Path(minimum["input_manifest"]["path"]).resolve()
    if sha256(preflight_path) != minimum["input_manifest"]["sha256"]:
        raise ValueError("minimum preflight configuration changed")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    site = prior["site"]
    n_id, h_id, o_id, cl_id = (int(site[key]) for key in ("n_atom_id", "h_atom_id", "o_atom_id", "cl_atom_id"))
    z_displacement = float(prior["direction"][2]) * float(prior["path_length_A"])
    if z_displacement <= 0:
        raise ValueError("this explicit scan expects a positive z displacement")
    zmap = {1: 1, 2: 6, 3: 7, 4: 8, 5: 17, 6: 19}
    atoms = read(source, format="lammps-data", atom_style="atomic", Z_of_type=zmap)
    molecules, pairs, _ = molecule_inventory(atoms, nh_cutoff=float(prior_config["n_h_contact_cutoff_A"]),
                                             heavy_bond_scale=1.2, expected_formula={"C": 6, "N": 2})
    if len(molecules) != 192 or (n_id, h_id) not in {(n, h) for n, h, _ in pairs}:
        raise ValueError("reference donor topology is not the expected crystal")
    ids = np.asarray(atoms.arrays["id"], dtype=int)
    index = {int(value): i for i, value in enumerate(ids)}
    output = args.output_root.resolve()
    allowed = Path(preflight["isotope_lammps_data"]).resolve().parent / "_transfer_axis_scan_feasibility"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("axis scan output must be a new child of the isotope structure directory")
    output.mkdir(parents=True, exist_ok=False)
    minimization = dict(config["minimization"])
    if minimization["style"] != "fire" or float(minimization["energy_tolerance"]) != 0:
        raise ValueError("fixed-axis scan requires explicit FIRE settings")
    if args.startup_check:
        fractions = [0.5]
        minimization.update({"max_iterations": 10, "max_evaluations": 100})
    else:
        fractions = list(map(float, config["image_fractions"]))
        if len(fractions) < 3 or fractions != sorted(set(fractions)) or fractions[0] != 0 or fractions[-1] != 1:
            raise ValueError("axis scan fractions must be unique, ordered, and span 0 to 1")
    status = {"schema": "pap-h2.isotope-transfer-axis-scan-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "startup_only": args.startup_check,
              "config": record(config_path), "prior_scan": record(prior_path), "prior_scan_config": record(prior_config_path),
              "minimum_structure": record(source), "model": model, "site": site, "fixed_axis": "z",
              "endpoint_z_displacement_A": z_displacement, "minimization": minimization,
              "software": {"driver": record(Path(__file__)), "base_driver": record(Path(__file__).parent / "preflight_isotope_transfer_scan.py"),
                           "scan_helper": record(Path(__file__).parent / "_lib/isotope_transfer_scan.py")},
              "claim_boundary": config["claim_boundary"], "images": []}
    if args.startup_success:
        status["startup_success"] = record(args.startup_success)
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        expected_heavy = heavy_components(atoms)
        other_pairs = [(n, h) for n, h, _ in pairs if h != h_id]
        rows, outputs = [], []
        for image_index, fraction in enumerate(fractions):
            case = output / f"image-{image_index:02d}"
            case.mkdir()
            text = render_image(source, model["path"], [n_id, h_id, o_id, cl_id],
                                np.array([0.0, 0.0, fraction * z_displacement]), minimization)
            if text.count("fix hold transfer setforce 0.0 0.0 0.0") != 1:
                raise ValueError("base fixed-H input has changed")
            text = text.replace("fix hold transfer setforce 0.0 0.0 0.0", "fix hold transfer setforce NULL NULL 0.0")
            input_file = case / "in.lmp"
            input_file.write_text(text, encoding="utf-8")
            with (case / "lammps.stdout.log").open("x", encoding="utf-8") as log:
                subprocess.run([preflight["lammps"], "-in", str(input_file)], cwd=case, stdout=log,
                               stderr=subprocess.STDOUT, env=environment(Path(preflight["environment_root"])),
                               timeout=int(config["timeout_seconds_per_image"]), check=True)
            log_text = (case / "lammps.stdout.log").read_text(encoding="utf-8", errors="replace")
            stop = re.search(r"Stopping criterion\s*=\s*(.+)", log_text)
            maximum = re.search(r"Force max component initial, final\s*=\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)", log_text)
            energies = re.findall(r"(?m)^\s*SCAN_PE\s+([-+0-9.eE]+)\s*$", log_text)
            if not stop or not maximum or len(energies) != 1:
                raise ValueError("constrained minimization or energy marker missing")
            force_rows = read_force_dump(case / "probe_forces.lammpstrj")
            forces = {int(row[0]): row[5:8] for row in force_rows}
            if set(forces) != {n_id, h_id, o_id, cl_id}:
                raise ValueError("local force dump has unexpected atom IDs")
            image = read(case / "relaxed_image.lmp", format="lammps-data", atom_style="atomic", Z_of_type=zmap)
            image_ids = np.asarray(image.arrays["id"], dtype=int)
            image_index_by_id = {int(value): i for i, value in enumerate(image_ids)}
            target = atoms.positions[index[h_id]] + np.array([0.0, 0.0, fraction * z_displacement])
            delta, _ = find_mic(image.positions[image_index_by_id[h_id]] - target, image.cell, pbc=image.pbc)
            fixed_z_error = abs(float(delta[2]))
            if fixed_z_error > 1e-4:
                raise ValueError("the constrained hydrogen moved away from its prescribed z coordinate")
            def distance(a, b):
                return float(find_mic(image.positions[image_index_by_id[b]] - image.positions[image_index_by_id[a]],
                                      image.cell, pbc=image.pbc)[1])
            same_heavy = heavy_components(image) == expected_heavy and np.allclose(image.cell.array, atoms.cell.array)
            vectors = np.asarray([image.positions[image_index_by_id[h]] - image.positions[image_index_by_id[n]] for n, h in other_pairs])
            _, distances = find_mic(vectors, image.cell, pbc=image.pbc)
            other_lost = int(np.count_nonzero(distances > float(prior_config["n_h_contact_cutoff_A"])))
            rows.append({"image_index": image_index, "fraction": fraction, "fixed_h_z_displacement_A": fraction * z_displacement,
                         "potential_eV": float(energies[0]), "constrained_max_force_component_eV_A": float(maximum.group(2)),
                         "stopping_criterion": stop.group(1).strip(), "h_z_force_eV_A": float(forces[h_id][2]),
                         "h_xy_force_eV_A": float(np.linalg.norm(forces[h_id][:2])), "n_h_A": distance(n_id, h_id),
                         "h_o_A": distance(h_id, o_id), "cl_o_A": distance(cl_id, o_id), "fixed_h_z_error_A": fixed_z_error,
                         "same_heavy_components_and_cell": same_heavy, "other_initial_n_h_beyond_cutoff": other_lost})
            outputs.extend(record(case / name) for name in ("in.lmp", "lammps.stdout.log", "probe_forces.lammpstrj", "relaxed_image.lmp"))
            status["images"].append(rows[-1])
            status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            print(f"completed axis-scan image {image_index + 1}/{len(fractions)}", flush=True)
        reference = rows[0]["potential_eV"]
        for row in rows:
            row["energy_relative_to_first_image_eV"] = row["potential_eV"] - reference
        table = output / "axis_scan.csv"
        with table.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        brackets = descending_force_brackets([x["fraction"] for x in rows], [x["h_z_force_eV_A"] for x in rows]) if len(rows) > 1 else []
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
