#!/usr/bin/env python3
"""Check four deployed models at the same fixed reactant geometry."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from ase.io import read
import numpy as np

from preflight_isotope_heating import environment, potential_from_log, read_force_dump, render_run0, sha256
from preflight_isotope_reactant_minimum import force_projections
from prepare_isotope_structures import molecule_inventory


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    input_path = args.input_manifest.resolve()
    config = json.loads(input_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-local-hessian-input/v1":
        raise ValueError("unsupported explicit local feasibility input")
    receipt_path = Path(config["minimum_receipt"]).resolve()
    if sha256(receipt_path) != config["minimum_receipt_sha256"]:
        raise ValueError("minimum receipt changed")
    minimum = json.loads(receipt_path.read_text(encoding="utf-8"))
    if minimum.get("status") != "complete" or not minimum.get("same_initial_n_h_pairs"):
        raise ValueError("minimum preflight has not completed with the initial topology")
    sources = [x for x in minimum["output_files"] if Path(x["path"]).name == "reactant_minimum.lmp"]
    forces = [x for x in minimum["output_files"] if Path(x["path"]).name == "minimum_forces.lammpstrj"]
    if len(sources) != 1 or len(forces) != 1 or any(sha256(Path(x["path"])) != x["sha256"] for x in sources + forces):
        raise ValueError("minimum structure or force dump changed")
    for model in minimum["models"]:
        if sha256(Path(model["path"])) != model["sha256"]:
            raise ValueError("deployed model artifact changed")
    preflight_path = Path(minimum["input_manifest"]["path"])
    if sha256(preflight_path) != minimum["input_manifest"]["sha256"]:
        raise ValueError("minimum source configuration changed")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    source = Path(sources[0]["path"])
    atoms = read(source, format="lammps-data", atom_style="atomic", Z_of_type={1: 1, 2: 6, 3: 7, 4: 8, 5: 17, 6: 19})
    molecules, pairs, _ = molecule_inventory(atoms, nh_cutoff=1.224, heavy_bond_scale=1.2, expected_formula={"C": 6, "N": 2})
    if len(molecules) != 192 or len(pairs) != 384:
        raise ValueError("reactant structure does not retain the expected topology")
    output = args.output_root.resolve()
    allowed = Path(preflight["isotope_lammps_data"]).resolve().parent / "_model_minimum_sensitivity"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("model sensitivity output must be a new child of the sample structure directory")
    output.mkdir(parents=True, exist_ok=False)
    status = {"schema": "pap-h2.isotope-model-minimum-sensitivity/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "input_manifest": record(input_path),
              "minimum_receipt": record(receipt_path), "minimum_structure": record(source),
              "minimum_force_dump": record(forces[0]["path"]), "models": minimum["models"],
              "software": {"driver": record(Path(__file__)), "preflight_helper": record(Path(__file__).parent / "preflight_isotope_heating.py"),
                           "projection_helper": record(Path(__file__).parent / "preflight_isotope_reactant_minimum.py")},
              "claim_boundary": "Same-geometry model-force sensitivity, not reference-force accuracy or a transition-state KIE."}
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        old_force = read_force_dump(Path(forces[0]["path"]))
        rows, source_files = [], []
        for index, model in enumerate(minimum["models"]):
            case = output / f"model-{index}"
            case.mkdir()
            (case / "in.lmp").write_text(render_run0(source, ["H", "C", "N", "O", "Cl", "K"],
                [1.008, 12.011, 14.007, 15.999, 35.45, 39.0983], [model["path"]]), encoding="utf-8")
            with (case / "lammps.stdout.log").open("x", encoding="utf-8") as log:
                subprocess.run([preflight["lammps"], "-in", "in.lmp"], cwd=case, stdout=log, stderr=subprocess.STDOUT,
                               env=environment(Path(preflight["environment_root"])), timeout=300, check=True)
            force_path = case / "forces.lammpstrj"
            current = read_force_dump(force_path)
            if not np.array_equal(current[:, 0], old_force[:, 0]):
                raise ValueError("model force dump has different atom IDs")
            projection = force_projections(atoms, force_path, pairs)
            abs_nh = np.abs([x["h_force_along_n_to_h_eV_A"] for x in projection])
            rows.append({"model_index": index, "model_sha256": model["sha256"],
                "potential_eV_per_atom": potential_from_log(case / "lammps.stdout.log") / len(atoms),
                "max_force_component_eV_A": float(np.max(np.abs(current[:, 5:8]))),
                "median_abs_n_h_force_projection_eV_A": float(np.median(abs_nh)),
                "p95_abs_n_h_force_projection_eV_A": float(np.percentile(abs_nh, 95)),
                "max_component_difference_from_minimum_force_eV_A": float(np.max(np.abs(current[:, 5:8] - old_force[:, 5:8])))})
            source_files.extend(record(case / name) for name in ("in.lmp", "lammps.stdout.log", "forces.lammpstrj"))
        table = output / "same_geometry_model_forces.csv"
        with table.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        status.update({"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "table": record(table), "output_files": source_files})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "complete", "models": rows}, indent=2))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
