#!/usr/bin/env python3
"""Check whether the fixed-cell reactant can be minimized for a vibration study."""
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
from prepare_isotope_structures import molecule_inventory


def force_projections(atoms, force_path, pairs):
    force_dump = read_force_dump(force_path)
    if len(force_dump) != len(atoms):
        raise ValueError("force dump does not contain the crystal atom count")
    forces = {int(row[0]): row[5:8] for row in force_dump}
    indices = {int(value): index for index, value in enumerate(atoms.arrays["id"])}
    result = []
    for n, h, _ in pairs:
        vector, distance = find_mic(atoms.positions[indices[h]] - atoms.positions[indices[n]], atoms.cell, pbc=atoms.pbc)
        component = float(np.dot(forces[h], vector / distance))
        result.append({"n_atom_id": int(n), "h_atom_id": int(h), "n_h_A": float(distance),
                       "h_force_along_n_to_h_eV_A": component})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--force-preflight-success", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--min-style", choices=("cg", "fire"), default="cg")
    parser.add_argument("--max-iterations", type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.max_iterations <= 10000:
        raise ValueError("max-iterations must be between 1 and 10000")
    manifest_path, success_path = args.input_manifest.resolve(), args.force_preflight_success.resolve()
    config = json.loads(manifest_path.read_text(encoding="utf-8"))
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-preflight-input/v1" or success.get("status") != "passed":
        raise ValueError("a passed, explicit isotope force preflight is required")
    source = Path(config["source_lammps_data"]).resolve()
    baseline_path = Path(config["baseline_input_manifest"]).resolve()
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if sha256(source) != config["source_lammps_data_sha256"] or success["baseline_input_manifest"]["sha256"] != sha256(baseline_path):
        raise ValueError("source structure or baseline provenance changed")
    for model in baseline["models"]:
        if sha256(Path(model["path"])) != model["sha256"]:
            raise ValueError("baseline model artifact changed")
    if baseline["models"] != success["models"]:
        raise ValueError("preflight and baseline model lists differ")
    old_force = success_path.parent / "run0-H/forces.lammpstrj"
    old_input, old_log = success_path.parent / "run0-H/in.lmp", success_path.parent / "run0-H/lammps.stdout.log"
    if not all(path.is_file() for path in (old_force, old_input, old_log)):
        raise FileNotFoundError("the original force-preflight outputs are incomplete")
    zmap = {1: 1, 2: 6, 3: 7, 4: 8, 5: 17, 6: 19}
    original = read(source, format="lammps-data", atom_style="atomic", Z_of_type=zmap)
    molecules, original_pairs, _ = molecule_inventory(original, nh_cutoff=1.224, heavy_bond_scale=1.2,
                                                      expected_formula={"C": 6, "N": 2})
    if len(molecules) != 192 or len(original_pairs) != 384:
        raise ValueError("original DAP-2 topology is not the expected 192 cations")
    output = args.output_root.resolve()
    allowed = Path(config["isotope_lammps_data"]).resolve().parent / "_reactant_vibration_feasibility"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("reactant feasibility output must be a new child of the isotope structure directory")
    output.mkdir(parents=True, exist_ok=False)
    models = [record["path"] for record in baseline["models"]]
    commands = f'''units metal
atom_style atomic
boundary p p p
atom_modify map yes
read_data {source}
mass 1 1.008
mass 2 12.011
mass 3 14.007
mass 4 15.999
mass 5 35.45
mass 6 39.0983
pair_style deepmd {' '.join(models)} out_freq 1000 out_file model_devi.out relative 1.0
pair_coeff * * H C N O Cl K
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 8.0
thermo 25
thermo_style custom step atoms pe fnorm fmax
min_style {args.min_style}
minimize 0.0 1.0e-6 {args.max_iterations} {args.max_iterations * 10}
write_data reactant_minimum.lmp
write_dump all custom minimum_forces.lammpstrj id type x y z fx fy fz modify sort id format float %.17g
'''
    (output / "in.lmp").write_text(commands, encoding="utf-8")
    status = {"schema": "pap-h2.isotope-reactant-minimum-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "source_structure": {"path": str(source), "sha256": sha256(source)},
              "input_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
              "force_preflight": {"path": str(success_path), "sha256": sha256(success_path)},
              "baseline_input": {"path": str(baseline_path), "sha256": sha256(baseline_path)},
              "models": baseline["models"], "minimization": {"cell": "fixed", "style": args.min_style,
              "energy_tolerance": 0.0, "force_tolerance_eV_A": 1e-6, "max_iterations": args.max_iterations,
              "max_evaluations": args.max_iterations * 10},
              "claim_boundary": "Fixed-cell classical potential feasibility only; no transition state, vibrational free energy or experimental KIE."}
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        with (output / "lammps.stdout.log").open("x", encoding="utf-8") as log:
            subprocess.run([config["lammps"], "-in", "in.lmp"], cwd=output, stdout=log, stderr=subprocess.STDOUT,
                           env=environment(Path(config["environment_root"])), timeout=1800, check=True)
        text = (output / "lammps.stdout.log").read_text(encoding="utf-8", errors="replace")
        stopping = re.search(r"Stopping criterion\s*=\s*(.+)", text)
        maximum = re.search(r"Force max component initial, final\s*=\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)", text)
        if not stopping or not maximum:
            raise ValueError("LAMMPS minimization statistics are missing")
        minimum_path = output / "reactant_minimum.lmp"
        minimum = read(minimum_path, format="lammps-data", atom_style="atomic", Z_of_type=zmap)
        final_molecules, final_pairs, _ = molecule_inventory(minimum, nh_cutoff=1.224, heavy_bond_scale=1.2,
                                                            expected_formula={"C": 6, "N": 2})
        same_pairs = {(n, h) for n, h, _ in original_pairs} == {(n, h) for n, h, _ in final_pairs}
        if len(final_molecules) != 192 or not same_pairs or not np.allclose(original.cell.array, minimum.cell.array):
            raise ValueError("minimization changed fixed-cell reactant connectivity")
        before = force_projections(original, old_force, original_pairs)
        after = force_projections(minimum, output / "minimum_forces.lammpstrj", final_pairs)
        before_abs = np.abs([row["h_force_along_n_to_h_eV_A"] for row in before])
        after_abs = np.abs([row["h_force_along_n_to_h_eV_A"] for row in after])
        status.update({"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
            "stopping_criterion": stopping.group(1).strip(), "force_max_initial_eV_A": float(maximum.group(1)),
            "force_max_final_eV_A": float(maximum.group(2)), "same_initial_n_h_pairs": same_pairs,
            "initial_abs_n_h_force_projection_median_eV_A": float(np.median(before_abs)),
            "initial_abs_n_h_force_projection_p95_eV_A": float(np.percentile(before_abs, 95)),
            "minimum_abs_n_h_force_projection_median_eV_A": float(np.median(after_abs)),
            "minimum_abs_n_h_force_projection_p95_eV_A": float(np.percentile(after_abs, 95)),
            "original_force_dump": {"path": str(old_force), "sha256": sha256(old_force)},
            "original_lammps_input": {"path": str(old_input), "sha256": sha256(old_input)},
            "original_lammps_log": {"path": str(old_log), "sha256": sha256(old_log)},
            "output_files": [{"path": str(output / name), "sha256": sha256(output / name)} for name in
                             ("in.lmp", "lammps.stdout.log", "reactant_minimum.lmp", "minimum_forces.lammpstrj")],
            "software": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())}})
        (output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(status, indent=2))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        (output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
