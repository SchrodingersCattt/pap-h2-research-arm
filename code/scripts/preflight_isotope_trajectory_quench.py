#!/usr/bin/env python3
"""Quench one real post-transfer snapshot without claiming a TS or experimental KIE."""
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
from preflight_isotope_product_relaxation import geometry
from preflight_isotope_transfer_scan import heavy_components
from prepare_isotope_structures import molecule_inventory


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def validate_fixture_ids(path, selected_index, expected_atoms):
    with path.open(encoding="utf-8") as stream:
        for index in range(selected_index + 1):
            header = [stream.readline() for _ in range(9)]
            if not header[0] or int(header[3]) != expected_atoms or not header[8].startswith("ITEM: ATOMS "):
                raise ValueError("invalid real-event fixture")
            id_column = header[8].split()[2:].index("id")
            ids = [int(stream.readline().split()[id_column]) for _ in range(expected_atoms)]
            if index == selected_index and set(ids) != set(range(1, expected_atoms + 1)):
                raise ValueError("real-event fixture atom IDs are not unique and contiguous")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--startup-check", action="store_true")
    parser.add_argument("--startup-success", type=Path)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-trajectory-quench-config/v1":
        raise ValueError("unsupported trajectory-quench configuration")
    for key in ("event_manifest", "event_success", "fixture_trajectory", "force_preflight_manifest"):
        if sha256(Path(config[key])) != config[key + "_sha256"]:
            raise ValueError(f"real-event or force-preflight input changed: {key}")
    event_path, success_path = Path(config["event_manifest"]).resolve(), Path(config["event_success"]).resolve()
    event, event_success = json.loads(event_path.read_text(encoding="utf-8")), json.loads(success_path.read_text(encoding="utf-8"))
    if (event_success.get("status") != "passed" or event_success["input_manifest"]["sha256"] != sha256(event_path) or
            int(config["source_frame"]) not in event["frames"]):
        raise ValueError("real-event fixture was not passed for the selected frame")
    if any(int(event[name]) != int(config[key]) for name, key in (("donor_n_atom_id_one_based", "n_atom_id"),
            ("transferred_h_atom_id_one_based", "h_atom_id"), ("acceptor_o_atom_id_one_based", "o_atom_id"))):
        raise ValueError("configured donor/acceptor IDs do not match the verified event")
    preflight_path = Path(config["force_preflight_manifest"]).resolve()
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    source_data, fixture = Path(preflight["source_lammps_data"]).resolve(), Path(config["fixture_trajectory"]).resolve()
    if sha256(source_data) != preflight["source_lammps_data_sha256"]:
        raise ValueError("source crystal changed")
    baseline_path = Path(preflight["baseline_input_manifest"]).resolve()
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    model = baseline["models"][int(config["model_index"])]
    if sha256(Path(model["path"])) != model["sha256"]:
        raise ValueError("deployed potential changed")
    structure_manifest = Path(preflight["isotope_structures_manifest"]).resolve()
    structure_data = json.loads(structure_manifest.read_text(encoding="utf-8"))
    isotope_map_path = Path(preflight["isotope_map"]).resolve()
    if structure_data["isotope_map"]["sha256"] != sha256(isotope_map_path):
        raise ValueError("initial isotope map changed")
    isotope_map = json.loads(isotope_map_path.read_text(encoding="utf-8"))
    if args.startup_check and args.startup_success:
        raise ValueError("startup check and full quench are separate modes")
    if not args.startup_check:
        if not args.startup_success:
            raise ValueError("full quench requires an explicit successful startup check")
        startup = json.loads(args.startup_success.read_text(encoding="utf-8"))
        if (startup.get("status") != "passed" or startup["config"]["sha256"] != sha256(config_path) or
                startup["software"]["driver"]["sha256"] != sha256(Path(__file__).resolve())):
            raise ValueError("startup check is missing, failed, or uses different inputs")
    selected = event["frames"].index(int(config["source_frame"]))
    validate_fixture_ids(fixture, selected, int(event["expected_atoms"]))
    snapshot = read(fixture, format="lammps-dump-text", index=selected, order=True)
    snapshot.new_array("id", np.arange(1, len(snapshot) + 1, dtype=int))
    zmap = {1: 1, 2: 6, 3: 7, 4: 8, 5: 17, 6: 19}
    source = read(source_data, format="lammps-data", atom_style="atomic", Z_of_type=zmap)
    molecules, original_pairs, _ = molecule_inventory(source, nh_cutoff=float(config["n_h_contact_cutoff_A"]),
                                                      heavy_bond_scale=1.2, expected_formula={"C": 6, "N": 2})
    if len(molecules) != 192 or len(original_pairs) != 384:
        raise ValueError("original crystal topology is not the expected DAP-2 structure")
    atom_ids = [int(config[key]) for key in ("n_atom_id", "h_atom_id", "o_atom_id", "cl_atom_id")]
    donor = [m for m in isotope_map["molecules"] if atom_ids[0] in m["nitrogen_atom_ids"]]
    if len(donor) != 1 or atom_ids[1] not in donor[0]["initial_n_h_atom_ids"]:
        raise ValueError("verified event atoms do not match the initial donor mapping")
    initial_geometry = geometry(snapshot, atom_ids, config)
    if (initial_geometry["classification"] != "product-like by distance" or
            initial_geometry["cl_o_A"] >= float(config["cl_o_contact_cutoff_A"])):
        raise ValueError("selected hot snapshot is not the expected local O–H/Cl–O geometry")
    output = args.output_root.resolve()
    allowed = Path(preflight["isotope_lammps_data"]).resolve().parent / "_trajectory_quench_feasibility"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("quench output must be a new child of the isotope structure directory")
    output.mkdir(parents=True, exist_ok=False)
    minimization = dict(config["minimization"])
    if minimization["style"] != "fire" or float(minimization["energy_tolerance"]) != 0:
        raise ValueError("trajectory quench requires the explicit fixed-cell FIRE settings")
    if args.startup_check:
        minimization.update({"max_iterations": 10, "max_evaluations": 100})
    commands = f'''units metal
atom_style atomic
boundary p p p
atom_modify map yes
read_data {source_data}
read_dump {fixture} {int(config['source_timestep'])} x y z box yes replace yes
pair_style deepmd {model['path']} out_freq 1000 out_file model_devi.out relative 1.0
pair_coeff * * H C N O Cl K
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 8.0
thermo 100
thermo_style custom step atoms pe fnorm fmax
group probe id {' '.join(map(str, atom_ids))}
run 0
write_dump probe custom initial_probe.lammpstrj id type x y z fx fy fz modify sort id format float %.17g
min_style fire
minimize 0.0 {float(minimization['force_tolerance_eV_A']):.12g} {int(minimization['max_iterations'])} {int(minimization['max_evaluations'])}
run 0
variable final_pe equal pe
print "FINAL_PE ${{final_pe}}"
write_dump probe custom final_probe.lammpstrj id type x y z fx fy fz modify sort id format float %.17g
write_data quenched.lmp
'''
    (output / "in.lmp").write_text(commands, encoding="utf-8")
    status = {"schema": "pap-h2.isotope-trajectory-quench-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "startup_only": args.startup_check,
              "config": record(config_path), "event_manifest": record(event_path), "event_success": record(success_path),
              "fixture_trajectory": record(fixture), "source_data": record(source_data), "baseline_input": record(baseline_path),
              "isotope_map": record(isotope_map_path), "model": model, "source_frame": config["source_frame"],
              "atom_ids": atom_ids, "minimization": minimization, "initial_geometry": initial_geometry,
              "software": {"driver": record(Path(__file__)), "geometry_helper": record(Path(__file__).parent / "preflight_isotope_product_relaxation.py"),
                           "topology_helper": record(Path(__file__).parent / "preflight_isotope_transfer_scan.py")},
              "claim_boundary": config["claim_boundary"]}
    if args.startup_success:
        status["startup_success"] = record(args.startup_success)
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        with (output / "lammps.stdout.log").open("x", encoding="utf-8") as log:
            subprocess.run([preflight["lammps"], "-in", "in.lmp"], cwd=output, stdout=log, stderr=subprocess.STDOUT,
                           env=environment(Path(preflight["environment_root"])), timeout=int(config["timeout_seconds"]), check=True)
        text = (output / "lammps.stdout.log").read_text(encoding="utf-8", errors="replace")
        stopping = re.search(r"Stopping criterion\s*=\s*(.+)", text)
        maximum = re.search(r"Force max component initial, final\s*=\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)", text)
        energies = re.findall(r"(?m)^\s*FINAL_PE\s+([-+0-9.eE]+)\s*$", text)
        if not stopping or not maximum or len(energies) != 1:
            raise ValueError("quench minimization or energy marker missing")
        probe = read_force_dump(output / "initial_probe.lammpstrj")
        probe_positions = {int(row[0]): row[2:5] for row in probe}
        if set(probe_positions) != set(atom_ids):
            raise ValueError("initial probe atom IDs changed")
        displacements = [find_mic(probe_positions[atom_id] - snapshot.positions[atom_id - 1], snapshot.cell, pbc=snapshot.pbc)[1]
                         for atom_id in atom_ids]
        if max(displacements) > 1e-4:
            raise ValueError("LAMMPS read_dump did not preserve the selected event coordinates")
        final = read(output / "quenched.lmp", format="lammps-data", atom_style="atomic", Z_of_type=zmap)
        final_ids = np.asarray(final.arrays["id"], dtype=int)
        if set(final_ids.tolist()) != set(range(1, len(snapshot) + 1)) or not np.allclose(final.cell.array, snapshot.cell.array):
            raise ValueError("quench output changed atom IDs or fixed cell")
        target_heavy = frozenset(map(int, donor[0]["heavy_atom_ids"]))
        hot_components, final_components = heavy_components(snapshot), heavy_components(final)
        final_index = {int(value): i for i, value in enumerate(final_ids)}
        other_pairs = [(n, h) for n, h, _ in original_pairs if h != atom_ids[1]]
        vectors = np.asarray([final.positions[final_index[h]] - final.positions[final_index[n]] for n, h in other_pairs])
        _, distances = find_mic(vectors, final.cell, pbc=final.pbc)
        final_probe = read_force_dump(output / "final_probe.lammpstrj")
        forces = {int(row[0]): row[5:8] for row in final_probe}
        if set(forces) != set(atom_ids):
            raise ValueError("final probe atom IDs changed")
        status.update({"status": "passed" if args.startup_check else "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "stopping_criterion": stopping.group(1).strip(), "force_max_final_eV_A": float(maximum.group(2)),
                       "h_force_norm_eV_A": float(np.linalg.norm(forces[atom_ids[1]])), "final_potential_eV": float(energies[0]),
                       "final_geometry": geometry(final, atom_ids, config), "max_initial_probe_position_error_A": float(max(displacements)),
                       "target_heavy_component_intact_in_hot_snapshot": target_heavy in hot_components,
                       "target_heavy_component_intact_after_quench": target_heavy in final_components,
                       "hot_heavy_component_count": len(hot_components), "final_heavy_component_count": len(final_components),
                       "other_initial_n_h_beyond_cutoff_after_quench": int(np.count_nonzero(distances > float(config["n_h_contact_cutoff_A"]))),
                       "output_files": [record(output / name) for name in ("in.lmp", "lammps.stdout.log", "initial_probe.lammpstrj",
                                         "final_probe.lammpstrj", "quenched.lmp")]})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: status[key] for key in ("status", "stopping_criterion", "force_max_final_eV_A", "initial_geometry", "final_geometry")}, indent=2))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
