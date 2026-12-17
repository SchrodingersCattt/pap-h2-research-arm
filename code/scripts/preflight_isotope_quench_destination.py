#!/usr/bin/env python3
"""Audit geometric oxygen contacts after one unconverged trajectory quench."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from ase.geometry import find_mic
from ase.io import read
import numpy as np

from preflight_isotope_heating import sha256


ROOT = Path(__file__).resolve().parents[1]


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quench-success", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    success_path = args.quench_success.resolve()
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if success.get("schema") != "pap-h2.isotope-trajectory-quench-preflight/v1" or success.get("status") != "complete":
        raise ValueError("a completed real-snapshot quench is required")
    config_path = Path(success["config"]["path"]).resolve()
    if sha256(config_path) != success["config"]["sha256"]:
        raise ValueError("quench configuration changed")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    sources = [x for x in success["output_files"] if Path(x["path"]).name == "quenched.lmp"]
    if len(sources) != 1 or sha256(Path(sources[0]["path"])) != sources[0]["sha256"]:
        raise ValueError("quenched structure changed")
    source = Path(sources[0]["path"]).resolve()
    atoms = read(source, format="lammps-data", atom_style="atomic", Z_of_type={1: 1, 2: 6, 3: 7, 4: 8, 5: 17, 6: 19})
    ids = np.asarray(atoms.arrays["id"], dtype=int)
    symbols = np.asarray(atoms.get_chemical_symbols())
    index = {int(value): i for i, value in enumerate(ids)}
    h_id = int(config["h_atom_id"])
    if symbols[index[h_id]] != "H":
        raise ValueError("transferred atom is not chemical H")
    oxygen = np.flatnonzero(symbols == "O")
    _, h_o = find_mic(atoms.positions[oxygen] - atoms.positions[index[h_id]], atoms.cell, pbc=atoms.pbc)
    order = np.argsort(h_o)
    chlorine = np.flatnonzero(symbols == "Cl")
    hydrogen = np.flatnonzero(symbols == "H")
    rows = []
    for rank, position in enumerate(order[:5], 1):
        o_index = int(oxygen[position])
        o_id = int(ids[o_index])
        _, o_cl = find_mic(atoms.positions[chlorine] - atoms.positions[o_index], atoms.cell, pbc=atoms.pbc)
        cl_position = int(np.argmin(o_cl))
        cl_index, cl_id = int(chlorine[cl_position]), int(ids[chlorine[cl_position]])
        _, cl_o = find_mic(atoms.positions[oxygen] - atoms.positions[cl_index], atoms.cell, pbc=atoms.pbc)
        _, o_h = find_mic(atoms.positions[hydrogen] - atoms.positions[o_index], atoms.cell, pbc=atoms.pbc)
        o_neighbors = sorted(int(ids[oxygen[j]]) for j in np.flatnonzero(cl_o <= float(config["cl_o_contact_cutoff_A"])))
        h_neighbors = sorted(int(ids[hydrogen[j]]) for j in np.flatnonzero(o_h <= float(config["o_h_contact_cutoff_A"])))
        rows.append({"rank": rank, "h_atom_id": h_id, "oxygen_atom_id": o_id, "h_o_A": float(h_o[position]),
                     "nearest_cl_atom_id": cl_id, "o_cl_A": float(o_cl[cl_position]),
                     "nearest_cl_oxygen_count_within_cutoff": len(o_neighbors),
                     "nearest_cl_oxygen_ids": ";".join(map(str, o_neighbors)),
                     "oxygen_hydrogen_count_within_cutoff": len(h_neighbors),
                     "oxygen_hydrogen_ids": ";".join(map(str, h_neighbors)),
                     "original_event_oxygen": o_id == int(config["o_atom_id"])})
    output = args.output_root.resolve()
    allowed = (ROOT / "data/heating" / config["model"]).resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("quench audit output must be a new child of the model's data/heating directory")
    output.mkdir(parents=True, exist_ok=False)
    table = output / "nearest_oxygen_contacts.csv"
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    manifest = {"schema": "pap-h2.isotope-quench-destination-audit/v1", "status": "complete",
                "created_utc": datetime.now(timezone.utc).isoformat(), "quench_success": record(success_path),
                "config": record(config_path), "quenched_structure": record(source), "software": record(Path(__file__)),
                "quench_stopping_criterion": success["stopping_criterion"], "quench_max_force_component_eV_A": success["force_max_final_eV_A"],
                "other_initial_n_h_beyond_cutoff_after_quench": success["other_initial_n_h_beyond_cutoff_after_quench"],
                "tables": [record(table)],
                "claim_boundary": "Geometric contacts in one unconverged quenched snapshot, not a validated product basin, TS, mechanism, activation barrier, or experimental KIE."}
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "nearest": rows[0], "quench_force_max_eV_A": success["force_max_final_eV_A"]}, indent=2))


if __name__ == "__main__":
    main()
