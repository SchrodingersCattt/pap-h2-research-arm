#!/usr/bin/env python3
"""Reconcile initial isotope origins with first-exit audit for one candidate."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

from preflight_isotope_heating import sha256

ROOT = Path(__file__).resolve().parents[1]


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--window-success", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    config_path, window_path = args.config.resolve(), args.window_success.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    window = json.loads(window_path.read_text(encoding="utf-8"))
    if (config.get("schema") != "pap-h2.isotope-exchange-window-config/v1" or window.get("status") != "complete" or
            window["config"]["sha256"] != sha256(config_path)):
        raise ValueError("raw-window receipt and configuration do not match")
    exchange_path = Path(config["exchange_preflight_success"]).resolve()
    if sha256(exchange_path) != config["exchange_preflight_success_sha256"]:
        raise ValueError("sampled occupancy preflight changed")
    exchange = json.loads(exchange_path.read_text(encoding="utf-8"))
    audit_path = Path(exchange["first_exit_table"]["path"]).resolve()
    if sha256(audit_path) != exchange["first_exit_table"]["sha256"]:
        raise ValueError("first-exit audit changed")
    map_path = Path(window["isotope_map"]["path"]).resolve()
    if sha256(map_path) != window["isotope_map"]["sha256"]:
        raise ValueError("initial isotope map changed")
    mapping = json.loads(map_path.read_text(encoding="utf-8"))
    audit = pd.read_csv(audit_path)
    candidate = window["candidate"]
    seed = int(config["seed"])
    subset = audit[(audit["material"] == "DAP-2") & (audit["temperature_K"] == 1666) &
                   (audit["seed"] == seed) & (audit["persistence_fs"] == 500)]
    rows = []
    for origin in window["initial_origins"]:
        site = int(origin["site"])
        molecule = mapping["molecules"][site]
        match = subset[subset["site"] == site]
        if len(match) != 1:
            raise ValueError("each initial isotope origin needs one first-exit audit row")
        item = match.iloc[0]
        heavy = {int(value) + 1 for value in item["parent_heavy_ids_zero_based"].split(";")}
        if heavy != set(map(int, molecule["heavy_atom_ids"])):
            raise ValueError("initial isotope site does not match the audited heavy atoms")
        atom_id = int(origin["initial_h_atom_id"])
        if atom_id == int(candidate["previous_contact_atom_id"]):
            role = "previous_H_on_target_N"
        elif atom_id == int(candidate["new_contact_atom_id"]):
            role = "incoming_D_initial_origin"
        else:
            raise ValueError("origin atom is not part of the candidate")
        exit_frame = None if pd.isna(item["exit_frame"]) else int(item["exit_frame"])
        rows.append({"seed": seed, "role": role, "initial_site": site,
                     "initial_n_atom_id": int(origin["initial_n_atom_id"]), "isotope_atom_id": atom_id,
                     "initial_isotope": origin["initial_isotope"], "first_persistent_exit_frame": exit_frame if exit_frame is not None else "",
                     "first_persistent_exit_time_fs": exit_frame * float(config["trajectory_frame_fs"]) if exit_frame is not None else "",
                     "first_exit_pathway": item["pathway"],
                     "exit_precedes_new_D_contact": exit_frame is not None and exit_frame < int(candidate["new_start_frame"])})
    if {row["role"] for row in rows} != {"previous_H_on_target_N", "incoming_D_initial_origin"}:
        raise ValueError("candidate origins are incomplete")
    output = args.output_root.resolve()
    allowed = (ROOT / "data/heating" / config["model"]).resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("origin audit output must be a new child of the model's data/heating directory")
    output.mkdir(parents=True, exist_ok=False)
    table = output / "candidate_origin_first_exits.csv"
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    manifest = {"schema": "pap-h2.isotope-exchange-origin-audit/v1", "status": "complete",
                "created_utc": datetime.now(timezone.utc).isoformat(), "config": record(config_path),
                "window_success": record(window_path), "sampled_preflight": record(exchange_path),
                "first_exit_table": record(audit_path), "isotope_map": record(map_path),
                "software": record(Path(__file__)), "tables": [record(table)],
                "claim_boundary": "Initial-site first-exit context for one occupancy candidate; no direct exchange mechanism or KIE is inferred."}
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(output), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
