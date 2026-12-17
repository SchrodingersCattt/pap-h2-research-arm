#!/usr/bin/env python3
"""Summarize short same-oxygen contacts around one isotope occupancy candidate."""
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


def verified_table(manifest, name):
    matches = [item for item in manifest["tables"] if Path(item["path"]).name == name]
    if len(matches) != 1 or sha256(Path(matches[0]["path"])) != matches[0]["sha256"]:
        raise ValueError(f"source table is missing or changed: {name}")
    return Path(matches[0]["path"]).resolve()


def contiguous_runs(rows, key_fields):
    if not rows:
        return []
    ordered = sorted(rows, key=lambda x: x["raw_frame"])
    runs, start = [], 0
    for stop in range(1, len(ordered) + 1):
        changed = (stop == len(ordered) or ordered[stop]["raw_frame"] != ordered[stop - 1]["raw_frame"] + 1 or
                   any(ordered[stop][field] != ordered[start][field] for field in key_fields))
        if changed:
            item = {field: ordered[start][field] for field in key_fields}
            item.update({"first_raw_frame": int(ordered[start]["raw_frame"]),
                         "last_raw_frame": int(ordered[stop - 1]["raw_frame"]), "consecutive_snapshots": stop - start})
            runs.append(item)
            start = stop
    return runs


def write_table(path, rows, fields):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-exchange-relay-config/v1":
        raise ValueError("unsupported isotope relay-audit configuration")
    oxygen_path, window_path = Path(config["oxygen_analysis_manifest"]).resolve(), Path(config["window_success"]).resolve()
    if sha256(oxygen_path) != config["oxygen_analysis_manifest_sha256"] or sha256(window_path) != config["window_success_sha256"]:
        raise ValueError("oxygen analysis or raw-window receipt changed")
    oxygen = json.loads(oxygen_path.read_text(encoding="utf-8"))
    window = json.loads(window_path.read_text(encoding="utf-8"))
    if (oxygen.get("status") != "complete" or window.get("status") != "complete" or
            oxygen["window_success"]["sha256"] != config["window_success_sha256"]):
        raise ValueError("oxygen analysis and raw window are not the same completed candidate")
    contacts_path = verified_table(oxygen, "oxygen_contacts.csv")
    water_path = verified_table(oxygen, "water_like_runs.csv")
    window_contacts_path = verified_table(window, "window_contacts.csv")
    contacts = pd.read_csv(contacts_path)
    d = contacts[contacts["atom_label"] == "incoming_D"].copy()
    h = contacts[contacts["atom_label"] == "previous_H"].copy()
    if d["raw_frame"].duplicated().any() or h["raw_frame"].duplicated().any():
        raise ValueError("oxygen audit contains duplicate atom/frame records")
    paired = d.merge(h, on="raw_frame", suffixes=("_d", "_h"), validate="one_to_one")
    if len(paired) != len(d) or len(paired) != len(h):
        raise ValueError("H and D oxygen records do not cover the same frames")
    target_frame = int(window["candidate"]["new_start_frame"])
    target_d = int(window["candidate"]["new_contact_atom_id"])
    window_contacts = pd.read_csv(window_contacts_path)
    target = window_contacts[window_contacts["raw_frame"] == target_frame]
    if len(target) != 1 or int(target.iloc[0]["state"]) != 2 or int(target.iloc[0]["contact_atom_id"]) != target_d:
        raise ValueError("target N–D contact does not match the raw-frame audit")
    shared = paired[(paired["unique_oxygen_atom_id_d"] > 0) &
                    (paired["unique_oxygen_atom_id_d"] == paired["unique_oxygen_atom_id_h"]) &
                    (paired["reacnet_species_smiles_d"] == paired["reacnet_species_smiles_h"])]
    shared_rows = [{"raw_frame": int(row.raw_frame), "oxygen_atom_id": int(row.unique_oxygen_atom_id_d),
                    "species_smiles": row.reacnet_species_smiles_d} for row in shared.itertuples(index=False)]
    shared_runs = [row for row in contiguous_runs(shared_rows, ["oxygen_atom_id", "species_smiles"])
                   if row["consecutive_snapshots"] >= int(config["minimum_shared_snapshots"])]
    for row in shared_runs:
        row["three_h_oxygen_connectivity"] = row["species_smiles"] == config["three_h_oxygen_smiles"]
        row["span_fs"] = (row["last_raw_frame"] - row["first_raw_frame"]) * float(config["trajectory_frame_fs"])
    water = pd.read_csv(water_path)
    incoming_water = water[(water["atom_label"] == "incoming_D") & (water["last_raw_frame"] < target_frame)]
    if incoming_water.empty:
        raise ValueError("no long incoming-D water-like run precedes the target contact")
    after_water = int(incoming_water["last_raw_frame"].max())
    approach = d[(d["raw_frame"] > after_water) & (d["raw_frame"] < target_frame) &
                 (d["unique_oxygen_atom_id"] > 0)]
    approach_rows = [{"raw_frame": int(row.raw_frame), "oxygen_atom_id": int(row.unique_oxygen_atom_id),
                      "species_smiles": row.reacnet_species_smiles} for row in approach.itertuples(index=False)]
    approach_runs = contiguous_runs(approach_rows, ["oxygen_atom_id", "species_smiles"])
    for row in approach_runs:
        row["span_fs"] = (row["last_raw_frame"] - row["first_raw_frame"]) * float(config["trajectory_frame_fs"])
    output = args.output_root.resolve()
    allowed = (ROOT / "data/heating" / config["model"]).resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("relay audit output must be a new child of the model's data/heating directory")
    output.mkdir(parents=True, exist_ok=False)
    shared_path, approach_path = output / "same_oxygen_overlap_runs.csv", output / "incoming_d_oxygen_approach_runs.csv"
    write_table(shared_path, shared_runs, ["oxygen_atom_id", "species_smiles", "first_raw_frame", "last_raw_frame", "consecutive_snapshots", "three_h_oxygen_connectivity", "span_fs"])
    write_table(approach_path, approach_runs, ["oxygen_atom_id", "species_smiles", "first_raw_frame", "last_raw_frame", "consecutive_snapshots", "span_fs"])
    manifest = {"schema": "pap-h2.isotope-exchange-relay-audit/v1", "status": "complete",
                "created_utc": datetime.now(timezone.utc).isoformat(), "config": record(config_path),
                "oxygen_analysis": record(oxygen_path), "window_success": record(window_path),
                "source_tables": [record(contacts_path), record(water_path), record(window_contacts_path)],
                "target_d_n_contact_start_frame": target_frame, "incoming_d_atom_id": target_d,
                "previous_h_atom_id": int(window["candidate"]["previous_contact_atom_id"]),
                "software": record(Path(__file__)), "tables": [record(shared_path), record(approach_path)],
                "claim_boundary": config["claim_boundary"]}
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "shared_runs": shared_runs, "approach_runs": approach_runs}, indent=2))


if __name__ == "__main__":
    main()
