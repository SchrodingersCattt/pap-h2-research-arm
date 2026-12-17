#!/usr/bin/env python3
"""Cross-check oxygen contacts and ReacNet species for one isotope candidate."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from _lib.isotope_oxygen import oxygen_contacts, water_like_runs
from _lib.legacy_heating import read_routes
from _lib.legacy_npt300 import iter_lammps_dump
from preflight_isotope_heating import sha256


ROOT = Path(__file__).resolve().parents[1]


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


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
    if config.get("schema") != "pap-h2.isotope-exchange-oxygen-config/v1":
        raise ValueError("unsupported oxygen-contact audit configuration")
    window_path, reacnet_path = Path(config["window_success"]).resolve(), Path(config["reacnet_success"]).resolve()
    if sha256(window_path) != config["window_success_sha256"] or sha256(reacnet_path) != config["reacnet_success_sha256"]:
        raise ValueError("raw-window or ReacNet receipt changed")
    window = json.loads(window_path.read_text(encoding="utf-8"))
    reacnet = json.loads(reacnet_path.read_text(encoding="utf-8"))
    if window.get("status") != "complete" or reacnet.get("status") != "complete":
        raise ValueError("raw-window or ReacNet processing is incomplete")
    raw_window, map_path = Path(window["raw_window"]["path"]).resolve(), Path(window["isotope_map"]["path"]).resolve()
    route_path = Path(reacnet["sidecars"]["route"]["path"]).resolve()
    if (sha256(raw_window) != window["raw_window"]["sha256"] or sha256(map_path) != window["isotope_map"]["sha256"] or
            sha256(route_path) != config["route_sha256"] or reacnet["sidecars"]["route"]["sha256"] != config["route_sha256"]):
        raise ValueError("raw frames, isotope map, or route sidecar changed")
    exchange_path = Path(window["sampled_preflight"]["path"]).resolve()
    if sha256(exchange_path) != window["sampled_preflight"]["sha256"]:
        raise ValueError("sampled preflight changed")
    exchange = json.loads(exchange_path.read_text(encoding="utf-8"))
    candidate = window["candidate"]
    seed = int(candidate["seed"])
    items = [x for x in exchange["records"] if x["record_id"].endswith(f"/seed-{seed}")]
    if len(items) != 1 or items[0]["simulation_success"]["sha256"] != reacnet["simulation_success"]["sha256"]:
        raise ValueError("raw window and ReacNet route come from different simulation receipts")
    mapping = json.loads(map_path.read_text(encoding="utf-8"))
    selected_d = set(map(int, mapping["selected_atom_ids_one_based"]))
    d_atom, h_atom = int(candidate["new_contact_atom_id"]), int(candidate["previous_contact_atom_id"])
    if d_atom not in selected_d or h_atom in selected_d:
        raise ValueError("candidate isotope atom IDs do not match the initial map")
    routes = read_routes(route_path, {d_atom - 1, h_atom - 1})
    route_starts = {atom: [int(frame) for frame, _ in routes[atom - 1]] for atom in (d_atom, h_atom)}
    window_config_path = Path(window["config"]["path"]).resolve()
    if sha256(window_config_path) != window["config"]["sha256"]:
        raise ValueError("raw-window configuration changed")
    window_config = json.loads(window_config_path.read_text(encoding="utf-8"))
    first, last = int(window_config["first_raw_frame"]), int(window_config["last_raw_frame"])
    if float(window_config["trajectory_frame_fs"]) != float(config["trajectory_frame_fs"]):
        raise ValueError("raw-frame time scale differs from oxygen-audit configuration")
    output = args.output_root.resolve()
    allowed = (ROOT / "data/heating" / config["model"]).resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("oxygen audit output must be a new child of the model's data/heating directory")
    output.mkdir(parents=True, exist_ok=False)
    status = {"schema": "pap-h2.isotope-exchange-oxygen-audit/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "config": record(config_path),
              "window_success": record(window_path), "sampled_preflight": record(exchange_path),
              "reacnet_success": record(reacnet_path), "route": record(route_path),
              "raw_window": record(raw_window), "isotope_map": record(map_path),
              "software": {"driver": record(Path(__file__)), "oxygen_helper": record(Path(__file__).parent / "_lib/isotope_oxygen.py"),
                           "route_reader": record(Path(__file__).parent / "_lib/legacy_heating.py"),
                           "dump_reader": record(Path(__file__).parent / "_lib/legacy_npt300.py")},
              "claim_boundary": config["claim_boundary"]}
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        rows = []
        by_atom = {d_atom: {"frames": [], "oxygen": [], "water": []}, h_atom: {"frames": [], "oxygen": [], "water": []}}
        for index, frame in enumerate(iter_lammps_dump(raw_window)):
            raw_frame = first + index
            if frame.timestep != raw_frame * int(window_config["raw_dump_interval_steps"]):
                raise ValueError("raw-window timestep mismatch")
            if set((np.flatnonzero(frame.atom_types == 7) + 1).tolist()) != selected_d:
                raise ValueError("raw D atom IDs differ from the initial isotope map")
            oxygen, counts = oxygen_contacts(frame.positions, frame.cell, frame.atom_types, [d_atom, h_atom],
                                             float(config["oxygen_hydrogen_cutoff_A"]))
            for offset, (label, atom_id) in enumerate((("incoming_D", d_atom), ("previous_H", h_atom))):
                route_index = bisect_right(route_starts[atom_id], raw_frame) - 1
                if route_index < 0:
                    raise ValueError("route has no species at the selected frame")
                smiles = routes[atom_id - 1][route_index][1]
                water = smiles == config["water_like_smiles"]
                rows.append({"raw_frame": raw_frame, "time_fs": raw_frame * float(config["trajectory_frame_fs"]),
                             "atom_label": label, "atom_id": atom_id, "unique_oxygen_atom_id": int(oxygen[offset]),
                             "oxygen_contact_count": int(counts[offset]), "reacnet_species_smiles": smiles,
                             "reacnet_water_like": water})
                by_atom[atom_id]["frames"].append(raw_frame)
                by_atom[atom_id]["oxygen"].append(int(oxygen[offset]))
                by_atom[atom_id]["water"].append(water)
        if len(rows) != 2 * (last - first + 1):
            raise ValueError("raw window does not have the expected number of frames")
        runs = []
        for label, atom_id in (("incoming_D", d_atom), ("previous_H", h_atom)):
            series = by_atom[atom_id]
            for run in water_like_runs(series["frames"], series["oxygen"], series["water"], int(config["minimum_contiguous_snapshots"])):
                runs.append({"atom_label": label, "atom_id": atom_id, **run,
                             "span_fs": (run["last_raw_frame"] - run["first_raw_frame"]) * float(config["trajectory_frame_fs"])})
        pairs = []
        for d_run in [x for x in runs if x["atom_label"] == "incoming_D"]:
            for h_run in [x for x in runs if x["atom_label"] == "previous_H"]:
                if d_run["oxygen_atom_id"] == h_run["oxygen_atom_id"] and d_run["last_raw_frame"] < h_run["first_raw_frame"]:
                    pairs.append({"oxygen_atom_id": d_run["oxygen_atom_id"], "d_first_frame": d_run["first_raw_frame"],
                                  "d_last_frame": d_run["last_raw_frame"], "h_first_frame": h_run["first_raw_frame"],
                                  "h_last_frame": h_run["last_raw_frame"],
                                  "new_d_n_contact_start_frame": int(candidate["new_start_frame"])})
        contacts_path, runs_path, pairs_path = (output / "oxygen_contacts.csv", output / "water_like_runs.csv", output / "same_oxygen_candidates.csv")
        write_table(contacts_path, rows, ["raw_frame", "time_fs", "atom_label", "atom_id", "unique_oxygen_atom_id", "oxygen_contact_count", "reacnet_species_smiles", "reacnet_water_like"])
        write_table(runs_path, runs, ["atom_label", "atom_id", "oxygen_atom_id", "first_raw_frame", "last_raw_frame", "consecutive_snapshots", "span_fs"])
        write_table(pairs_path, pairs, ["oxygen_atom_id", "d_first_frame", "d_last_frame", "h_first_frame", "h_last_frame", "new_d_n_contact_start_frame"])
        status.update({"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "same_oxygen_candidate_count": len(pairs), "water_like_runs": runs,
                       "tables": [record(contacts_path), record(runs_path), record(pairs_path)]})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "analysis_manifest.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "complete", "same_oxygen_candidates": pairs, "water_like_runs": runs}, indent=2))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
