#!/usr/bin/env python3
"""Recheck a sampled N–H/N–D occupancy candidate at raw frame resolution."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from itertools import islice
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _lib.isotope_exchange import nitrogen_occupancy
from _lib.legacy_npt300 import iter_lammps_dump
from preflight_isotope_heating import sha256


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def extract_window(source, target, first, last, expected_atoms, interval_steps):
    """Copy a bounded set of complete raw frames without changing their contents."""
    found = 0
    with source.open("rb") as stream, target.open("xb") as destination:
        for index in range(last + 1):
            header = [stream.readline() for _ in range(9)]
            if (not header[0] or header[0].strip() != b"ITEM: TIMESTEP" or
                    int(header[1]) != index * interval_steps or int(header[3]) != expected_atoms or
                    not header[8].startswith(b"ITEM: ATOMS ")):
                raise ValueError(f"invalid source trajectory header at frame {index}")
            block = b"".join(islice(stream, expected_atoms))
            if block.count(b"\n") != expected_atoms:
                raise ValueError(f"truncated source trajectory at frame {index}")
            if index >= first:
                destination.writelines(header)
                destination.write(block)
                found += 1
    if found != last - first + 1:
        raise ValueError("the requested raw-frame window is incomplete")
    return found


def occupancy_runs(states, partners, frames):
    runs, start = [], 0
    for stop in range(1, len(states) + 1):
        if stop == len(states) or states[stop] != states[start] or partners[stop] != partners[start]:
            runs.append({"state": int(states[start]), "contact_atom_id": int(partners[start]),
                         "first_raw_frame": int(frames[start]), "last_raw_frame": int(frames[stop - 1]),
                         "consecutive_snapshots": stop - start})
            start = stop
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-exchange-window-config/v1":
        raise ValueError("unsupported exchange-window configuration")
    preflight_path, candidate_path = Path(config["exchange_preflight_success"]), Path(config["candidate_table"])
    if sha256(preflight_path) != config["exchange_preflight_success_sha256"] or sha256(candidate_path) != config["candidate_table_sha256"]:
        raise ValueError("sampled-occupancy preflight or candidate table changed")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight.get("status") != "complete":
        raise ValueError("sampled-occupancy preflight is incomplete")
    candidates = pd.read_csv(candidate_path)
    selected = candidates[(candidates["seed"] == config["seed"]) & (candidates["n_atom_id"] == config["n_atom_id"]) &
                          (candidates["phase"] == config["phase"])]
    if len(selected) != 1:
        raise ValueError("window input must identify one explicit sampled candidate")
    candidate = selected.iloc[0].to_dict()
    if candidate["from_isotope"] != "H" or candidate["to_isotope"] != "D":
        raise ValueError("this explicit candidate is not an H-to-D occupancy switch")
    item = next(x for x in preflight["records"] if x["record_id"] == f'{config["sample_id"]}/T1666/seed-{config["seed"]}')
    for key in ("simulation_success", "raw_trajectory", "isotope_map", "occupancy_matrix"):
        if sha256(Path(item[key]["path"])) != item[key]["sha256"]:
            raise ValueError(f"sampled preflight source changed: {key}")
    mapping = json.loads(Path(item["isotope_map"]["path"]).read_text(encoding="utf-8"))
    d_ids = set(map(int, mapping["selected_atom_ids_one_based"]))
    n_ids = [int(n) for molecule in mapping["molecules"] for n in molecule["nitrogen_atom_ids"]]
    if len(n_ids) != 384 or config["n_atom_id"] not in n_ids:
        raise ValueError("initial nitrogen inventory does not match candidate")
    origin = []
    for site, molecule in enumerate(mapping["molecules"]):
        for n, h in zip(molecule["nitrogen_atom_ids"], molecule["initial_n_h_atom_ids"]):
            if int(h) in (int(candidate["previous_contact_atom_id"]), int(candidate["new_contact_atom_id"])):
                origin.append({"site": site, "initial_n_atom_id": int(n), "initial_h_atom_id": int(h),
                               "initial_isotope": "D" if int(h) in d_ids else "H"})
    if len(origin) != 2:
        raise ValueError("candidate contact atoms are not uniquely identified initial N–H/D atoms")
    first, last = int(config["first_raw_frame"]), int(config["last_raw_frame"])
    if not (0 <= first < int(candidate["previous_end_frame"]) < int(candidate["new_start_frame"]) <=
            int(candidate["confirmation_frame"]) < last < int(candidate["first_persistent_exit_frame"])):
        raise ValueError("window does not bracket the candidate before first persistent exit")
    output = args.output_root.resolve()
    allowed = preflight_path.parent / "_window"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("window output must be a new child of the sampled preflight directory")
    output.mkdir(parents=True, exist_ok=False)
    status = {"schema": "pap-h2.isotope-exchange-window/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "config": record(config_path),
              "sampled_preflight": record(preflight_path), "candidate_table": record(candidate_path),
              "raw_trajectory": item["raw_trajectory"], "isotope_map": item["isotope_map"],
              "software": {"driver": record(Path(__file__)),
                           "occupancy_helper": record(Path(__file__).parent / "_lib/isotope_exchange.py"),
                           "dump_reader": record(Path(__file__).parent / "_lib/legacy_npt300.py")},
              "candidate": candidate, "initial_origins": origin, "claim_boundary": config["claim_boundary"]}
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        raw_window = output / "raw_window.lammpstrj"
        count = extract_window(Path(item["raw_trajectory"]["path"]), raw_window, first, last, 7296,
                               int(config["raw_dump_interval_steps"]))
        sampled = np.load(item["occupancy_matrix"]["path"])
        sample_frames = sampled["raw_frames"]
        n_column = n_ids.index(int(config["n_atom_id"]))
        if sampled["nitrogen_atom_ids"].tolist() != n_ids:
            raise ValueError("sampled occupancy nitrogen ordering changed")
        rows, comparisons = [], 0
        for index, frame in enumerate(iter_lammps_dump(raw_window)):
            raw_frame = first + index
            if frame.timestep != raw_frame * int(config["raw_dump_interval_steps"]):
                raise ValueError("window frame timestep mismatch")
            state, partner = nitrogen_occupancy(frame.positions, frame.cell, frame.atom_types, n_ids, d_ids,
                                                float(config["n_h_contact_cutoff_A"]))
            location = int(np.searchsorted(sample_frames, raw_frame))
            if location < len(sample_frames) and sample_frames[location] == raw_frame:
                if (state[n_column] != sampled["occupancy_states"][location, n_column] or
                        partner[n_column] != sampled["contact_atom_ids"][location, n_column]):
                    raise ValueError("raw-frame occupancy disagrees with the 100 fs sampled audit")
                comparisons += 1
            rows.append({"raw_frame": raw_frame, "time_fs": raw_frame * float(config["trajectory_frame_fs"]),
                         "state": int(state[n_column]), "contact_atom_id": int(partner[n_column])})
        if len(rows) != count or comparisons < 2:
            raise ValueError("raw-frame window or sampled comparison is incomplete")
        states = np.asarray([r["state"] for r in rows]); partners = np.asarray([r["contact_atom_id"] for r in rows])
        frames = np.asarray([r["raw_frame"] for r in rows])
        runs = occupancy_runs(states, partners, frames)
        matching = [run for run in runs if run["state"] == 2 and run["contact_atom_id"] == int(candidate["new_contact_atom_id"]) and
                    run["first_raw_frame"] <= int(candidate["new_start_frame"]) <= run["last_raw_frame"] and
                    run["consecutive_snapshots"] >= int(config["minimum_contiguous_snapshots"])]
        for name, data in (("window_contacts.csv", rows), ("window_runs.csv", runs)):
            with (output / name).open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
        status.update({"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "raw_window": record(raw_window), "compared_100fs_snapshots": comparisons,
                       "same_D_contact_spans_at_least_500fs": bool(matching), "matching_runs": matching,
                       "tables": [record(output / "window_contacts.csv"), record(output / "window_runs.csv")]})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "complete", "same_D_contact_spans_at_least_500fs": bool(matching),
                          "matching_runs": matching, "initial_origins": origin}, indent=2))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
