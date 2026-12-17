#!/usr/bin/env python3
"""Audit sampled N–H/N–D occupancy switches without claiming direct exchange."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _lib.fast_lammps import sample_lammps_dump
from _lib.isotope_exchange import nitrogen_occupancy, sampled_isotope_switches
from _lib.legacy_npt300 import iter_lammps_dump
from preflight_isotope_heating import sha256


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def write_csv(path, rows, fields):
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
    if config.get("schema") != "pap-h2.isotope-exchange-preflight-config/v1":
        raise ValueError("unsupported isotope occupancy diagnostic configuration")
    for key in ("simulation_manifest", "persistent_analysis_manifest", "persistent_exits", "fixture_success"):
        if sha256(Path(config[key])) != config[key + "_sha256"]:
            raise ValueError(f"input provenance changed: {key}")
    fixture = json.loads(Path(config["fixture_success"]).read_text(encoding="utf-8"))
    helper_path = Path(__file__).parent / "_lib/isotope_exchange.py"
    if fixture.get("status") != "passed" or fixture["helper"]["sha256"] != sha256(helper_path):
        raise ValueError("the known-event occupancy fixture or helper hash did not pass")
    analysis = json.loads(Path(config["persistent_analysis_manifest"]).read_text(encoding="utf-8"))
    entry = [x for x in analysis["tables"] if x["path"] == "audit/persistent_exits.csv"]
    if (len(entry) != 1 or entry[0]["sha256"] != config["persistent_exits_sha256"] or
            float(analysis["scientific_contract"]["persistent_window_fs"]) != 500):
        raise ValueError("the existing 500 fs first-exit audit does not match")
    simulation = json.loads(Path(config["simulation_manifest"]).read_text(encoding="utf-8"))
    records = [r for r in simulation["records"] if r["sample_id"] == config["sample_id"] and
               int(r["temperature_K"]) == int(config["temperature_K"]) and int(r["seed"]) in config["seeds"]]
    if len(records) != len(config["seeds"]) or {int(r["seed"]) for r in records} != set(config["seeds"]):
        raise ValueError("sampled isotope records do not match the explicit seed list")
    persistent = pd.read_csv(config["persistent_exits"])
    output = args.output_root.resolve()
    first = Path(records[0]["output_dir"]).resolve()
    allowed = first.parents[1] / "_exchange_preflight"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("occupancy diagnostic output must be a new child of the sample preflight directory")
    output.mkdir(parents=True, exist_ok=False)
    status = {"schema": "pap-h2.isotope-exchange-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "config": record(config_path),
              "fixture": record(config["fixture_success"]), "first_exit_analysis": record(config["persistent_analysis_manifest"]),
              "first_exit_table": record(config["persistent_exits"]),
              "software": {"driver": record(Path(__file__)), "occupancy_helper": record(helper_path),
                           "sampler": record(Path(__file__).parent / "_lib/fast_lammps.py"),
                           "dump_reader": record(Path(__file__).parent / "_lib/legacy_npt300.py")},
              "claim_boundary": config["claim_boundary"], "records": []}
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        all_timeline, all_events, all_summary = [], [], []
        for item in sorted(records, key=lambda x: int(x["seed"])):
            seed = int(item["seed"])
            success_path = Path(item["output_dir"]) / "SUCCESS.json"
            success = json.loads(success_path.read_text(encoding="utf-8"))
            if (success.get("status") != "complete" or success["record"]["record_id"] != item["record_id"] or
                    int(success["trajectory"]["frames"]) != 10001):
                raise ValueError(f"simulation receipt is incomplete: {item['record_id']}")
            trajectory, map_path = Path(success["trajectory"]["path"]), Path(item["isotope_map"])
            if sha256(trajectory) != success["trajectory"]["sha256"] or sha256(map_path) != success["isotope_map"]["sha256"]:
                raise ValueError("raw isotope trajectory or atom map changed")
            mapping = json.loads(map_path.read_text(encoding="utf-8"))
            d_ids = set(map(int, mapping["selected_atom_ids_one_based"]))
            molecules = mapping["molecules"]
            if len(d_ids) != 192 or len(molecules) != 192:
                raise ValueError("expected 192 initial D labels across 192 A-site molecules")
            per_seed = persistent[(persistent["material"] == "DAP-2") &
                                  (persistent["temperature_K"] == config["temperature_K"]) &
                                  (persistent["seed"] == seed) & (persistent["persistence_fs"] == 500)].sort_values("site")
            if len(per_seed) != 192 or per_seed["site"].astype(int).tolist() != list(range(192)):
                raise ValueError("first-exit audit lacks the complete ordered A-site list")
            n_ids, initial_h_ids, sites, exit_frames = [], [], [], []
            for site, (molecule, row) in enumerate(zip(molecules, per_seed.to_dict("records"))):
                heavy = {int(x) + 1 for x in row["parent_heavy_ids_zero_based"].split(";")}
                if heavy != set(map(int, molecule["heavy_atom_ids"])):
                    raise ValueError("first-exit A-site ordering does not match the isotope map")
                ns, hs = molecule["nitrogen_atom_ids"], molecule["initial_n_h_atom_ids"]
                if len(ns) != 2 or len(hs) != 2:
                    raise ValueError("expected two N–H positions per A site")
                for n, h in zip(ns, hs):
                    n_ids.append(int(n)); initial_h_ids.append(int(h)); sites.append(site)
                    exit_frames.append(None if pd.isna(row["exit_frame"]) else int(row["exit_frame"]))
            if len(set(n_ids)) != 384 or len(set(initial_h_ids)) != 384:
                raise ValueError("initial N–H atom mapping is not one to one")
            initial = np.asarray([2 if h in d_ids else 1 for h in initial_h_ids], dtype=np.uint8)
            run = output / f"seed-{seed}"
            run.mkdir()
            sampled = run / "sampled_raw_isotopes.lammpstrj"
            sample_lammps_dump(trajectory, sampled, int(config["sample_stride_frames"]))
            state_rows, partner_rows, raw_frames = [], [], []
            for frame in iter_lammps_dump(sampled):
                if frame.timestep % int(config["raw_dump_interval_steps"]):
                    raise ValueError("sampled timestep does not match original dump interval")
                raw_frame = frame.timestep // int(config["raw_dump_interval_steps"])
                state, partner = nitrogen_occupancy(frame.positions, frame.cell, frame.atom_types, n_ids, d_ids,
                                                    float(config["n_h_contact_cutoff_A"]))
                state_rows.append(state); partner_rows.append(partner); raw_frames.append(raw_frame)
            states = np.asarray(state_rows, dtype=np.uint8)
            partners = np.asarray(partner_rows, dtype=np.int32)
            frames = np.asarray(raw_frames, dtype=int)
            expected = np.arange(0, 10001, int(config["sample_stride_frames"]))
            if states.shape != (int(config["expected_sampled_frames"]), 384) or not np.array_equal(frames, expected):
                raise ValueError("sampled raw trajectory does not span the expected frames")
            matrix_path = run / "sampled_occupancy.npz"
            np.savez_compressed(matrix_path, raw_frames=frames, nitrogen_atom_ids=np.asarray(n_ids),
                                initial_h_atom_ids=np.asarray(initial_h_ids), initial_isotope_states=initial,
                                occupancy_states=states, contact_atom_ids=partners)
            for row_index, frame in enumerate(frames):
                state = states[row_index]
                all_timeline.append({"seed": seed, "raw_frame": int(frame), "time_fs": float(frame * config["trajectory_frame_fs"]),
                    "unique_H": int(np.count_nonzero(state == 1)), "unique_D": int(np.count_nonzero(state == 2)),
                    "none": int(np.count_nonzero(state == 0)), "ambiguous": int(np.count_nonzero(state == 3)),
                    "unique_isotope_differs_from_initial": int(np.count_nonzero(np.isin(state, [1, 2]) & (state != initial)))})
            seed_events = []
            for column, n_id in enumerate(n_ids):
                for event in sampled_isotope_switches(states[:, column], frames, int(config["minimum_consecutive_samples"])):
                    confirmation, start, previous_end = event["confirmation_frame"], event["new_start_frame"], event["previous_end_frame"]
                    start_i = int(np.searchsorted(frames, start)); end_i = int(np.searchsorted(frames, previous_end))
                    exit_frame = exit_frames[column]
                    event.update({"seed": seed, "site": sites[column], "n_atom_id": n_id,
                        "initial_h_atom_id": initial_h_ids[column], "initial_isotope": "D" if initial[column] == 2 else "H",
                        "previous_contact_atom_id": int(partners[end_i, column]), "new_contact_atom_id": int(partners[start_i, column]),
                        "first_persistent_exit_frame": "" if exit_frame is None else exit_frame,
                        "phase": "confirmed_before_first_exit" if exit_frame is None or confirmation < exit_frame else "at_or_after_first_exit"})
                    seed_events.append(event)
            all_events.extend(seed_events)
            first_state = states[0]
            all_summary.append({"seed": seed, "sampled_frames": len(frames), "nitrogen_sites": len(n_ids),
                "initial_D_labels": int(np.count_nonzero(initial == 2)),
                "at_frame0_unique_isotope_differs_from_initial": int(np.count_nonzero(np.isin(first_state, [1, 2]) & (first_state != initial))),
                "at_frame0_none": int(np.count_nonzero(first_state == 0)), "at_frame0_ambiguous": int(np.count_nonzero(first_state == 3)),
                "sampled_switch_candidates": len(seed_events),
                "unique_nitrogens_with_candidates": len({row["n_atom_id"] for row in seed_events}),
                "confirmed_before_first_exit": sum(row["phase"] == "confirmed_before_first_exit" for row in seed_events),
                "at_or_after_first_exit": sum(row["phase"] == "at_or_after_first_exit" for row in seed_events)})
            status["records"].append({"record_id": item["record_id"], "simulation_success": record(success_path),
                "raw_trajectory": record(trajectory), "isotope_map": record(map_path),
                "sampled_trajectory": record(sampled), "occupancy_matrix": record(matrix_path)})
            status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            print(f"completed sampled occupancy: {item['record_id']}", flush=True)
        timeline_fields = ["seed", "raw_frame", "time_fs", "unique_H", "unique_D", "none", "ambiguous", "unique_isotope_differs_from_initial"]
        event_fields = ["seed", "site", "n_atom_id", "initial_h_atom_id", "initial_isotope", "from_isotope", "to_isotope",
                        "previous_end_frame", "new_start_frame", "confirmation_frame", "unresolved_sample_count",
                        "previous_contact_atom_id", "new_contact_atom_id", "first_persistent_exit_frame", "phase"]
        summary_fields = list(all_summary[0])
        for name, rows, fields in (("sampled_timeline.csv", all_timeline, timeline_fields),
                                   ("sampled_switch_candidates.csv", all_events, event_fields),
                                   ("summary_by_seed.csv", all_summary, summary_fields)):
            write_csv(output / name, rows, fields)
        status.update({"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "tables": [record(output / name) for name in ("sampled_timeline.csv", "sampled_switch_candidates.csv", "summary_by_seed.csv")],
                       "sampling": {"stride_original_frames": config["sample_stride_frames"],
                           "snapshot_spacing_fs": config["sample_stride_frames"] * config["trajectory_frame_fs"],
                           "minimum_consecutive_samples": config["minimum_consecutive_samples"],
                           "span_fs": (config["minimum_consecutive_samples"] - 1) * config["sample_stride_frames"] * config["trajectory_frame_fs"],
                           "n_h_contact_cutoff_A": config["n_h_contact_cutoff_A"]}})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "complete", "summary": all_summary}, indent=2))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
