#!/usr/bin/env python3
"""Trace sampled N-contact histories for one raw-validated isotope candidate."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from preflight_isotope_heating import sha256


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
    exchange_path = Path(config["exchange_preflight_success"])
    if sha256(exchange_path) != config["exchange_preflight_success_sha256"]:
        raise ValueError("sampled occupancy preflight changed")
    exchange = json.loads(exchange_path.read_text(encoding="utf-8"))
    item = next(x for x in exchange["records"] if x["record_id"] == f'{config["sample_id"]}/T1666/seed-{config["seed"]}')
    matrix_path = Path(item["occupancy_matrix"]["path"])
    if sha256(matrix_path) != item["occupancy_matrix"]["sha256"]:
        raise ValueError("sampled contact matrix changed")
    candidate = window["candidate"]
    atoms = [("previous_H", int(candidate["previous_contact_atom_id"])),
             ("new_D", int(candidate["new_contact_atom_id"]))]
    data = np.load(matrix_path)
    frames, n_ids, contacts = data["raw_frames"], data["nitrogen_atom_ids"], data["contact_atom_ids"]
    if contacts.shape != (len(frames), len(n_ids)) or (np.diff(frames) <= 0).any():
        raise ValueError("sampled contact matrix dimensions or frame order are invalid")
    keep = frames <= int(config["last_raw_frame"])
    frames, contacts = frames[keep], contacts[keep]
    histories = []
    for label, atom_id in atoms:
        assignments = []
        for row in contacts:
            hits = np.flatnonzero(row == atom_id)
            if len(hits) > 1:
                raise ValueError("one hydrogen atom is uniquely assigned to multiple nitrogens")
            assignments.append(int(n_ids[hits[0]]) if len(hits) else 0)
        start = 0
        for stop in range(1, len(assignments) + 1):
            if stop == len(assignments) or assignments[stop] != assignments[start]:
                histories.append({"atom_label": label, "atom_id": atom_id,
                    "initial_n_atom_id": next(x["initial_n_atom_id"] for x in window["initial_origins"] if x["initial_h_atom_id"] == atom_id),
                    "assigned_n_atom_id": assignments[start], "first_raw_frame": int(frames[start]),
                    "last_raw_frame": int(frames[stop - 1]), "sample_count": stop - start,
                    "first_time_fs": float(frames[start] * config["trajectory_frame_fs"]),
                    "last_time_fs": float(frames[stop - 1] * config["trajectory_frame_fs"])})
                start = stop
    output = args.output_root.resolve()
    allowed = window_path.parent / "_history"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("history output must be a new child of the raw-window directory")
    output.mkdir(parents=True, exist_ok=False)
    table = output / "sampled_n_contact_history.csv"
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(histories[0])); writer.writeheader(); writer.writerows(histories)
    status = {"schema": "pap-h2.isotope-exchange-history/v1", "status": "complete",
              "created_utc": datetime.now(timezone.utc).isoformat(), "config": record(config_path),
              "window_success": record(window_path), "exchange_preflight": record(exchange_path),
              "sampled_matrix": record(matrix_path), "software": record(Path(__file__)), "table": record(table),
              "claim_boundary": "100 fs snapshots of unique contact to initial N atoms; zero means no unique N assignment, not an identified chemical destination or a direct exchange mechanism."}
    (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "table": str(table), "runs": len(histories)}))


if __name__ == "__main__":
    main()
