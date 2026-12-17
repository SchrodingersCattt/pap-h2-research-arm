#!/usr/bin/env python3
"""Check isotope atom-ID tracking against a known H-transfer occurrence.

The H-to-D type change here is synthetic and is used only to validate the
analysis adapter. These frames are not deuterated dynamics or KIE data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from ase.io import read
from ase.geometry import find_mic

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def extract_frames(source, original, labeled, frames, label_id, expected_atoms):
    wanted = set(frames)
    found = []
    frame = 0
    while True:
        header = [source.readline() for _ in range(9)]
        if not header[0]:
            break
        if header[0].strip() != "ITEM: TIMESTEP" or not header[8].startswith("ITEM: ATOMS "):
            raise ValueError(f"invalid trajectory frame {frame}")
        count = int(header[3])
        if count != expected_atoms:
            raise ValueError("unexpected atom count")
        columns = header[8].split()[2:]
        id_index, type_index = columns.index("id"), columns.index("type")
        selected = frame in wanted
        if selected:
            original.writelines(header)
            labeled.writelines(header)
            found.append(frame)
        saw_label = False
        for _ in range(count):
            line = source.readline()
            if not line:
                raise ValueError("truncated trajectory")
            if selected:
                original.write(line)
                fields = line.split()
                if int(fields[id_index]) == label_id:
                    if int(fields[type_index]) != 1:
                        raise ValueError("fixture atom was not H type 1")
                    fields[type_index] = "7"
                    line = " ".join(fields) + "\n"
                    saw_label = True
                labeled.write(line)
        if selected and not saw_label:
            raise ValueError("fixture atom is missing")
        if frame >= max(wanted):
            break
        frame += 1
    if found != frames:
        raise ValueError(f"missing or out-of-order fixture frames: {found}")


def read_route(path, atom_id):
    prefix = f"Atom {atom_id} H:"
    with path.open(encoding="utf-8", errors="replace") as f:
        matches = [line.strip() for line in f if line.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"expected one route for atom {atom_id}")
    return matches[0]


def species_counts(line):
    _, separator, body = line.partition(": ")
    if not separator:
        raise ValueError("invalid species line")
    fields = body.split()
    if len(fields) % 2:
        raise ValueError("invalid species/count pairs")
    return Counter({fields[i]: int(fields[i + 1]) for i in range(0, len(fields), 2)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.input_manifest.resolve()
    c = json.loads(manifest_path.read_text(encoding="utf-8"))
    if c.get("schema") != "pap-h2.isotope-event-fixture-input/v1":
        raise ValueError("unsupported isotope-event fixture manifest")
    source = Path(c["trajectory"]).resolve()
    if sha256(source) != c["trajectory_sha256"]:
        raise ValueError("baseline trajectory hash mismatch")
    frames = [int(x) for x in c["frames"]]
    if frames != sorted(set(frames)):
        raise ValueError("fixture frames must be sorted and unique")
    out = args.output_root.resolve()
    out.mkdir(parents=True, exist_ok=False)
    status = {"schema": "pap-h2.isotope-event-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "input_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)}}
    status_path = out / "preflight_status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        source_link = out / "baseline_source.lammpstrj"
        os.symlink(source, source_link)
        original = out / "fixture_h.lammpstrj"
        labeled = out / "fixture_artificial_d.lammpstrj"
        with source_link.open(encoding="utf-8") as raw, original.open("x", encoding="utf-8") as h, labeled.open("x", encoding="utf-8") as d:
            extract_frames(raw, h, d, frames, int(c["transferred_h_atom_id_one_based"]), int(c["expected_atoms"]))
        marker = out / "fixture_isotope_map.json"
        marker.write_text(json.dumps({"schema": "pap-h2.synthetic-test-isotope-map/v1",
            "selected_atom_ids_one_based": [c["transferred_h_atom_id_one_based"]],
            "scope": "analysis fixture only; not a D trajectory"}, indent=2) + "\n", encoding="utf-8")
        view_manifest = {"schema": "pap-h2.isotope-reacnet-view-input/v1", "sample_id": "synthetic-fixture",
            "chemical_material": c["chemical_material"], "trajectory": str(labeled), "trajectory_sha256": sha256(labeled),
            "isotope_map": str(marker), "isotope_map_sha256": sha256(marker), "isotope_type": 7,
            "hydrogen_type": 1, "expected_atoms": c["expected_atoms"], "expected_frames": len(frames)}
        view_path = out / "fixture_view_input.json"
        view_path.write_text(json.dumps(view_manifest, indent=2) + "\n", encoding="utf-8")
        view_cmd = [c["python"], str(ROOT / "scripts/prepare_isotope_reacnet_view.py"),
                    "--input-manifest", str(view_path), "--output-root", str(out / "view")]
        with (out / "view.log").open("x", encoding="utf-8") as log:
            subprocess.run(view_cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=int(c["timeout_seconds"]))

        # Independently check the known N–H breaking and H–O formation geometry.
        before = read(original, format="lammps-dump-text", index=frames.index(int(c["transition_previous_frame"])))
        after = read(original, format="lammps-dump-text", index=frames.index(int(c["transition_frame"])))
        n, h_id, o = (int(c[k]) - 1 for k in ("donor_n_atom_id_one_based", "transferred_h_atom_id_one_based", "acceptor_o_atom_id_one_based"))
        def distance(atoms, a, b):
            return float(find_mic(atoms.positions[b] - atoms.positions[a], atoms.cell, pbc=atoms.pbc)[1])
        distances = {"n_h_before_A": distance(before, n, h_id), "n_h_after_A": distance(after, n, h_id),
                     "h_o_before_A": distance(before, h_id, o), "h_o_after_A": distance(after, h_id, o)}
        if not (distances["n_h_before_A"] < 1.224 <= distances["n_h_after_A"] and
                distances["h_o_before_A"] >= 1.164 > distances["h_o_after_A"]):
            raise ValueError(f"known transfer geometry does not cross both cutoffs: {distances}")
        status["transfer_geometry"] = distances

        variants = [("original-h", original), ("normalized-d", out / "view/canonical_h.lammpstrj")]
        outputs = {}
        for label, trajectory in variants:
            record = out / f"{label}.csv"
            with record.open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["campaign", "model", "variant", "material", "temperature_K", "seed", "trajectory", "expected_frames"])
                writer.writeheader()
                writer.writerow({"campaign": "heating", "model": c["model"], "variant": "isotope-fixture-" + label,
                    "material": c["chemical_material"], "temperature_K": c["temperature_K"], "seed": c["seed"],
                    "trajectory": str(trajectory), "expected_frames": len(frames)})
            target = out / f"reacnet-{label}"
            cmd = [c["python"], str(ROOT / "scripts/run_reacnet.py"), "--input-manifest", str(record),
                "--output-dir", str(target), "--structures-manifest", c["structures_manifest"],
                "--executable", c["reacnet"], "--items", "reactions", "--nproc", str(c["reacnet_processes"]),
                "--stepinterval", "1", "--ase-cutoff-mult", "1.2", "--reaction-event"]
            print(f"reconstructing {label} fixture", flush=True)
            with (out / f"{label}.log").open("x", encoding="utf-8") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=int(c["timeout_seconds"]))
            sidecars = target / "sidecars" / c["chemical_material"] / f"T{c['temperature_K']}" / f"seed-{c['seed']}"
            outputs[label] = sidecars
        roles = ("species", "reactions", "route", "moname", "reactionevent")
        comparisons = {role: sha256(outputs["original-h"] / role) == sha256(outputs["normalized-d"] / role)
                       for role in roles}
        if not all(comparisons.values()):
            raise ValueError(f"normalized fixture differs from original sidecars: {comparisons}")
        route = read_route(outputs["normalized-d"] / "route", int(c["transferred_h_atom_id_one_based"]))
        if "[H][O][Cl]([O])([O])[O]" not in route:
            raise ValueError("the selected atom's route does not contain the expected HClO4 product")
        baseline_match = None
        if c.get("baseline_species"):
            baseline_path = Path(c["baseline_species"])
            selected = {}
            with baseline_path.open(encoding="utf-8") as f:
                for index, line in enumerate(f):
                    if index in frames:
                        selected[index] = species_counts(line)
                    if index >= max(frames):
                        break
            produced = (outputs["original-h"] / "species").read_text(encoding="utf-8").splitlines()
            baseline_match = len(produced) == len(frames) and all(
                selected[frame] == species_counts(line) for frame, line in zip(frames, produced)
            )
            if not baseline_match:
                raise ValueError("fixture species do not reproduce the existing baseline at the selected frames")
            status["baseline_species"] = {"path": str(baseline_path), "sha256": sha256(baseline_path)}
        status.update({"status": "passed", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "sidecar_hashes_match": comparisons, "transferred_atom_route": route,
                       "isotope_id_one_based": c["transferred_h_atom_id_one_based"],
                       "baseline_species_match": baseline_match,
                       "script_sha256": sha256(Path(__file__)),
                       "claim_boundary": "synthetic type label validates event tracking only; no D dynamics or KIE"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (out / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(status, indent=2), flush=True)
    except Exception as exc:
        status.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
