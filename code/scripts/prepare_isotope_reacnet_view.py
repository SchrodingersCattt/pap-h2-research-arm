#!/usr/bin/env python3
"""Create a chemical-element view of a mass-labeled trajectory for ReacNet.

The raw trajectory is introduced only by symlink. A separate, explicitly
recorded derived view maps the D-mass atom type back to the H element type;
isotope identities remain attached to the original atom IDs in the sidecar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize(source, destination, *, isotope_ids, source_type, target_type, expected_atoms):
    frames = 0
    steps = []
    replaced_total = 0
    while True:
        first = source.readline()
        if not first:
            break
        if first.strip() != "ITEM: TIMESTEP":
            raise ValueError(f"invalid timestep header at frame {frames}")
        second = source.readline()
        number_header = source.readline()
        number_line = source.readline()
        box_header = source.readline()
        box_lines = [source.readline() for _ in range(3)]
        atoms_header = source.readline()
        if (number_header.strip() != "ITEM: NUMBER OF ATOMS" or
                not box_header.startswith("ITEM: BOX BOUNDS") or
                not atoms_header.startswith("ITEM: ATOMS ")):
            raise ValueError(f"invalid frame headers at frame {frames}")
        atom_count = int(number_line.strip())
        if atom_count != expected_atoms:
            raise ValueError(f"frame {frames} has {atom_count} atoms, expected {expected_atoms}")
        columns = atoms_header.split()[2:]
        id_column, type_column = columns.index("id"), columns.index("type")
        header = [first, second, number_header, number_line, box_header, *box_lines, atoms_header]
        destination.writelines(header)
        observed = set()
        isotope_seen = set()
        for _ in range(atom_count):
            line = source.readline()
            if not line:
                raise ValueError(f"truncated atom records at frame {frames}")
            fields = line.split()
            if len(fields) != len(columns):
                raise ValueError(f"invalid atom record at frame {frames}")
            atom_id = int(fields[id_column])
            atom_type = int(fields[type_column])
            if atom_id in observed:
                raise ValueError(f"duplicate atom id {atom_id} at frame {frames}")
            observed.add(atom_id)
            if atom_type == source_type:
                isotope_seen.add(atom_id)
                fields[type_column] = str(target_type)
                line = " ".join(fields) + "\n"
                replaced_total += 1
            destination.write(line)
        if isotope_seen != isotope_ids:
            raise ValueError(f"isotope atom IDs changed at frame {frames}")
        if observed != set(range(1, expected_atoms + 1)):
            raise ValueError(f"atom ID coverage changed at frame {frames}")
        steps.append(int(second.strip()))
        frames += 1
    if not frames:
        raise ValueError("empty trajectory")
    if any(a >= b for a, b in zip(steps, steps[1:])):
        raise ValueError("trajectory timesteps must strictly increase")
    return {"frames": frames, "first_timestep": steps[0], "last_timestep": steps[-1],
            "replaced_atom_records": replaced_total}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.input_manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pap-h2.isotope-reacnet-view-input/v1":
        raise ValueError("unsupported isotope-view manifest schema")
    raw = Path(manifest["trajectory"]).resolve()
    isotope_map = Path(manifest["isotope_map"]).resolve()
    if sha256(raw) != manifest["trajectory_sha256"] or sha256(isotope_map) != manifest["isotope_map_sha256"]:
        raise ValueError("trajectory or isotope-map hash mismatch")
    map_data = json.loads(isotope_map.read_text(encoding="utf-8"))
    isotope_ids = set(map(int, map_data["selected_atom_ids_one_based"]))
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    link = root / "raw.lammpstrj"
    os.symlink(raw, link)
    view = root / "canonical_h.lammpstrj"
    with link.open(encoding="utf-8") as source, view.open("x", encoding="utf-8", newline="\n") as target:
        stats = normalize(source, target, isotope_ids=isotope_ids,
                          source_type=int(manifest["isotope_type"]),
                          target_type=int(manifest["hydrogen_type"]),
                          expected_atoms=int(manifest["expected_atoms"]))
    if manifest.get("expected_frames") is not None and stats["frames"] != int(manifest["expected_frames"]):
        raise ValueError("normalized view has an unexpected frame count")
    receipt = {"schema": "pap-h2.isotope-reacnet-view/v1", "sample_id": manifest["sample_id"],
               "chemical_material": manifest["chemical_material"],
               "input_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
               "raw_trajectory": {"path": str(raw), "sha256": manifest["trajectory_sha256"],
                                  "symlink": str(link)},
               "isotope_map": {"path": str(isotope_map), "sha256": manifest["isotope_map_sha256"]},
               "view": {"path": str(view), "sha256": sha256(view)},
               "type_mapping": {str(manifest["isotope_type"]): int(manifest["hydrogen_type"])},
               "atom_ids_unchanged": True, "statistics": stats,
               "scope": "chemical connectivity view only; isotope identity is retained by atom ID"}
    (root / "view_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
