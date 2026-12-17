#!/usr/bin/env python3
"""Index initial 50% isotope labels by molecule and periodic crystal position."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from ase.geometry import find_mic
from ase.io import read
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def periodic_nitrogen_midpoint(first, second, cell, pbc):
    """Wrap the midpoint of the shortest N–N image into the unit cell."""
    vector, _ = find_mic(np.asarray(second) - np.asarray(first), cell, pbc=pbc)
    fractional = cell.scaled_positions(np.asarray(first) + 0.5 * vector) % 1.0
    return fractional, cell.cartesian_positions(fractional)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--structures-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    input_path = args.input_manifest.resolve()
    inputs = json.loads(input_path.read_text(encoding="utf-8"))
    if inputs.get("schema") != "pap-h2.isotope-structure-input/v1":
        raise ValueError("unsupported isotope structure input")
    source = Path(inputs["source_lammps_data"]).resolve()
    if sha256(source) != inputs["source_lammps_data_sha256"]:
        raise ValueError("original crystal hash has changed")
    atoms = read(source, format="lammps-data", atom_style="atomic", Z_of_type={1: 1, 2: 6, 3: 7, 4: 8, 5: 17, 6: 19})
    atom_ids = np.asarray(atoms.arrays["id"], dtype=int)
    if (len(atoms) != int(inputs["expected_atoms"]) or len(set(atom_ids)) != len(atom_ids) or
            not np.asarray(atoms.pbc).all()):
        raise ValueError("unexpected atom IDs, atom count, or periodicity")
    positions = {int(atom_id): atoms.positions[index] for index, atom_id in enumerate(atom_ids)}
    elements = {int(atom_id): atoms[index].symbol for index, atom_id in enumerate(atom_ids)}
    sample_id = "DAP-2_nh-d50-random"
    sample = next(x for x in inputs["samples"] if x["sample_id"] == sample_id)
    if sample["selection"] != "exact_count_random_initial_n_h" or sample["initial_n_d_fraction"] != 0.5:
        raise ValueError("unexpected mixed-isotope selection")
    molecules, bins, sources = [], [], []
    for replica in sample["replicas"]:
        seed, label_seed = int(replica["trajectory_seed"]), int(replica["label_seed"])
        map_path = args.structures_root.resolve() / sample_id / f"seed-{seed}" / "initial_isotope_map.json"
        mapping = json.loads(map_path.read_text(encoding="utf-8"))
        if (mapping["schema"] != "pap-h2.initial-isotope-map/v1" or mapping["sample_id"] != sample_id or
                mapping["trajectory_seed"] != seed or mapping["label_seed"] != label_seed or
                mapping["source"]["sha256"] != sha256(source) or mapping["input_manifest"]["sha256"] != sha256(input_path)):
            raise ValueError(f"isotope map provenance mismatch: {map_path}")
        selected = set(map(int, mapping["selected_atom_ids_one_based"]))
        if len(selected) != 192 or len(mapping["molecules"]) != int(inputs["expected_a_site_molecules"]):
            raise ValueError("mixed labels or molecule count do not match the intended 50% system")
        counts, spatial = Counter(), defaultdict(Counter)
        seen = set()
        for index, molecule in enumerate(mapping["molecules"], 1):
            ns, hs = list(map(int, molecule["nitrogen_atom_ids"])), list(map(int, molecule["initial_n_h_atom_ids"]))
            if len(ns) != 2 or len(hs) != 2 or any(elements[x] != "N" for x in ns) or any(elements[x] != "H" for x in hs):
                raise ValueError("unexpected N–H identity in initial molecule")
            if seen.intersection(hs):
                raise ValueError("initial N–H atom belongs to multiple molecules")
            seen.update(hs)
            state = ("H2", "HD", "D2")[sum(h in selected for h in hs)]
            fractional, cartesian = periodic_nitrogen_midpoint(positions[ns[0]], positions[ns[1]], atoms.cell, atoms.pbc)
            index3 = tuple(min(int(x * 2), 1) for x in fractional)
            counts[state] += 1
            spatial[index3][state] += 1
            spatial[index3]["N_D"] += sum(h in selected for h in hs)
            molecules.append({"trajectory_seed": seed, "label_seed": label_seed, "molecule_index_one_based": index,
                "n1_atom_id": ns[0], "n2_atom_id": ns[1], "h1_atom_id": hs[0], "h2_atom_id": hs[1],
                "n1_initial_isotope": "D" if hs[0] in selected else "H",
                "n2_initial_isotope": "D" if hs[1] in selected else "H", "initial_isotopologue": state,
                "fractional_a": fractional[0], "fractional_b": fractional[1], "fractional_c": fractional[2],
                "x_A": cartesian[0], "y_A": cartesian[1], "z_A": cartesian[2],
                "bin_a": index3[0], "bin_b": index3[1], "bin_c": index3[2]})
        if not selected.issubset(seen) or any(counts[k] != mapping["initial_isotopologue_counts"][k] for k in ("H2", "HD", "D2")):
            raise ValueError("molecule labels do not reproduce the recorded isotope map")
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    group = spatial[a, b, c]
                    total = sum(group[k] for k in ("H2", "HD", "D2"))
                    bins.append({"trajectory_seed": seed, "label_seed": label_seed, "bin_a": a, "bin_b": b,
                        "bin_c": c, "molecules": total, "H2": group["H2"], "HD": group["HD"], "D2": group["D2"],
                        "N_D_sites": group["N_D"], "N_D_fraction": group["N_D"] / (2 * total) if total else ""})
        sources.append({"path": str(map_path), "sha256": sha256(map_path), "trajectory_seed": seed,
                        "label_seed": label_seed, "counts": dict(counts)})
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    tables = []
    for filename, rows in (("initial_molecule_occupancy.csv", molecules), ("initial_spatial_bins.csv", bins)):
        path = output / filename
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tables.append({"path": str(path), "sha256": sha256(path), "rows": len(rows)})
    manifest = {"schema": "pap-h2.initial-isotope-occupancy/v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": inputs["model"], "sample_id": sample_id, "input_manifest": {"path": str(input_path), "sha256": sha256(input_path)},
        "source_structure": {"path": str(source), "sha256": sha256(source)}, "isotope_maps": sources,
        "indexer": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        "parameters": {"center": "minimum-image midpoint of the two initial N atoms, wrapped to the original periodic cell",
                       "fractional_bin_edges": [0, 0.5, 1], "cell_A": atoms.cell.array.tolist()}, "tables": tables,
        "claim_boundary": "Initial geometry and labels only; the 2x2x2 bins describe occupancy and do not test spatial randomness or post-heating exchange."}
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(output), "tables": tables}, indent=2))


if __name__ == "__main__":
    main()
