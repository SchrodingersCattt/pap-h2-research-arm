#!/usr/bin/env python3
"""Audit a manifest of atom-mapped periodic path candidates against one reference.

The geometry spec supplies every atom index and threshold. Paths are compared
under minimum-image periodic boundary conditions. Ring puckering uses the public
MolCrysKit API; all reported quantities are geometric, not electronic-state or
transition-state assignments.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from ase.io import read

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.path_interpolation import fragment_deformation  # noqa: E402
from products.audit_cp2k_relaxation import signed_height  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mic_delta(atoms, start, end):
    vector, _ = find_mic(atoms.positions[end] - atoms.positions[start], atoms.cell, atoms.pbc)
    return vector


def angle_sum(atoms, center: int, neighbors: list[int]) -> float:
    vectors = [mic_delta(atoms, center, i) for i in neighbors]
    total = 0.0
    for i, j in ((0, 1), (1, 2), (2, 0)):
        cosine = np.dot(vectors[i], vectors[j]) / (np.linalg.norm(vectors[i]) * np.linalg.norm(vectors[j]))
        total += float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return total


def ring_puckering(atoms, ring: list[int]) -> dict:
    from molcrys_kit.analysis.ring_conformation import puckering_coordinates
    from molcrys_kit.structures.molecule import CrystalMolecule

    unwrapped = [atoms.positions[ring[0]]]
    for left, right in zip(ring, ring[1:]):
        unwrapped.append(unwrapped[-1] + mic_delta(atoms, left, right))
    molecule = CrystalMolecule(Atoms([atoms[i].symbol for i in ring], positions=unwrapped), check_pbc=False)
    result = puckering_coordinates(molecule, tuple(range(len(ring))))
    return {
        "ring_Q_A": float(result.total_amplitude),
        "ring_mode_amplitudes_A": [float(v) for v in result.amplitudes],
        "ring_mode_phases_rad": [float(v) for v in result.phases],
    }


def crossing_rows(rows: list[dict], x_key: str, value_keys: list[str]) -> list[dict]:
    """Linearly interpolate observables at every zero crossing of a coordinate."""

    found = []
    for left, right in zip(rows, rows[1:]):
        q0, q1 = left[x_key], right[x_key]
        if q0 == 0:
            fraction = 0.0
        elif q0 * q1 < 0:
            fraction = -q0 / (q1 - q0)
        else:
            continue
        item = {"left_frame": left["frame"], "right_frame": right["frame"], "fraction": float(fraction)}
        item.update({key: float(left[key] + fraction * (right[key] - left[key])) for key in value_keys})
        found.append(item)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--geometry-spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    imported = json.loads(args.input_manifest.read_text(encoding="utf-8"))
    spec = json.loads(args.geometry_spec.read_text(encoding="utf-8"))
    source_records = [r for r in imported["outputs"] if r["role"] in {"initial", "optimized"}]
    if not source_records:
        raise SystemExit("input manifest contains no initial/optimized paths")
    reference_path = ROOT / spec["reference_initial_path"]
    reference = read(reference_path, index=":")
    reference_symbols = reference[0].get_chemical_symbols()
    ref_cell = np.asarray(reference[0].cell)
    if not np.all(reference[0].pbc):
        raise SystemExit("reference must be periodic in all three directions")
    p = spec["indices_zero_based"]
    donor, transfer_h, acceptor, chlorine = (int(p[x]) for x in ("donor", "transfer_h", "acceptor", "chlorine"))
    plane_neighbors = [int(i) for i in p["plane_neighbors"]]
    ring = [int(i) for i in p["ring_cycle"]]
    acceptor_fragment = [int(i) for i in p["acceptor_fragment"]]
    if len(plane_neighbors) != 3 or len(ring) != 7 or len(set(ring)) != 7:
        raise SystemExit("the explicit plane and ring indices are malformed")
    if any(i < 0 or i >= len(reference_symbols) for i in [donor, transfer_h, acceptor, chlorine] + plane_neighbors + ring + acceptor_fragment):
        raise SystemExit("an atom index is outside the reference")
    for index, expected_symbol in spec.get("expected_symbols", {}).items():
        if reference_symbols[int(index)] != expected_symbol:
            raise SystemExit(f"reference atom {index} is not the declared element {expected_symbol}")

    all_rows, summaries = [], []
    for record in source_records:
        path = ROOT / record["path"]
        if sha256(path) != record["sha256"]:
            raise SystemExit(f"path hash differs from input manifest: {path}")
        frames = read(path, index=":")
        if len(frames) != len(reference):
            raise SystemExit(f"frame count differs from reference: {path}")
        for frame in frames:
            if frame.get_chemical_symbols() != reference_symbols or not np.array_equal(frame.pbc, reference[0].pbc):
                raise SystemExit(f"element order or periodicity differs from reference: {path}")
            if not np.allclose(frame.cell, ref_cell, atol=1e-8, rtol=0) or not np.isfinite(frame.positions).all():
                raise SystemExit(f"cell or coordinate invariant fails: {path}")
        endpoint_errors = []
        for actual, expected in ((frames[0], reference[0]), (frames[-1], reference[-1])):
            delta, _ = find_mic(actual.positions - expected.positions, actual.cell, actual.pbc)
            endpoint_errors.append(float(np.linalg.norm(delta, axis=1).max()))
        if max(endpoint_errors) > float(spec["endpoint_tolerance_A"]):
            raise SystemExit(f"endpoint differs from reference by {max(endpoint_errors)} A: {path}")

        rows = []
        for index, frame in enumerate(frames):
            ring_data = ring_puckering(frame, ring)
            rotation = fragment_deformation(frames[0].positions, frame.positions, frame.cell, acceptor_fragment)
            nh = float(frame.get_distance(donor, transfer_h, mic=True))
            oh = float(frame.get_distance(acceptor, transfer_h, mic=True))
            row = {
                "candidate": path.stem, "stage": record["role"], "frame": index,
                "donor_H_A": nh, "acceptor_H_A": oh, "q_A": nh - oh,
                "N_height_A": signed_height(frame, donor, *plane_neighbors),
                "N_angle_sum_deg": angle_sum(frame, donor, plane_neighbors),
                "acceptor_bond_A": float(frame.get_distance(chlorine, acceptor, mic=True)),
                "acceptor_rotation_deg": rotation["rotation_deg"],
                "acceptor_rigid_fit_rmsd_A": rotation["deformation_A"],
                **ring_data,
            }
            if index:
                delta, _ = find_mic(frame.positions - frames[index - 1].positions, frame.cell, frame.pbc)
                row["max_atom_step_A"] = float(np.linalg.norm(delta, axis=1).max())
            else:
                row["max_atom_step_A"] = 0.0
            rows.append(row)
        crossing = crossing_rows(rows, "q_A", ["N_height_A", "N_angle_sum_deg", "ring_Q_A", "acceptor_rotation_deg"])
        all_rows.extend(rows)
        summaries.append({"path": record["path"], "sha256": record["sha256"], "stage": record["role"],
                          "n_images": len(frames), "endpoint_max_mic_error_A": endpoint_errors,
                          "max_atom_step_A": max(row["max_atom_step_A"] for row in rows),
                          "q_zero_crossings": crossing, "start": rows[0], "end": rows[-1]})

    args.output_dir.mkdir(parents=True, exist_ok=False)
    csv_path = args.output_dir / "geometry_by_image.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    import molcrys_kit
    mck_module = Path(molcrys_kit.__file__).resolve()
    revision = subprocess.run(["git", "-C", str(mck_module.parent.parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False)
    try:
        mck_version = importlib.metadata.version("molcrys-kit")
    except importlib.metadata.PackageNotFoundError:
        mck_version = None
    result = {
        "schema": "pap-h2.mapped-candidate-path-audit/v1",
        "inputs": [{"path": str(p), "sha256": sha256(p)} for p in (args.input_manifest, args.geometry_spec)],
        "reference_sha256": sha256(reference_path), "n_paths": len(summaries), "paths": summaries,
        "software": {"molcrys_kit_module": str(mck_module), "molcrys_kit_revision": revision.stdout.strip() or None,
                     "molcrys_kit_distribution": mck_version, "python": sys.version.split()[0]},
        "geometry_csv": {"path": str(csv_path), "sha256": sha256(csv_path)},
        "mapping_limit": "Element row order is checked; independent same-element atom IDs are unavailable.",
        "claim_boundary": "Geometric candidate comparison for one endpoint pair and one potential. Image index is not time; q=0 is not a validated transition state; ring shape and fitted fragment rotation do not determine charge, spin, hybridization, or a physical barrier.",
    }
    (args.output_dir / "analysis_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"n_paths": len(summaries), "n_images": len(all_rows), "geometry_csv": str(csv_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
