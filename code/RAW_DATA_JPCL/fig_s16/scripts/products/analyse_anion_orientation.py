#!/usr/bin/env python3
"""Measure orientational mobility of the perchlorate anion from a trajectory.

Reviewer request: is the simulated window above the anion's rotational or
disordering transition under this potential, or is the BX6 environment still a
rigid framework at 1666 K?

Method: for every perchlorate, the four Cl-O bond vectors are treated as body
vectors of the anion.  The orientational correlation function of a unit vector is

    C1(tau) = < u(t) . u(t + tau) >,     P2(tau) = < (3 (u.u)^2 - 1) / 2 >

averaged over bond vectors, anions, and time origins.  The integral or a
single-exponential fit gives a rotational relaxation time tau_rot, which is
compared with the A-site reaction onset time in the same trajectory.

Survival condition: the four O neighbours of each Cl are identified once, in
frame zero.  A Cl-O vector enters the average at lag tau only if the pair stays
bonded (distance below --bond-cutoff-a) at every frame from t to t + tau.  A
broken pair otherwise keeps contributing through two separated centres whose
relative direction turns far more slowly than a 1.45 A bond vector, which
artificially slows the short-lag decay at the highest temperatures.

The measurement is geometry-only.  It does not define a phase transition and does
not assign a melting point; it states whether the anions reorient on the time
scale of the chemistry.

    python scripts/products/analyse_anion_orientation.py \
        --trajectory runtime/heating/ft_iter7/PAP-H2/T1666/seed-26083101/dump_nvt_freq-100.lammpstrj \
        --label PAP-H2@1666K \
        --output-csv data/heating/ft_iter7/reacnet-si01-10fs/plots/anion_orientation_paph2_1666K.csv \
        --manifest data/heating/ft_iter7/reacnet-si01-10fs/plots/anion_orientation.manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

CL_O_MAX_A = 1.85


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--stride", type=int, default=5, help="frame stride (frames)")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--tau-max-frames", type=int, default=200)
    parser.add_argument("--frame-fs", type=float, default=10.0)
    parser.add_argument(
        "--bond-cutoff-a",
        type=float,
        default=1.9,
        help=(
            "Cl-O distance in A that counts as bonded. A pair contributes to a lag "
            "only while it stays below this value across the whole window. Pass a large "
            "value, or 0, to reproduce the unfiltered estimator."
        ),
    )
    parser.add_argument(
        "--type-map",
        nargs="+",
        default=["H", "C", "N", "O", "Cl", "K"],
        help="LAMMPS type id to element map, one symbol per type id",
    )
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--append-manifest",
        action="store_true",
        help="add this run to an existing manifest instead of replacing it",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_frames(path: Path, stride: int, max_frames: int | None, type_map=None):
    """Yield frames with the anion topology fixed from frame zero."""

    from mat_viewer.loader.lammps_batch import index_lammps_dump, read_lammps_frame

    dump = index_lammps_dump(str(path))
    frame = read_lammps_frame(dump, 0, type_map=type_map, sort_by_id=True)
    numbers = np.asarray(frame.atomic_numbers)
    cl_centres = np.flatnonzero(numbers == 17)
    cell0 = np.asarray(frame.cell, dtype=float)
    positions0 = np.asarray(frame.positions)

    def mic(current: np.ndarray, reference: np.ndarray) -> np.ndarray:
        delta = current - reference
        fractional = delta @ np.linalg.inv(cell0)
        fractional -= np.rint(fractional)
        return fractional @ cell0

    oxygen_indices = []
    for centre in cl_centres:
        deltas = mic(positions0, positions0[centre])
        distances = np.linalg.norm(deltas, axis=1)
        candidates = [int(index) for index in np.argsort(distances) if numbers[index] == 8][:4]
        if len(candidates) != 4 or distances[candidates[-1]] > CL_O_MAX_A:
            raise ValueError(
                f"perchlorate {centre} has oxygens at "
                f"{[round(float(distances[i]), 3) for i in candidates]}"
            )
        oxygen_indices.extend(sorted(candidates))
    oxygen = np.asarray(oxygen_indices, dtype=int)

    collected = []
    for frame_index in range(0, len(dump.records), stride):
        record = read_lammps_frame(dump, frame_index, type_map=type_map, sort_by_id=True)
        positions = np.asarray(record.positions)
        cell = np.asarray(record.cell, dtype=float)
        delta = positions[oxygen] - positions[np.repeat(cl_centres, 4)]
        fractional = delta @ np.linalg.inv(cell)
        fractional -= np.rint(fractional)
        vectors = fractional @ cell
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        collected.append((frame_index, cell, vectors / norms, norms[:, 0]))
        if max_frames is not None and len(collected) >= max_frames:
            break
    return cl_centres, oxygen, collected


def bonded_run_lengths(distances: np.ndarray, cutoff: float) -> np.ndarray:
    """Consecutive frames from t onward with the pair still bonded."""

    bonded = distances < cutoff
    run = np.zeros(bonded.shape, dtype=np.int64)
    run[-1] = bonded[-1]
    for frame in range(bonded.shape[0] - 2, -1, -1):
        run[frame] = np.where(bonded[frame], run[frame + 1] + 1, 0)
    return run


def correlation(
    collected, tau_frames: int, frame_fs: float, bond_cutoff: float | None = None
) -> dict[str, float] | None:
    vectors = np.stack([item[2] for item in collected])  # (T, 4N, 3)
    n_frames = vectors.shape[0]
    if n_frames <= tau_frames:
        raise ValueError("not enough frames for the requested lag")
    dots = np.einsum("tij,tij->ti", vectors[: n_frames - tau_frames], vectors[tau_frames:])
    total = int(dots.size)
    if bond_cutoff is not None:
        distances = np.stack([item[3] for item in collected])  # (T, 4N)
        run = bonded_run_lengths(distances, bond_cutoff)
        surviving = run[: n_frames - tau_frames] > tau_frames
        dots = dots[surviving]
        if dots.size == 0:
            return None
    c1 = float(np.mean(dots))
    p2 = float(np.mean(0.5 * (3.0 * dots**2 - 1.0)))
    return {
        "tau_fs": tau_frames * frame_fs,
        "C1": c1,
        "P2": p2,
        "pairs": int(dots.size),
        "surviving_fraction": float(dots.size / total),
    }


def main() -> int:
    args = parse_args()
    cl_centres, oxygen, collected = read_frames(
        args.trajectory, max(1, args.stride), args.max_frames, type_map=args.type_map
    )
    if len(collected) < 10:
        raise SystemExit("not enough frames read")
    times = np.array([item[0] for item in collected], dtype=float) * args.frame_fs / 1000.0
    bond_cutoff = args.bond_cutoff_a if args.bond_cutoff_a > 0 else None
    rows = []
    for lag in range(0, min(args.tau_max_frames, len(collected) - 1) + 1):
        if lag == 0:
            rows.append(
                {
                    "tau_fs": 0.0,
                    "C1": 1.0,
                    "P2": 1.0,
                    "pairs": int(collected[0][2].size * len(collected)),
                    "surviving_fraction": 1.0,
                }
            )
            continue
        row = correlation(collected, lag, args.frame_fs * args.stride, bond_cutoff)
        if row is None:
            break
        rows.append(row)

    import csv

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["tau_fs", "C1", "P2", "pairs", "surviving_fraction"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)

    table = np.array([[row["tau_fs"], row["C1"], row["P2"]] for row in rows])
    fractions = np.array([row.get("surviving_fraction", 1.0) for row in rows], dtype=float)
    # Single-exponential relaxation time from the P2 decay, where C crosses 1/e.
    crossing = _crossing(table[:, 0], table[:, 2], 1.0 / np.e)
    tau_rot = _fit_tau(table[:, 0], table[:, 2])
    print(f"{args.label}: {len(collected)} frames, window {times[-1]:.2f} ps")
    print(f"  C1 at 1 ps: {_interp(table[:,0], table[:,1], 1000.0):.3f}   P2 at 1 ps: {_interp(table[:,0], table[:,2], 1000.0):.3f}")
    print(f"  P2 1/e crossing: {('%.0f fs' % crossing) if crossing else 'beyond window'}; single-exponential tau_rot {('%.0f fs' % tau_rot) if tau_rot else 'n/a'}")
    if bond_cutoff is not None and len(rows) > 1:
        print(f"  surviving pairs at {rows[-1]['tau_fs']:.0f} fs: {rows[-1]['surviving_fraction']:.3f}")

    if args.manifest is not None:
        payload = {
            "schema": "pap-h2.anion-orientation/v1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": {
                "trajectory": str(args.trajectory),
                "sha256": sha256(args.trajectory),
                "label": args.label,
            },
            "parameters": {
                "stride_frames": args.stride,
                "frame_fs": args.frame_fs,
                "effective_frame_fs": args.frame_fs * args.stride,
                "tau_max_frames": args.tau_max_frames,
                "frames_used": len(collected),
                "window_ps": float(times[-1]),
                "n_anions": int(cl_centres.size),
                "cl_o_max_a": CL_O_MAX_A,
                "bond_cutoff_a": args.bond_cutoff_a,
                "definition": (
                    "C1(tau) = <u(t).u(t+tau)> and P2(tau) = <(3(u.u)^2-1)/2> over the four Cl-O bond "
                    "vectors of every perchlorate, all time origins, with each vector included at lag tau "
                    "only if that Cl-O pair stays below the bond cutoff across the entire window"
                    if bond_cutoff is not None
                    else "C1(tau) = <u(t).u(t+tau)> and P2(tau) = <(3(u.u)^2-1)/2> over the four Cl-O bond "
                    "vectors of every perchlorate, all time origins, no survival filter"
                ),
            },
            "results": {
                "P2_at_1ps": _interp(table[:, 0], table[:, 2], 1000.0),
                "C1_at_1ps": _interp(table[:, 0], table[:, 1], 1000.0),
                "P2_one_over_e_crossing_fs": crossing,
                "single_exponential_tau_rot_fs": tau_rot,
                "P2_at_tau_max": float(table[-1, 2]),
                "surviving_fraction_at_1ps": float(np.interp(1000.0, table[:, 0], fractions)),
                "surviving_fraction_at_tau_max": float(fractions[-1]),
            },
            "outputs": {"csv": str(args.output_csv), "csv_sha256": sha256(args.output_csv)},
            "claim_boundary": (
                "Geometry-only orientational correlation of the perchlorate anion under one potential, "
                "restricted to Cl-O pairs that stay bonded across the lag window. "
                "Not a phase transition, not a melting point, and not a comparison with an experimental "
                "rotational linewidth."
            ),
        }
        if args.append_manifest and args.manifest.exists():
            existing = json.loads(args.manifest.read_text(encoding="utf-8"))
            existing.setdefault("runs", []).append(
                {
                    "label": args.label,
                    "trajectory": str(args.trajectory),
                    "sha256": sha256(args.trajectory),
                    "results": payload["results"],
                }
            )
            existing["generated_utc"] = payload["generated_utc"]
            existing["outputs"] = payload["outputs"]
            args.manifest.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        else:
            payload = {
                "schema": "pap-h2.anion-orientation/v1",
                "generated_utc": payload["generated_utc"],
                "parameters_common": payload["parameters"],
                "runs": [
                    {
                        "label": args.label,
                        "trajectory": str(args.trajectory),
                        "sha256": sha256(args.trajectory),
                        "results": payload["results"],
                    }
                ],
                "outputs": payload["outputs"],
                "claim_boundary": payload["claim_boundary"],
            }
            args.manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.output_csv} and {args.manifest}")
    return 0


def _interp(x: np.ndarray, y: np.ndarray, target: float) -> float:
    return float(np.interp(target, x, y))


def _crossing(x: np.ndarray, y: np.ndarray, level: float) -> float | None:
    below = np.where(y <= level)[0]
    if below.size == 0:
        return None
    index = int(below[0])
    if index == 0:
        return float(x[0])
    x0, x1 = x[index - 1], x[index]
    y0, y1 = y[index - 1], y[index]
    if y1 == y0:
        return float(x1)
    return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0))


def _fit_tau(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = (x > 0) & (y > 0.05)
    if mask.sum() < 3:
        return None
    slope, _ = np.polyfit(x[mask], np.log(y[mask]), 1)
    return float(-1.0 / slope) if slope < 0 else None


if __name__ == "__main__":
    raise SystemExit(main())
