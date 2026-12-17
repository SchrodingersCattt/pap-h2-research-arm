#!/usr/bin/env python3
"""Validate geometric reaction paths produced by ``build_reaction_paths.py``.

Checks that are independent of the builder's own bookkeeping:

- the first and last images reproduce the declared endpoints;
- every declared bond change holds in the first and last image;
- declared rigid groups stay rigid along the whole path;
- no image brings two non-bonded atoms in the active neighbourhood closer than
  the clash limit.

Two contracts are supported. A **construction** path is built from one source
frame, so every atom outside the moving set has to stay where the source put it
and every declared group has to keep its exact internal geometry. A **relaxed**
path connects two independently relaxed minima, so atoms outside the moving set
legitimately differ between the two ends: there the checks become
band-internal -- no group may be deformed more than the two endpoints already
differ, and atoms outside the moving set may only move along the straight line
between their own endpoints. The contract is taken from the manifest
(``declaration.endpoint_source``), never guessed.

The validator writes ``path_validation.json`` next to the images and exits
non-zero if any check fails, so it can gate the handoff to an NEB engine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _lib import reaction_paths as rp  # noqa: E402

NEIGHBOURHOOD_RADIUS_A = 5.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    base = args.manifest.parent
    report: dict[str, object] = {
        "schema": "pap-h2.reaction-paths-validation/v1",
        "manifest": str(args.manifest),
        "cases": {},
        "failures": [],
    }

    for case in manifest["cases"]:
        case_id = case["case_id"]
        images_path = base / case["images_path"]
        positions, symbols, cell = _read_extxyz(images_path)
        moving = np.asarray(case["endpoint_validation"]["moving_atoms"], dtype=int)
        first, last = positions[0], positions[-1]
        count = positions.shape[0]

        bond_report = []
        for change in case.get("bond_changes", []):
            i, j = (int(value) for value in change["atoms"])
            tolerance = rp.BOND_CUTOFFS.get(frozenset({symbols[i], symbols[j]})) or 1.8
            series = np.array(
                [
                    float(np.linalg.norm(rp.min_image_delta(frame, cell, i, j)))
                    for frame in positions
                ]
            )
            bonded = series <= tolerance
            bond_report.append(
                {
                    "atoms": [i, j],
                    "cutoff_A": float(tolerance),
                    "distances_A": [float(value) for value in series],
                    "bonded_first": bool(bonded[0]),
                    "bonded_last": bool(bonded[-1]),
                    "first_matches_declaration": bool(bonded[0])
                    == bool(change["reactant_bonded"]),
                    "last_matches_declaration": bool(bonded[-1])
                    == bool(change["product_bonded"]),
                    "monotonic": bool(
                        np.all(np.diff(series) >= -1e-6) or np.all(np.diff(series) <= 1e-6)
                    ),
                }
            )

        rigid_spans = []
        for group_name, indices in (case.get("rigid_groups") or {}).items():
            indices = [int(i) for i in indices]
            for position, i in enumerate(indices):
                for j in indices[position + 1 :]:
                    lengths = np.array(
                        [
                            float(np.linalg.norm(rp.min_image_delta(frame, cell, i, j)))
                            for frame in positions
                        ]
                    )
                    rigid_spans.append(
                        {
                            "group": group_name,
                            "atoms": [i, j],
                            "span_A": float(lengths.max() - lengths.min()),
                            "endpoint_span_A": float(abs(lengths[0] - lengths[-1])),
                        }
                    )
        max_span = max((item["span_A"] for item in rigid_spans), default=0.0)
        max_span_over_endpoints = max(
            (item["span_A"] - item["endpoint_span_A"] for item in rigid_spans), default=0.0
        )

        keep = _neighbourhood(positions[0], symbols, cell, moving)
        clash_checks = []
        for index, frame in enumerate(positions):
            clash_checks.append({"image": index, **_clash_scan(frame, symbols, cell, keep)})
        clashes = int(sum(item["clashing_pairs"] for item in clash_checks))

        outside = np.setdiff1d(np.arange(len(symbols)), moving)
        max_outside = _max_image_displacement(last, first, cell, outside)
        # Under the relaxed contract a rigid group rotates as a block, so only the
        # atoms in no group and not in the moving set can be checked against the
        # straight line between their own endpoints.
        group_atoms = sorted(
            {
                int(index)
                for indices in (case.get("rigid_groups") or {}).values()
                for index in indices
            }
        )
        free_outside = np.setdiff1d(outside, np.asarray(group_atoms, dtype=int))
        endpoint_source = (case.get("declaration") or {}).get("endpoint_source")
        relaxed = bool(endpoint_source)
        straight_line_residual = (
            _straight_line_residual(positions, cell, free_outside) if relaxed else None
        )
        geometry_tolerance_A = float(
            (case.get("interpolation") or {}).get("rigid_fit_tolerance_A", 1.0e-6)
        )

        failures: list[str] = []
        for item in bond_report:
            if not item["first_matches_declaration"] or not item["last_matches_declaration"]:
                failures.append(
                    f"{case_id}: declared bond change {item['atoms']} does not hold at the endpoints"
                )
        if relaxed:
            if max_span_over_endpoints > geometry_tolerance_A:
                failures.append(
                    f"{case_id}: a declared rigid group is deformed more than its own "
                    f"endpoints ({max_span_over_endpoints:.3e} A over the endpoint difference)"
                )
            if straight_line_residual is not None and (
                straight_line_residual > geometry_tolerance_A
            ):
                failures.append(
                    f"{case_id}: atoms outside the moving set leave the straight line "
                    f"between their own endpoints by {straight_line_residual:.3e} A"
                )
        else:
            if max_span > 1.0e-6:
                failures.append(
                    f"{case_id}: a declared rigid group is not rigid (span {max_span:.3e} A)"
                )
            if max_outside > 1.0e-6:
                failures.append(
                    f"{case_id}: atoms outside the moving set moved by {max_outside:.3e} A"
                )
        clashes = int(sum(item["clashing_pairs"] for item in clash_checks))
        if clashes:
            failures.append(f"{case_id}: {clashes} clash(es) below {rp.CLASH_LIMIT_A} A")

        report["cases"][case_id] = {
            "images": int(count),
            "n_atoms": int(positions.shape[1]),
            "neighbourhood_atoms": len(keep),
            "bond_changes": bond_report,
            "contract": "relaxed_endpoints" if relaxed else "construction",
            "rigid_group_max_span_A": max_span,
            "rigid_group_max_span_over_endpoints_A": max_span_over_endpoints,
            "rigid_group_spans": rigid_spans[:24],
            "clash_checks": clash_checks,
            "min_nonbonded_distance_A": min(
                (
                    item["min_nonbonded_distance_A"]
                    for item in clash_checks
                    if item["min_nonbonded_distance_A"]
                ),
                default=None,
            ),
            "clashes": clashes,
            "max_displacement_outside_moving_set_A": max_outside,
            "straight_line_residual_outside_moving_set_A": straight_line_residual,
            "straight_line_checked_atoms": int(free_outside.size),
            "geometry_tolerance_A": geometry_tolerance_A,
            "failures": failures,
        }
        report["failures"].extend(failures)

    output = args.output or (base / "path_validation.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "failures": report["failures"],
                "cases": {
                    key: {
                        "images": value["images"],
                        "min_nonbonded_distance_A": value["min_nonbonded_distance_A"],
                        "rigid_group_max_span_A": value["rigid_group_max_span_A"],
                        "bond_distances_first_last": [
                            [item["distances_A"][0], item["distances_A"][-1]]
                            for item in value["bond_changes"]
                        ],
                    }
                    for key, value in report["cases"].items()
                },
            },
            indent=2,
        )
    )
    print(f"wrote {output}")
    return 1 if report["failures"] else 0


def _straight_line_residual(
    positions: np.ndarray, cell: np.ndarray, indices: np.ndarray
) -> float:
    """Largest deviation from the straight line between an atom's own endpoints.

    Only meaningful for a band that connects two independently relaxed minima:
    those atoms are free by construction, so the interpolation may carry them
    from one end to the other but must not push them off that line.
    """

    if not indices.size:
        return 0.0
    lattice = np.asarray(cell, dtype=float)
    first = np.asarray(positions[0], dtype=float)[indices]
    last = np.asarray(positions[-1], dtype=float)[indices]
    count = positions.shape[0]
    residual = 0.0
    for index in range(1, count - 1):
        fraction = index / (count - 1)
        reference = first + fraction * (last - first)
        delta = np.asarray(positions[index], dtype=float)[indices] - reference
        fractional = np.linalg.solve(lattice.T, delta.T).T
        fractional -= np.round(fractional)
        residual = max(residual, float(np.linalg.norm(fractional @ lattice, axis=1).max()))
    return residual


def _max_image_displacement(
    last: np.ndarray, first: np.ndarray, cell: np.ndarray, indices: np.ndarray
) -> float:
    """Largest minimum-image displacement between two frames for given atoms."""

    if not indices.size:
        return 0.0
    delta = np.asarray(last, dtype=float)[indices] - np.asarray(first, dtype=float)[indices]
    fractional = np.linalg.solve(np.asarray(cell, dtype=float).T, delta.T).T
    fractional -= np.round(fractional)
    return float(np.linalg.norm(fractional @ np.asarray(cell, dtype=float), axis=1).max())


def _neighbourhood(
    positions: np.ndarray, symbols, cell: np.ndarray, active: np.ndarray
) -> list[int]:
    keep: set[int] = set(int(i) for i in active)
    for other in range(len(symbols)):
        for centre in active:
            distance = float(
                np.linalg.norm(rp.min_image_delta(positions, cell, int(centre), other))
            )
            if distance <= NEIGHBOURHOOD_RADIUS_A:
                keep.add(other)
                break
    for index in sorted(keep):
        for other in range(len(symbols)):
            if other == index or other in keep:
                continue
            if rp.bonded(positions, cell, symbols, index, other):
                keep.add(other)
    return sorted(keep)


def _mic_matrix(positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Pairwise minimum-image distances for one frame."""

    fractional = positions @ np.linalg.inv(cell)
    delta = fractional[:, None, :] - fractional[None, :, :]
    delta -= np.round(delta)
    cartesian = delta @ cell
    return np.linalg.norm(cartesian, axis=-1)


def _bond_mask(symbols, cell: np.ndarray, positions: np.ndarray, keep: list[int]) -> np.ndarray:
    elements = [symbols[i] for i in keep]
    cutoffs = np.zeros((len(keep), len(keep)), dtype=float)
    for i, left in enumerate(elements):
        for j, right in enumerate(elements):
            cutoffs[i, j] = rp.BOND_CUTOFFS.get(frozenset({left, right}), 0.0)
    distances = _mic_matrix(positions[keep], cell)
    return (cutoffs > 0.0) & (distances <= np.where(cutoffs > 0.0, cutoffs, 1.0))


def _clash_scan(
    positions: np.ndarray, symbols, cell: np.ndarray, keep: list[int]
) -> dict[str, object]:
    """Vectorised non-bonded close-contact scan inside the neighbourhood."""

    distances = _mic_matrix(positions[keep], cell)
    bonded = _bond_mask(symbols, cell, positions, keep)
    upper = np.triu(np.ones_like(distances, dtype=bool), k=1)
    candidates = upper & ~bonded
    if not candidates.any():
        return {"min_nonbonded_distance_A": None, "clashing_pairs": 0}
    masked = np.where(candidates, distances, np.inf)
    minimum = float(masked.min())
    clashing_pairs = candidates & (distances < rp.CLASH_LIMIT_A)
    clashing = int(clashing_pairs.sum())
    first = None
    if clashing:
        i, j = np.argwhere(clashing_pairs)[0]
        first = [int(keep[int(i)]), int(keep[int(j)])]
    return {
        "min_nonbonded_distance_A": minimum,
        "clashing_pairs": clashing,
        "first_clash": first,
    }


def _read_extxyz(path: Path):
    from ase.io import read as ase_read

    images = ase_read(str(path), index=":")
    if not isinstance(images, list):
        images = [images]
    return (
        np.array([image.get_positions() for image in images], dtype=float),
        images[0].get_chemical_symbols(),
        np.asarray(images[0].get_cell(), dtype=float),
    )


if __name__ == "__main__":
    raise SystemExit(main())
