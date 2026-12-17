#!/usr/bin/env python3
"""Build a protonated-perchlorate endpoint with sensible HClO4 internal geometry.

The earlier construction moved only the hydrogen. It left the accepting oxygen at
its perchlorate Cl-O distance (1.44 A) while putting the proton 1.00 A from it, so
the "product" was a proton stuck on an unrelaxed tetrahedron rather than
perchloric acid: in real HClO4 the protonated Cl-O lengthens to about 1.63 A.
That is why the constructed product was not a minimum anywhere and why the path
looked nothing like a chemical step.

This builds the endpoint the other way around:

1. pick the A-site N-H...O(perchlorate) contact whose atoms sit furthest from any
   cell face, so the review does not have to reason about periodic images;
2. lengthen the accepting Cl-O from its perchlorate value to a target HClO4 value,
   moving only that oxygen along its own Cl-O direction;
3. put the hydrogen on that oxygen at the O-H distance of perchloric acid, along
   the direction it was already approaching from.

Everything else is left where the deposited structure has it. The result is a
geometric endpoint, not a minimum: it still has to be relaxed on each surface
before anything is claimed about it.

    python scripts/build_protonated_perchlorate_endpoint.py \
        --structure runtime/structures/PAP-H2/ordered.cif \
        --output-dir data/heating/.../protonated_endpoint \
        --cl-o-protonated 1.63 --o-h 0.97 --margin-min 2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _lib import reaction_paths as rp  # noqa: E402

# HClO4 reference geometry, and the perchlorate values it starts from.
CL_O_PEROXIDE_A = 1.44
CL_O_PROTONATED_A = 1.63
O_H_A = 0.97
O_CL_CL_A = 1.60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--structure", type=Path, required=True, help="CIF of the ordered experimental cell")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cl-o-protonated", type=float, default=CL_O_PROTONATED_A)
    parser.add_argument("--o-h", type=float, default=O_H_A)
    parser.add_argument(
        "--margin-min",
        type=float,
        default=2.0,
        help="minimum distance in Angstrom from any cell face for every atom of the site",
    )
    parser.add_argument("--max-candidates", type=int, default=6)
    parser.add_argument("--keep", default="all", help="'all' or 'radius:<A>' around the site")
    return parser.parse_args()


def cell_margin(position: np.ndarray, cell: np.ndarray) -> float:
    """Distance from a Cartesian point to the nearest cell face, in Angstrom."""

    fractional = position @ np.linalg.inv(cell)
    # distance to the nearer of the two faces along each axis
    to_face = np.minimum(fractional, 1.0 - fractional)
    return float(np.min(np.abs(to_face) * np.linalg.norm(cell, axis=1)))


def main() -> int:
    args = parse_args()
    from ase import Atoms
    from ase.io import write as ase_write

    frame = rp.read_cif_frame(args.structure)
    positions, _ = rp.wrap_into_cell(frame)
    positions, _ = rp.normalize_xh(rp.Frame(
        positions=positions,
        symbols=frame.symbols,
        atom_ids=frame.atom_ids,
        cell=frame.cell,
        step=frame.step,
        source_note=frame.source_note,
    ))
    cell = np.asarray(frame.cell, dtype=float)
    symbols = list(frame.symbols)

    # every candidate N-H...O contact, scored by how far its atoms are from a face
    candidates = []
    hydrogens = [i for i, s in enumerate(symbols) if s == "H"]
    for h in hydrogens:
        near_n = [
            i
            for i, s in enumerate(symbols)
            if s == "N" and np.linalg.norm(rp.min_image_delta(positions, cell, i, h)) < 1.2
        ]
        if not near_n:
            continue
        donor = near_n[0]
        for o in (i for i, s in enumerate(symbols) if s == "O"):
            chlorine = [
                i
                for i, s in enumerate(symbols)
                if s == "Cl" and np.linalg.norm(rp.min_image_delta(positions, cell, i, o)) < 1.6
            ]
            if not chlorine:
                continue
            distance = float(np.linalg.norm(rp.min_image_delta(positions, cell, o, h)))
            if not 1.5 < distance < 2.6:
                continue
            group = [chlorine[0], o]
            margin = min(cell_margin(positions[i], cell) for i in (donor, h, o, chlorine[0]))
            candidates.append(
                {
                    "donor_nitrogen": donor,
                    "hydrogen": h,
                    "acceptor_oxygen": o,
                    "chlorine": chlorine[0],
                    "n_h_A": float(np.linalg.norm(rp.min_image_delta(positions, cell, donor, h))),
                    "h_o_A": distance,
                    "margin_A": margin,
                }
            )

    if not candidates:
        raise SystemExit("no N-H...O(perchlorate) contact found in the requested distance window")

    candidates.sort(key=lambda c: (-c["margin_A"], c["h_o_A"]))
    print(f"{len(candidates)} candidates; best by distance from the cell faces:")
    for c in candidates[: args.max_candidates]:
        print(
            f"  N{c['donor_nitrogen']:>4}-H{c['hydrogen']:>4}...O{c['acceptor_oxygen']:>4} "
            f"(Cl{c['chlorine']:>4})  N-H {c['n_h_A']:.3f}  H...O {c['h_o_A']:.3f}  "
            f"margin {c['margin_A']:.2f} A"
        )

    chosen = candidates[0]
    if chosen["margin_A"] < args.margin_min:
        print(
            f"warning: best candidate has a {chosen['margin_A']:.2f} A margin, "
            f"below the requested {args.margin_min} A"
        )

    # build the product
    acceptor = chosen["acceptor_oxygen"]
    chlorine = chosen["chlorine"]
    hydrogen = chosen["hydrogen"]
    product = positions.copy()

    cl_to_o = rp.min_image_delta(positions, cell, chlorine, acceptor)
    cl_to_o /= np.linalg.norm(cl_to_o)
    product[acceptor] = positions[chlorine] + cl_to_o * args.cl_o_protonated
    # the proton keeps the approach direction it already had
    o_to_h = rp.min_image_delta(positions, cell, acceptor, hydrogen)
    o_to_h /= np.linalg.norm(o_to_h)
    product[hydrogen] = product[acceptor] + o_to_h * args.o_h

    # what changed
    report = {
        "acceptor_oxygen": acceptor,
        "chlorine": chlorine,
        "transferred_hydrogen": hydrogen,
        "donor_nitrogen": chosen["donor_nitrogen"],
        "reactant": {
            "cl_o_A": float(np.linalg.norm(rp.min_image_delta(positions, cell, chlorine, acceptor))),
            "h_o_A": chosen["h_o_A"],
            "n_h_A": chosen["n_h_A"],
        },
        "product": {
            "cl_o_A": float(np.linalg.norm(rp.min_image_delta(product, cell, chlorine, acceptor))),
            "o_h_A": float(np.linalg.norm(rp.min_image_delta(product, cell, acceptor, hydrogen))),
            "n_h_A": float(
                np.linalg.norm(rp.min_image_delta(product, cell, chosen["donor_nitrogen"], hydrogen))
            ),
            "n_o_A": float(
                np.linalg.norm(rp.min_image_delta(product, cell, chosen["donor_nitrogen"], acceptor))
            ),
        },
        "margin_A": chosen["margin_A"],
    }
    print()
    print("product:")
    for key, value in report["product"].items():
        print(f"  {key:>8} {value:.3f} A")
    print(f"  (reactant Cl-O was {report['reactant']['cl_o_A']:.3f} A)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, coords in (("reactant", positions), ("product", product)):
        atoms = Atoms(symbols=symbols, positions=coords, cell=cell, pbc=True)
        ase_write(str(args.output_dir / f"{name}.extxyz"), atoms)
        np.save(args.output_dir / f"{name}_positions.npy", coords)

    manifest = {
        "schema": "pap-h2.protonated-perchlorate-endpoint/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "structure": {
            "path": str(args.structure),
            "sha256": hashlib.sha256(args.structure.read_bytes()).hexdigest(),
            "n_atoms": len(symbols),
            "cell_lengths_A": [round(float(x), 4) for x in np.linalg.norm(cell, axis=1)],
            "cell_volume_A3": round(float(abs(np.linalg.det(cell))), 3),
        },
        "settings": {
            "cl_o_protonated_A": args.cl_o_protonated,
            "o_h_A": args.o_h,
            "margin_min_A": args.margin_min,
            "site_choice": "largest distance from any cell face, then shortest H...O",
        },
        "site": report,
        "all_candidates": candidates[:20],
        "claim_boundary": (
            "A geometric endpoint built so the HClO4 internal geometry is right. It is not a "
            "minimum on any surface: it must be relaxed before a barrier or a reaction energy is "
            "quoted from it, and the deepest point of the site is recorded so the periodic images "
            "do not have to be reasoned about."
        ),
    }
    (args.output_dir / "endpoint_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
