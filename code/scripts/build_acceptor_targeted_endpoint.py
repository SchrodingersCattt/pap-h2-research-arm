#!/usr/bin/env python3
"""Build a protonated-perchlorate endpoint against a *named* acceptor oxygen.

``scripts/build_protonated_perchlorate_endpoint.py`` picks its acceptor by "furthest
from a cell face, then shortest H...O".  This variant keeps that construction rule
(Cl-O lengthened along its own axis to the HClO4 value, then H placed along the
direction it was already approaching from) but lets the acceptor be named, because
the deep-potential relaxation at production density moved the proton to a different
perchlorate than the face-margin rule selects.  The reason for the choice has to be
recorded, so ``--selection-note`` is mandatory and lands in the manifest.

Writes the same schema as the original builder so ``build_path_from_endpoints.py
--site`` and ``run_dp_neb.py --site`` can consume it unchanged.

    python build_acceptor_targeted_endpoint.py \
        --structure screen/md/reactant.relaxed.extxyz \
        --acceptor-oxygen 112 \
        --selection-note "selected by the deep-potential relaxation at production density" \
        --output-dir screen/md/o112
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.io import read as ase_read, write as ase_write

DONOR_N, TRANSFER_H = 156, 172
CL_O_BOND_A = 1.85


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", type=Path, required=True,
                   help="relaxed reactant, extended XYZ, one frame")
    p.add_argument("--acceptor-oxygen", type=int, required=True)
    p.add_argument("--donor-nitrogen", type=int, default=DONOR_N)
    p.add_argument("--hydrogen", type=int, default=TRANSFER_H)
    p.add_argument("--cl-o-protonated", type=float, default=1.63)
    p.add_argument("--o-h", type=float, default=0.97)
    p.add_argument("--selection-note", type=str, required=True,
                   help="why this acceptor; recorded verbatim in the manifest")
    p.add_argument("--source-manifest", type=Path, default=None,
                   help="protonated_endpoint manifest this acceptor came out of, if any")
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def mic(positions, cell, i, j):
    d = positions[j] - positions[i]
    frac = np.linalg.solve(np.asarray(cell, float).T, d)
    return d - np.asarray(cell, float).T @ np.round(frac)


def cell_margin(position, cell):
    frac = position @ np.linalg.inv(np.asarray(cell, float))
    to_face = np.minimum(frac, 1.0 - frac)
    return float(np.min(np.abs(to_face) * np.linalg.norm(cell, axis=1)))


def main() -> int:
    args = parse_args()
    start = ase_read(str(args.structure))
    positions = np.array(start.get_positions(), dtype=float)
    cell = np.asarray(start.get_cell(), dtype=float)
    symbols = list(start.get_chemical_symbols())

    o = args.acceptor_oxygen
    h = args.hydrogen
    n = args.donor_nitrogen
    if symbols[o] != "O":
        raise SystemExit(f"index {o} is {symbols[o]}, not O")
    if symbols[h] != "H" or symbols[n] != "N":
        raise SystemExit(f"donor/hydrogen indices wrong: {symbols[n]}/{symbols[h]}")
    chlorines = [i for i, s in enumerate(symbols)
                 if s == "Cl" and np.linalg.norm(mic(positions, cell, i, o)) < CL_O_BOND_A]
    if len(chlorines) != 1:
        raise SystemExit(f"acceptor O {o} has {len(chlorines)} Cl within {CL_O_BOND_A} A")
    cl = chlorines[0]

    reactant = positions.copy()
    product = positions.copy()
    axis = mic(reactant, cell, cl, o)
    axis = axis / np.linalg.norm(axis)
    product[o] = reactant[cl] + axis * args.cl_o_protonated
    approach = mic(reactant, cell, o, h)
    approach = approach / np.linalg.norm(approach)
    product[h] = product[o] + approach * args.o_h

    group = [cl] + [i for i, s in enumerate(symbols)
                    if s == "O" and np.linalg.norm(mic(reactant, cell, cl, i)) < CL_O_BOND_A]
    site = {
        "acceptor_oxygen": o,
        "chlorine": cl,
        "transferred_hydrogen": h,
        "donor_nitrogen": n,
        "reactant": {
            "cl_o_A": float(np.linalg.norm(mic(reactant, cell, cl, o))),
            "h_o_A": float(np.linalg.norm(mic(reactant, cell, o, h))),
            "n_h_A": float(np.linalg.norm(mic(reactant, cell, n, h))),
        },
        "product": {
            "cl_o_A": float(np.linalg.norm(mic(product, cell, cl, o))),
            "o_h_A": float(np.linalg.norm(mic(product, cell, o, h))),
            "n_h_A": float(np.linalg.norm(mic(product, cell, n, h))),
            "n_o_A": float(np.linalg.norm(mic(product, cell, n, o))),
        },
        "margin_A": min(cell_margin(reactant[i], cell) for i in (n, h, o, cl)),
        "acceptor_group_indices": sorted(set(group)),
    }
    print(f"acceptor O{o} (Cl{cl}) from a structure with V = {abs(np.linalg.det(cell)):.3f} A^3")
    print("  reactant:", {k: round(v, 4) for k, v in site["reactant"].items()})
    print("  product :", {k: round(v, 4) for k, v in site["product"].items()})
    print(f"  face margin {site['margin_A']:.3f} A")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, coords in (("reactant", reactant), ("product", product)):
        ase_write(str(args.output_dir / f"{name}.extxyz"),
                  start.__class__(symbols=symbols, positions=coords, cell=cell, pbc=True),
                  format="extxyz")
        np.save(args.output_dir / f"{name}_positions.npy", coords)

    manifest = {
        "schema": "pap-h2.protonated-perchlorate-endpoint/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "structure": {
            "path": str(args.structure),
            "sha256": hashlib.sha256(Path(args.structure).read_bytes()).hexdigest(),
            "n_atoms": len(symbols),
            "cell_lengths_A": [round(float(x), 6) for x in np.linalg.norm(cell, axis=1)],
            "cell_volume_A3": round(float(abs(np.linalg.det(cell))), 4),
        },
        "settings": {
            "cl_o_protonated_A": args.cl_o_protonated,
            "o_h_A": args.o_h,
            "margin_min_A": None,
            "site_choice": "acceptor named on the command line, not chosen by face margin",
        },
        "provenance": {
            "acceptor_selection_note": args.selection_note,
            "source_manifest": str(args.source_manifest) if args.source_manifest else None,
            "construction": "acceptor Cl-O lengthened along its own axis, then H placed at the "
                            "requested O-H distance along the direction from that oxygen to the "
                            "hydrogen in the input geometry",
        },
        "site": site,
        "claim_boundary": (
            "A geometric endpoint built so the HClO4 internal geometry is right. It is not a "
            "minimum on any surface: it must be relaxed before a barrier or a reaction energy is "
            "quoted from it. Naming the acceptor does not establish that this acceptor is the one "
            "the dynamics uses."
        ),
    }
    (args.output_dir / "endpoint_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
