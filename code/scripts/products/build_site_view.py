"""Cut a contiguous, non-periodic view of the transfer site for figure review.

A full-cell figure of this crystal is not reviewable: the potassium-oxygen
sublattice dominates, and any boundary-replica scheme that completes the bonds also
scatters atoms outside the drawn box. A local view is what the site actually needs
to be judged -- whole molecules, no periodic images, no atoms outside the frame.

The cut is molecular, not radial: every covalent fragment with at least one atom
inside the radius is included whole and unwrapped so it is contiguous in space. The
result is written into a box large enough that nothing is near a face, so the
renderer never has to think about periodicity.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _lib import path_interpolation as pi  # noqa: E402
from _lib.reaction_paths import Frame, molecule_of  # noqa: E402

DATA = ROOT / "data" / "heating" / "ft_iter7" / "reacnet-si01-10fs" / "protonated_endpoint"


def fragments_of(frame: Frame) -> list[list[int]]:
    seen: set[int] = set()
    out: list[list[int]] = []
    for atom in range(frame.n_atoms):
        if atom in seen:
            continue
        group = molecule_of(frame, atom, ionic=False)
        seen.update(group)
        out.append(sorted(group))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=DATA / "reactant.extxyz")
    parser.add_argument("--site-manifest", type=Path, default=DATA / "endpoint_manifest.json")
    parser.add_argument("--radius", type=float, default=7.0, help="Angstrom")
    parser.add_argument(
        "--only-site-fragments",
        action="store_true",
        help="keep only the fragments that contain the site atoms: the donor molecule "
        "and the acceptor anion, nothing else",
    )
    parser.add_argument("--output", type=Path, default=DATA / "site_view_reactant.extxyz")
    parser.add_argument("--pad", type=float, default=8.0, help="box padding, Angstrom")
    args = parser.parse_args(argv)

    from ase import Atoms
    from ase.io import read, write

    atoms = read(str(args.source), index=0)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    symbols = tuple(atoms.get_chemical_symbols())
    positions = np.asarray(atoms.get_positions(), dtype=float)

    site = json.loads(args.site_manifest.read_text(encoding="utf-8"))["site"]
    focus = {
        key: int(site[key])
        for key in ("donor_nitrogen", "transferred_hydrogen", "acceptor_oxygen", "chlorine")
    }
    centre = positions[list(focus.values())].mean(axis=0)
    print(f"site atoms {focus}")
    print(f"centre {np.round(centre, 3)}")

    frame = Frame(
        positions=positions,
        symbols=symbols,
        atom_ids=np.arange(len(symbols), dtype=int) + 1,
        cell=cell,
        step=0,
    )
    fragments = fragments_of(frame)
    print(f"{len(fragments)} covalent fragments in the cell")

    kept: list[int] = []
    for group in fragments:
        if args.only_site_fragments:
            wanted = {
                focus["donor_nitrogen"],
                focus["transferred_hydrogen"],
                focus["acceptor_oxygen"],
                focus["chlorine"],
            }
            if wanted & set(group):
                kept.extend(group)
            continue
        near = min(
            float(np.linalg.norm(pi.mic_delta(positions, cell, focus["transferred_hydrogen"], atom)))
            for atom in group
        )
        if near <= args.radius:
            kept.extend(group)
    kept = sorted(set(kept))
    print(f"keeping {len(kept)} atoms from {sum(1 for g in fragments if set(g) <= set(kept))} whole fragments")

    # unwrap each kept fragment so it is contiguous, then place it in the image
    # nearest the site so the cut is a single compact object
    local = positions.copy()
    for group in fragments:
        if not set(group) <= set(kept):
            continue
        piece = pi.unwrap_fragment(positions, cell, group)[group]
        centroid = piece.mean(axis=0)
        frac = np.linalg.solve(cell.T, centre - centroid)
        local[group] = piece + np.round(frac) @ cell.T

    subset = local[kept]
    sub_centre = subset.mean(axis=0)
    subset = subset - sub_centre

    span = subset.max(axis=0) - subset.min(axis=0)
    side = span + 2 * args.pad
    new_cell = np.diag(side)
    print(f"local span {np.round(span, 2)} A, new box {np.round(side, 2)} A")

    out = Atoms(
        symbols=[symbols[i] for i in kept],
        positions=subset + side / 2,
        cell=new_cell,
        pbc=False,
    )
    write(str(args.output), out)

    # where the site sits in the new frame, so the renderer can be aimed at it
    local_focus = {
        name: [float(v) for v in (local[index] - sub_centre + side / 2)]
        for name, index in focus.items()
    }
    site_centre = np.mean([np.asarray(v) for v in local_focus.values()], axis=0)
    meta = {
        "source": str(args.source),
        "radius_A": args.radius,
        "n_atoms": len(kept),
        "composition": dict(sorted(Counter(symbols[i] for i in kept).items())),
        "site_atoms_local_indices": {
            name: kept.index(index) for name, index in focus.items()
        },
        "site_centre_local_A": [float(v) for v in site_centre],
        "local_span_A": [float(v) for v in span],
        "box_A": [float(v) for v in side],
        "site_positions_local_A": local_focus,
    }
    args.output.with_suffix(".site.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"site centre in the local frame: {np.round(site_centre, 3)}")
    print(f"wrote {args.output.with_suffix('.site.json')}")

    from collections import Counter as _Counter  # noqa: F401 - kept for readability

    counts = Counter(symbols[i] for i in kept)
    print(f"composition: {dict(sorted(counts.items()))}")
    print(f"wrote {args.output}")

    # census: are the kept fragments complete?
    frag_frame = Frame(
        positions=np.asarray(out.get_positions()),
        symbols=[symbols[i] for i in kept],
        atom_ids=np.arange(len(kept), dtype=int) + 1,
        cell=new_cell,
        step=0,
    )
    local_frags = fragments_of(frag_frame)
    sizes = sorted((len(g) for g in local_frags), reverse=True)
    print(f"fragments in the cut: {len(local_frags)}, sizes {sizes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
