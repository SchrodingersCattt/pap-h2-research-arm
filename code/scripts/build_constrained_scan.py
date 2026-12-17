#!/usr/bin/env python3
"""Constrained scan along one interatomic distance, on the deep potential.

Produces (a) a deep-potential profile along the chosen coordinate and (b) a
multi-frame extended XYZ of the same constrained geometries, ready to hand to
``scripts/run_cp2k_neb_jobs.py prepare --band ... --constrain-atoms ...
--constrain-targets ...`` so both surfaces are sampled at identical constraint
values.

The coordinate is a distance, not a reaction coordinate: for a ring opening it is
the bond being broken, for the N-H channel it is the donor bond. Everything except
that distance is relaxed.

    python build_constrained_scan.py \
        --structure cn-open-inputs/C2-N-short-arc-open.initial.extxyz \
        --atoms 129 225 --targets 1.53 1.7 1.9 2.1 2.3 2.5 2.7 \
        --model runtime/heating/ft_iter7/PAP-H2/T1666/seed-26083101/frozen_iter7_0.pt2 \
        --output-dir .../cn_short_scan --relax-fmax 0.02
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.io import read as ase_read, write as ase_write


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--structure", type=Path, required=True, help="single-frame extended XYZ")
    p.add_argument("--atoms", nargs=2, type=int, required=True, metavar=("I", "J"),
                   help="zero-based indices of the constrained pair")
    p.add_argument("--targets", nargs="+", type=float, required=True, help="angstrom")
    p.add_argument("--model", type=Path, default=None, help="deep potential; omit to only build geometries")
    p.add_argument("--committee-models", nargs="*", type=Path, default=[])
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--relax-fmax", type=float, default=0.02)
    p.add_argument("--relax-steps", type=int, default=1500)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--case-id", type=str, default="scan")
    p.add_argument("--watch-atoms", nargs="*", type=int, default=[],
                   help="extra zero-based indices whose distance to atom I is reported")
    return p.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mic(atoms, vec):
    cell = np.asarray(atoms.get_cell(), float)
    frac = np.linalg.solve(cell.T, vec)
    return vec - cell.T @ np.round(frac)


def dist(atoms, i, j):
    return float(np.linalg.norm(mic(atoms, atoms.get_positions()[j] - atoms.get_positions()[i])))


def preset(atoms, i, j, target):
    """Move the pair apart/together along their minimum-image axis, splitting the shift."""
    out = atoms.copy()
    pos = out.get_positions()
    d = mic(out, pos[j] - pos[i])
    length = float(np.linalg.norm(d))
    if length < 1e-6:
        raise SystemExit(f"atoms {i} and {j} coincide")
    axis = d / length
    shift = 0.5 * (target - length)
    pos[i] = pos[i] - axis * shift
    pos[j] = pos[j] + axis * shift
    out.set_positions(pos)
    return out


def main() -> int:
    args = parse_args()
    if args.device:
        os.environ.setdefault("DP_DEVICE", args.device)
    import ase
    from ase.constraints import FixBondLength
    from ase.optimize import FIRE
    from deepmd.calculator import DP
    try:
        import deepmd
        deepmd_version = getattr(deepmd, "__version__", "unknown")
    except Exception:                                       # noqa: BLE001
        deepmd_version = "unknown"

    i, j = args.atoms
    start = ase_read(str(args.structure))
    symbols = list(start.get_chemical_symbols())
    if symbols[i] not in ("C", "N", "O", "H") or symbols[j] not in ("C", "N", "O", "H"):
        print(f"warning: constrained pair is {symbols[i]}{i}-{symbols[j]}{j}", file=sys.stderr)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    calc = DP(model=str(args.model)) if args.model is not None else None
    committee = [DP(model=str(m)) for m in args.committee_models]

    rows, frames = [], []
    current = start
    for target in args.targets:
        geom = preset(current, i, j, target)
        if geom.get_cell() is not None:
            geom.set_cell(start.get_cell())
        if calc is not None:
            geom.calc = calc
            geom.set_constraint(FixBondLength(i, j))
            e0 = float(geom.get_potential_energy())
            t0 = time.time()
            opt = FIRE(geom, logfile=None, maxstep=0.15)
            ok = False
            try:
                ok = bool(opt.run(fmax=args.relax_fmax, steps=args.relax_steps))
            except Exception as exc:                        # noqa: BLE001
                print(f"  !! target {target}: {exc}", file=sys.stderr)
            fmax = float(np.abs(geom.get_forces()).max())
            e1 = float(geom.get_potential_energy())
            spread = None
            if committee:
                probe = geom.copy()
                probe.set_constraint()
                vals = []
                for c in committee:
                    probe.calc = c
                    vals.append(float(probe.get_potential_energy()) - e1)
                spread = round(max(vals) - min(vals), 6)
                geom.calc = calc
                geom.set_constraint(FixBondLength(i, j))
        else:
            e0 = e1 = fmax = float("nan")
            ok = None
            t0 = time.time()
            spread = None
        current = geom.copy()
        current.set_constraint()
        frames.append(current)
        row = {"target_A": target,
               "achieved_A": round(dist(current, i, j), 6),
               "e_start_eV": None if calc is None else round(e0, 6),
               "e_relaxed_eV": None if calc is None else round(e1, 6),
               "fmax_eV_per_A": None if calc is None else round(fmax, 6),
               "converged": ok, "spread_eV": spread,
               "seconds": round(time.time() - t0, 1),
               "watched": {f"d_{k}": round(dist(current, i, k), 5) for k in args.watch_atoms}}
        rows.append(row)
        print(f"[{args.case_id}] target {target:.3f} A -> {row['achieved_A']:.4f} A | "
              f"E {row['e_relaxed_eV']} eV | fmax {row['fmax_eV_per_A']} | "
              f"converged {ok} | {row['watched']}", flush=True)

    base = rows[0]["e_relaxed_eV"]
    for r in rows:
        r["relative_eV"] = None if base is None or r["e_relaxed_eV"] is None \
            else round(r["e_relaxed_eV"] - base, 6)

    out_xyz = args.output_dir / f"{args.case_id}.scan.extxyz"
    ase_write(str(out_xyz), frames, format="extxyz")
    with (args.output_dir / f"{args.case_id}_dp_profile.csv").open("w", encoding="utf-8") as fh:
        fh.write("target_A,achieved_A,e_relaxed_eV,relative_eV,fmax_eV_per_A,converged,spread_eV\n")
        for r in rows:
            fh.write(f"{r['target_A']},{r['achieved_A']},{r['e_relaxed_eV']},"
                     f"{r['relative_eV']},{r['fmax_eV_per_A']},{r['converged']},{r['spread_eV']}\n")

    highest = max((r["relative_eV"] for r in rows if r["relative_eV"] is not None), default=None)
    manifest = {
        "schema": "pap-h2.constrained-scan/v1",
        "case_id": args.case_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"node": platform.node(), "python": sys.version.split()[0],
                 "ase": ase.__version__, "deepmd": deepmd_version,
                 "numpy": np.__version__,
                 "device": args.device or os.environ.get("DP_DEVICE", "default")},
        "inputs": {str(args.structure): sha256(args.structure),
                   **({str(args.model): sha256(args.model)} if args.model else {})},
        "coordinate": {"atoms_zero_based": [i, j], "symbols": [symbols[i], symbols[j]],
                       "atoms_1_based_for_cp2k": [i + 1, j + 1],
                       "start_distance_A": round(dist(start, i, j), 6),
                       "targets_A": list(args.targets)},
        "cell": {"lengths_A": [round(float(x), 6) for x in np.linalg.norm(np.asarray(start.get_cell()), axis=1)],
                 "volume_A3": round(float(abs(np.linalg.det(np.asarray(start.get_cell())))), 4)},
        "settings": {"optimiser": "ASE FIRE, maxstep 0.15 A", "constraint": "FixBondLength",
                     "relax_fmax_eV_per_A": args.relax_fmax, "relax_steps": args.relax_steps,
                     "cell": "fixed; all other degrees of freedom relaxed",
                     "warm_start": "each target starts from the previous relaxed geometry, "
                                    "then the pair is preset along its own axis"},
        "results": rows,
        "highest_relative_eV": highest,
        "outputs": {"geometries": str(out_xyz),
                    "dp_profile": str(args.output_dir / f"{args.case_id}_dp_profile.csv")},
        "claim_boundary": (
            "A constrained scan of one interatomic distance on the deep-potential surface. The "
            "highest point is an upper estimate of the cost along that coordinate; it is not a "
            "minimum-energy path, not a verified transition state, and not a barrier. Deep-"
            "potential energies are not electronic-structure energies, free energies, or "
            "zero-point corrected. The same coordinate must be scanned with the electronic-"
            "structure method before any statement about agreement is made."
        ),
    }
    (args.output_dir / f"{args.case_id}_scan_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_xyz} ({len(frames)} frames) and "
          f"{args.case_id}_scan_manifest.json; highest relative DP energy "
          f"{'n/a' if highest is None else f'{highest:+.4f}'} eV")
    print(f"next: run_cp2k_neb_jobs.py prepare --band {out_xyz} --run-type GEO_OPT "
          f"--constrain-atoms {i + 1} {j + 1} --constrain-targets {' '.join(str(t) for t in args.targets)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
