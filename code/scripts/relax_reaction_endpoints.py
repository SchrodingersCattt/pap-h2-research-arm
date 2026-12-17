#!/usr/bin/env python3
"""Relax the reactive-path endpoints under the deep potential and check topology.

This is the gate before any nudged-elastic-band run: a fixed-cell NEB is only
defined when both endpoints are stationary minima *and* they keep the declared
connectivity.  The earlier campaign on a related system found that an
unconstrained product relaxation can let the transferred hydrogen collapse back,
in which case a two-minimum NEB does not exist on that surface and a constrained
scan is the fallback.

The script relaxes the first and last image of every case with the same deep
potential the dynamics used, fixed cell, every atom free, then reports:

- the residual maximum force and whether the run converged;
- the energies of both endpoints on the relaxed geometry;
- the distances that define the declared reaction, measured by minimum image;
- whether the declared bond changes still hold (the same rule the path validator
  uses: bonded means closer than the covalent cutoff).

    python scripts/relax_reaction_endpoints.py \
        --manifest data/heating/.../reaction_paths_cell/paths_manifest.json \
        --model runtime/heating/ft_iter7/PAP-H2/T1666/seed-26083101/frozen_iter7_0.pt2 \
        --output-dir data/heating/.../reaction_paths_cell/relaxation \
        --fmax 0.05 --steps 400
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _lib import reaction_paths as rp  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fmax", type=float, default=0.05, help="eV/Angstrom")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--logfile", type=Path, default=None)
    parser.add_argument("--cases", nargs="+", default=None, help="case ids to relax")
    parser.add_argument("--device", type=str, default=None, help="e.g. cuda:1 or cpu")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bonded(symbols, positions, cell, i: int, j: int) -> bool:
    cutoff = rp.BOND_CUTOFFS.get(frozenset({symbols[i], symbols[j]}))
    if cutoff is None:
        return False
    return float(np.linalg.norm(rp.min_image_delta(positions, cell, i, j))) <= cutoff


def distance(symbols, positions, cell, i: int, j: int) -> float:
    return float(np.linalg.norm(rp.min_image_delta(positions, cell, i, j)))


def main() -> int:
    args = parse_args()
    from ase.io import read as ase_read, write as ase_write
    from ase.optimize import BFGS

    try:
        from deepmd.calculator import DP
    except ImportError as exc:  # pragma: no cover - environment guard
        raise SystemExit("deepmd is required for this script") from exc

    if args.device:
        os.environ.setdefault("DP_DEVICE", args.device)

    manifest_path = args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = args.logfile.open("w", encoding="utf-8") if args.logfile else None

    calculator = DP(model=str(args.model))
    results = []
    for case in manifest["cases"]:
        case_id = case["case_id"]
        if args.cases and case_id not in args.cases:
            continue
        symbols_source = case["bond_changes"]
        images = ase_read(str(base / case["images_path"]), index=":")
        symbols = list(images[0].get_chemical_symbols())
        cell = np.asarray(images[0].get_cell(), dtype=float)
        endpoints = {"reactant": images[0], "product": images[-1]}

        charges = [
            {
                "atoms": [int(change["atoms"][0]), int(change["atoms"][1])],
                "reactant_bonded": bool(change["reactant_bonded"]),
                "product_bonded": bool(change["product_bonded"]),
            }
            for change in symbols_source
        ]
        entry: dict[str, object] = {
            "case_id": case_id,
            "symbols_sha256": hashlib.sha256("".join(symbols).encode()).hexdigest(),
            "declared_bond_changes": charges,
            "endpoints": {},
        }
        for label, atoms in endpoints.items():
            start = time.time()
            atoms = atoms.copy()
            atoms.calc = calculator
            initial_energy = float(atoms.get_potential_energy())
            optimiser = BFGS(
                atoms,
                logfile=str(args.logfile) if args.logfile else None,
                maxstep=0.1,
            )
            converged = False
            try:
                converged = bool(optimiser.run(fmax=args.fmax, steps=args.steps))
            except Exception as exc:  # pragma: no cover - surfaced in the record
                entry["endpoints"][label] = {"error": f"{type(exc).__name__}: {exc}"}
                if log:
                    log.write(f"{case_id} {label}: optimisation failed: {exc}\n")
                continue
            positions = np.asarray(atoms.get_positions(), dtype=float)
            forces = np.asarray(atoms.get_forces(), dtype=float)
            final_energy = float(atoms.get_potential_energy())
            relaxed_path = args.output_dir / f"{case_id}.{label}.relaxed.extxyz"
            ase_write(str(relaxed_path), atoms)
            bond_state = [
                {
                    "atoms": change["atoms"],
                    "bonded_final": bonded(
                        symbols, positions, cell, change["atoms"][0], change["atoms"][1]
                    ),
                    "expected_final": bool(change["product_bonded"])
                    if label == "product"
                    else bool(change["reactant_bonded"]),
                    "distance_final_A": distance(
                        symbols, positions, cell, change["atoms"][0], change["atoms"][1]
                    ),
                }
                for change in charges
            ]
            entry["endpoints"][label] = {
                "converged": converged,
                "steps": int(getattr(optimiser, "get_number_of_steps", lambda: -1)()),
                "fmax_final_eV_per_A": float(np.abs(forces).max()),
                "energy_initial_eV": initial_energy,
                "energy_final_eV": final_energy,
                "energy_drop_eV": initial_energy - final_energy,
                "wall_seconds": round(time.time() - start, 1),
                "relaxed_structure": str(relaxed_path.relative_to(args.output_dir)),
                "relaxed_structure_sha256": sha256(relaxed_path),
                "bond_state": bond_state,
                "topology_preserved": all(
                    item["bonded_final"] == item["expected_final"] for item in bond_state
                ),
            }
            if log:
                log.write(
                    f"{case_id} {label}: converged={converged} "
                    f"fmax={entry['endpoints'][label]['fmax_final_eV_per_A']:.4f} "
                    f"topology={entry['endpoints'][label]['topology_preserved']}\n"
                )
            print(
                f"{case_id} {label}: converged={converged} "
                f"fmax={entry['endpoints'][label]['fmax_final_eV_per_A']:.4f} eV/A "
                f"dE={entry['endpoints'][label]['energy_drop_eV']:.3f} eV "
                f"topology={entry['endpoints'][label]['topology_preserved']}",
                flush=True,
            )
        reaction_energy = None
        if all(
            isinstance(entry["endpoints"].get(side), dict)
            and "energy_final_eV" in entry["endpoints"][side]
            for side in ("reactant", "product")
        ):
            reaction_energy = entry["endpoints"]["product"]["energy_final_eV"] - entry[
                "endpoints"
            ]["reactant"]["energy_final_eV"]
        entry["relaxed_reaction_energy_eV"] = reaction_energy
        results.append(entry)

    payload = {
        "schema": "pap-h2.reaction-endpoint-relaxation/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "paths_manifest": str(manifest_path),
            "paths_manifest_sha256": sha256(manifest_path),
            "model": str(args.model),
            "model_sha256": sha256(args.model),
        },
        "settings": {
            "optimiser": "ASE BFGS, maxstep 0.1 Angstrom",
            "fmax_eV_per_A": args.fmax,
            "max_steps": args.steps,
            "cell": "fixed; every atom free",
            "device": args.device or os.environ.get("DP_DEVICE", "default"),
        },
        "cases": results,
        "claim_boundary": (
            "Endpoint relaxation only. Reports whether the declared endpoints are stationary "
            "and keep their connectivity under the potential used for the dynamics. No barrier, "
            "no transition state, and no nudged-elastic-band result is produced here."
        ),
    }
    out = args.output_dir / "relaxation_manifest.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if log:
        log.close()
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
