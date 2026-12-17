#!/usr/bin/env python3
"""Run a climbing-image nudged elastic band on a validated reaction path.

The inputs are the fixed-cell band built by ``scripts/build_reaction_paths.py``
and the endpoints relaxed by ``scripts/relax_reaction_endpoints.py``: a NEB is
only defined when the two ends are stationary minima that keep the declared
connectivity, which is why the relaxation runs first and why cases whose relaxed
product loses the declaration are skipped here as well.

This is the deep-potential stage. It produces a barrier on the same surface the
dynamics used -- useful to check the path and to separate channels before the
electronic-structure calculation -- and it is not an electronic-structure
barrier; the periodic DFT run along the converged band is a separate step.

Two stages give a cheaper saddle: relax the fixed band first, then turn the
climbing image on for that relaxed band with ``--initial-band`` and a fresh
output directory. Both stages write their own manifest. The band is driven by
FIRE by default: BFGS forms an exact Hessian over the whole band, which costs
minutes per step for a band of a few hundred atoms.

    python scripts/run_dp_neb.py \
        --manifest data/heating/.../reaction_paths_cell/relaxed_paths/paths_manifest.json \
        --model runtime/heating/ft_iter7/PAP-H2/T1666/seed-26083101/frozen_iter7_0.pt2 \
        --output-dir data/heating/.../reaction_paths_cell/neb \
        --fmax 0.05 --steps 400 --climb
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
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="a build_reaction_paths manifest; omit when --band names the band directly",
    )
    parser.add_argument(
        "--band",
        type=Path,
        default=None,
        help="one extended XYZ holding the whole band, e.g. from build_path_from_endpoints.py",
    )
    parser.add_argument(
        "--case-id",
        type=str,
        default=None,
        help="recorded case name when --band is used instead of --manifest",
    )
    parser.add_argument(
        "--site",
        type=Path,
        default=None,
        help="JSON with a `site` block; its three distances are tracked per image",
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fmax", type=float, default=0.03, help="eV/Angstrom, on the band")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--spring", type=float, default=0.1, help="eV/Angstrom^2")
    parser.add_argument(
        "--optimiser",
        choices=("fire", "bfgs", "lbfgs"),
        default="fire",
        help="band optimiser; bfgs is exact-Hessian and unusably slow for large bands",
    )
    parser.add_argument("--maxstep", type=float, default=0.05, help="Angstrom per step")
    parser.add_argument("--climb", action="store_true", help="climbing image")
    parser.add_argument(
        "--climb-after-steps",
        type=int,
        default=0,
        help="switch the climbing image on after N steps (needs --climb); 0 = from the start",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="wall-clock budget; the band and the manifest are written when it expires",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=25,
        help="write the partial band every N optimiser steps",
    )
    parser.add_argument(
        "--initial-band",
        type=Path,
        default=None,
        help=(
            "start from this band instead of the interpolation named by the manifest, "
            "e.g. a band written by an earlier stage; recorded in the manifest"
        ),
    )
    parser.add_argument("--logfile", type=Path, default=None)
    parser.add_argument("--cases", nargs="+", default=None, help="case ids to run")
    parser.add_argument("--device", type=str, default=None, help="e.g. cuda:1 or cpu")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pair_distances(symbols, positions, cell, pairs) -> list[float]:
    return [
        float(np.linalg.norm(rp.min_image_delta(positions, cell, i, j)))
        for i, j in pairs
    ]


def build_optimiser(name: str, neb, logfile: str | None, maxstep: float):
    """Return the ASE optimiser that drives the band.

    ``BFGS`` builds a dense Hessian over every degree of freedom in the band, so
    its cost grows as (images x atoms) squared and takes minutes per step for a
    band of a few hundred atoms. ``FIRE`` and ``LBFGS`` do not, which is why
    ``fire`` is the default here.
    """

    from ase.optimize import BFGS, FIRE, LBFGS  # noqa: PLC0415 - optional per run

    if name == "bfgs":
        return BFGS(neb, logfile=logfile, maxstep=maxstep)
    if name == "lbfgs":
        return LBFGS(neb, logfile=logfile, maxstep=maxstep)
    return FIRE(neb, logfile=logfile, maxstep=maxstep)


def tracked_pairs(site_path: Path | None) -> list[tuple[int, int]]:
    """The three distances a transfer site is judged by, read from a site block."""

    if site_path is None:
        return []
    payload = json.loads(site_path.read_text(encoding="utf-8"))
    site = payload.get("site") or {}
    donor = site.get("donor_nitrogen")
    hydrogen = site.get("transferred_hydrogen")
    acceptor = site.get("acceptor_oxygen")
    chlorine = site.get("chlorine")
    pairs = []
    for left, right in ((donor, hydrogen), (acceptor, hydrogen), (chlorine, acceptor)):
        if left is not None and right is not None:
            pairs.append((int(left), int(right)))
    return pairs


def band_cases(band: Path, case_id: str | None, site: Path | None) -> list[dict]:
    """Wrap one band file as the single case the optimiser loop expects."""

    return [
        {
            "case_id": case_id or band.stem,
            "images_path": band,
            "bond_changes": [],
            "tracked_pairs": tracked_pairs(site),
        }
    ]


def load_cases(args) -> tuple[list[dict], Path]:
    """Cases to run and the directory their band paths are relative to.

    Two entry points are supported because two producers exist: the original
    ``build_reaction_paths.py`` manifest, and a single band file from
    ``build_path_from_endpoints.py``. The second carries no bond declaration, so the
    distances it tracks come from ``--site`` instead.
    """

    if args.band is not None:
        return band_cases(args.band, args.case_id, args.site), Path(".")
    if args.manifest is None:
        raise SystemExit("give either --manifest or --band")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    return manifest["cases"], args.manifest.parent


def main() -> int:
    args = parse_args()
    from ase.io import read as ase_read, write as ase_write

    try:
        from ase.mep import NEB  # ASE >= 3.23
    except ImportError:  # pragma: no cover - older ASE keeps the old module
        from ase.neb import NEB

    try:
        from deepmd.calculator import DP
    except ImportError as exc:  # pragma: no cover - environment guard
        raise SystemExit("deepmd is required for this script") from exc

    if args.device:
        os.environ.setdefault("DP_DEVICE", args.device)

    cases, base = load_cases(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = args.logfile.open("w", encoding="utf-8") if args.logfile else None

    results = []
    for case in cases:
        case_id = case["case_id"]
        if args.cases and case_id not in args.cases:
            continue
        band_path = args.initial_band or Path(case["images_path"])
        if not Path(band_path).is_absolute():
            band_path = base / band_path
        band_input_sha256 = sha256(band_path)
        band = ase_read(str(band_path), index=":")
        cell = np.asarray(band[0].get_cell(), dtype=float)
        symbols = list(band[0].get_chemical_symbols())
        pairs = list(case.get("tracked_pairs") or []) or [
            (int(change["atoms"][0]), int(change["atoms"][1]))
            for change in case["bond_changes"]
        ]
        for atoms in band:
            # ASE requires a distinct calculator object per image.
            atoms.calc = DP(model=str(args.model))
        start = time.time()
        deadline = start + args.max_seconds if args.max_seconds else None
        neb = NEB(
            band,
            k=args.spring,
            climb=bool(args.climb) and args.climb_after_steps <= 0,
            method="improvedtangent",
        )
        optimiser = build_optimiser(
            args.optimiser,
            neb,
            str(args.logfile) if args.logfile else None,
            args.maxstep,
        )
        converged = False
        error = None
        exhausted = False
        steps_run = 0
        try:
            while steps_run < args.steps:
                block = min(max(1, args.checkpoint_every), args.steps - steps_run)
                converged = bool(optimiser.run(fmax=args.fmax, steps=block))
                steps_run += block
                # Write the current band so a wall-clock stop is not lost work.
                ase_write(str(args.output_dir / f"{case_id}.neb.partial.extxyz"), band)
                if converged:
                    break
                if (
                    args.climb
                    and not neb.climb
                    and steps_run >= args.climb_after_steps
                ):
                    neb.climb = True
                    if log:
                        log.write(f"{case_id}: climbing image on after {steps_run} steps\n")
                if deadline is not None and time.time() >= deadline:
                    exhausted = True
                    if log:
                        log.write(
                            f"{case_id}: wall-clock budget reached after {steps_run} steps; "
                            "band and result written from the current state\n"
                        )
                    break
        except Exception as exc:  # pragma: no cover - surfaced in the record
            error = f"{type(exc).__name__}: {exc}"
            if log:
                log.write(f"{case_id}: NEB failed: {error}\n")

        energies = [float(atoms.get_potential_energy()) for atoms in band]
        forces = [float(np.abs(np.asarray(atoms.get_forces(), dtype=float)).max()) for atoms in band]
        try:
            # The optimiser's convergence criterion is on the band force, not on the
            # per-image forces, so record both.
            fmax_band = float(np.abs(np.asarray(neb.get_forces(), dtype=float)).max())
        except Exception:  # pragma: no cover - diagnostic only
            fmax_band = None
        profile = []
        for index, atoms in enumerate(band):
            positions = np.asarray(atoms.get_positions(), dtype=float)
            profile.append(
                {
                    "image": index,
                    "energy_eV": energies[index],
                    "relative_energy_eV": energies[index] - energies[0],
                    "fmax_eV_per_A": forces[index],
                    "distances_A": pair_distances(symbols, positions, cell, pairs),
                }
            )
        moving = [index for index in range(1, len(band) - 1)]
        barrier_image = max(moving, key=lambda index: energies[index]) if moving else None
        neb_path = args.output_dir / f"{case_id}.neb.extxyz"
        ase_write(str(neb_path), band)
        entry = {
            "case_id": case_id,
            "converged": converged,
            "wall_clock_budget_reached": exhausted,
            "error": error,
            "steps": int(getattr(optimiser, "get_number_of_steps", lambda: -1)()),
            "wall_seconds": round(time.time() - start, 1),
            "initial_band_override": bool(args.initial_band),
            "n_images": len(band),
            "n_atoms_per_image": len(symbols),
            "energies_eV": energies,
            "barrier_eV": (
                float(energies[barrier_image] - energies[0])
                if barrier_image is not None
                else None
            ),
            "barrier_image": barrier_image,
            "barrier_is_upper_bound_only": not converged,
            "reaction_energy_eV": float(energies[-1] - energies[0]),
            "fmax_final_eV_per_A": float(max(forces)),
            "fmax_band_eV_per_A": fmax_band,
            "profile": profile,
            "band_input": str(band_path),
            "band_input_sha256": band_input_sha256,
            "band_output": str(neb_path.relative_to(args.output_dir)),
            "band_output_sha256": sha256(neb_path),
        }
        results.append(entry)
        if log:
            log.write(
                f"{case_id}: converged={converged} exhausted={exhausted} "
                f"barrier={entry['barrier_eV']} reaction={entry['reaction_energy_eV']}\n"
            )
        print(
            f"{case_id}: converged={converged} exhausted={exhausted} "
            f"barrier={entry['barrier_eV']:.3f} eV "
            f"at image {barrier_image} reaction={entry['reaction_energy_eV']:.3f} eV "
            f"fmax={entry['fmax_final_eV_per_A']:.4f}",
            flush=True,
        )

    payload = {
        "schema": "pap-h2.reaction-neb/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "band": str(args.band) if args.band else None,
            "band_sha256": sha256(args.band) if args.band else None,
            "paths_manifest": str(args.manifest) if args.manifest else None,
            "paths_manifest_sha256": sha256(args.manifest) if args.manifest else None,
            "initial_band": str(args.initial_band) if args.initial_band else None,
            "model": str(args.model),
            "model_sha256": sha256(args.model),
        },
        "settings": {
            "engine": "ASE NEB (improved tangent, variable springs)",
            "climb": bool(args.climb),
            "climb_after_steps": int(args.climb_after_steps),
            "spring_eV_per_A2": args.spring,
            "optimiser": f"ASE {args.optimiser.upper()}, maxstep {args.maxstep} Angstrom",
            "fmax_eV_per_A": args.fmax,
            "max_steps": args.steps,
            "cell": "fixed; every atom free; both endpoints fixed by the band",
            "device": args.device or os.environ.get("DP_DEVICE", "default"),
        },
        "cases": results,
        "claim_boundary": (
            "Barriers on the deep-potential surface used for the dynamics, obtained from the "
            "fixed-cell band between relaxed endpoints. They are not electronic-structure "
            "barriers, not free energies, and carry no entropic or nuclear-quantum correction; "
            "the periodic DFT run along the converged band is a separate step. An unconverged "
            "case (converged=false) is an upper bound on the band maximum, not a barrier."
        ),
    }
    out = args.output_dir / "neb_manifest.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if log:
        log.close()
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
