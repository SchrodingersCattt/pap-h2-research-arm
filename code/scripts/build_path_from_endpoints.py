"""Build a reaction-path band between two endpoint structures and score it.

This replaces the hand-tuned construction that put a rotation angle and a proton
displacement on a shared smoothstep schedule: the schedule had no basis, and the
images it produced were not minima on any surface. Two endpoints are read, relaxed
on the deep potential (optional but recommended, because a path between unrelaxed
structures cannot be judged), and then interpolated by one or more published
schemes. Every band is scored mechanically, so "the trajectory is physically
reasonable" becomes a table rather than an opinion.

    python scripts/build_path_from_endpoints.py \
        --endpoints data/heating/.../protonated_endpoint/reactant.extxyz \
                    data/heating/.../protonated_endpoint/product.extxyz \
        --model runtime/heating/ft_iter7/PAP-H2/T1666/seed-26083101/frozen_iter7_0.pt2 \
        --relax-fmax 0.01 \
        --methods slerp-idpp \
        --n-interior 21 \
        --output-dir data/heating/.../path_comparison

A per-atom Cartesian line is refused unless ``--allow-linear-baseline`` is given.
The same opt-in is required when automatic fragment selection finds no rigid
fragments: otherwise even the nominal SLERP/IDPP initialization silently starts
from a per-atom line. For a separately constructed path, use the generic path
interface and pass its output directly to the downstream NEB runner.

Outputs: the relaxed endpoints, one ``<method>.extxyz`` per scheme, a
``path_comparison.csv`` with the headline numbers and a
``path_comparison_manifest.json`` holding the full per-band reports, the fragment
analysis and the input hashes. The bands are starting guesses for a nudged elastic
band, not minimum-energy paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _lib import path_interpolation as pi  # noqa: E402
from _lib.contracts import atomic_write_json, sha256_file  # noqa: E402
from _lib.reaction_paths import Frame, molecule_of  # noqa: E402

METHODS = ("idpp", "slerp", "slerp-idpp", "linear")


def reject_atomwise_linear(methods: list[str], *, allowed: bool) -> None:
    """Refuse to deliver a per-atom linear band.

    Every atom on its own straight line is not an interpolation of a rearrangement:
    a group that reorients passes through its own centre and the cell tears apart.
    It survives here only as the diagnostic baseline that makes the point, so it has
    to be asked for by name.
    """

    if "linear" in methods and not allowed:
        raise SystemExit(
            "refusing to build a per-atom linear band: it disintegrates a rigid group. "
            "Use slerp-idpp (rigid fragments on a geodesic, then IDPP for the transfer), "
            "or pass --allow-linear-baseline to keep it as a comparison only."
        )


def validate_warm_start_fragments(
    methods: list[str], fragments: list[list[int]], *, allow_linear_baseline: bool
) -> str:
    """Make the all-linear fallback an explicit, recorded diagnostic choice."""

    needs_warm_start = any(method in {"idpp", "slerp", "slerp-idpp"} for method in methods)
    if needs_warm_start and not fragments:
        if not allow_linear_baseline:
            raise SystemExit(
                "no rigid fragments were selected: the requested SLERP/IDPP warm start "
                "would silently become atomwise-linear. Supply an independently constructed "
                "generic path to the NEB runner, adjust the declared fragment selection, "
                "or explicitly pass --allow-linear-baseline for diagnostic use."
            )
        return "atomwise-linear (explicit diagnostic opt-in; no selected rigid fragments)"
    return "fragment-slerp" if needs_warm_start else "atomwise-linear (explicit baseline)"


def frame_from_atoms(atoms) -> Frame:
    return Frame(
        positions=np.asarray(atoms.get_positions(), dtype=float),
        symbols=tuple(atoms.get_chemical_symbols()),
        atom_ids=np.arange(len(atoms), dtype=int) + 1,
        cell=np.asarray(atoms.get_cell(), dtype=float),
        step=0,
    )


def molecules_of(frame: Frame) -> list[list[int]]:
    """Every covalent fragment in the cell, each listed once.

    ``ionic=False`` on purpose: including the potassium-oxygen contacts would merge
    the whole ionic sublattice into one object and hide the perchlorates inside it.
    """

    seen: set[int] = set()
    fragments: list[list[int]] = []
    for atom in range(frame.n_atoms):
        if atom in seen:
            continue
        group = molecule_of(frame, atom, ionic=False)
        seen.update(group)
        fragments.append(sorted(group))
    return fragments


def covalent_bonds(start_atoms, end_atoms, cell, symbols) -> set[tuple[int, int]]:
    """Pairs that are covalently bonded in either endpoint, by the project cutoffs."""

    from _lib.reaction_paths import bonded

    frames = [
        Frame(
            positions=np.asarray(atoms.get_positions(), dtype=float),
            symbols=tuple(symbols),
            atom_ids=np.arange(len(symbols), dtype=int) + 1,
            cell=cell,
            step=0,
        )
        for atoms in (start_atoms, end_atoms)
    ]
    pairs: set[tuple[int, int]] = set()
    for frame in frames:
        for i in range(len(symbols)):
            for j in range(i + 1, len(symbols)):
                if bonded(frame.positions, frame.cell, frame.symbols, i, j):
                    pairs.add((i, j))
    return pairs


def relax_endpoint(atoms, model: Path, fmax: float, steps: int):
    from ase.optimize import LBFGS

    from deepmd.calculator import DP

    atoms = atoms.copy()
    atoms.calc = DP(model=str(model))
    optimiser = LBFGS(atoms, logfile=None)
    converged = bool(optimiser.run(fmax=fmax, steps=steps))
    forces = atoms.get_forces()
    return atoms, {
        "converged": converged,
        "fmax_eV_per_A": float(np.sqrt((forces**2).sum(axis=1).max())),
        "energy_eV": float(atoms.get_potential_energy()),
        "steps": int(optimiser.get_number_of_steps()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--endpoints",
        type=Path,
        nargs=2,
        required=True,
        metavar=("REACTANT", "PRODUCT"),
        help="two single-frame extended XYZ files",
    )
    parser.add_argument("--model", type=Path, default=None, help="deep-potential model for endpoint relaxation")
    parser.add_argument("--relax-fmax", type=float, default=0.01, help="eV/Angstrom")
    parser.add_argument("--relax-steps", type=int, default=600)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=["slerp-idpp"],
        help="slerp-idpp is the production scheme; linear is a diagnostic baseline",
    )
    parser.add_argument(
        "--allow-linear-baseline",
        action="store_true",
        help="permit explicit linear baselines, including empty-fragment warm starts, for diagnostics",
    )
    parser.add_argument("--n-interior", type=int, default=21)
    parser.add_argument(
        "--rotation-threshold-deg",
        type=float,
        default=15.0,
        help="a fragment is treated as reorienting above this rigid-fit rotation",
    )
    parser.add_argument(
        "--rigidity-tolerance-A",
        type=float,
        default=0.10,
        help="largest rigid-fit residual still called a rigid fragment",
    )
    parser.add_argument("--site", type=Path, default=None, help="endpoint manifest, for the site indices in the report")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--idpp-steps", type=int, default=800)
    parser.add_argument("--idpp-ftol", type=float, default=1e-3)
    args = parser.parse_args(argv)
    reject_atomwise_linear(args.methods, allowed=args.allow_linear_baseline)

    from ase.io import read as ase_read
    from ase.io import write as ase_write

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    endpoints = []
    endpoint_meta = []
    for path, tag in zip(args.endpoints, ("reactant", "product")):
        atoms = ase_read(str(path))
        if len(atoms) == 0:
            raise SystemExit(f"empty structure: {path}")
        if args.model is not None:
            atoms, info = relax_endpoint(atoms, args.model, args.relax_fmax, args.relax_steps)
            ase_write(str(out / f"relaxed_{tag}.extxyz"), atoms)
        else:
            info = {"converged": None, "relaxed": False}
        endpoints.append(atoms)
        endpoint_meta.append(
            {
                "tag": tag,
                "path": str(path),
                "sha256": sha256_file(path),
                "relaxation": info,
            }
        )

    start_atoms, end_atoms = endpoints
    if start_atoms.get_chemical_symbols() != end_atoms.get_chemical_symbols():
        raise SystemExit("endpoint atom counts or element order differ; explicit atom mapping is required")
    if not np.allclose(start_atoms.get_cell(), end_atoms.get_cell(), atol=1e-8, rtol=0):
        raise SystemExit("endpoint cells differ; this path builder requires a fixed cell")
    if not (np.all(start_atoms.get_pbc()) and np.array_equal(start_atoms.get_pbc(), end_atoms.get_pbc())):
        raise SystemExit("endpoint periodicity must match and be periodic in all three directions")
    cell = np.asarray(start_atoms.get_cell(), dtype=float)
    symbols = tuple(start_atoms.get_chemical_symbols())
    start = np.asarray(start_atoms.get_positions(), dtype=float)
    end = np.asarray(end_atoms.get_positions(), dtype=float)

    site = json.loads(args.site.read_text(encoding="utf-8"))["site"] if args.site else None

    frame = frame_from_atoms(start_atoms)
    fragments = molecules_of(frame)
    covalent_pairs = covalent_bonds(start_atoms, end_atoms, cell, symbols)
    fragment_info = []
    reorienting = []
    for indices in fragments:
        stats = pi.fragment_deformation(start, end, cell, indices)
        stats["indices"] = indices
        stats["composition"] = _composition(symbols, indices)
        fragment_info.append(stats)
        if (
            stats["rotation_deg"] >= args.rotation_threshold_deg
            and stats["deformation_A"] <= args.rigidity_tolerance_A
        ):
            reorienting.append(indices)
    reorienting.sort(key=len)
    warm_start_mode = validate_warm_start_fragments(
        list(args.methods), reorienting, allow_linear_baseline=args.allow_linear_baseline
    )
    if warm_start_mode.startswith("atomwise-linear"):
        print(f"WARNING: {warm_start_mode}", file=sys.stderr)

    bands = {}
    reports = {}
    rigid_warm = pi.slerp_band(
        start, end, cell, n_interior=args.n_interior, fragments=reorienting, symbols=symbols
    )
    for method in args.methods:
        if method == "linear":
            band = pi.linear_band(start, end, cell, n_interior=args.n_interior, symbols=symbols)
        elif method == "idpp":
            # always relax from a rigid-body placement, never from a per-atom line
            band = pi.idpp_band(
                start,
                end,
                cell,
                n_interior=args.n_interior,
                symbols=symbols,
                warm_start=rigid_warm.images[1:-1],
                steps=args.idpp_steps,
                ftol=args.idpp_ftol,
            )
        elif method == "slerp":
            band = pi.slerp_band(
                start, end, cell, n_interior=args.n_interior, fragments=reorienting, symbols=symbols
            )
        else:
            band = pi.slerp_idpp_band(
                start,
                end,
                cell,
                n_interior=args.n_interior,
                fragments=reorienting,
                symbols=symbols,
                steps=args.idpp_steps,
                ftol=args.idpp_ftol,
            )
        bands[method] = band
        reports[method] = pi.band_report(
            band, site=site, covalent_pairs=covalent_pairs
        )
        ase_write(str(out / f"{method}.extxyz"), _atoms_list(band, symbols, cell))

    headline = [
        "method",
        "n_images",
        "closest_contact_A",
        "clash_images",
        "worst_squeeze_A",
        "squeezed_pairs",
        "max_atom_step_A_overall",
        "mean_rms_step_A",
        "cl_o_max_deviation_A",
        "n_h_monotone",
        "o_h_monotone",
        "end_endpoint_error_A",
    ]
    with (out / "path_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headline)
        for method in args.methods:
            report = reports[method]
            writer.writerow(
                [
                    method,
                    report["n_images"],
                    f"{report['closest_contact_A_overall']:.4f}",
                    len(report["clash_images"]),
                    f"{report['worst_squeeze_A']:.4f}",
                    report["squeezed_pair_count"],
                    f"{report['max_atom_step_A_overall']:.4f}",
                    f"{report['mean_rms_step_A']:.4f}",
                    f"{report.get('cl_o_max_deviation_from_reactant_A', 0.0):.4f}",
                    report.get("n_h_monotone"),
                    report.get("o_h_monotone"),
                    f"{report.get('end_endpoint_error_A', 0.0):.2e}",
                ]
            )

    manifest = {
        "schema": "pap-h2.path-interpolation-comparison/v1",
        "settings": {
            "n_interior": args.n_interior,
            "methods": list(args.methods),
            "initialization_mode": warm_start_mode,
            "allow_linear_baseline": bool(args.allow_linear_baseline),
            "atom_mapping": "endpoint row order; same-element identity is not independently verified",
            "cell": "fixed, read from the reactant endpoint",
            "rotation_threshold_deg": args.rotation_threshold_deg,
            "rigidity_tolerance_A": args.rigidity_tolerance_A,
            "idpp": {
                "objective": "1/2 sum_ij (d_ij - rho_ij)^2 / d_ij^4",
                "mic": True,
                "steps": args.idpp_steps,
                "ftol": args.idpp_ftol,
            },
            "relaxed_on": str(args.model) if args.model else None,
            "relax_fmax_eV_per_A": args.relax_fmax if args.model else None,
        },
        "endpoints": endpoint_meta,
        "n_atoms": int(len(symbols)),
        "n_fragments": len(fragments),
        "reorienting_fragments": [
            _composition(symbols, indices) for indices in reorienting
        ],
        "reorienting_fragment_indices": [list(map(int, indices)) for indices in reorienting],
        "fragments": fragment_info,
        "reports": reports,
        "claim_boundary": (
            "Initial guesses for a nudged elastic band, scored for geometric "
            "plausibility only. None of these bands is a minimum-energy path and "
            "none of them has been relaxed on any surface."
        ),
    }
    atomic_write_json(out / "path_comparison_manifest.json", manifest)

    print(f"fragments: {len(fragments)}; reorienting (rigid + rotated): {len(reorienting)}")
    for indices in reorienting:
        stats = next(s for s in fragment_info if s["indices"] == indices)
        print(
            f"  {stats['composition']}: {stats['rotation_deg']:.2f} deg, "
            f"rigid-fit residual {stats['deformation_A']:.4f} A, {len(indices)} atoms"
        )
    print()
    print("  ".join(headline))
    for method in args.methods:
        report = reports[method]
        print(
            f"{method:<11} {report['n_images']:>3} "
            f"{report['closest_contact_A_overall']:>8.3f} {len(report['clash_images']):>5} "
            f"{report['worst_squeeze_A']:>8.4f} {report['squeezed_pair_count']:>8} "
            f"{report['max_atom_step_A_overall']:>8.3f} {report['mean_rms_step_A']:>8.3f} "
            f"{report.get('cl_o_max_deviation_from_reactant_A', 0.0):>8.4f} "
            f"{str(report.get('n_h_monotone')):>5} {str(report.get('o_h_monotone')):>5} "
            f"{report.get('end_endpoint_error_A', 0.0):>9.1e}"
        )
    print()
    print(f"written under {out}")
    return 0


def _composition(symbols, indices) -> str:
    from collections import Counter

    counts = Counter(symbols[i] for i in indices)
    return "".join(
        f"{element}{counts[element]}" if counts[element] > 1 else element
        for element in sorted(counts, key=lambda e: (e != "C", e))
    )


def _atoms_list(band: pi.Band, symbols, cell):
    from ase import Atoms

    images = []
    for frame in band.images:
        atoms = Atoms(symbols=symbols, positions=frame, cell=cell, pbc=True)
        images.append(atoms)
    return images


if __name__ == "__main__":
    raise SystemExit(main())
