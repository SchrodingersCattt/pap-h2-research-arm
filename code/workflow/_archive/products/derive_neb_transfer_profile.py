#!/usr/bin/env python3
"""Measure the A-site N-H transfer path for the figure table.

Two fixed-cell bands connect the same two relaxed endpoints: the geometric
initial guess the path builder interpolated, and the band the deep-potential NEB
converged to. The figure needs them on identical definitions, so this script
measures both here and writes one table.

    python scripts/products/derive_neb_transfer_profile.py \
        --paths-root data/heating/.../reaction_paths_cell \
        --band neb_dense21 \
        --output data/heating/.../plots/neb_transfer_profile.csv

Definitions, all with the minimum image under the fixed cell:

- ``n_h_A`` and ``h_o_A`` are the donor N-H and acceptor H-O distances;
- ``rotation_deg`` is the Kabsch rotation angle of the acceptor perchlorate's
  four oxygens against their own first frame, so a rigid reorientation reads as
  the angle it is and a deformation is absorbed by the best-fit rotation.

The band files are large and stay out of Git; their hashes are already recorded
by the NEB manifest, which is what the analysis manifest quotes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from products.common import atomic_write_json, repo_path, sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths-root", type=Path, default=None)
    parser.add_argument("--band", type=str, default=None, help="NEB directory holding the manifest")
    parser.add_argument(
        "--neb-manifest",
        type=Path,
        default=None,
        help="direct path to a neb_manifest.json; takes precedence over --paths-root/--band",
    )
    parser.add_argument("--case-id", type=str, default=None)
    parser.add_argument(
        "--constructed-band",
        type=str,
        default="relaxed_paths_21",
        help="directory holding the interpolation this band started from",
    )
    parser.add_argument(
        "--constructed-band-file",
        type=Path,
        default=None,
        help=(
            "direct path to the interpolation band; takes precedence over "
            "--constructed-band, which needs a paths_manifest.json that the newer "
            "build_path_from_endpoints.py layout does not write"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, default=None)
    parser.add_argument("--donor-nitrogen", type=int, required=True)
    parser.add_argument("--hydrogen", type=int, required=True)
    parser.add_argument("--acceptor-oxygen", type=int, required=True)
    args = parser.parse_args()
    if args.neb_manifest is None and (args.paths_root is None or args.band is None):
        parser.error("give either --neb-manifest or both --paths-root and --band")
    if args.constructed_band_file is None and args.paths_root is None:
        parser.error("give either --constructed-band-file or --paths-root")
    return args


def resolve_bands(args) -> tuple[Path, Path, Path, Path | None, dict | None]:
    """The NEB manifest and case, the converged band, the band it started from.

    Two producer layouts exist: ``build_reaction_paths.py`` writes a
    ``paths_manifest.json`` per directory, and ``build_path_from_endpoints.py`` writes
    one band file per scheme plus a single comparison manifest. Rather than require a
    shim file for one of them, either path can be given directly. The returned
    ``constructed_manifest_path`` and ``constructed_case`` are ``None`` in the direct
    case, so the caller records the band file itself as the provenance.
    """

    manifest_path = (
        args.neb_manifest
        if args.neb_manifest is not None
        else args.paths_root / args.band / "neb_manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    case = next(
        (
            record
            for record in manifest["cases"]
            if args.case_id is None or record["case_id"] == args.case_id
        ),
        None,
    )
    if case is None:
        raise SystemExit(f"case {args.case_id!r} is not in {manifest_path}")
    band_dir = (
        args.neb_manifest.parent
        if args.neb_manifest is not None
        else args.paths_root / args.band
    )
    relaxed_path = (band_dir / case["band_output"]).resolve()

    if args.constructed_band_file is not None:
        return manifest_path, relaxed_path, args.constructed_band_file.resolve(), None, None

    constructed_manifest_path = (
        args.paths_root / args.constructed_band / "paths_manifest.json"
    )
    constructed_manifest = json.loads(
        constructed_manifest_path.read_text(encoding="utf-8")
    )
    constructed_case = next(
        record
        for record in constructed_manifest["cases"]
        if record["case_id"] == case["case_id"]
    )
    constructed_path = (
        args.paths_root / args.constructed_band / constructed_case["images_path"]
    ).resolve()
    return (
        manifest_path,
        relaxed_path,
        constructed_path,
        constructed_manifest_path,
        constructed_case,
    )


def minimum_image(vector: np.ndarray, cell: np.ndarray) -> np.ndarray:
    return vector - np.round(vector @ np.linalg.inv(cell)) @ cell


def kabsch_angle(reference: np.ndarray, current: np.ndarray) -> float:
    a = reference - reference.mean(axis=0)
    b = current - current.mean(axis=0)
    u, _, vt = np.linalg.svd(b.T @ a)
    sign = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1.0, 1.0, sign]) @ vt
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))))


def main() -> int:
    args = parse_args()
    from ase.io import read as ase_read

    manifest_path, relaxed_path, constructed_path, constructed_manifest_path, constructed_case = (
        resolve_bands(args)
    )
    case = next(
        record
        for record in json.loads(manifest_path.read_text(encoding="utf-8"))["cases"]
        if args.case_id is None or record["case_id"] == args.case_id
    )

    reference = ase_read(str(relaxed_path), index=0)
    cell = np.asarray(reference.get_cell(), dtype=float)
    symbols = np.array(reference.get_chemical_symbols())
    positions = np.asarray(reference.get_positions(), dtype=float)
    nitrogen, hydrogen, oxygen = args.donor_nitrogen, args.hydrogen, args.acceptor_oxygen
    if (symbols[nitrogen], symbols[hydrogen], symbols[oxygen]) != ("N", "H", "O"):
        raise SystemExit(
            f"declared indices are {symbols[nitrogen]}-{symbols[hydrogen]}-{symbols[oxygen]}, expected N-H-O"
        )
    chlorine = min(
        (index for index, symbol in enumerate(symbols) if symbol == "Cl"),
        key=lambda index: np.linalg.norm(minimum_image(positions[index] - positions[oxygen], cell)),
    )
    oxygens = [
        index
        for index, symbol in enumerate(symbols)
        if symbol == "O"
        and np.linalg.norm(minimum_image(positions[index] - positions[chlorine], cell)) < 1.60
    ]
    if len(oxygens) != 4:
        raise SystemExit(f"the acceptor perchlorate has {len(oxygens)} oxygens, expected 4")

    def geometry(path: Path) -> list[dict[str, float]]:
        frames = ase_read(str(path), index=":")
        reference_oxygens = np.asarray(frames[0].get_positions(), dtype=float)[oxygens]
        rows = []
        for frame in frames:
            current = np.asarray(frame.get_positions(), dtype=float)
            rows.append(
                {
                    "n_h_A": round(
                        float(np.linalg.norm(minimum_image(current[nitrogen] - current[hydrogen], cell))), 4
                    ),
                    "h_o_A": round(
                        float(np.linalg.norm(minimum_image(current[oxygen] - current[hydrogen], cell))), 4
                    ),
                    "rotation_deg": round(kabsch_angle(reference_oxygens, current[oxygens]), 3),
                }
            )
        return rows

    bands = {
        "constructed": geometry(constructed_path),
        "relaxed": geometry(relaxed_path),
    }
    profile = case["profile"]
    if any(len(rows) != len(profile) for rows in bands.values()):
        raise SystemExit("band lengths disagree with the NEB manifest profile")

    records = []
    for index, energy in enumerate(profile):
        record: dict[str, float | int] = {
            "image": index,
            "lambda": round(index / (len(profile) - 1), 4),
            "relative_energy_eV": round(float(energy["relative_energy_eV"]), 5),
            "fmax_eV_per_A": round(float(energy["fmax_eV_per_A"]), 4),
        }
        for name, rows in bands.items():
            for key, value in rows[index].items():
                record[f"{name}_{key}"] = value
        records.append(record)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    if args.manifest_output:
        relaxed_sha256 = case.get("band_output_sha256") or sha256_file(relaxed_path)
        constructed_sha256 = (
            constructed_case["images_sha256"]
            if constructed_case is not None
            else sha256_file(constructed_path)
        )
        constructed_source = (
            constructed_manifest_path
            if constructed_manifest_path is not None
            else constructed_path
        )
        atomic_write_json(
            args.manifest_output,
            {
                "schema": "pap-h2.reaction-path-profile-table/v1",
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "inputs": [
                    {
                        "role": "neb_manifest",
                        "path": repo_path(manifest_path),
                        "sha256": sha256_file(manifest_path),
                    },
                    {
                        "role": "constructed_manifest"
                        if constructed_manifest_path is not None
                        else "constructed_band",
                        "path": repo_path(constructed_source),
                        "sha256": sha256_file(constructed_source),
                    },
                ],
                "band_files_not_tracked": {
                    "relaxed": {
                        "path": repo_path(relaxed_path),
                        "sha256": relaxed_sha256,
                    },
                    "constructed": {
                        "path": repo_path(constructed_path),
                        "sha256": constructed_sha256,
                    },
                },
                "definitions": {
                    "distances": "minimum-image N-H (donor) and H-O (acceptor) in Angstrom",
                    "rotation_deg": (
                        "Kabsch rotation of the acceptor perchlorate's four oxygens against their own "
                        "first frame"
                    ),
                    "excursion_A": "no coordinate is wrapped or unwrapped; the cell is fixed",
                },
                "atoms": {
                    "donor_nitrogen": nitrogen,
                    "hydrogen": hydrogen,
                    "acceptor_oxygen": oxygen,
                    "acceptor_chlorine": chlorine,
                    "acceptor_oxygens": oxygens,
                },
                "output": str(args.output),
                "claim_boundary": (
                    "Geometry measured on the declared bands. The energies in the table are the "
                    "deep-potential NEB profile and are not electronic-structure or free energies."
                ),
            },
        )
    print(f"wrote {args.output} ({len(records)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

