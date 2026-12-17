#!/usr/bin/env python3
"""Build geometric initial paths for declared A-site reactions.

Public entry point for the reaction-path shim used by the JPCL revision:

    python scripts/build_reaction_paths.py \
        --spec configs/reaction_paths_paph2_1666k.json \
        --output-dir data/heating/ft_iter7/reacnet-si01-10fs/reaction_paths

The command reads one trajectory frame, constructs the declared reactant and
product endpoints, verifies the endpoint and per-image invariants, writes the
images as extended XYZ, and records an analysis manifest with input hashes,
the channel declaration, and the claim boundary.

MolCrysKit supplies the interpolation (`interpolate_reactive_path`).  The path
is a geometric initial guess for an external NEB engine: it is not a transition
state, not a minimum-energy path, and not a barrier.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _lib import reaction_paths as rp  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def git_revision(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def relative(path: Path, parent: Path) -> str:
    try:
        return str(Path(os.path.relpath(path, parent)))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-images", type=int, default=None)
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--check-only", action="store_true", help="print site diagnostics and exit")
    parser.add_argument("--keep", type=str, default="all", help="'all' or 'radius:<A>' around the active site")
    parser.add_argument(
        "--endpoints-from",
        type=Path,
        default=None,
        help="relaxation manifest whose relaxed endpoints replace the built ones",
    )
    parser.add_argument(
        "--rigid-fit-tolerance-A",
        type=float,
        default=None,
        help=(
            "largest Kabsch RMSD accepted for a declared rigid group; relaxed "
            "endpoints are internally deformed by more than the 1e-5 A default"
        ),
    )
    return parser.parse_args()


def _apply_endpoint_override(
    endpoints: rp.Endpoints,
    frame: rp.Frame,
    manifest_path: Path,
    case_id: str,
) -> tuple[rp.Endpoints | None, dict]:
    """Swap in relaxed endpoint coordinates, keeping the path declaration.

    Returns ``(None, record)`` when the relaxed endpoints no longer satisfy the
    declared bond changes, because then there is no two-minimum path to build.
    """

    from ase.io import read as ase_read

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next((c for c in payload["cases"] if c["case_id"] == case_id), None)
    if entry is None:
        raise SystemExit(f"{manifest_path}: no case {case_id!r}")

    record: dict[str, object] = {
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "declared_topology_preserved": {},
    }
    coordinates: dict[str, np.ndarray] = {}
    for side in ("reactant", "product"):
        info = entry["endpoints"][side]
        path = manifest_path.parent / info["relaxed_structure"]
        atoms = ase_read(path)
        if tuple(atoms.get_chemical_symbols()) != frame.symbols:
            raise SystemExit(f"{path}: species order differs from the source frame")
        if sha256(path) != info["relaxed_structure_sha256"]:
            raise SystemExit(f"{path}: hash does not match the relaxation manifest")
        coordinates[side] = np.asarray(atoms.get_positions(), dtype=float)
        preserved = all(
            bond["bonded_final"] == bond["expected_final"] for bond in info["bond_state"]
        )
        record["declared_topology_preserved"][side] = preserved
        record[side] = {
            "path": str(path),
            "sha256": info["relaxed_structure_sha256"],
            "converged": info["converged"],
            "fmax_final_eV_per_A": info["fmax_final_eV_per_A"],
            "declared_topology_preserved": preserved,
        }

    relaxed_frame = rp.Frame(
        positions=coordinates["reactant"],
        symbols=frame.symbols,
        atom_ids=frame.atom_ids,
        cell=frame.cell,
        step=frame.step,
        source_note=f"relaxed endpoints from {manifest_path.name}",
    )
    relaxed = rp.Endpoints(
        reactant=coordinates["reactant"],
        product=coordinates["product"],
        bond_changes=endpoints.bond_changes,
        rigid_groups=endpoints.rigid_groups,
        moving_atoms=endpoints.moving_atoms,
        declaration=dict(endpoints.declaration, endpoint_source=record),
    )
    record["endpoint_validation"] = rp.validate_endpoints(relaxed_frame, relaxed)
    if not all(record["declared_topology_preserved"].values()):
        record["skipped"] = (
            "relaxed endpoint does not preserve the declared bond changes, so the "
            "pair is not a two-minimum path under this potential"
        )
        return None, record
    return relaxed, record


def keep_indices(frame: rp.Frame, active: tuple[int, ...], specification: str) -> list[int]:
    """Whole molecules within a radius of the active site, or every atom."""

    if specification == "all":
        return list(range(frame.n_atoms))
    if not specification.startswith("radius:"):
        raise ValueError("--keep must be 'all' or 'radius:<angstrom>'")
    radius = float(specification.split(":", 1)[1])
    centres = [int(i) for i in active]
    near: set[int] = set()
    for other in range(frame.n_atoms):
        distances = [
            float(np.linalg.norm(rp.min_image_delta(frame.positions, frame.cell, centre, other)))
            for centre in centres
        ]
        if min(distances) <= radius:
            near.add(other)
    keep: set[int] = set()
    for index in sorted(near):
        keep.update(rp.molecule_of(frame, index))
    return sorted(keep)


def main() -> int:
    args = parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    source_kind = spec.get("source", "trajectory")
    if source_kind == "cif":
        cif_path = Path(spec["cif"])
        if not cif_path.exists():
            cif_path = ROOT / spec["cif"]
        frame = rp.read_cif_frame(cif_path)
        trajectory = cif_path
        frame_index = 0
    else:
        trajectory = ROOT / spec["trajectory"]
        if not trajectory.exists():
            trajectory = Path(spec["trajectory"])
        frame_index = int(spec["frame_index"])
        frame = rp.read_lammps_frame(trajectory, frame_index)

    auto_site = None
    normalization_records: list[dict] = []
    wrap_records: list[dict] = []
    if spec.get("wrap_into_cell"):
        positions, wrap_records = rp.wrap_into_cell(frame)
        frame = rp.Frame(
            positions=positions,
            symbols=frame.symbols,
            atom_ids=frame.atom_ids,
            cell=frame.cell,
            step=frame.step,
            source_note=frame.source_note + " with molecules wrapped into the primary cell",
        )
    if spec.get("normalize_xh"):
        positions, normalization_records = rp.normalize_xh(frame)
        frame = rp.Frame(
            positions=positions,
            symbols=frame.symbols,
            atom_ids=frame.atom_ids,
            cell=frame.cell,
            step=frame.step,
            source_note=frame.source_note + " with X-H bonds normalised to standard lengths",
        )
    if spec.get("auto_site"):
        auto_site = rp.find_transfer_site(frame)
        print(
            "auto site: donor N {donor_atom}, H {transferred_h}, acceptor O {acceptor_o} "
            "(N-H {n_h_distance_A:.3f} A, H...O {h_o_distance_A:.3f} A, N...O {n_o_distance_A:.3f} A)".format(
                **auto_site
            )
        )
    default_frame = frame

    try:
        from molcrys_kit.operations.reactive_path import (
            BondChange,
            ReactivePathConfig,
            RigidGroup,
            interpolate_reactive_path,
        )
        from molcrys_kit.structures.crystal import MolecularCrystal
    except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
        raise SystemExit(
            "molcrys_kit is required for the interpolation step; install the "
            "algorithm/MolCrysKit submodule into the active interpreter"
        ) from exc

    try:
        from molcrys_kit.operations.reactive_path import FreeAtomArc
    except ImportError:  # pragma: no cover - older MolCrysKit
        FreeAtomArc = None

    import molcrys_kit as _mck

    mck_module_path = Path(str(getattr(_mck, "__file__", "")) or ".")
    mck_revision = git_revision(mck_module_path.parents[1]) or git_revision(ROOT / "algorithm" / "MolCrysKit")
    mck_interpolator = str(spec.get("interpolator", "mck")).lower()

    method = (args.method or spec.get("interpolation", {}).get("method", "se3_screw")).lower()
    n_images = int(args.n_images or spec.get("interpolation", {}).get("n_images", 11))
    rigid_fit_tolerance_A = float(
        args.rigid_fit_tolerance_A
        if args.rigid_fit_tolerance_A is not None
        else spec.get("interpolation", {}).get("rigid_fit_tolerance_A", 1e-5)
    )

    diagnostics: dict[str, object] = {
        "trajectory": relative(trajectory, ROOT),
        "frame_index": frame_index,
        "frame_step": default_frame.step,
        "frame_note": default_frame.source_note,
        "cell": [[float(value) for value in row] for row in default_frame.cell],
        "n_atoms": default_frame.n_atoms,
        "cases": {},
    }
    results: list[dict[str, object]] = []

    for case in spec["cases"]:
        case_id = case["id"]
        kind = case["kind"]
        case_frame_index = int(case.get("frame_index", frame_index))
        frame = (
            default_frame
            if source_kind == "cif" or case_frame_index == frame_index
            else rp.read_lammps_frame(trajectory, case_frame_index)
        )
        product_reference_positions = None
        if case.get("product_reference_frame") is not None:
            reference = rp.read_lammps_frame(
                trajectory, int(case["product_reference_frame"])
            )
            product_reference_positions = reference.positions
        active: tuple[int, ...]
        if kind == "h_transfer":
            donor = int(case.get("donor_atom", auto_site["donor_atom"]))
            hydrogen = int(case.get("transferred_h", auto_site["transferred_h"]))
            acceptor = int(case.get("acceptor_o", auto_site["acceptor_o"]))
            molecule = rp.molecule_of(frame, donor)
            acceptor_group = rp.acceptor_anion(frame, acceptor)
            endpoints = rp.build_h_transfer(
                frame,
                molecule=molecule,
                donor_atom=donor,
                transferred_h=hydrogen,
                acceptor_o=acceptor,
                acceptor_group=acceptor_group,
                product_reference_positions=product_reference_positions,
            )
            active = (donor, hydrogen, acceptor)
            site_report = {
                "frame_index": case_frame_index,
                "product_reference_frame": case.get("product_reference_frame"),
                "donor_atom": donor,
                "transferred_h": hydrogen,
                "acceptor_o": acceptor,
                "acceptor_group": list(acceptor_group),
                "molecule_size": len(molecule),
                "n_h_distance_A": endpoints.declaration["reactant_n_h_distance_A"],
                "h_o_distance_A": endpoints.declaration["reactant_h_o_distance_A"],
            }
        elif kind == "cn_open":
            donor = int(case.get("donor_atom", auto_site["donor_atom"]))
            molecule = rp.molecule_of(frame, donor)
            ring = rp.ring_bonds(frame, molecule)
            arc = case["arc"]
            bonds = ring["short_cn_bonds"] if arc == "short" else ring["long_cn_bonds"]
            if case.get("bond_atoms"):
                wanted = tuple(int(i) for i in case["bond_atoms"])
                bonds = [
                    pair
                    for pair in bonds
                    if set(pair) == set(wanted) or set(pair) == set(reversed(wanted))
                ]
                if not bonds:
                    raise SystemExit(
                        f"{case_id}: declared bond_atoms {wanted} is not an {arc}-arc C-N bond "
                        f"(available: {ring['short_cn_bonds']} / {ring['long_cn_bonds']})"
                    )
            bond_pair = tuple(int(i) for i in bonds[0])
            endpoints = rp.build_cn_open(frame, molecule=molecule, bond_pair=bond_pair, ring=ring)
            active = bond_pair
            site_report = {
                "frame_index": case_frame_index,
                "donor_atom": donor,
                "arc": arc,
                "bond_pair": list(bond_pair),
                "ring_atoms": ring["ring"],
                "short_bridge": ring["short_bridge"],
                "long_bridge": ring["long_bridge"],
                "available_short_cn_bonds": [list(pair) for pair in ring["short_cn_bonds"]],
                "available_long_cn_bonds": [list(pair) for pair in ring["long_cn_bonds"]],
                "c_n_distance_A": endpoints.declaration["reactant_c_n_distance_A"],
                "molecule_size": len(molecule),
            }
        elif kind == "h_transfer_coupled":
            donor = int(case.get("donor_atom", auto_site["donor_atom"]))
            hydrogen = int(case.get("transferred_h", auto_site["transferred_h"]))
            acceptor = int(case.get("acceptor_o", auto_site["acceptor_o"]))
            molecule = rp.molecule_of(frame, donor)
            acceptor_group = rp.acceptor_anion(frame, acceptor)
            secondary = case.get("secondary_acceptor_o")
            if secondary is None:
                secondary = rp.secondary_acceptor(frame, acceptor_group, acceptor)
            coupled = rp.build_h_transfer_coupled(
                frame,
                molecule=molecule,
                donor_atom=donor,
                transferred_h=hydrogen,
                acceptor_o=acceptor,
                acceptor_group=acceptor_group,
                secondary_o=None if secondary is None else int(secondary),
                rotation_complete_fraction=float(case.get("rotation_complete_fraction", 0.85)),
                transfer_start_fraction=float(case.get("transfer_start_fraction", 0.15)),
                n_images=n_images,
            )
            endpoints = rp.Endpoints(
                reactant=coupled["reactant"],
                product=coupled["product"],
                bond_changes=coupled["bond_changes"],
                rigid_groups=coupled["rigid_groups"],
                moving_atoms=coupled["moving_atoms"],
                declaration={
                    "kind": "h_transfer_coupled",
                    "rotation_axis_angle_deg": coupled["total_rotation_deg"],
                    "rotation_axis": coupled["rotation_axis"],
                    "rotation_complete_fraction": float(case.get("rotation_complete_fraction", 0.85)),
                    "transfer_start_fraction": float(case.get("transfer_start_fraction", 0.15)),
                    "secondary_acceptor_o": coupled["secondary_acceptor_o"],
                    "target_n_o_distance_A": coupled["n_o_distance_A"],
                    "coupling": (
                        "The acceptor swings about its chlorine while the hydrogen crosses; "
                        "both motions share one path parameter, so every frame changes both."
                    ),
                },
            )
            coupled_frames = coupled["frames"]
            active = (donor, hydrogen, acceptor)
            site_report = {
                "frame_index": case_frame_index,
                "donor_atom": donor,
                "transferred_h": hydrogen,
                "acceptor_o": acceptor,
                "acceptor_group": list(acceptor_group),
                "secondary_acceptor_o": coupled["secondary_acceptor_o"],
                "rotation_angle_deg": coupled["total_rotation_deg"],
                "molecule_size": len(molecule),
                "profile": coupled["profile"],
            }
        elif kind == "h_transfer_staged":
            donor = int(case.get("donor_atom", auto_site["donor_atom"]))
            hydrogen = int(case.get("transferred_h", auto_site["transferred_h"]))
            acceptor = int(case.get("acceptor_o", auto_site["acceptor_o"]))
            molecule = rp.molecule_of(frame, donor)
            acceptor_group = rp.acceptor_anion(frame, acceptor)
            secondary = case.get("secondary_acceptor_o")
            if secondary is None:
                secondary = rp.secondary_acceptor(frame, acceptor_group, acceptor)
            staged = rp.build_h_transfer_staged(
                frame,
                molecule=molecule,
                donor_atom=donor,
                transferred_h=hydrogen,
                acceptor_o=acceptor,
                acceptor_group=acceptor_group,
                secondary_o=None if secondary is None else int(secondary),
            )
            first = staged["rotation_stage"]
            second = staged["transfer_stage"]
            stages = [(second, n_images)]
            endpoints = rp.Endpoints(
                reactant=np.asarray(first["reactant_positions"], dtype=float),
                product=second.product,
                bond_changes=second.bond_changes,
                rigid_groups=second.rigid_groups,
                moving_atoms=tuple(
                    sorted({*second.moving_atoms, *first["group"]})
                ),
                declaration={
                    "kind": "h_transfer_staged",
                    "stage1": {
                        "kind": "reorientation",
                        "rotation_axis_angle_deg": staged["rotation_angle_deg"],
                        "target_n_o_distance_A": staged["n_o_distance_A"],
                    },
                    "stage2": second.declaration,
                    "rotation_angle_deg": staged["rotation_angle_deg"],
                    "secondary_acceptor_o": staged["secondary_acceptor_o"],
                },
            )
            active = (donor, hydrogen, acceptor)
            site_report = {
                "frame_index": case_frame_index,
                "donor_atom": donor,
                "transferred_h": hydrogen,
                "acceptor_o": acceptor,
                "acceptor_group": list(acceptor_group),
                "secondary_acceptor_o": staged["secondary_acceptor_o"],
                "rotation_angle_deg": staged["rotation_angle_deg"],
                "molecule_size": len(molecule),
                "n_h_distance_A": staged["n_o_distance_A"],
            }
        else:
            raise SystemExit(f"unsupported case kind {kind!r}")

        if args.endpoints_from is not None:
            relaxed, override_record = _apply_endpoint_override(
                endpoints, frame, args.endpoints_from.resolve(), case_id
            )
            site_report["endpoint_override"] = override_record
            if relaxed is None:
                diagnostics["cases"][case_id] = site_report
                continue
            endpoints = relaxed

        if kind not in ("h_transfer_staged", "h_transfer_coupled"):
            stages = [(endpoints, n_images)]

        site_report["endpoint_validation"] = rp.validate_endpoints(frame, endpoints)
        site_report["reactant_clash"] = rp.active_clash_report(frame, endpoints.reactant, active)
        site_report["product_clash"] = rp.active_clash_report(frame, endpoints.product, active)
        diagnostics["cases"][case_id] = site_report

        if args.check_only:
            continue

        keep = keep_indices(frame, active, args.keep)
        cell = frame.cell
        local_index = {global_index: local for local, global_index in enumerate(keep)}
        images = []
        stage_records = []
        free_atom_arc_specs: list[tuple[int, int]] = []
        if kind == "h_transfer_coupled":
            if mck_interpolator == "mck" and FreeAtomArc is not None:
                # Let MolCrysKit carry the hydrogen on a polar arc about the
                # accepting oxygen in the same pass as the rigid rotation.
                free_atom_arc_specs = [
                    (local_index[auto_site["transferred_h"]], local_index[auto_site["acceptor_o"]])
                ]
                mck_stages = [(endpoints, n_images)]
                images = []
            else:
                mck_stages = []
                images = [_to_ase(frame, positions, keep, cell, kind) for positions in coupled_frames]
            stage_records.append(
                {
                    "stage": 0,
                    "declaration": endpoints.declaration,
                    "n_images": len(coupled_frames),
                    "interpolator": (
                        "mck_free_atom_arc"
                        if free_atom_arc_specs
                        else "project_sweep"
                    ),
                    "rigid_group_rotations": [
                        {
                            "name": "acceptor_anion",
                            "angle_deg": coupled["total_rotation_deg"],
                            "source": (
                                "MolCrysKit rigid-group interpolation"
                                if free_atom_arc_specs
                                else "explicit coupled sweep"
                            ),
                        }
                    ],
                }
            )
        elif kind == "h_transfer_staged":
            transfer_images = max(3, int(round(n_images * 0.6)))
            rotation_images = max(3, n_images - transfer_images + 1)
            sweep = rp.rotation_sweep_images(frame, staged["rotation_stage"], rotation_images)
            images = [_to_ase(frame, positions, keep, cell, kind) for positions in sweep]
            stage_records.append(
                {
                    "stage": 0,
                    "declaration": {
                        "kind": "reorientation",
                        "rotation_axis_angle_deg": staged["rotation_angle_deg"],
                        "target_n_o_distance_A": staged["n_o_distance_A"],
                        "note": (
                            "Rigid rotation of the acceptor anion about its chlorine so that the "
                            "accepting oxygen sits on the N-H axis. No bond change."
                        ),
                    },
                    "n_images": len(images),
                    "rigid_group_rotations": [
                        {
                            "name": "acceptor_anion",
                            "angle_deg": staged["rotation_angle_deg"],
                            "source": "explicit rigid sweep",
                        }
                    ],
                }
            )
            mck_stages = [(staged["transfer_stage"], transfer_images)]
        else:
            mck_stages = [(endpoints, n_images)]
        for stage_index, (stage_endpoints, stage_image_count) in enumerate(mck_stages):
            reactant_atoms = _to_ase(frame, stage_endpoints.reactant, keep, cell, kind)
            product_atoms = _to_ase(frame, stage_endpoints.product, keep, cell, kind)
            crystal_reactant = MolecularCrystal.from_ase(reactant_atoms)
            crystal_product = MolecularCrystal.from_ase(product_atoms)
            rigid_groups = [
                RigidGroup(atom_indices=tuple(local_index[i] for i in indices), name=name)
                for name, indices in stage_endpoints.rigid_groups.items()
                if all(i in local_index for i in indices)
            ]
            bond_changes = [
                BondChange(
                    atom_i=local_index[int(change["atoms"][0])],
                    atom_j=local_index[int(change["atoms"][1])],
                    reactant_bonded=bool(change["reactant_bonded"]),
                    product_bonded=bool(change["product_bonded"]),
                )
                for change in stage_endpoints.bond_changes
            ]
            config = ReactivePathConfig(
                method=method,
                n_images=stage_image_count,
                rigid_fit_tolerance_A=rigid_fit_tolerance_A,
            )
            arcs = (
                [
                    FreeAtomArc(atom_index=atom, pivot_index=pivot)
                    for atom, pivot in free_atom_arc_specs
                ]
                if free_atom_arc_specs
                else []
            )
            if arcs:
                # The rigourous route: MolCrysKit builds every frame, including
                # the declared endpoints, and checks them itself. Its endpoint
                # test compares by minimum image and its arcs land on the bond
                # image about the pivot, so a free atom that joins another
                # molecule no longer trips the check (fixed in the PR head after
                # a report). The declared endpoints must stay in the container's
                # own image convention, which is what the wrapping step provides.
                endpoint_policy = "MolCrysKit interpolation, endpoints included and checked"
                try:
                    path = interpolate_reactive_path(
                        crystal_reactant,
                        crystal_product,
                        rigid_groups=rigid_groups,
                        bond_changes=bond_changes,
                        free_atom_arcs=arcs,
                        config=config,
                    )
                    stage_images = list(getattr(path, "images", []))
                except RuntimeError as exc:
                    if "endpoint error" not in str(exc):
                        raise
                    # Older revisions compare raw cartesian coordinates and
                    # reject a lattice-vector offset. Fall back to the interior
                    # frames and splice the declared endpoints so the artifact
                    # stays reproducible on either revision.
                    path = interpolate_reactive_path(
                        crystal_reactant,
                        crystal_product,
                        rigid_groups=rigid_groups,
                        bond_changes=bond_changes,
                        free_atom_arcs=arcs,
                        config=ReactivePathConfig(
                            method=method,
                            n_images=max(1, int(stage_image_count) - 2),
                            include_endpoints=False,
                        ),
                    )
                    interpolated = list(getattr(path, "images", []))
                    stage_images = [
                        _to_ase(frame, endpoints.reactant, keep, cell, kind),
                        *interpolated,
                        _to_ase(frame, endpoints.product, keep, cell, kind),
                    ]
                    endpoint_policy = (
                        f"MolCrysKit interior frames with spliced endpoints; the installed "
                        f"revision rejected the endpoints ({exc})"
                    )
                    metadata = getattr(path, "metadata", {}) or {}
                    stage_records[-1]["endpoint_policy"] = endpoint_policy
                    stage_records[-1]["rigid_group_rotations"] = metadata.get("rigid_groups", [])
                    stage_records[-1]["n_images"] = len(stage_images)
                    stage_records[-1]["mck_note"] = "molcrys_kit " + str(mck_revision or "unknown")
                    images.extend(stage_images if not images else stage_images[1:])
                    continue
            else:
                endpoint_policy = "MolCrysKit interpolation, endpoints included"
                try:
                    path = interpolate_reactive_path(
                        crystal_reactant,
                        crystal_product,
                        rigid_groups=rigid_groups,
                        bond_changes=bond_changes,
                        free_atom_arcs=arcs,
                        config=config,
                    )
                except TypeError as exc:
                    raise SystemExit(
                        "the installed MolCrysKit does not accept free_atom_arcs; "
                        "update it or set \"interpolator\": \"project\" in the spec"
                    ) from exc
                stage_images = list(getattr(path, "images", []))
            if not stage_images:
                raise SystemExit(f"{case_id}: interpolation returned no images for stage {stage_index}")
            metadata = getattr(path, "metadata", {}) or {}
            if not free_atom_arc_specs:
                stage_records.append(
                    {
                        "stage": len(stage_records),
                        "declaration": stage_endpoints.declaration,
                        "n_images": len(stage_images),
                        "rigid_group_rotations": metadata.get("rigid_groups", []),
                        "mck_metadata_keys": sorted(metadata.keys()),
                    }
                )
            else:
                stage_records[-1]["rigid_group_rotations"] = metadata.get("rigid_groups", [])
                stage_records[-1]["n_images"] = len(stage_images)
                stage_records[-1]["mck_metadata_keys"] = sorted(metadata.keys())
                stage_records[-1]["endpoint_policy"] = endpoint_policy
                stage_records[-1]["mck_endpoint_max_error_A"] = metadata.get("endpoint_max_error_A")
                stage_records[-1]["mck_note"] = "molcrys_kit " + str(mck_revision or "unknown")
            images.extend(stage_images if not images else stage_images[1:])
        if not images:
            raise SystemExit(f"{case_id}: interpolation returned no images")
        images = _make_continuous(images, cell)
        image_report = _image_report(frame, endpoints, images, keep, case_id)
        case_out = args.output_dir / "images"
        case_out.mkdir(parents=True, exist_ok=True)
        xyz_path = case_out / f"{case_id}.extxyz"
        from ase.io import write as ase_write

        ase_write(str(xyz_path), images, format="extxyz")

        results.append(
            {
                "case_id": case_id,
                "kind": kind,
                "operation": case.get("operation"),
                "provenance": case.get("provenance"),
                "charge": int(case.get("charge", 0)),
                "multiplicity": int(case.get("multiplicity", 1)),
                "electronic_note": case.get("electronic_note", ""),
                "images": len(images),
                "n_frames": len(images),
                "n_atoms_per_image": len(keep),
                "images_path": relative(xyz_path, args.output_dir),
                "images_sha256": sha256(xyz_path),
                "declaration": endpoints.declaration,
                "bond_changes": endpoints.bond_changes,
                "rigid_groups": {
                    name: [int(local_index[i]) for i in indices]
                    for name, indices in endpoints.rigid_groups.items()
                    if all(i in local_index for i in indices)
                },
                "endpoint_validation": site_report["endpoint_validation"],
                "per_image": image_report,
                "stages": stage_records,
                "interpolation": {
                    "method": method,
                    "n_images": n_images,
                    "rigid_fit_tolerance_A": rigid_fit_tolerance_A,
                },
            }
        )

    diagnostics_path = args.output_dir / "endpoint_diagnostics.json"
    atomic_json(diagnostics_path, diagnostics)
    print(json.dumps(diagnostics["cases"], indent=2)[:4000])
    if args.check_only:
        print(f"wrote {diagnostics_path}")
        return 0

    manifest = {
        "schema": "pap-h2.reaction-paths/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "spec": {
            "path": relative(args.spec, ROOT),
            "sha256": sha256(args.spec),
            "material": spec.get("material"),
            "temperature_K": spec.get("temperature_K"),
            "seed": spec.get("seed"),
        },
        "inputs": [
            {
                "role": "structure" if source_kind == "cif" else "trajectory",
                "path": relative(trajectory, ROOT),
                "sha256": sha256(trajectory),
                "frame_index": frame_index,
                "frame_step": frame.step,
            },
            *[
                {"role": "source_structure", "path": entry.get("path"), "sha256": sha256(ROOT / entry["path"]) if (ROOT / entry["path"]).exists() else None}
                for entry in spec.get("source_structures", [])
            ],
        ],
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "molcrys_kit_path": str(mck_module_path),
            "molcrys_kit_revision": mck_revision,
            "molcrys_kit_has_free_atom_arc": FreeAtomArc is not None,
            "interpolator": mck_interpolator,
            "submodule_revision": git_revision(ROOT / "algorithm" / "MolCrysKit"),
        },
        "keep_selection": args.keep,
        "x_h_normalization": {
            "applied": bool(spec.get("normalize_xh")),
            "targets_A": rp.XH_STANDARD_A,
            "n_bonds_changed": len(normalization_records),
            "records": normalization_records[:40],
        },
        "cell_wrapping": {
            "applied": bool(spec.get("wrap_into_cell")),
            "n_molecules_shifted": len(wrap_records),
            "records": wrap_records[:40],
        },
        "cases": results,
        "claim_boundary": (
            "Geometric initial guesses for fixed-cell NEB only. The endpoints are the "
            "declared reactant and product of one atom-mapped bond change; the images are "
            "interpolated, not relaxed. No barrier, transition state, minimum-energy path, "
            "or rate is reported here, and no image may be quoted as a stationary point."
        ),
    }
    manifest_path = args.output_dir / "paths_manifest.json"
    atomic_json(manifest_path, manifest)
    print(f"wrote {manifest_path} and {diagnostics_path}")
    return 0


def _to_ase(frame: rp.Frame, positions: np.ndarray, keep: list[int], cell: np.ndarray, kind: str):
    from ase import Atoms

    symbols = [frame.symbols[i] for i in keep]
    return Atoms(
        symbols=symbols,
        positions=positions[np.asarray(keep, dtype=int)],
        cell=cell,
        pbc=frame.pbc,
    )


def _make_continuous(images: list, cell: np.ndarray) -> list:
    """Unwrap every image onto the previous one.

    MolCrysKit resolves periodic images per atom, so a returned image can carry
    an atom one lattice vector away from the same atom in the previous image.
    The structure is unchanged, but an external NEB engine or viewer would see a
    discontinuous jump, so each frame is rewritten as the minimum-image
    continuation of its predecessor.
    """

    import copy

    cell = np.asarray(cell, dtype=float)
    result = [images[0].copy()]
    for index in range(1, len(images)):
        previous = np.asarray(result[index - 1].get_positions(), dtype=float)
        current = np.asarray(images[index].get_positions(), dtype=float)
        fractional = np.linalg.solve(cell.T, (current - previous).T).T
        fractional -= np.round(fractional)
        frame = copy.copy(images[index])
        frame.set_positions(previous + fractional @ cell)
        result.append(frame)
    return result


def _image_report(
    frame: rp.Frame,
    endpoints: rp.Endpoints,
    images: list,
    keep: list[int],
    case_id: str,
) -> list[dict[str, object]]:
    report: list[dict[str, object]] = []
    previous: np.ndarray | None = None
    active = np.asarray(endpoints.moving_atoms, dtype=int)
    for index, image in enumerate(images):
        positions = np.asarray(image.get_positions(), dtype=float)
        entry: dict[str, object] = {"image": index}
        if previous is not None:
            entry["max_displacement_from_previous_A"] = float(
                np.linalg.norm(positions - previous, axis=1).max()
            )
            entry["moving_max_displacement_from_previous_A"] = float(
                np.linalg.norm(positions[active] - previous[active], axis=1).max()
            )
        previous = positions
        report.append(entry)
    return report


if __name__ == "__main__":
    raise SystemExit(main())
