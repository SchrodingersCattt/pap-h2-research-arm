#!/usr/bin/env python3
"""Run ReacNetGenerator with explicit input and output manifests."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from _lib.contracts import (
    as_int,
    atomic_write_json,
    file_record,
    sha256_file,
    load_records,
    parse_items,
    repository_root,
    resolve_manifest_path,
    resolve_path,
    require_columns,
)


DEFAULT_ASE_PAIR_CUTOFFS = "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0"
REQUIRED_COLUMNS = {
    "campaign",
    "model",
    "variant",
    "material",
    "temperature_K",
    "seed",
    "trajectory",
}
SIDECAR_SUFFIXES = {
    "species": ".species",
    "reactions": ".reactionabcd",
    "route": ".route",
    "moname": ".moname",
    "molecules": ".molecules.csv",
    "reactionevent": ".reactionevent.csv",
}


def load_structure_types(path: Path, material: str) -> list[str]:
    if path.suffix.lower() in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required to read the structures manifest")
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
    try:
        return list(payload["materials"][material]["elements_by_lammps_type"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"No element mapping for material {material!r}: {path}") from error


def record_directory(output_root: Path, row: dict[str, Any]) -> Path:
    temperature = as_int(row["temperature_K"], "temperature_K")
    seed = as_int(row["seed"], "seed")
    return output_root / "sidecars" / str(row["material"]) / f"T{temperature}" / f"seed-{seed}"


def expected_roles(items: tuple[str, ...]) -> tuple[str, ...]:
    roles = ["species"]
    if "reactions" in items or "network" in items or "report" in items:
        roles.extend(["reactions", "route", "moname"])
    return tuple(roles)


def old_sidecar_candidates(
    trajectory: Path, row: dict[str, Any], role: str, manifest_dir: Path
) -> list[Path]:
    explicit = row.get(f"existing_{role}")
    candidates: list[Path] = []
    if explicit:
        candidate = Path(str(explicit))
        candidates.append(resolve_manifest_path(manifest_dir, candidate, f"existing_{role}"))
    variant = str(row.get("variant", ""))
    suffixes = ["-si01", ""] if "si01" in variant else ["", "-si01"]
    for suffix in suffixes:
        candidates.append(Path(f"{trajectory}{suffix}{SIDECAR_SUFFIXES[role]}"))
    return candidates


def nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def materialize(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def validate_existing(
    trajectory: Path,
    row: dict[str, Any],
    roles: tuple[str, ...],
    expected_frames: int | None,
    manifest_dir: Path,
) -> dict[str, Path]:
    selected: dict[str, Path] = {}
    for role in roles:
        found = next(
            (
                candidate
                for candidate in old_sidecar_candidates(trajectory, row, role, manifest_dir)
                if nonempty(candidate)
            ),
            None,
        )
        if found is None:
            raise FileNotFoundError(
                f"No valid existing {role} sidecar for {trajectory}"
            )
        selected[role] = found
    if expected_frames is not None:
        species_lines = sum(
            1
            for line in selected["species"].read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if line.strip()
        )
        if species_lines != expected_frames:
            raise ValueError(
                f"{selected['species']}: expected {expected_frames} frames, got {species_lines}"
            )
    return selected


def build_command(
    executable: str,
    input_name: str,
    atom_names: list[str],
    args: argparse.Namespace,
    items: tuple[str, ...],
) -> list[str]:
    command = [
        executable,
        "-i",
        input_name,
        "--type",
        "dump",
        "-a",
        *atom_names,
        "-n",
        str(args.nproc),
        "--nohmm",
        "--stepinterval",
        str(args.stepinterval),
        "--maxspecies",
        str(args.maxspecies),
        "--items",
        ",".join(items),
    ]
    if args.use_ase:
        command.extend(["--use-ase", "--ase-cutoff-mult", str(args.ase_cutoff_mult)])
        if args.ase_pair_cutoffs:
            command.extend(["--ase-pair-cutoffs", args.ase_pair_cutoffs])
    if args.reaction_event:
        command.append("--reaction-event")
    if args.molecule_frames:
        command.extend(["--molecule-frame", *map(str, args.molecule_frames)])
    if args.molecule_timesteps:
        command.extend(["--molecule-timestep", *map(str, args.molecule_timesteps)])
    return command


def run_record(
    row: dict[str, Any],
    output_root: Path,
    structure_manifest: Path,
    args: argparse.Namespace,
    items: tuple[str, ...],
    manifest_dir: Path,
) -> dict[str, Any]:
    raw_trajectory = Path(str(row["trajectory"]))
    trajectory = resolve_manifest_path(manifest_dir, raw_trajectory, "trajectory")
    if not nonempty(trajectory):
        raise FileNotFoundError(f"Trajectory is missing or empty: {trajectory}")
    target_dir = record_directory(output_root, row)
    roles = expected_roles(items)
    expected_frames = (
        as_int(row["expected_frames"], "expected_frames")
        if row.get("expected_frames")
        else None
    )
    sidecars: dict[str, dict[str, Any]] = {}
    source_sidecars: dict[str, dict[str, Any]] = {}
    materialization: dict[str, str] = {}
    command: list[str] | None = None
    log_path = target_dir / "reacnet.log"

    if args.reuse_existing:
        try:
            existing = validate_existing(trajectory, row, roles, expected_frames, manifest_dir)
        except (FileNotFoundError, ValueError):
            if args.check:
                raise
        else:
            if args.check:
                return {
                    **row,
                    "status": "reusable",
                    "trajectory": file_record(trajectory),
                    "source_sidecars": {
                        role: file_record(source) for role, source in existing.items()
                    },
                }
            target_dir.mkdir(parents=True, exist_ok=True)
            for role, source in existing.items():
                target = target_dir / role
                materialization[role] = materialize(source, target)
                sidecars[role] = file_record(target, root=output_root)
                source_sidecars[role] = file_record(source)
            log_path.write_text(
                "Reused existing sidecars after validation.\n", encoding="utf-8"
            )
            return {
                **row,
                "temperature_K": as_int(row["temperature_K"], "temperature_K"),
                "seed": as_int(row["seed"], "seed"),
                "trajectory": file_record(trajectory),
                "sidecars": sidecars,
                "source_sidecars": source_sidecars,
                "materialization": materialization,
                "command": None,
                "returncode": 0,
                "log": file_record(log_path, root=output_root),
                "status": "reused",
            }

    if args.check:
        raise FileNotFoundError(
            f"No reusable sidecars for {trajectory}; check mode never runs ReacNet"
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".reacnet-", dir=output_root) as work:
        workdir = Path(work)
        input_name = "trajectory.lammpstrj"
        (workdir / input_name).symlink_to(trajectory)
        atom_names = load_structure_types(structure_manifest, str(row["material"]))
        command = build_command(args.executable, input_name, atom_names, args, items)
        completed = subprocess.run(
            command,
            cwd=workdir,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log_path.write_text(completed.stdout, encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(
                f"ReacNet failed for {trajectory} with return code {completed.returncode}"
            )
        for role in roles:
            generated = workdir / f"{input_name}{SIDECAR_SUFFIXES[role]}"
            if not nonempty(generated):
                raise RuntimeError(f"ReacNet did not create {role}: {generated}")
            target = target_dir / role
            shutil.move(str(generated), str(target))
            sidecars[role] = file_record(target, root=output_root)
        optional_roles = []
        if args.molecule_frames or args.molecule_timesteps:
            optional_roles.append("molecules")
        if args.reaction_event:
            optional_roles.append("reactionevent")
        for role in optional_roles:
            generated = workdir / f"{input_name}{SIDECAR_SUFFIXES[role]}"
            if not nonempty(generated):
                raise RuntimeError(f"ReacNet did not create {role}: {generated}")
            target = target_dir / role
            shutil.move(str(generated), str(target))
            sidecars[role] = file_record(target, root=output_root)

    return {
        **row,
        "temperature_K": as_int(row["temperature_K"], "temperature_K"),
        "seed": as_int(row["seed"], "seed"),
        "trajectory": file_record(trajectory),
        "sidecars": sidecars,
        "source_sidecars": source_sidecars,
        "materialization": materialization,
        "command": command,
        "returncode": 0,
        "log": file_record(log_path, root=output_root),
        "status": "generated",
    }


def check_manifest(
    path: Path,
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    items: tuple[str, ...],
    manifest_dir: Path,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_identity = {
        "campaign": str(rows[0]["campaign"]),
        "model": str(rows[0]["model"]),
        "variant": str(rows[0]["variant"]),
    }
    actual_identity = {key: str(payload.get(key)) for key in expected_identity}
    if actual_identity != expected_identity:
        raise ValueError(f"{path}: manifest identity does not match current input manifest")
    if Path(str(payload.get("output_root", ""))).resolve() != path.parent.resolve():
        raise ValueError(f"{path}: output_root does not match manifest location")
    stored_parameters = payload.get("parameters", {})
    for key, expected in {
        "stepinterval": args.stepinterval,
        "maxspecies": args.maxspecies,
        "nproc": args.nproc,
        "use_ase": args.use_ase,
        "ase_cutoff_mult": args.ase_cutoff_mult,
        "ase_pair_cutoffs": args.ase_pair_cutoffs,
        "reaction_event": args.reaction_event,
        "molecule_frames": args.molecule_frames,
        "molecule_timesteps": args.molecule_timesteps,
        "executable": args.executable,
    }.items():
        if stored_parameters.get(key) != expected:
            raise ValueError(f"{path}: parameter mismatch for {key}: {stored_parameters.get(key)!r} != {expected!r}")
    if set(payload.get("items", [])) != set(items):
        raise ValueError(f"{path}: requested item set differs from stored manifest")
    required_roles = set(expected_roles(items))
    current = {(str(row["material"]), int(row["temperature_K"]), int(row["seed"])): row for row in rows}
    stored = {(str(row.get("material")), int(row.get("temperature_K")), int(row.get("seed"))): row for row in payload.get("records", [])}
    if set(current) != set(stored):
        raise ValueError(f"{path}: record identity set differs from current input manifest")
    failures = []
    for record in payload.get("records", []):
        key = (str(record.get("material")), int(record.get("temperature_K")), int(record.get("seed")))
        raw_current = Path(str(current[key]["trajectory"]))
        current_trajectory = raw_current if raw_current.is_absolute() else (manifest_dir / raw_current).resolve()
        stored_trajectory = record.get("trajectory", {})
        if stored_trajectory.get("sha256") != sha256_file(current_trajectory):
            failures.append(f"{key}: trajectory identity changed")
        if not required_roles.issubset(record.get("sidecars", {})):
            failures.append(f"{key}: missing requested semantic sidecar")
        for role, item in record.get("sidecars", {}).items():
            candidate = path.parent / item["path"]
            if not nonempty(candidate):
                failures.append(f"{record.get('material')} {role}: {candidate}")
                continue
            actual = file_record(candidate, root=path.parent)
            if actual["bytes"] != item.get("bytes") or actual["sha256"] != item.get("sha256"):
                failures.append(f"{record.get('material')} {role}: sidecar identity changed")
    if failures:
        raise ValueError("Invalid ReacNet manifest: " + "; ".join(failures))
    return payload


def load_append_manifest(
    path: Path,
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    items: tuple[str, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    identity = {
        "campaign": str(rows[0]["campaign"]),
        "model": str(rows[0]["model"]),
        "variant": str(rows[0]["variant"]),
    }
    if any(str(payload.get(key)) != value for key, value in identity.items()):
        raise ValueError("Existing manifest identity is incompatible with append input")
    stored_parameters = dict(payload.get("parameters") or {})
    stored_executable = str(stored_parameters.get("executable") or "")
    request_executable = str(args.executable or "")
    if stored_executable and request_executable:
        if Path(stored_executable).name == Path(request_executable).name:
            stored_parameters["executable"] = request_executable
    expected_parameters = {
        "stepinterval": args.stepinterval,
        "maxspecies": args.maxspecies,
        "nproc": args.nproc,
        "use_ase": args.use_ase,
        "ase_cutoff_mult": args.ase_cutoff_mult,
        "ase_pair_cutoffs": args.ase_pair_cutoffs,
        "reaction_event": args.reaction_event,
        "molecule_frames": args.molecule_frames,
        "molecule_timesteps": args.molecule_timesteps,
        "executable": args.executable,
    }
    if stored_parameters != expected_parameters:
        raise ValueError("Existing manifest parameters are incompatible with append input")
    if set(payload.get("items", [])) != set(items):
        raise ValueError("Existing manifest item set is incompatible with append input")
    return payload, list(payload.get("records", []))

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--structures-manifest", default="manifests/structures_manifest.yaml")
    parser.add_argument("--executable", default="reacnetgenerator")
    parser.add_argument("--items", default="species")
    parser.add_argument("--nproc", type=int, default=16)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stepinterval", type=int, default=1)
    parser.add_argument("--maxspecies", type=int, default=50)
    parser.add_argument("--use-ase", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ase-cutoff-mult", type=float, default=1.2)
    parser.add_argument("--ase-pair-cutoffs", default=DEFAULT_ASE_PAIR_CUTOFFS)
    parser.add_argument("--reaction-event", action="store_true")
    parser.add_argument("--molecule-frame", dest="molecule_frames", nargs="+", type=int)
    parser.add_argument("--molecule-timestep", dest="molecule_timesteps", nargs="+", type=int)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append new record identities to a compatible existing run manifest.",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.workers != 1:
        raise ValueError("The manifest contract currently requires --workers 1")
    if args.stepinterval <= 0 or args.nproc <= 0 or args.maxspecies <= 0:
        raise ValueError("stepinterval, nproc and maxspecies must be positive")
    items = parse_items(args.items, {"species", "reactions", "network", "report"})
    manifest_path = resolve_path(repository_root(), args.input_manifest)
    rows = load_records(manifest_path)
    require_columns(rows, REQUIRED_COLUMNS, "ReacNet input manifest")
    if not rows:
        raise ValueError("ReacNet input manifest is empty")
    identities = {
        (str(row["campaign"]), str(row["model"]), str(row["variant"]))
        for row in rows
    }
    if len(identities) != 1:
        raise ValueError("One ReacNet run must contain one campaign/model/variant")
    keys = {(str(row["material"]), int(row["temperature_K"]), int(row["seed"])) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("ReacNet input manifest contains duplicate material/temperature/seed records")
    output_root = resolve_path(repository_root(), args.output_dir)
    append_payload: dict[str, Any] | None = None
    append_records: list[dict[str, Any]] = []
    if args.append:
        existing_manifest = output_root / "run_manifest.json"
        if not existing_manifest.is_file():
            raise FileNotFoundError(
                f"--append requires an existing run manifest: {existing_manifest}"
            )
        append_payload, append_records = load_append_manifest(
            existing_manifest, rows, args, items
        )
        existing_keys = {
            (str(row["material"]), int(row["temperature_K"]), int(row["seed"]))
            for row in append_records
        }
        overlap = existing_keys & keys
        if overlap:
            raise ValueError(f"Append input duplicates existing record identities: {sorted(overlap)}")
        for row in rows:
            target = record_directory(output_root, row)
            if target.exists() and any(target.iterdir()):
                raise RuntimeError(
                    f"Append target contains partial artifacts; remove or quarantine before retry: {target}"
                )
    if args.check and (output_root / "run_manifest.json").exists():
        payload = check_manifest(output_root / "run_manifest.json", rows, args, items, manifest_path.parent)
        print(json.dumps({"status": "valid", "records": len(payload["records"])}, indent=2))
        return
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry-run",
                    "items": items,
                    "output_dir": str(output_root),
                    "records": rows,
                },
                indent=2,
            )
        )
        return
    output_root.mkdir(parents=True, exist_ok=True)
    existing_records = append_records

    generated = [
        run_record(
            row,
            output_root,
            resolve_path(repository_root(), args.structures_manifest),
            args,
            items,
            manifest_path.parent,
        )
        for row in rows
    ]
    if args.check:
        print(json.dumps({"status": "valid", "records": len(generated)}, indent=2))
        return

    payload = {
        "schema_version": 2,
        "campaign": rows[0]["campaign"],
        "model": rows[0]["model"],
        "variant": rows[0]["variant"],
        "output_root": str(output_root),
        "items": list(items),
        "parameters": {
            "stepinterval": args.stepinterval,
            "maxspecies": args.maxspecies,
            "nproc": args.nproc,
            "use_ase": args.use_ase,
            "ase_cutoff_mult": args.ase_cutoff_mult,
            "ase_pair_cutoffs": args.ase_pair_cutoffs,
            "reaction_event": args.reaction_event,
            "molecule_frames": args.molecule_frames,
            "molecule_timesteps": args.molecule_timesteps,
            "executable": args.executable,
        },
        "records": sorted(
            [*existing_records, *generated],
            key=lambda row: (
                str(row["material"]), int(row["temperature_K"]), int(row["seed"])
            ),
        ),
    }
    atomic_write_json(output_root / "run_manifest.json", payload)
    print(json.dumps({"status": "complete", "records": len(generated)}, indent=2))


if __name__ == "__main__":
    main()
