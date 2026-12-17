#!/usr/bin/env python3
"""Run explicit, isolated DAP-2 isotope heating records with matched H models."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from preflight_isotope_heating import environment

ROOT = Path(__file__).resolve().parents[1]


def repository_head(root):
    """Read the checked-out Git commit without requiring a Git binary in a job image."""
    git_dir = root / ".git"
    if git_dir.is_file():
        line = git_dir.read_text(encoding="utf-8").strip()
        if not line.startswith("gitdir: "):
            raise ValueError("invalid Git worktree pointer")
        target = Path(line[len("gitdir: "):])
        git_dir = (root / target).resolve() if not target.is_absolute() else target
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if head.startswith("ref: "):
        ref = head[len("ref: "):]
        ref_path = git_dir / ref
        if ref_path.is_file():
            head = ref_path.read_text(encoding="utf-8").strip()
        else:
            packed = (git_dir / "packed-refs").read_text(encoding="utf-8").splitlines()
            matches = [line.split()[0] for line in packed if not line.startswith(("#", "^"))
                       and len(line.split()) == 2 and line.split()[1] == ref]
            if len(matches) != 1:
                raise ValueError(f"unable to resolve Git reference {ref}")
            head = matches[0]
    if not re.fullmatch(r"[0-9a-f]{40,64}", head):
        raise ValueError("invalid Git commit")
    return head


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_boundary_frame(path, *, last, expected_atoms, isotope_ids):
    with path.open("rb") as f:
        if last:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 4 * 1024 * 1024))
            data = f.read()
            start = data.rfind(b"ITEM: TIMESTEP\n")
            if start < 0:
                raise ValueError("last dump frame header not found")
            lines = data[start:].decode("utf-8").splitlines()
        else:
            lines = [f.readline().decode("utf-8").rstrip("\n") for _ in range(expected_atoms + 9)]
    if len(lines) < expected_atoms + 9 or lines[0].strip() != "ITEM: TIMESTEP":
        raise ValueError("invalid boundary frame")
    if int(lines[3]) != expected_atoms or not lines[8].startswith("ITEM: ATOMS "):
        raise ValueError("invalid boundary atom count or columns")
    columns = lines[8].split()[2:]
    id_index, type_index = columns.index("id"), columns.index("type")
    ids, labeled = set(), set()
    for line in lines[9:9 + expected_atoms]:
        fields = line.split()
        atom_id, atom_type = int(fields[id_index]), int(fields[type_index])
        if atom_id in ids:
            raise ValueError("duplicate atom ID in boundary frame")
        ids.add(atom_id)
        if atom_type == 7:
            labeled.add(atom_id)
    if ids != set(range(1, expected_atoms + 1)) or labeled != isotope_ids:
        raise ValueError("atom IDs or D labels changed in boundary frame")
    return int(lines[1].strip())


def validate_dump(path, *, expected_atoms, expected_frames, final_step, isotope_ids):
    marker = b"ITEM: TIMESTEP\n"
    digest = hashlib.sha256()
    count = 0
    tail = b""
    with path.open("rb") as f:
        while block := f.read(8 * 1024 * 1024):
            digest.update(block)
            combined = tail + block
            count += combined.count(marker)
            tail = combined[-(len(marker) - 1):]
    first = read_boundary_frame(path, last=False, expected_atoms=expected_atoms, isotope_ids=isotope_ids)
    last = read_boundary_frame(path, last=True, expected_atoms=expected_atoms, isotope_ids=isotope_ids)
    if count != expected_frames or first != 0 or last != final_step:
        raise ValueError(f"invalid dump frames/timesteps: count={count}, first={first}, last={last}")
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": path.stat().st_size,
            "frames": count, "first_timestep": first, "last_timestep": last,
            "boundary_atom_ids_and_isotope_types": "passed"}


def verify_gate(config):
    evidence = {}
    for key in ("mass_preflight_success", "event_preflight_success"):
        path = Path(config[key])
        content = json.loads(path.read_text(encoding="utf-8"))
        if content.get("status") != "passed":
            raise ValueError(f"required preflight did not pass: {path}")
        evidence[key] = {"path": str(path), "sha256": sha256(path)}
    path = Path(config["geometry_sanity"])
    content = json.loads(path.read_text(encoding="utf-8"))
    if content.get("n_failed") != 0 or content.get("n_passed") != 1:
        raise ValueError("isotope output geometry sanity did not pass")
    evidence["geometry_sanity"] = {"path": str(path), "sha256": sha256(path)}
    geometry = Path(config["geometry_manifest"])
    geometry_data = json.loads(geometry.read_text(encoding="utf-8"))
    if geometry_data.get("geometry_and_chemical_elements_identical") is not True:
        raise ValueError("isotope geometry equivalence was not established")
    evidence["geometry_manifest"] = {"path": str(geometry), "sha256": sha256(geometry)}
    return evidence


def run_record(record, config, manifest_path, config_path, preflight, startup_output=None):
    model_root = Path(config["output_model_root"]).resolve()
    out = Path(record["output_dir"]).resolve()
    expected = model_root / record["sample_id"] / f"T{record['temperature_K']}" / f"seed-{record['seed']}"
    if out != expected or record["sample_id"] not in {"DAP-2_nh-d", "DAP-2_nh-d50-random"}:
        raise ValueError(f"unsafe or unexpected output directory: {out}")
    if startup_output is not None:
        startup_root = (model_root / record["sample_id"] / "_recovery_preflight").resolve()
        out = Path(startup_output).resolve()
        if out == startup_root or not out.is_relative_to(startup_root):
            raise ValueError("startup output must be a new child of the sample recovery-preflight directory")
    structure = Path(record["structure_manifest"]).resolve()
    isotope_map = Path(record["isotope_map"]).resolve()
    data = Path(record["lammps_data"]).resolve()
    material = config["chemical_material"]
    structure_data = json.loads(structure.read_text(encoding="utf-8"))["materials"][material]
    labels = json.loads(isotope_map.read_text(encoding="utf-8"))
    if sha256(data) != structure_data["lammps_data_sha256"] or sha256(data) != labels["output"]["sha256"]:
        raise ValueError("isotope structure hash mismatch")
    if labels["sample_id"] != record["sample_id"] or labels["trajectory_seed"] not in (None, record["seed"]):
        raise ValueError("isotope labels do not match the record identity")
    isotope_ids = set(map(int, labels["selected_atom_ids_one_based"]))
    baseline_path = Path(record["baseline_input_manifest"]).resolve()
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if (baseline["model_id"] != config["model"] or baseline["material"] != material or
            int(baseline["temperature_K"]) != record["temperature_K"] or int(baseline["seed"]) != record["seed"]):
        raise ValueError("baseline identity does not match isotope record")
    models = []
    for item in baseline["models"]:
        model_path = Path(item["path"])
        if sha256(model_path) != item["sha256"]:
            raise ValueError(f"baseline model artifact hash mismatch: {model_path}")
        models.append(str(model_path))
    if len(models) != 4:
        raise ValueError("expected the exact four baseline model artifacts")
    out.mkdir(parents=True, exist_ok=False)
    status_path = out / "run_status.json"
    status = {"schema": "pap-h2.isotope-heating-run/v1", "record": record, "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "preflight": preflight,
              "startup_check_only": startup_output is not None}
    atomic_json(status_path, status)
    try:
        status.update({
            "input_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
            "config": {"path": str(config_path), "sha256": sha256(config_path)},
            "baseline_input_manifest": {"path": str(baseline_path), "sha256": sha256(baseline_path)},
            "structure_manifest": {"path": str(structure), "sha256": sha256(structure)},
            "isotope_map": {"path": str(isotope_map), "sha256": sha256(isotope_map)},
            "model_artifacts": baseline["models"], "claim_boundary": config["claim_boundary"],
            "software": {
                "repository_head": repository_head(ROOT),
                "runner": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))},
                "renderer": {"path": config["renderer"], "sha256": sha256(config["renderer"])},
                "validator": {"path": config["validator"], "sha256": sha256(config["validator"])},
            }})
        atomic_json(status_path, status)
        env = environment(Path(config["environment_root"]))
        command = [config["python"], config["renderer"], "--manifest", str(structure),
                   "--model-id", config["model"], "--material", material,
                   "--temperature", str(record["temperature_K"]), "--seed", str(record["seed"]),
                   "--data", str(data), "--models", *models,
                   "--out-freq", str(config["model_deviation_interval_steps"]),
                   "--relative", str(config["relative_force_level_eV_per_A"]), "--output", str(out / "in.lmp")]
        with (out / "renderer.stdout.log").open("x", encoding="utf-8") as log:
            subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=600, check=True)
        rendered = (out / "in.lmp").read_text(encoding="utf-8")
        required = ["timestep 0.0001", "fix npt_eq all npt temp 300.0 300.0 0.01 iso 1.0 1.0 0.1",
                    f"run {config['npt_steps']}\n", f"run {config['nvt_steps']}\n",
                    f"dump nvt_dump all custom {config['nvt_dump_interval_steps']} ",
                    "pair_coeff * * H C N O Cl K H"]
        if config["timestep_fs"] != 0.1 or any(text not in rendered for text in required):
            raise ValueError("rendered LAMMPS protocol does not match approved baseline")
        final_step = int(config["nvt_steps"])
        expected_frames = int(config["expected_nvt_frames"])
        if startup_output is not None:
            check = config["startup_check"]
            replacements = {
                "minimize 1.0e-6 1.0e-8 10000 100000":
                    f"minimize 1.0e-6 1.0e-8 {int(check['minimize_max_iterations'])} {int(check['minimize_max_evaluations'])}",
                f"run {config['npt_steps']}\n": f"run {int(check['npt_steps'])}\n",
                f"run {config['nvt_steps']}\n": f"run {int(check['nvt_steps'])}\n",
                f"dump nvt_dump all custom {config['nvt_dump_interval_steps']} ":
                    f"dump nvt_dump all custom {int(check['dump_interval_steps'])} ",
            }
            for before, after in replacements.items():
                if rendered.count(before) != 1:
                    raise ValueError(f"startup check cannot safely replace {before!r}")
                rendered = rendered.replace(before, after, 1)
            (out / "in.lmp").write_text(rendered, encoding="utf-8")
            final_step = int(check["nvt_steps"])
            interval = int(check["dump_interval_steps"])
            if final_step % interval:
                raise ValueError("startup NVT steps must divide the dump interval")
            expected_frames = 1 + final_step // interval
        print(f"starting {record['record_id']}", flush=True)
        with (out / "lammps.stdout.log").open("x", encoding="utf-8") as log:
            subprocess.run([config["lammps"], "-in", "in.lmp"], cwd=out, env=env,
                           stdout=log, stderr=subprocess.STDOUT,
                           timeout=int(config["run_timeout_seconds"]), check=True)
        validation_path = out / "validation.json"
        subprocess.run([config["python"], config["validator"], "--log", str(out / "log.lammps"),
                        "--expected-final-step", str(final_step), "--summary", str(validation_path)],
                       cwd=out, env=env, timeout=300, check=True)
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if not validation.get("passed"):
            raise ValueError("LAMMPS validation did not pass")
        dump = validate_dump(out / "dump_nvt_freq-100.lammpstrj",
                             expected_atoms=int(config["expected_atoms"]),
                             expected_frames=expected_frames, final_step=final_step, isotope_ids=isotope_ids)
        status.update({"status": "startup_check_passed" if startup_output is not None else "complete",
                       "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "lammps_input_sha256": sha256(out / "in.lmp"),
                       "validation": {"path": str(validation_path), "sha256": sha256(validation_path)},
                       "trajectory": dump})
        atomic_json(status_path, status)
        atomic_json(out / "SUCCESS.json", status)
        print(f"completed {record['record_id']}", flush=True)
    except Exception as exc:
        status.update({"status": "failed", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "error": f"{type(exc).__name__}: {exc}"})
        atomic_json(status_path, status)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-manifest", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--batch", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--startup-check-output", type=Path,
                   help="run the first real record with short explicit steps in a new recovery-preflight directory")
    args = p.parse_args()
    manifest_path, config_path = args.input_manifest.resolve(), args.config.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pap-h2.isotope-heating-input/v1" or config.get("schema") != "pap-h2.isotope-heating-config/v1":
        raise ValueError("unsupported input or config schema")
    if (manifest.get("model") != config["model"] or manifest.get("chemical_material") != config["chemical_material"] or
            config["npt_temperature_K"] != 300 or config["npt_pressure_bar"] != 1.0):
        raise ValueError("manifest/model or NPT configuration mismatch")
    if len({r["record_id"] for r in manifest["records"]}) != len(manifest["records"]):
        raise ValueError("input manifest contains duplicate record IDs")
    records = [r for r in manifest["records"] if r["batch"] == args.batch]
    if not records or len({r["record_id"] for r in records}) != len(records):
        raise ValueError("batch is empty or contains duplicate record IDs")
    preflight = verify_gate(config)
    model_root = Path(config["output_model_root"]).resolve()
    for index, record in enumerate(records):
        expected = model_root / record["sample_id"] / f"T{record['temperature_K']}" / f"seed-{record['seed']}"
        if (record["sample_id"] not in {"DAP-2_nh-d", "DAP-2_nh-d50-random"} or
                Path(record["output_dir"]).resolve() != expected or
                ((expected.exists() or expected.is_symlink()) and not (args.startup_check_output and index == 0))):
            raise ValueError(f"invalid or pre-existing production output: {expected}")
        for key in ("structure_manifest", "isotope_map", "lammps_data", "baseline_input_manifest"):
            if not Path(record[key]).is_file():
                raise FileNotFoundError(f"missing {key}: {record[key]}")
    if args.dry_run:
        if args.startup_check_output:
            raise ValueError("dry-run and startup check are separate modes")
        print(json.dumps({"status": "dry-run", "batch": args.batch, "preflight": preflight, "records": records}, indent=2))
        return 0
    if args.startup_check_output:
        run_record(records[0], config, manifest_path, config_path, preflight, args.startup_check_output)
        return 0
    for record in records:
        run_record(record, config, manifest_path, config_path, preflight)
    return 0


if __name__ == "__main__":
    sys.exit(main())
