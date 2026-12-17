#!/usr/bin/env python3
"""Process one completed isotope trajectory or assemble explicit analysis inputs."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def progress(message, stream=None):
    """An interrupted observer must not invalidate completed scientific output."""
    target = sys.stdout if stream is None else stream
    try:
        print(message, file=target, flush=True)
    except BrokenPipeError:
        if stream is None:
            try:
                fd = os.open(os.devnull, os.O_WRONLY)
                os.dup2(fd, target.fileno())
                os.close(fd)
            except (OSError, ValueError, AttributeError):
                pass


def source_tree_sha256(source_runtime):
    files = sorted(p for p in (source_runtime / "reacnetgenerator").rglob("*")
                   if p.is_file() and p.suffix in {".py", ".so"})
    if not files:
        raise ValueError("ReacNet runtime has no source or compiled extension files")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(source_runtime).as_posix().encode() + b"\0" +
                      sha256(path).encode() + b"\n")
    return digest.hexdigest()


def record_key(record):
    return f"T{int(record['temperature_K'])}/seed-{int(record['seed'])}"


def verify_existing(record, config):
    variant = config["samples"][record["sample_id"]]
    root = Path(config["runtime_model_root"]).resolve() / variant / "inputs" / record_key(record)
    success_path = root / "SUCCESS.json"
    receipt = json.loads(success_path.read_text(encoding="utf-8"))
    if (receipt.get("status") != "complete" or receipt.get("record_id") != record["record_id"] or
            receipt.get("species_frames") != int(config["expected_frames"]) or
            receipt.get("route_atoms") != int(config["expected_atoms"]) or
            receipt["reacnet_source"]["source_tree_sha256"] != config["reacnet_source_tree_sha256"] or
            set(receipt["sidecars"]) != {"species", "reactions", "route", "moname", "reactionevent"} or
            Path(receipt["isotope_map"]["path"]).resolve() != Path(record["isotope_map"]).resolve() or
            Path(receipt["simulation_success"]["path"]).resolve() != (Path(record["output_dir"]) / "SUCCESS.json").resolve()):
        raise ValueError("existing ReacNet receipt identity or coverage is invalid")
    for item in (receipt["trajectory"], receipt["isotope_map"], receipt["simulation_success"],
                 receipt["view_manifest"], receipt["reacnet_manifest"], *receipt["sidecars"].values()):
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError(f"existing ReacNet artifact hash mismatch: {item['path']}")
    if source_tree_sha256(Path(config["reacnet_source_runtime"]).resolve()) != config["reacnet_source_tree_sha256"]:
        raise ValueError("configured ReacNet source changed")
    return {"status": "verified_complete", "record_id": record["record_id"],
            "success_receipt": str(success_path), "success_sha256": sha256(success_path),
            "species_frames": receipt["species_frames"], "route_atoms": receipt["route_atoms"],
            "verified_sidecars": sorted(receipt["sidecars"])}


def process(record, config, manifest_path, config_path):
    sample = record["sample_id"]
    variant = config["samples"][sample]
    model_root = Path(config["runtime_model_root"]).resolve()
    variant_root = model_root / variant
    run_root = variant_root / "records" / record_key(record)
    view_root = variant_root / "views" / record_key(record)
    input_root = variant_root / "inputs" / record_key(record)
    if any(path.exists() or path.is_symlink() for path in (run_root, view_root, input_root)):
        raise FileExistsError("record has existing or partial artifacts; inspect them before retry")
    success_path = Path(record["output_dir"]) / "SUCCESS.json"
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if success.get("status") != "complete" or success["record"]["record_id"] != record["record_id"]:
        raise ValueError("simulation has no matching successful production receipt")
    trajectory = Path(success["trajectory"]["path"]).resolve()
    isotope_map = Path(record["isotope_map"]).resolve()
    if sha256(isotope_map) != success["isotope_map"]["sha256"]:
        raise ValueError("isotope map changed since the simulation")
    input_root.mkdir(parents=True, exist_ok=False)
    status_path = input_root / "processing_status.json"
    status = {"schema": "pap-h2.isotope-reacnet-record/v1", "status": "running",
              "record_id": record["record_id"], "sample_id": sample, "variant": variant,
              "started_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(status_path, status)
    try:
        status.update({
            "input_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
            "config": {"path": str(config_path), "sha256": sha256(config_path)},
            "simulation_success": {"path": str(success_path), "sha256": sha256(success_path)},
            "isotope_map": {"path": str(isotope_map), "sha256": sha256(isotope_map)},
            "software": {
                "driver": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))},
                "reacnet_entry": {"path": str(ROOT / "scripts/run_reacnet.py"), "sha256": sha256(ROOT / "scripts/run_reacnet.py")},
                "view_preparer": {"path": str(ROOT / "scripts/prepare_isotope_reacnet_view.py"), "sha256": sha256(ROOT / "scripts/prepare_isotope_reacnet_view.py")},
            },
            "claim_boundary": config["claim_boundary"]})
        atomic_json(status_path, status)
        view_input = {"schema": "pap-h2.isotope-reacnet-view-input/v1", "sample_id": sample,
                      "chemical_material": config["chemical_material"], "trajectory": str(trajectory),
                      "trajectory_sha256": success["trajectory"]["sha256"], "isotope_map": str(isotope_map),
                      "isotope_map_sha256": sha256(isotope_map), "isotope_type": 7, "hydrogen_type": 1,
                      "expected_atoms": config["expected_atoms"], "expected_frames": config["expected_frames"]}
        view_input_path = input_root / "view_input.json"
        view_input_path.write_text(json.dumps(view_input, indent=2) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        env.pop("PYTHONPATH", None)
        command = [config["preparer_python"], str(ROOT / "scripts/prepare_isotope_reacnet_view.py"),
                   "--input-manifest", str(view_input_path), "--output-root", str(view_root)]
        progress(f"preparing normalized view: {record['record_id']}")
        with (input_root / "view.log").open("x", encoding="utf-8") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=int(config["timeout_seconds_per_record"]), check=True)
        csv_path = input_root / "reacnet_input.csv"
        fields = ["campaign", "model", "variant", "material", "sample_id", "temperature_K", "seed", "trajectory", "expected_frames"]
        with csv_path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerow({"campaign": "heating", "model": config["model"], "variant": variant,
                "material": config["chemical_material"], "sample_id": sample,
                "temperature_K": record["temperature_K"], "seed": record["seed"],
                "trajectory": str(view_root / "canonical_h.lammpstrj"), "expected_frames": config["expected_frames"]})
        command = [config["reacnet_python"], str(ROOT / "scripts/run_reacnet.py"),
                   "--input-manifest", str(csv_path), "--output-dir", str(run_root),
                   "--structures-manifest", config["canonical_structures_manifest"],
                   "--executable", config["reacnet_executable"], "--items", "reactions",
                   "--nproc", str(config["reacnet_processes"]), "--stepinterval", str(config["stepinterval"]),
                   "--ase-cutoff-mult", str(config["ase_cutoff_mult"]),
                   "--ase-pair-cutoffs", config["ase_pair_cutoffs"], "--reaction-event"]
        source_runtime = Path(config["reacnet_source_runtime"]).resolve()
        source_manifest = source_runtime / "RUNTIME.json"
        source_info = json.loads(source_manifest.read_text(encoding="utf-8"))
        if source_info.get("commit") != config["reacnet_source_commit"]:
            raise ValueError("ReacNet source revision does not match the configured baseline")
        tree_hash = source_tree_sha256(source_runtime)
        if tree_hash != config["reacnet_source_tree_sha256"]:
            raise ValueError("ReacNet source files changed from the configured baseline")
        env["PYTHONPATH"] = str(source_runtime)
        probe = subprocess.check_output([config["reacnet_python"], "-c",
            "import json,reacnetgenerator;print(json.dumps({'path':reacnetgenerator.__file__,'version':reacnetgenerator.__version__}))"],
            env=env, text=True, timeout=60)
        module = json.loads(probe)
        if not Path(module["path"]).resolve().is_relative_to(source_runtime):
            raise ValueError("ReacNet import did not resolve to the configured baseline source")
        baseline_gate = Path(config["baseline_event_preflight_success"])
        gate = json.loads(baseline_gate.read_text(encoding="utf-8"))
        if gate.get("status") != "passed" or gate.get("baseline_species_match") is not True:
            raise ValueError("baseline-version event preflight has not passed")
        status["reacnet_source"] = {"repository": config["reacnet_source_repository"],
            "runtime": str(source_runtime), "commit": config["reacnet_source_commit"],
            "runtime_manifest_sha256": sha256(source_manifest), "source_tree_sha256": tree_hash,
            "module": module,
            "baseline_event_preflight": {"path": str(baseline_gate), "sha256": sha256(baseline_gate)}}
        atomic_json(status_path, status)
        progress(f"running ReacNet: {record['record_id']}")
        with (input_root / "reacnet_driver.log").open("x", encoding="utf-8") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=int(config["timeout_seconds_per_record"]), check=True)
        if source_tree_sha256(source_runtime) != tree_hash:
            raise ValueError("ReacNet source changed while processing the trajectory")
        manifest_file = run_root / "run_manifest.json"
        run_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if len(run_manifest.get("records", [])) != 1:
            raise ValueError("single-record ReacNet manifest has wrong record count")
        entry = run_manifest["records"][0]
        sidecars = {}
        for role in ("species", "reactions", "route", "moname", "reactionevent"):
            info = entry["sidecars"][role]
            path = Path(info["path"])
            path = path if path.is_absolute() else run_root / path
            if sha256(path) != info["sha256"]:
                raise ValueError(f"sidecar hash mismatch: {role}")
            sidecars[role] = {"path": str(path), "sha256": info["sha256"]}
        with Path(sidecars["species"]["path"]).open(encoding="utf-8", errors="replace") as f:
            species_frames = sum(1 for line in f if line.strip())
        with Path(sidecars["route"]["path"]).open(encoding="utf-8", errors="replace") as f:
            route_atoms = sum(1 for line in f if line.startswith("Atom "))
        if species_frames != int(config["expected_frames"]) or route_atoms != int(config["expected_atoms"]):
            raise ValueError(f"incomplete ReacNet coverage: {species_frames} frames, {route_atoms} atoms")
        status.update({"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "view_manifest": {"path": str(view_root / "view_manifest.json"),
                                         "sha256": sha256(view_root / "view_manifest.json")},
                       "trajectory": {"path": str(view_root / "canonical_h.lammpstrj"),
                                      "sha256": sha256(view_root / "canonical_h.lammpstrj")},
                       "reacnet_manifest": {"path": str(manifest_file), "sha256": sha256(manifest_file)},
                       "sidecars": sidecars, "species_frames": species_frames, "route_atoms": route_atoms})
        atomic_json(status_path, status)
        atomic_json(input_root / "SUCCESS.json", status)
    except Exception as exc:
        status.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                       "finished_utc": datetime.now(timezone.utc).isoformat()})
        atomic_json(status_path, status)
        raise
    progress(f"completed ReacNet: {record['record_id']}")


def aggregate(records, config, sample, manifest_path, config_path):
    variant = config["samples"][sample]
    variant_root = Path(config["runtime_model_root"]).resolve() / variant
    selected = [r for r in records if r["sample_id"] == sample]
    if not selected:
        raise ValueError("no records for sample")
    output = variant_root / "analysis_input_manifest.json"
    if output.exists() or output.is_symlink():
        raise FileExistsError("analysis input already exists; preserve it and inspect before retry")
    entries = []
    receipts = []
    for record in selected:
        receipt_path = variant_root / "inputs" / record_key(record) / "SUCCESS.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("status") != "complete" or receipt.get("record_id") != record["record_id"]:
            raise ValueError(f"incomplete ReacNet record: {record['record_id']}")
        for item in (receipt["trajectory"], *receipt["sidecars"].values()):
            if sha256(item["path"]) != item["sha256"]:
                raise ValueError(f"analysis input changed after processing: {item['path']}")
        entries.append({"campaign": "heating", "model": config["model"], "variant": variant,
                        "material": config["chemical_material"], "sample_id": sample,
                        "temperature_K": record["temperature_K"], "seed": record["seed"],
                        "trajectory": receipt["trajectory"]["path"],
                        "isotope_map": receipt["isotope_map"],
                        "sidecars": {k: v["path"] for k, v in receipt["sidecars"].items()}})
        receipts.append({"path": str(receipt_path), "sha256": sha256(receipt_path)})
    payload = {"schema": "pap-h2.isotope-heating-analysis-input/v1", "campaign": "heating",
               "model": config["model"], "variant": variant, "sample_id": sample,
               "parameters": {"stepinterval": config["stepinterval"], "frame_fs": config["frame_fs"],
                              "ase_cutoff_mult": config["ase_cutoff_mult"]},
               "source_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
               "config": {"path": str(config_path), "sha256": sha256(config_path)},
               "record_receipts": receipts, "claim_boundary": config["claim_boundary"], "records": entries}
    with output.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(json.dumps({"analysis_manifest": str(output), "records": len(entries)}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-manifest", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record-id")
    mode.add_argument("--aggregate-sample")
    p.add_argument("--verify-existing", action="store_true",
                   help="verify a completed record without rewriting any of its artifacts")
    args = p.parse_args()
    manifest_path, config_path = args.input_manifest.resolve(), args.config.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pap-h2.isotope-heating-input/v1" or config.get("schema") != "pap-h2.isotope-reacnet-config/v1":
        raise ValueError("unsupported isotope processing manifest/config")
    if manifest["model"] != config["model"] or manifest["chemical_material"] != config["chemical_material"]:
        raise ValueError("model or chemical material mismatch")
    if args.record_id:
        matches = [r for r in manifest["records"] if r["record_id"] == args.record_id]
        if len(matches) != 1:
            raise ValueError("record ID must occur exactly once")
        if args.verify_existing:
            print(json.dumps(verify_existing(matches[0], config), indent=2))
        else:
            process(matches[0], config, manifest_path, config_path)
    else:
        if args.verify_existing:
            raise ValueError("--verify-existing requires --record-id")
        aggregate(manifest["records"], config, args.aggregate_sample, manifest_path, config_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
