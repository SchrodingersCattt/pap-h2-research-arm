#!/usr/bin/env python3
"""Prepare isolated portable GPU job inputs from an explicit heating manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_isothermal_heating_case import validate_manifest

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_or_link(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--preflight-job-id", type=int, required=True)
    parser.add_argument("--lammps-binary-sha256", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--machine", required=True)
    args = parser.parse_args()
    source = args.input_manifest.resolve()
    config = json.loads(source.read_text(encoding="utf-8"))
    for seed in config["seeds"]:
        validate_manifest(source, seed)
    output = args.output_root.resolve()
    if output != (Path(config["runtime_root"]) / "_bohrium_production").resolve():
        raise ValueError("portable jobs must use their own manifested runtime root")
    output.mkdir(parents=True, exist_ok=False)
    environment = {"OMP_NUM_THREADS": "1", "DP_INTRA_OP_PARALLELISM_THREADS": "1",
                   "DP_INTER_OP_PARALLELISM_THREADS": "1", "DP_INTERFACE_PREC": "high",
                   "DP_CUDA_INFER": "2", "DP_AMP_INFER": "0", "DP_TF32_INFER": "0",
                   "CUDA_VISIBLE_DEVICES": "0"}
    records = []
    for seed in config["seeds"]:
        job = output / f"seed-{seed}"
        job.mkdir()
        input_dir = job / "input"
        input_dir.mkdir()
        copy_or_link(Path(config["lammps_data"]), input_dir / "conf.lmp")
        for i, entry in enumerate(config["models"]):
            copy_or_link(Path(entry["path"]), input_dir / f"model_{i}.pt2")
        for filename in ("run_isothermal_heating_case.py", "run_isothermal_heating_portable.py", "validate_lammps_log.py"):
            shutil.copy2(ROOT / "scripts" / filename, input_dir / filename)
        command = [config["python"], str(ROOT / "scripts/render_lammps_input_model_devi.py"),
            "--manifest", config["structure_manifest"], "--model-id", config["model"],
            "--material", config["material"], "--temperature", str(config["temperature_K"]),
            "--seed", str(seed), "--data", config["lammps_data"], "--models",
            *[entry["path"] for entry in config["models"]], "--out-freq",
            str(config["model_deviation_interval_steps"]), "--relative",
            str(config["model_deviation_relative_level_eV_per_A"]), "--production-steps",
            str(config["production_steps"]), "--output", str(input_dir / "in.lmp")]
        subprocess.run(command, cwd=ROOT, check=True)
        generated = (input_dir / "in.lmp").read_text(encoding="utf-8")
        baseline = (ROOT / "runtime/heating/ft_iter7/PAP-H2/T1666/seed-26083101/in.lmp").read_text(encoding="utf-8")
        expected = (baseline.replace("variable target_temp equal 1666", f"variable target_temp equal {config['temperature_K']}")
                    .replace("variable random_seed equal 26083101", f"variable random_seed equal {seed}")
                    .replace("run 1000000\n", f"run {config['production_steps']}\n"))
        if generated != expected:
            raise ValueError(f"rendered seed {seed} changes the baseline protocol beyond the declared parameters")
        portable = generated.replace(config["lammps_data"], "conf.lmp")
        for i, entry in enumerate(config["models"]):
            portable = portable.replace(entry["path"], f"model_{i}.pt2")
        (input_dir / "in.lmp").write_text(portable, encoding="utf-8")
        provenance = json.loads((input_dir / "input_manifest.json").read_text(encoding="utf-8"))
        provenance.update({"source_manifest": str(source), "source_manifest_sha256": sha256(source),
                           "portable_job_input_sha256": sha256(input_dir / "in.lmp"),
                           "preflight_job_id": args.preflight_job_id})
        (input_dir / "input_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        exports = " ".join(f"{key}={value}" for key, value in environment.items())
        (input_dir / "run.sh").write_text(
            "#!/bin/bash\nset -euo pipefail\nexec > >(tee entrypoint.log) 2>&1\n"
            f"export {exports}\npython run_isothermal_heating_portable.py --input-manifest job_manifest.json\n",
            encoding="utf-8")
        names = ["conf.lmp", "in.lmp", "input_manifest.json", "run.sh", "run_isothermal_heating_case.py",
                 "run_isothermal_heating_portable.py", "validate_lammps_log.py", *[f"model_{i}.pt2" for i in range(4)]]
        manifest = {"schema": "pap-h2.portable-isothermal-heating/v1", "material": config["material"],
                    "model": config["model"], "variant": config["variant"], "seed": seed,
                    "temperature_K": config["temperature_K"], "production_steps": config["production_steps"],
                    "dump_interval_steps": config["dump_interval_steps"], "expected_atoms": config["expected_atoms"],
                    "expected_frames": config["expected_frames"], "environment": environment,
                    "deepmd_version": "3.2.0", "torch_version": "2.11.0+cu126",
                    "deepmd_source_commit": "8cfd46e3", "expected_gpu": "NVIDIA GeForce RTX 4090",
                    "expected_lammps_binary_sha256": args.lammps_binary_sha256,
                    "inputs": [{"path": name, "sha256": sha256(input_dir / name)} for name in names]}
        (input_dir / "job_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        records.append({"seed": seed, "input_dir": str(input_dir),
                        "job_manifest_sha256": sha256(input_dir / "job_manifest.json"),
                        "input_sha256": sha256(input_dir / "in.lmp")})
    result = {"schema": "pap-h2.portable-isothermal-preparation/v1", "source_manifest": str(source),
              "source_manifest_sha256": sha256(source), "preflight_job_id": args.preflight_job_id,
              "image": args.image, "machine": args.machine,
              "lammps_binary_sha256": args.lammps_binary_sha256, "records": records}
    (output / "preparation_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
