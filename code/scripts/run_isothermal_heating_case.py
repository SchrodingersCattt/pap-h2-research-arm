#!/usr/bin/env python3
"""Run one explicitly manifested heating trajectory without overwriting prior work."""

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
import time

ROOT = Path(__file__).resolve().parents[1]
RENDERER = ROOT / "scripts/render_lammps_input_model_devi.py"
VALIDATOR = ROOT / "scripts/validate_lammps_log.py"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def validate_manifest(path: Path, seed: int) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["schema"] != "pap-h2.isothermal-heating/v1" or config["campaign"] != "heating":
        raise ValueError("unsupported heating manifest")
    if seed not in config["seeds"] or len(config["seeds"]) != len(set(config["seeds"])):
        raise ValueError("seed is not uniquely declared in the input manifest")
    if config["timestep_fs"] != 0.1 or config["npt_steps"] != 100000:
        raise ValueError("renderer supports the declared 0.1 fs / 100000-step NPT protocol only")
    if config["dump_interval_steps"] != 100 or config["production_steps"] % 100:
        raise ValueError("renderer requires output every 100 steps and a divisible run length")
    if config["expected_frames"] != config["production_steps"] // 100 + 1:
        raise ValueError("expected frame count disagrees with production steps")
    if len(config["models"]) != 4:
        raise ValueError("this experiment requires exactly four declared models")
    if Path(config["runtime_root"]).resolve() != (ROOT / "runtime/heating" / config["model"] / config["variant"]).resolve():
        raise ValueError("runtime root does not match the model/variant contract")
    for key in ("python", "lammps", "environment_root"):
        if not Path(config[key]).exists():
            raise FileNotFoundError(config[key])
    items = [
        (config["structure_manifest"], config["structure_manifest_sha256"]),
        (config["lammps_data"], config["lammps_data_sha256"]),
        *((entry["path"], entry["sha256"]) for entry in config["models"]),
    ]
    for filename, expected in items:
        file = Path(filename)
        if not file.is_file() or sha256(file) != expected:
            raise ValueError(f"missing or mismatched input: {file}")
    return config


def inspect_dump(path: Path, expected_atoms: int, interval: int) -> dict:
    """Hash the dump and verify every frame header and timestep in one pass."""
    pattern = re.compile(rb"ITEM: (TIMESTEP|NUMBER OF ATOMS)\r?\n(\d+)\r?\n")
    digest = hashlib.sha256()
    carry = b""
    steps = 0
    atoms = 0
    previous = None
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
            data = carry + block
            for match in pattern.finditer(data):
                if match.end() <= len(carry):
                    continue
                value = int(match.group(2))
                if match.group(1) == b"TIMESTEP":
                    if (previous is None and value != 0) or (previous is not None and value != previous + interval):
                        raise ValueError(f"unexpected trajectory timestep after {previous}: {value}")
                    previous = value
                    steps += 1
                else:
                    if value != expected_atoms:
                        raise ValueError(f"unexpected frame atom count: {value}")
                    atoms += 1
            carry = data[-128:]
    if steps != atoms:
        raise ValueError(f"trajectory frame and atom-header counts differ: {steps}, {atoms}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest(),
            "frames": steps, "last_timestep": previous, "atoms_per_frame": expected_atoms}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    manifest = args.input_manifest.resolve()
    config = validate_manifest(manifest, args.seed)
    output = Path(config["runtime_root"]) / config["material"] / f"T{config['temperature_K']}" / f"seed-{args.seed}"
    if args.check:
        if output.exists():
            raise FileExistsError(f"refusing to overwrite an existing case: {output}")
        print(json.dumps({"status": "ready", "seed": args.seed, "output": str(output),
                          "manifest_sha256": sha256(manifest)}, indent=2))
        return 0

    # Atomic directory creation prevents duplicate workers from sharing outputs.
    output.mkdir(parents=True, exist_ok=False)
    status = {"schema": "pap-h2.isothermal-heating-run/v1", "state": "running", "seed": args.seed,
              "material": config["material"], "temperature_K": config["temperature_K"],
              "variant": config["variant"], "started_utc": utcnow(), "manifest": str(manifest),
              "manifest_sha256": sha256(manifest), "runner_sha256": sha256(Path(__file__)),
              "renderer_sha256": sha256(RENDERER), "validator_sha256": sha256(VALIDATOR)}
    status_path = output / "run_status.json"
    write_json(status_path, status)
    start = time.monotonic()
    environment = dict(os.environ)
    env_root = Path(config["environment_root"])
    environment.update({"OMP_NUM_THREADS": "1", "DP_INTRA_OP_PARALLELISM_THREADS": "1",
                        "DP_INTER_OP_PARALLELISM_THREADS": "1", "DP_INTERFACE_PREC": "high",
                        "DP_CUDA_INFER": "2", "DP_AMP_INFER": "0", "DP_TF32_INFER": "0",
                        "CUDA_VISIBLE_DEVICES": "0"})
    environment.pop("PYTHONPATH", None)
    environment["LD_LIBRARY_PATH"] = ":".join([str(env_root / "kokkos/a800/lib"), str(env_root / "lib"),
        str(env_root / "lib/python3.12/site-packages/torch/lib"), environment.get("LD_LIBRARY_PATH", "")])
    try:
        command = [config["python"], str(RENDERER), "--manifest", config["structure_manifest"],
            "--model-id", config["model"], "--material", config["material"],
            "--temperature", str(config["temperature_K"]), "--seed", str(args.seed),
            "--data", config["lammps_data"], "--models", *[entry["path"] for entry in config["models"]],
            "--out-freq", str(config["model_deviation_interval_steps"]),
            "--relative", str(config["model_deviation_relative_level_eV_per_A"]),
            "--production-steps", str(config["production_steps"]), "--output", str(output / "in.lmp")]
        status["render_command"] = command
        subprocess.run(command, check=True, cwd=ROOT, env=environment)
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             text=True, capture_output=True, check=False)
        status["gpu_inventory"] = gpu.stdout.strip()
        status["lammps_command"] = [config["lammps"], "-in", "in.lmp"]
        write_json(status_path, status)
        with (output / "lammps.stdout.log").open("w", encoding="utf-8") as log:
            subprocess.run(status["lammps_command"], check=True, cwd=output, env=environment,
                           stdout=log, stderr=subprocess.STDOUT)
        subprocess.run([config["python"], str(VALIDATOR), "--log", str(output / "log.lammps"),
                        "--expected-final-step", str(config["production_steps"]),
                        "--summary", str(output / "validation.json")], check=True, cwd=ROOT, env=environment)
        dump = inspect_dump(output / "dump_nvt_freq-100.lammpstrj", config["expected_atoms"], config["dump_interval_steps"])
        if dump["frames"] != config["expected_frames"] or dump["last_timestep"] != config["production_steps"]:
            raise ValueError(f"trajectory length does not match the manifest: {dump}")
        status.update({"state": "complete", "finished_utc": utcnow(),
                       "elapsed_seconds": round(time.monotonic() - start, 2), "trajectory": dump,
                       "input_sha256": sha256(output / "in.lmp"), "log_sha256": sha256(output / "log.lammps"),
                       "npt_dump_sha256": sha256(output / "dump_npt_freq-1000.lammpstrj")})
        write_json(status_path, status)
        write_json(output / "SUCCESS.json", status)
    except BaseException as error:
        status.update({"state": "failed", "finished_utc": utcnow(), "error": repr(error),
                       "elapsed_seconds": round(time.monotonic() - start, 2)})
        write_json(status_path, status)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
