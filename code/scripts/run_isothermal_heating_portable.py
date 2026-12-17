#!/usr/bin/env python3
"""Run one self-contained manifested isothermal trajectory in a GPU job."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_isothermal_heating_case import inspect_dump


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path: Path, value: dict) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.input_manifest.resolve()
    os.chdir(manifest.parent)
    config = json.loads(manifest.read_text(encoding="utf-8"))
    if config["schema"] != "pap-h2.portable-isothermal-heating/v1":
        raise ValueError("unsupported job manifest")
    status_path = Path("run_status.json")
    descriptor = os.open(status_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump({"state": "starting", "started_utc": now()}, stream)
    started = time.monotonic()
    status = {"schema": "pap-h2.portable-isothermal-heating-run/v1", "state": "running",
              "started_utc": now(), "seed": config["seed"], "material": config["material"],
              "temperature_K": config["temperature_K"], "manifest_sha256": sha256(manifest)}
    try:
        import deepmd
        import torch

        if str(deepmd.__version__) != config["deepmd_version"] or str(torch.__version__) != config["torch_version"]:
            raise ValueError(f"unexpected software versions: deepmd {deepmd.__version__}, torch {torch.__version__}")
        for entry in config["inputs"]:
            path = Path(entry["path"])
            if not path.is_file() or sha256(path) != entry["sha256"]:
                raise ValueError(f"input hash mismatch: {path}")
        lammps = shutil.which("lmp")
        if not lammps:
            raise FileNotFoundError("LAMMPS executable lmp is missing")
        if sha256(Path(lammps)) != config["expected_lammps_binary_sha256"]:
            raise ValueError("LAMMPS binary does not match the verified GPU preflight")
        environment = dict(os.environ)
        environment.update(config["environment"])
        environment.pop("PYTHONPATH", None)
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             text=True, capture_output=True, check=True, env=environment).stdout.strip()
        if config["expected_gpu"] not in gpu:
            raise ValueError(f"GPU does not match the validated preflight: {gpu}")
        status.update({"lammps_binary": lammps, "lammps_binary_sha256": sha256(Path(lammps)),
                       "gpu_inventory": gpu,
                       "deepmd_version": str(deepmd.__version__), "torch_version": str(torch.__version__),
                       "environment": config["environment"], "lammps_command": [lammps, "-in", "in.lmp"]})
        save(status_path, status)
        with Path("lammps.stdout.log").open("w", encoding="utf-8") as log:
            subprocess.run(status["lammps_command"], check=True, env=environment, stdout=log, stderr=subprocess.STDOUT)
        subprocess.run([sys.executable, "validate_lammps_log.py", "--log", "log.lammps",
                        "--expected-final-step", str(config["production_steps"]), "--summary", "validation.json"], check=True)
        lammps_output = Path("lammps.stdout.log").read_text(encoding="utf-8", errors="replace")
        if f"source commit:      {config['deepmd_source_commit']}" not in lammps_output:
            raise ValueError("LAMMPS DeePMD source commit differs from the validated production implementation")
        trajectory = inspect_dump(Path("dump_nvt_freq-100.lammpstrj"), config["expected_atoms"], config["dump_interval_steps"])
        if trajectory["frames"] != config["expected_frames"] or trajectory["last_timestep"] != config["production_steps"]:
            raise ValueError("trajectory does not have the declared number of frames and steps")
        output_names = ["in.lmp", "input_manifest.json", "log.lammps", "lammps.stdout.log", "validation.json",
                        "model_devi.out", "dump_npt_freq-1000.lammpstrj"]
        empty = [name for name in output_names if not Path(name).is_file() or Path(name).stat().st_size == 0]
        if empty:
            raise ValueError(f"missing or empty required production output: {empty}")
        outputs = {name: {"bytes": Path(name).stat().st_size, "sha256": sha256(Path(name))} for name in output_names}
        outputs["dump_nvt_freq-100.lammpstrj"] = {key: trajectory[key] for key in ("bytes", "sha256", "frames", "last_timestep")}
        status.update({"state": "complete", "finished_utc": now(),
                       "elapsed_seconds": round(time.monotonic() - started, 2), "outputs": outputs})
        save(status_path, status)
        save(Path("SUCCESS.json"), status)
    except BaseException as error:
        status.update({"state": "failed", "finished_utc": now(), "error": repr(error),
                       "elapsed_seconds": round(time.monotonic() - started, 2)})
        save(status_path, status)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
