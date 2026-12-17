#!/usr/bin/env python3
"""Recover one missing ft_iter7 heating seed from a verified deployed ensemble.

This workflow reuses four already frozen/compressed deployment artifacts from a
completed seed. It does not repeat the nondeterministic AOTInductor export that
caused the original two seed failures. All scientific inputs remain explicit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def absolute(value: str, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"{label} must be absolute: {value}")
    return path


def build_environment(env_root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    torch_lib = env_root / "lib/python3.12/site-packages/torch/lib"
    environment.update(
        {
            "PATH": f"{env_root / 'bin'}:{environment.get('PATH', '')}",
            "LD_LIBRARY_PATH": ":".join(
                [
                    str(env_root / "kokkos/a800/lib"),
                    str(env_root / "lib"),
                    str(torch_lib),
                    environment.get("LD_LIBRARY_PATH", ""),
                ]
            ).rstrip(":"),
            "OMP_NUM_THREADS": "1",
            "DP_INTRA_OP_PARALLELISM_THREADS": "1",
            "DP_INTER_OP_PARALLELISM_THREADS": "1",
            "DP_INTERFACE_PREC": "high",
            "DP_CUDA_INFER": "2",
            "DP_AMP_INFER": "0",
            "DP_TF32_INFER": "0",
            "CUDA_VISIBLE_DEVICES": "0",
        }
    )
    environment.pop("PYTHONPATH", None)
    return environment


def aggregate_status(task_dir: Path, material: str, temperature: int, seeds: list[int]) -> dict[str, Any]:
    records = []
    for seed in seeds:
        status_path = task_dir / f"seed-{seed}" / "run_status.json"
        record = load_json(status_path) if status_path.is_file() else {
            "seed": seed,
            "status": "missing",
            "message": "No status file",
        }
        records.append(record)
    statuses = [record.get("status") for record in records]
    overall = "complete" if all(value == "complete" for value in statuses) else "failed"
    payload = {
        "material": material,
        "temperature_K": temperature,
        "status": overall,
        "seeds": records,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "recovery": "workflow/recover_ft_iter7_heating_seed.py",
    }
    atomic_json(task_dir / "task_status.json", payload)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--material", required=True, choices=("DAP-2", "PAP-H2", "PAP-2", "PAP-H4"))
    parser.add_argument("--temperature", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--source-deployment-dir", required=True)
    parser.add_argument("--structures-manifest", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--env-root", required=True)
    parser.add_argument("--lammps", required=True)
    parser.add_argument("--renderer", required=True)
    parser.add_argument("--validator", required=True)
    parser.add_argument("--out-freq", required=True, type=int)
    parser.add_argument("--relative", required=True, type=float)
    parser.add_argument("--expected-final-step", required=True, type=int)
    parser.add_argument("--campaign-seeds", required=True, type=int, nargs="+")
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = absolute(args.root, "root")
    source = absolute(args.source_deployment_dir, "source-deployment-dir")
    structures = absolute(args.structures_manifest, "structures-manifest")
    data = absolute(args.data, "data")
    output = absolute(args.output_dir, "output-dir")
    env_root = absolute(args.env_root, "env-root")
    lammps = absolute(args.lammps, "lammps")
    renderer = absolute(args.renderer, "renderer")
    validator = absolute(args.validator, "validator")
    python = env_root / "bin/python"

    for path in (root, source, structures, data, output, env_root, lammps, renderer, validator, python):
        if not path.exists():
            raise FileNotFoundError(path)

    target_status_path = output / "run_status.json"
    original_status = load_json(target_status_path)
    if original_status.get("status") != "failed":
        raise RuntimeError(f"Recovery requires failed target status, got {original_status.get('status')!r}")
    if int(original_status.get("seed")) != args.seed:
        raise RuntimeError("Target status seed does not match --seed")

    source_validation = load_json(source / "validation.json")
    if not source_validation.get("passed"):
        raise RuntimeError(f"Source deployment run is not validated: {source}")
    source_manifest_path = source / "input_manifest.json"
    source_manifest = load_json(source_manifest_path)
    if source_manifest.get("model_id") != args.model_id:
        raise RuntimeError("Source deployment model_id mismatch")
    if len(source_manifest.get("models", [])) != 4:
        raise RuntimeError("Source deployment does not contain four models")

    models = [source / f"compressed_iter7_{index}.pt2" for index in range(4)]
    model_records = []
    manifest_hashes = {Path(str(item["path"])).name: str(item["sha256"]) for item in source_manifest["models"]}
    for model in models:
        if not model.is_file() or model.stat().st_size == 0:
            raise FileNotFoundError(model)
        digest = sha256_file(model)
        if manifest_hashes.get(model.name) != digest:
            raise RuntimeError(f"Source deployment hash mismatch: {model}")
        model_records.append({"path": str(model), "sha256": digest})

    protected = [
        output / "log.lammps",
        output / "dump_nvt_freq-100.lammpstrj",
        output / "model_devi.out",
        output / "validation.json",
        output / "input_manifest.json",
    ]
    existing = [str(path) for path in protected if path.exists()]
    if existing:
        raise RuntimeError("Recovery target already contains production outputs: " + ", ".join(existing))

    plan = {
        "schema_version": 1,
        "status": "checked" if args.check else "running",
        "campaign": "heating",
        "model_id": args.model_id,
        "material": args.material,
        "temperature_K": args.temperature,
        "seed": args.seed,
        "output_dir": str(output),
        "source_deployment_dir": str(source),
        "source_input_manifest": str(source_manifest_path),
        "source_input_manifest_sha256": sha256_file(source_manifest_path),
        "models": model_records,
        "relative_force_level_eV_per_A": args.relative,
        "out_freq": args.out_freq,
        "expected_final_step": args.expected_final_step,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    if args.check:
        print(json.dumps(plan, indent=2))
        return

    original_copy = output / "run_status.original_failure.json"
    if not original_copy.exists():
        shutil.copy2(target_status_path, original_copy)
    atomic_json(output / "recovery_manifest.json", plan)
    atomic_json(
        target_status_path,
        {
            **original_status,
            "status": "running",
            "message": "Recovering failed seed with verified deployed iter7 ensemble",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "recovery_manifest": str(output / "recovery_manifest.json"),
        },
    )

    environment = build_environment(env_root)
    input_path = output / "in.recovery.lmp"
    render_command = [
        str(python), str(renderer),
        "--manifest", str(structures),
        "--model-id", args.model_id,
        "--material", args.material,
        "--temperature", str(args.temperature),
        "--seed", str(args.seed),
        "--data", str(data),
        "--models", *[str(model) for model in models],
        "--out-freq", str(args.out_freq),
        "--relative", str(args.relative),
        "--output", str(input_path),
    ]

    succeeded = False
    try:
        subprocess.run(render_command, env=environment, check=True)
        manifest = load_json(output / "input_manifest.json")
        manifest["recovery"] = plan
        atomic_json(output / "input_manifest.json", manifest)
        with (output / "lammps.recovery.stdout.log").open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                [str(lammps), "-in", input_path.name],
                cwd=output,
                env=environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode:
            raise RuntimeError(f"LAMMPS failed with return code {completed.returncode}")
        subprocess.run(
            [
                str(python), str(validator),
                "--log", str(output / "log.lammps"),
                "--expected-final-step", str(args.expected_final_step),
                "--summary", str(output / "validation.json"),
            ],
            env=environment,
            check=True,
        )
        finished = datetime.now(timezone.utc).isoformat()
        atomic_json(
            target_status_path,
            {
                "material": args.material,
                "temperature_K": args.temperature,
                "seed": args.seed,
                "status": "complete",
                "message": "Recovered with verified deployed iter7 ensemble",
                "lammps_returncode": 0,
                "created_at": original_status.get("created_at", finished),
                "updated_at": finished,
                "recovery_manifest": str(output / "recovery_manifest.json"),
            },
        )
        plan.update({"status": "complete", "completed_at": finished})
        atomic_json(output / "recovery_manifest.json", plan)
        succeeded = True
    except Exception as error:
        atomic_json(
            target_status_path,
            {
                "material": args.material,
                "temperature_K": args.temperature,
                "seed": args.seed,
                "status": "failed",
                "message": f"Recovery failed: {error}",
                "lammps_returncode": getattr(error, "returncode", 1),
                "created_at": original_status.get("created_at", datetime.now(timezone.utc).isoformat()),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "recovery_manifest": str(output / "recovery_manifest.json"),
            },
        )
        raise
    finally:
        aggregate = aggregate_status(
            output.parent, args.material, args.temperature, args.campaign_seeds
        )
        if succeeded and aggregate["status"] != "complete":
            raise RuntimeError(
                f"Recovered seed completed but campaign aggregate is {aggregate['status']}"
            )

    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
