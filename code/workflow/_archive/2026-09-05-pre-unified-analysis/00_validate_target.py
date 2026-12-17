#!/usr/bin/env python3
"""Validate one campaign/model/variant target before analysis or rendering."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PRODUCTS_DIR = Path(__file__).resolve().parent
if str(PRODUCTS_DIR) not in sys.path:
    sys.path.insert(0, str(PRODUCTS_DIR))

from common import (  # noqa: E402
    Target,
    atomic_write_json,
    resolve_target,
    run_directory,
    sha256_file,
)


BAD_PATTERNS = (
    "ERROR:",
    "Lost atoms",
    "Non-numeric",
    "Segmentation fault",
    "terminate called",
)
NONFINITE_TOKEN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?:nan|[+-]?inf)(?![A-Za-z0-9_])", re.I
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default="configs/figure_products.yaml")
    parser.add_argument("--campaign", required=True, choices=("heating", "npt300"))
    parser.add_argument("--model")
    parser.add_argument("--variant")
    parser.add_argument("--materials", nargs="+")
    parser.add_argument("--temperatures", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--require-analysis", action="store_true")
    parser.add_argument("--output")
    return parser.parse_args(argv)


def audit_lammps_log(path: Path, expected_final_step: int) -> dict[str, Any]:
    if not path.is_file():
        return {
            "accepted": False,
            "failures": ["missing LAMMPS log"],
            "final_step_seen": False,
            "normal_termination": False,
            "finite_thermo_rows": 0,
        }
    text = path.read_text(encoding="utf-8", errors="replace")
    failures = [pattern for pattern in BAD_PATTERNS if pattern.lower() in text.lower()]
    if NONFINITE_TOKEN_PATTERN.search(text):
        failures.append("non-finite token")
    steps: list[int] = []
    for line in text.splitlines():
        fields = line.split()
        if not fields or not re.fullmatch(r"\d+", fields[0]):
            continue
        try:
            values = [float(value) for value in fields]
        except ValueError:
            continue
        if all(math.isfinite(value) for value in values):
            steps.append(int(values[0]))
    final_step_seen = expected_final_step in steps
    normal_termination = "Total wall time:" in text
    if not final_step_seen:
        failures.append(f"missing final step {expected_final_step}")
    if not normal_termination:
        failures.append("missing normal LAMMPS termination")
    return {
        "accepted": not failures,
        "failures": sorted(set(failures)),
        "final_step_seen": final_step_seen,
        "normal_termination": normal_termination,
        "finite_thermo_rows": len(steps),
    }


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def source_model_hashes(target: Target) -> set[str]:
    manifest = load_json(target.model_manifest) if target.model_manifest.suffix == ".json" else None
    if manifest is None:
        import yaml

        manifest = yaml.safe_load(target.model_manifest.read_text(encoding="utf-8"))
    if target.model_config["mode"] == "single-model":
        record = manifest.get("compressed_model")
        if record:
            return {str(record["sha256"])}
        models = manifest.get("models", {})
        if isinstance(models, dict):
            return {
                str(item["sha256"])
                for item in models.values()
                if item.get("status") == "enabled" and item.get("sha256")
            }
    return {str(item["sha256"]) for item in manifest.get("models", [])}


def validate_model_provenance(
    target: Target,
    run: Path,
    input_manifest: dict[str, Any],
) -> list[str]:
    failures: list[str] = []
    mode = target.model_config["mode"]
    expected_hashes = source_model_hashes(target)
    if mode == "single-model":
        actual_hash = input_manifest.get("model_sha256")
        if actual_hash not in expected_hashes:
            failures.append("single-model SHA-256 does not match model manifest")
        return failures

    expected_prefix = str(target.model_config["artifact_prefix"])
    models = input_manifest.get("models")
    if not isinstance(models, list) or len(models) != 4:
        failures.append("ensemble input manifest must contain four models")
        return failures
    if input_manifest.get("model_id") != target.model:
        failures.append(
            f"input manifest model_id={input_manifest.get('model_id')!r}; "
            f"expected {target.model!r}"
        )
    actual_paths = []
    for item in models:
        path = Path(str(item.get("path", "")))
        actual_paths.append(path)
        if not path.name.startswith(expected_prefix) or path.suffix != ".pt2":
            failures.append(f"unexpected ensemble artifact: {path.name}")
            continue
        if not path.is_file():
            failures.append(f"missing ensemble artifact: {path}")
        elif item.get("sha256") != sha256_file(path):
            failures.append(f"ensemble artifact SHA-256 mismatch: {path.name}")
    relative = input_manifest.get("model_devi_relative_force_level_eV_per_A")
    if relative != 1.0:
        failures.append(f"relative force level is {relative!r}; expected 1.0")
    deviation = run / "model_devi.out"
    if not deviation.is_file() or deviation.stat().st_size == 0:
        failures.append("missing model_devi.out")
    return failures


def validate_analysis_files(target: Target, run: Path) -> list[str]:
    if target.campaign != "heating":
        return []
    name = str(target.variant_config["analysis_trajectory_name"])
    analysis_dump = run / name
    failures = []
    if not analysis_dump.is_file():
        failures.append(f"missing analysis trajectory: {name}")
    for suffix in target.variant_config.get("required_suffixes", []):
        path = run / f"{name}{suffix}"
        if not path.is_file() or path.stat().st_size == 0:
            failures.append(f"missing analysis file: {path.name}")
    return failures


def validate_run(
    target: Target,
    material: str,
    seed: int,
    temperature: int | None,
    require_analysis: bool,
) -> dict[str, Any]:
    run = run_directory(target, material, seed, temperature)
    failures: list[str] = []
    input_path = run / "input_manifest.json"
    input_manifest: dict[str, Any] = {}
    if not input_path.is_file():
        failures.append("missing input_manifest.json")
    else:
        try:
            input_manifest = load_json(input_path)
        except (ValueError, json.JSONDecodeError) as error:
            failures.append(f"invalid input_manifest.json: {error}")
    log_name = str(target.campaign_config["log_name"])
    log_path = run / log_name
    audit = audit_lammps_log(
        log_path, int(target.campaign_config["expected_final_step"])
    )
    failures.extend(audit["failures"])
    trajectory = run / str(target.campaign_config["trajectory_name"])
    if not trajectory.is_file() or trajectory.stat().st_size == 0:
        failures.append(f"missing trajectory: {trajectory.name}")
    if input_manifest:
        expected_material = input_manifest.get("material")
        if expected_material != material:
            failures.append(
                f"input material={expected_material!r}; expected {material!r}"
            )
        expected_seed = input_manifest.get("seed")
        if int(expected_seed) != seed:
            failures.append(f"input seed={expected_seed!r}; expected {seed}")
        failures.extend(validate_model_provenance(target, run, input_manifest))
    if require_analysis:
        failures.extend(validate_analysis_files(target, run))
    status_path = run / "run_status.json"
    reported_status = None
    if status_path.is_file():
        try:
            reported_status = load_json(status_path).get("status")
        except (ValueError, json.JSONDecodeError):
            reported_status = "invalid"
    accepted = not failures
    return {
        "campaign": target.campaign,
        "model": target.model,
        "variant": target.variant,
        "material": material,
        "temperature_K": 300 if target.campaign == "npt300" else temperature,
        "seed": seed,
        "run_directory": str(run.resolve()),
        "accepted": accepted,
        "failures": sorted(set(failures)),
        "reported_status": reported_status,
        "log_audit": audit,
        "input_manifest": str(input_path.resolve()),
        "trajectory": str(trajectory.resolve()),
    }


def validate_target(
    target: Target,
    materials: list[str] | None = None,
    temperatures: list[int] | None = None,
    seeds: list[int] | None = None,
    require_analysis: bool = False,
) -> dict[str, Any]:
    chosen_materials = materials or list(target.materials)
    chosen_temperatures = temperatures or list(target.temperatures)
    chosen_seeds = seeds or list(target.seeds)
    runs = []
    for material in chosen_materials:
        for temperature in chosen_temperatures:
            for seed in chosen_seeds:
                runs.append(
                    validate_run(
                        target,
                        material,
                        seed,
                        None if target.campaign == "npt300" else temperature,
                        require_analysis,
                    )
                )
    accepted = sum(record["accepted"] for record in runs)
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target": {
            "campaign": target.campaign,
            "model": target.model,
            "variant": target.variant,
            "runtime_root": str(target.runtime_root),
            "results_root": str(target.results_root),
            "figures_root": str(target.figures_root),
            "model_manifest": str(target.model_manifest),
            "model_manifest_sha256": sha256_file(target.model_manifest),
        },
        "accepted": accepted == len(runs),
        "summary": {
            "expected_runs": len(runs),
            "accepted_runs": accepted,
            "rejected_runs": len(runs) - accepted,
        },
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    root = Path(args.root).resolve()
    config = Path(args.config)
    if not config.is_absolute():
        config = root / config
    target = resolve_target(root, config, args.campaign, args.model, args.variant)
    inventory = validate_target(
        target,
        args.materials,
        args.temperatures,
        args.seeds,
        args.require_analysis,
    )
    output = (
        Path(args.output)
        if args.output
        else target.results_root / "input_inventory.json"
    )
    if not output.is_absolute():
        output = root / output
    atomic_write_json(output, inventory)
    summary = inventory["summary"]
    print(
        f"accepted {summary['accepted_runs']}/{summary['expected_runs']} runs; "
        f"inventory={output}"
    )
    if not inventory["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
