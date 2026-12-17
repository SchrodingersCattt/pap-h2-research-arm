#!/usr/bin/env python3
"""MatterVis animation command construction and receipt helpers."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common import Target, atomic_write_json, material_slug, run_directory, sha256_file


def resolve_mat_vis(executable: str | None) -> str:
    candidate = executable or shutil.which("mat-vis")
    if not candidate:
        raise FileNotFoundError(
            "mat-vis is not on PATH; pass --mat-vis with the public CLI executable"
        )
    return str(Path(candidate).resolve())


def animation_source(
    target: Target,
    material: str,
    temperature: int | None,
    seed: int,
) -> Path:
    run = run_directory(target, material, seed, temperature)
    source = run / str(target.campaign_config["trajectory_name"])
    if not source.is_file():
        raise FileNotFoundError(source)
    return source


def animation_output(target: Target, material: str) -> Path:
    stem = target.products["animations"][material]
    return target.figures_root / "animations" / stem / f"{stem}.mp4"


def build_command(
    executable: str,
    source: Path,
    output: Path,
    animation: dict[str, Any],
    check: bool = False,
) -> list[str]:
    command = [
        executable,
        "render",
        str(source.resolve()),
        "-o",
        str(output.resolve()),
        "--backend",
        "cpu",
        "--json",
        "--style",
        "ball_stick",
        "--show-cell",
        "--orthogonal",
        "--frame-range",
        str(animation["frame_range"]),
        "--stride",
        str(animation["stride"]),
        "--fps",
        str(animation["fps"]),
        "--width",
        str(animation["width"]),
        "--height",
        str(animation["height"]),
        "--display-time",
        "ps",
        "--time-step",
        str(animation["timestep_fs"]),
        "--time-step-unit",
        "fs",
        "--dump-frequency",
        str(animation["dump_frequency_steps"]),
    ]
    if check:
        command.append("--check")
    return command


def execute_animation(
    *,
    target: Target,
    material: str,
    temperature: int | None,
    seed: int,
    executable: str | None,
    check_only: bool,
    dry_run: bool,
) -> dict[str, Any]:
    source = animation_source(target, material, temperature, seed)
    output = animation_output(target, material)
    output.parent.mkdir(parents=True, exist_ok=True)
    mat_vis = resolve_mat_vis(executable)
    animation = dict(target.campaign_config["animation"])
    command = build_command(mat_vis, source, output, animation, check_only)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target": {
            "campaign": target.campaign,
            "model": target.model,
            "variant": target.variant,
            "material": material,
            "temperature_K": 300 if target.campaign == "npt300" else temperature,
            "seed": seed,
        },
        "source": {
            "path": str(source.resolve()),
            "bytes": source.stat().st_size,
            "sha256": sha256_file(source),
        },
        "output": str(output.resolve()),
        "command": command,
        "requested": animation,
        "check_only": check_only,
        "dry_run": dry_run,
    }
    if dry_run:
        return payload
    completed = subprocess.run(command, capture_output=True, text=True)
    payload["returncode"] = completed.returncode
    payload["stdout"] = completed.stdout
    payload["stderr"] = completed.stderr
    if completed.returncode:
        atomic_write_json(output.parent / "animation.receipt.json", payload)
        raise RuntimeError(
            f"MatterVis failed ({completed.returncode}): {completed.stderr.strip()}"
        )
    if not check_only:
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f"MatterVis did not create a non-empty output: {output}")
        payload["output_bytes"] = output.stat().st_size
        payload["output_sha256"] = sha256_file(output)
    try:
        payload["mattervis"] = json.loads(completed.stdout)
    except json.JSONDecodeError:
        payload["mattervis"] = None
    atomic_write_json(output.parent / "animation.receipt.json", payload)
    return payload
