#!/usr/bin/env python3
"""Manifest-driven NPT300 analysis facade.

The established MolCrysKit implementation remains the numerical engine, but
this public entry point owns the input/output contract.  It stages manifest
paths under a private runtime view, calls the old implementation without
exposing its defaults, and materialises compact plot-ready tables under the
requested data directory.  Plotters never need the staged runtime view.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml

from _lib.contracts import (
    atomic_write_json,
    file_record,
    load_records,
    parse_items,
    repository_root,
    require_columns,
    resolve_manifest_path,
    resolve_path,
    sha256_file,
)


REQUIRED = {
    "campaign",
    "model",
    "variant",
    "material",
    "seed",
    "trajectory",
    "thermo",
}
MATERIAL_ORDER = ["DAP-2", "PAP-2", "PAP-H2", "PAP-H4"]
ITEMS = {"inertia", "rotation", "rmsd", "ring", "contacts", "polyhedra", "qa", "all"}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-manifest", required=True)
    p.add_argument("--structures-manifest", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--items", default="all")
    p.add_argument("--max-frames", type=int, default=0)
    return p


def load_config(path: Path) -> dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"NPT config must be a mapping: {path}")
    return payload


def validate_records(records: list[dict], manifest_path: Path) -> tuple[str, str, str]:
    if not records:
        raise ValueError(f"NPT input manifest is empty: {manifest_path}")
    require_columns(records, REQUIRED, str(manifest_path))
    identities = {(str(r["campaign"]), str(r["model"]), str(r["variant"])) for r in records}
    if len(identities) != 1:
        raise ValueError("one invocation must contain exactly one campaign/model/variant")
    campaign, model, variant = next(iter(identities))
    if campaign != "npt300":
        raise ValueError(f"NPT entry point only accepts campaign=npt300, got {campaign}")
    keys = {(str(r["material"]), int(r["seed"])) for r in records}
    if len(keys) != len(records):
        raise ValueError("NPT input manifest contains duplicate material/seed records")
    if any(not str(r["trajectory"]).strip() or not str(r["thermo"]).strip() for r in records):
        raise ValueError("trajectory and thermo are required for every NPT record")
    return model, variant, campaign


def stage_runtime(records: list[dict], manifest_path: Path, root: Path, parent: Path) -> Path:
    stage = Path(tempfile.mkdtemp(prefix="npt300-input-", dir=str(parent)))
    manifest_dir = manifest_path.parent
    for record in records:
        material = str(record["material"])
        seed = int(record["seed"])
        destination = stage / material / f"seed-{seed}"
        destination.mkdir(parents=True, exist_ok=True)
        for key, name in (("trajectory", "trajectory.lammpstrj"), ("thermo", "thermo.csv")):
            source = resolve_manifest_path(manifest_dir, str(record[key]), key)
            if not source.exists() or source.stat().st_size == 0:
                raise FileNotFoundError(f"missing or empty {key}: {source}")
            os.symlink(source, destination / name)
    return stage


def config_args(config: dict) -> list[str]:
    md = config.get("md", {})
    analysis = config.get("analysis", {})
    def value(section: dict, key: str, fallback):
        return section.get(key, fallback)

    args = [
        "--timestep-fs", str(value(md, "timestep_fs", 0.5)),
        "--dump-interval-steps", str(value(md, "dump_every_steps", 20)),
        "--equilibration-ps", str(value(md, "equilibration_ps", 20.0)),
        "--production-ps", str(value(md, "production_ps", 200.0)),
        "--analysis-interval-fs", str(value(analysis, "analysis_interval_fs", 100.0)),
        "--orientation-interval-fs", str(value(analysis, "orientation_interval_fs", 10.0)),
        "--shape-interval-fs", str(value(analysis, "shape_interval_fs", 50000.0)),
        "--contact-interval-fs", str(value(analysis, "contact_interval_fs", 1000.0)),
        "--max-lag-ps", str(value(analysis, "max_lag_ps", 50.0)),
        "--blocks", str(value(analysis, "blocks", 4)),
        "--block-c2-lag-ps", str(value(analysis, "block_c2_lag_ps", 10.0)),
        "--equilibration-block-ps", str(value(analysis, "equilibration_block_ps", 5.0)),
        "--a-x-cutoff", str(value(analysis, "a_x_cutoff_A", 8.0)),
        "--contact-cutoff", str(value(analysis, "contact_cutoff_A", 2.6)),
        "--cshm-random-inits", str(value(analysis, "cshm_random_inits", 2)),
        "--cshm-max-iter", str(value(analysis, "cshm_max_iter", 20)),
    ]
    sampling = value(analysis, "sampling_intervals_fs", [10.0, 20.0, 50.0, 100.0])
    args += ["--sampling-intervals-fs", *[str(x) for x in sampling]]
    return args


def mean_sem(frame: pd.DataFrame, group: Iterable[str], columns: Iterable[str]) -> pd.DataFrame:
    group = list(group)
    columns = [c for c in columns if c in frame.columns]
    if not columns:
        return pd.DataFrame(columns=group)
    rows: list[dict] = []
    for keys, part in frame.groupby(group, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group, keys))
        for col in columns:
            numeric = pd.to_numeric(part[col], errors="coerce").dropna()
            row[f"{col}_mean"] = float(numeric.mean()) if len(numeric) else np.nan
            row[f"{col}_sem"] = float(numeric.std(ddof=1) / np.sqrt(len(numeric))) if len(numeric) > 1 else 0.0
            row[f"{col}_n"] = int(len(numeric))
        rows.append(row)
    return pd.DataFrame(rows)


def write_plot_tables(output: Path, items: set[str]) -> list[str]:
    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    frames_path = output / "a_site_npt_frames.csv"
    if frames_path.exists() and ({"inertia", "rmsd", "ring", "polyhedra"} & items):
        frames = pd.read_csv(frames_path)
        if "inertia" in items:
            columns = ["moment_I1_amu_A2", "moment_I2_amu_A2", "moment_I3_amu_A2"]
            mean_sem(frames, ["material", "time_ps"], columns).to_csv(plots / "inertia.csv", index=False)
            written.append("inertia.csv")
        if {"rmsd", "ring", "polyhedra"} & items:
            columns = []
            if "rmsd" in items:
                columns.append("conformational_rmsd_A")
            if "ring" in items:
                columns.append("ring_Q_A")
            if "polyhedra" in items:
                columns += ["cage_radial_cv", "cage_cn12_fraction"]
            mean_sem(frames, ["material", "time_ps"], columns).to_csv(plots / "shape.csv", index=False)
            written.append("shape.csv")

    rotation_path = output / "a_site_rotation.csv"
    if rotation_path.exists() and "rotation" in items:
        rotation = pd.read_csv(rotation_path)
        mean_sem(rotation, ["material", "lag_ps"], ["c2"]).to_csv(plots / "rotation.csv", index=False)
        written.append("rotation.csv")

    contact_path = output / "a_site_contacts.csv"
    if contact_path.exists() and "contacts" in items:
        contacts = pd.read_csv(contact_path)
        mean_sem(
            contacts,
            ["material", "time_ps"],
            ["mean_nearest_O_A", "q10_nearest_O_A", "close_contact_fraction"],
        ).to_csv(plots / "contacts.csv", index=False)
        written.append("contacts.csv")

    summary_path = output / "a_site_npt_summary.csv"
    if summary_path.exists() and "inertia" in items:
        summary = pd.read_csv(summary_path)
        summary.to_csv(plots / "summary.csv", index=False)
        written.append("summary.csv")

    for source_name, plot_name, selected in [
        ("a_site_sampling_convergence.csv", "sampling_convergence.csv", "qa" in items),
        ("a_site_block_convergence.csv", "block_convergence.csv", "qa" in items),
        ("a_site_equilibration.csv", "equilibration.csv", "qa" in items),
    ]:
        source = output / source_name
        if source.exists() and selected:
            pd.read_csv(source).to_csv(plots / plot_name, index=False)
            written.append(plot_name)

    if summary_path.exists() and "qa" in items:
        summary = pd.read_csv(summary_path)
        summary.to_csv(plots / "seed_qa.csv", index=False)
        written.append("seed_qa.csv")
    return written


def patch_validation(output: Path, model: str, variant: str, input_manifest: Path, structures: Path, config: dict) -> None:
    path = output / "a_site_polyhedra_validation.json"
    if not path.exists():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["ensemble"] = "NPT300 manifest records; model_id=the explicit manifest model"
    payload["model_id"] = model
    payload["variant"] = variant
    payload["input_manifest"] = str(input_manifest)
    payload["structures_manifest"] = str(structures)
    payload["config_sha256"] = sha256_file(config["_path"])
    atomic_write_json(path, payload)


def main() -> None:
    args = parser().parse_args()
    root = repository_root()
    input_manifest = resolve_path(root, args.input_manifest)
    structures = resolve_path(root, args.structures_manifest)
    config_path = resolve_path(root, args.config)
    output = resolve_path(root, args.output_dir)
    selected = set(parse_items(args.items, ITEMS))
    if "all" in selected:
        selected = ITEMS - {"all"}
    records = load_records(input_manifest)
    model, variant, campaign = validate_records(records, input_manifest)
    if not structures.exists() or structures.stat().st_size == 0:
        raise FileNotFoundError(f"missing structures manifest: {structures}")
    config = load_config(config_path)
    config["_path"] = config_path
    source_value = config.get("provenance", {}).get("molcryskit_source")
    if not source_value:
        raise ValueError("NPT config must explicitly set provenance.molcryskit_source")
    molcryskit_source = resolve_path(root, source_value)
    if not molcryskit_source.is_dir():
        raise FileNotFoundError(f"MolCrysKit source path not found: {molcryskit_source}")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="npt300-work-", dir=str(output.parent)) as temp:
        stage = stage_runtime(records, input_manifest, root, Path(temp))
        structures_for_engine = structures
        if structures.suffix.lower() != ".json":
            payload = yaml.safe_load(structures.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError(f"structures manifest must be a mapping: {structures}")
            structures_for_engine = Path(temp) / "structures_manifest.json"
            structures_for_engine.write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
        command = [
            sys.executable,
            str(root / "scripts" / "_lib" / "legacy_npt300.py"),
            "--root", str(root),
            "--runtime-root", str(stage),
            "--structures-manifest", str(structures_for_engine),
            "--materials", *sorted({str(r["material"]) for r in records}, key=MATERIAL_ORDER.index),
            "--seeds", *sorted({str(int(r["seed"])) for r in records}, key=int),
            "--trajectory-template", "{material}/seed-{seed}/trajectory.lammpstrj",
            "--thermo-template", "{material}/seed-{seed}/thermo.csv",
            "--outputs-dir", str(output),
            *config_args(config),
        ]
        if args.max_frames:
            command += ["--max-frames", str(args.max_frames)]
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            item for item in [str(molcryskit_source), env.get("PYTHONPATH", "")] if item
        )
        subprocess.run(command, cwd=root, check=True, env=env)
    written = write_plot_tables(output, selected)
    patch_validation(output, model, variant, input_manifest, structures, config)
    manifest = {
        "schema_version": 1,
        "campaign": campaign,
        "model": model,
        "variant": variant,
        "input_manifest": file_record(input_manifest, root=root),
        "structures_manifest": file_record(structures, root=root),
        "config": file_record(config_path, root=root),
        "analysis_engine": str(root / "scripts" / "_lib" / "legacy_npt300.py"),
        "analysis_engine_sha256": sha256_file(root / "scripts" / "_lib" / "legacy_npt300.py"),
        "molcryskit_source": str(molcryskit_source),
        "molcryskit_commit": config.get("provenance", {}).get("molcryskit_commit"),
        "items": sorted(selected),
        "records": records,
        "plot_ready_files": written,
        "outputs": [file_record(path, root=root) for path in sorted(output.glob("*.csv"))],
    }
    atomic_write_json(output / "analysis_manifest.json", manifest)


if __name__ == "__main__":
    main()
