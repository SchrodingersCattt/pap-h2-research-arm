#!/usr/bin/env python3
"""Fail-fast preflight for heating analysis variants before Volc submission."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def fail(message: str) -> None:
    raise SystemExit(f"PRECHECK FAILED: {message}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default="configs/heating_analysis_variants.yaml")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--python", default="/aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin/python")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    config_path = root / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    try:
        variant = config["variants"][args.variant]
    except KeyError:
        fail(f"unknown variant {args.variant!r}")

    runtime = root / variant["runtime_root"]
    output = root / variant["output_root"]
    figures = root / variant["figure_root"]
    persistent = variant["persistent"]
    reacnet = variant["reacnet"]
    expected = variant["expected"]

    if runtime == output or runtime == figures or output == figures:
        fail("runtime, output, and figure roots must be distinct")
    if not str(output).startswith(str(root / "results/heating")):
        fail(f"output root escapes results/heating: {output}")
    if not str(figures).startswith(str(root / "figures/heating")):
        fail(f"figure root escapes figures/heating: {figures}")
    products = variant.get("figure_products", [])
    if len(products) != len(set(products)) or any("/" in product for product in products):
        fail("figure products must be unique direct-child directory names")
    if "persistent" in products:
        fail("`persistent` is a result-table group, not a figure product directory")
    if persistent["frame_count"] != 1000000 // (100 * reacnet["stepinterval"]) + 1:
        fail("frame_count is inconsistent with 1,000,000 steps, dump every 100, and stepinterval")
    if persistent["frame_fs"] != reacnet["effective_frame_fs"]:
        fail("persistent frame_fs must equal ReacNet effective_frame_fs")
    if persistent["persistence_frames"] * persistent["frame_fs"] != persistent["persistence_fs"]:
        fail("persistence frame/time contract is inconsistent")
    if args.variant == "reacnet-si01-10fs" and reacnet["items"] != "reactions":
        fail("si01 persistent operation analysis requires --items reactions")
    if not reacnet["use_ase"]:
        fail("ASE backend is mandatory for K pair-cutoff control")
    pair_cutoffs = str(reacnet["ase_pair_cutoffs"])
    for pair in ("K-H:0", "K-C:0", "K-N:0", "K-O:0", "K-Cl:0", "K-K:0"):
        if pair not in pair_cutoffs:
            fail(f"missing mandatory K cutoff: {pair}")

    dumps = sorted(runtime.glob(f"*/*/seed-*/{variant['raw_dump_name']}"))
    if len(dumps) != expected["selected_trajectories"]:
        fail(f"expected {expected['selected_trajectories']} raw dumps, found {len(dumps)}")

    analysis_name = variant["analysis_dump_name"]
    missing_sidecars = []
    for raw in dumps:
        analysis = raw.parent / analysis_name
        if analysis_name != variant["raw_dump_name"]:
            if not analysis.exists():
                try:
                    os.link(raw, analysis)
                except OSError as error:
                    fail(f"cannot create hard-link analysis alias {analysis}: {error}")
            if not os.path.samefile(raw, analysis):
                fail(f"analysis alias is not the raw dump hard link: {analysis}")
        for suffix in expected["required_sidecars"]:
            sidecar = Path(f"{analysis}{suffix}")
            if not sidecar.is_file() or sidecar.stat().st_size == 0:
                missing_sidecars.append(str(sidecar))
    if missing_sidecars:
        fail(f"{len(missing_sidecars)} required sidecars are missing; first={missing_sidecars[0]}")

    python = Path(args.python)
    if not python.is_file():
        fail(f"Python interpreter missing: {python}")
    subprocess.run([str(python), "-m", "py_compile", str(root / "scripts/fit_parent_kinetics.py")], check=True)

    if args.smoke:
        first = dumps[0].parent / analysis_name
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            command = [
                str(python), str(root / "scripts/fit_parent_kinetics.py"),
                "--runs-root", str(runtime),
                "--dump-name", variant["raw_dump_name"],
                f"--sidecar-suffix={variant['sidecar_suffix']}",
                "--materials", first.parents[2].name,
                "--temperatures", first.parent.parent.name[1:],
                "--seeds", first.parent.name.split("-", 1)[1],
                "--workers", "1",
                "--frame-count", str(persistent["frame_count"]),
                "--reacnet-frame-fs", str(persistent["frame_fs"]),
                "--persistence-frames", str(persistent["persistence_frames"]),
                "--sensitivity-frames", ",".join(map(str, persistent["sensitivity_frames"])),
                "--raw-exits-output", str(temp / "raw.csv"),
                "--ledger-output", str(temp / "ledger.csv"),
                "--checks-output", str(temp / "checks.csv"),
                "--rates-output", str(temp / "rates.csv"),
                "--survival-output", str(temp / "survival.csv"),
                "--arrhenius-output", str(temp / "arrhenius.csv"),
                "--operation-output", str(temp / "operations.csv"),
                "--entropy-output", str(temp / "entropy.csv"),
                "--branch-output", str(temp / "branching.csv"),
                "--site-output", str(temp / "propensity.csv"),
                "--sensitivity-output", str(temp / "sensitivity.csv"),
                "--comparison-output", str(temp / "comparison.csv"),
                "--no-exact-reactions", "--no-plot",
            ]
            subprocess.run(command, cwd=root, check=True)
            import pandas as pd
            checks = pd.read_csv(temp / "checks.csv")
            if len(checks) != 1 or checks.iloc[0]["status"] != "passed":
                fail("single-trajectory persistent smoke test did not pass")
            rates = pd.read_csv(temp / "rates.csv")
            if len(rates) != 1 or int(rates.iloc[0]["persistence_fs"]) != persistent["persistence_fs"]:
                fail("single-trajectory smoke test persistence contract mismatch")

    receipt = {
        "status": "passed",
        "variant": args.variant,
        "config": str(config_path),
        "runtime_root": str(runtime),
        "output_root": str(output),
        "figure_root": str(figures),
        "selected_trajectories": len(dumps),
        "persistent": persistent,
        "reacnet": reacnet,
        "smoke": args.smoke,
    }
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
