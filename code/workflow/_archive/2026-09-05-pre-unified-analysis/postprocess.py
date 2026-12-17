#!/usr/bin/env python3
"""End-to-end, argument-controlled PAP-H2 post-processing driver."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


DEFAULT_ASE_PAIR_CUTOFFS = "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0"


def add_filters(command: list[str], args) -> None:
    for option in ("materials", "temperatures", "seeds"):
        value = getattr(args, option)
        if value:
            command.extend((f"--{option}", value))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stages",
        default="audit,reacnet,species",
        help="audit,reacnet,species,parent,products,collisions,rates,branching,arrhenius or all",
    )
    parser.add_argument("--runs-root", default="runtime/heating/zero-shot")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--config", default="configs/postprocess.yaml")
    parser.add_argument("--structures-manifest", default="manifests/structures_manifest.yaml")
    parser.add_argument("--materials")
    parser.add_argument("--temperatures")
    parser.add_argument("--seeds")
    parser.add_argument("--reacnet-executable", default="reacnetgenerator")
    parser.add_argument(
        "--reacnet-items",
        choices=("species", "reactions", "network", "report"),
        default="species",
    )
    parser.add_argument("--reacnet-workers", type=int, default=1)
    parser.add_argument("--sidecar-suffix", default="")
    parser.add_argument(
        "--reacnet-ase-pair-cutoffs", default=DEFAULT_ASE_PAIR_CUTOFFS
    )
    parser.add_argument("--collision-workers", type=int, default=1)
    parser.add_argument("--force-reacnet", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    scripts = Path(__file__).resolve().parent
    results = Path(args.results_dir)
    figures = Path(args.figures_dir)
    requested = {item.strip() for item in args.stages.split(",") if item.strip()}
    order = ["audit", "reacnet", "species", "parent", "products", "collisions", "rates", "branching", "arrhenius"]
    if "all" in requested:
        requested = set(order)
    unknown = requested - set(order)
    if unknown:
        parser.error(f"Unknown stages: {', '.join(sorted(unknown))}")

    common = ["--runs-root", args.runs_root]
    commands: dict[str, list[str]] = {
        "audit": [
            sys.executable, str(scripts / "audit_trajectories.py"), *common,
            "--output", str(results / "trajectory_audit.csv"),
        ],
        "reacnet": [
            sys.executable, str(scripts / "run_reacnet.py"), *common,
            "--structures-manifest", args.structures_manifest,
            "--executable", args.reacnet_executable,
            "--items", args.reacnet_items,
            "--workers", str(args.reacnet_workers),
            "--ase-pair-cutoffs", args.reacnet_ase_pair_cutoffs,
            "--summary", str(results / "reacnet_runs.json"),
        ],
        "species": [
            sys.executable, str(scripts / "analyze_species.py"), *common,
            "--config", args.config,
            f"--sidecar-suffix={args.sidecar_suffix}",
            "--output", str(results / "species_counts.csv"),
            "--summary-output", str(results / "species_summary.csv"),
            "--figures-dir", str(figures),
        ],
        "parent": [
            sys.executable, str(scripts / "fit_parent_kinetics.py"),
            f"--sidecar-suffix={args.sidecar_suffix}",
            "--input", str(results / "species_counts.csv"),
            "--rates-output", str(results / "parent_rates.csv"),
            "--arrhenius-output", str(results / "parent_arrhenius.csv"),
            "--figures-dir", str(figures),
        ],
        "products": [
            sys.executable, str(scripts / "analyze_products.py"), *common,
            "--config", args.config,
            "--structures-manifest", args.structures_manifest,
            "--output", str(results / "products.csv"),
            "--figures-dir", str(figures),
        ],
        "collisions": [
            sys.executable, str(scripts / "analyze_collisions.py"), *common,
            "--structures-manifest", args.structures_manifest,
            "--workers", str(args.collision_workers),
            "--output", str(results / "collisions.csv"),
            "--figures-dir", str(figures),
        ],
        "rates": [
            sys.executable, str(scripts / "calculate_rates.py"), *common,
            "--config", args.config,
            f"--sidecar-suffix={args.sidecar_suffix}",
            "--output", str(results / "rates.csv"),
            "--pathway-output", str(results / "pathway_counts.csv"),
        ],
        "branching": [
            sys.executable, str(scripts / "plot_pathway_branching.py"),
            "--input", str(results / "pathway_counts.csv"),
            "--output", str(results / "pathway_branching.csv"),
            "--figures-dir", str(figures),
        ],
        "arrhenius": [
            sys.executable, str(scripts / "fit_arrhenius.py"),
            "--input", str(results / "pathway_counts.csv"),
            "--output", str(results / "arrhenius.csv"),
            "--figures-dir", str(figures),
        ],
    }
    if args.force_reacnet:
        commands["reacnet"].append("--force")
    for stage in order:
        if stage not in requested:
            continue
        command = commands[stage]
        if stage in {"audit", "reacnet", "species", "products", "collisions", "rates"}:
            add_filters(command, args)
        print(f"[{stage}] {shlex.join(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

