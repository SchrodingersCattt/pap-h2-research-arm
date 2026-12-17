#!/usr/bin/env python3
"""Validate completed ft_iter7 analyses and render all current static figures."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def run(command: list[str], cwd: Path, log) -> None:
    print("[run]", " ".join(command), flush=True)
    completed = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log.write(completed.stdout)
    log.flush()
    if completed.returncode:
        raise subprocess.CalledProcessError(completed.returncode, command)


def require_nonempty(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError("Required outputs missing or empty:\n" + "\n".join(missing))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/aisi-nas/researcher/personal/pap-h2")
    parser.add_argument("--producer-success", required=True)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    producer_success = Path(args.producer_success)
    if not producer_success.is_absolute():
        producer_success = root / producer_success
    producer = json.loads(producer_success.read_text(encoding="utf-8"))
    if producer.get("status") != "success":
        raise RuntimeError(f"Producer did not report success: {producer_success}")

    python = Path("/aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin/python")
    variant = "reacnet-si01-10fs"
    persistent = root / "results/heating/ft_iter7" / variant / "persistent"
    heating_figures = root / "figures/heating/ft_iter7" / variant
    npt_results = root / "results/npt300/ft_iter7"
    npt_figures = root / "figures/npt300/ft_iter7/a-site-v1"
    log_path = root / "results/heating/ft_iter7/finalize_figures.log"
    success_path = root / "results/heating/ft_iter7/FIGURES_SUCCESS.json"
    success_path.unlink(missing_ok=True)

    tables = {
        "rates": persistent / "persistent_parent_rates.csv",
        "arrhenius": persistent / "persistent_parent_arrhenius.csv",
        "entropy": persistent / "persistent_parent_operation_entropy.csv",
        "branching": persistent / "persistent_parent_branching.csv",
        "propensity": persistent / "persistent_parent_site_propensity.csv",
    }
    require_nonempty(list(tables.values()))
    checks = pd.read_csv(persistent / "persistent_parent_checks.csv")
    if len(checks) != 58 or set(checks["status"]) != {"passed"}:
        raise RuntimeError(f"Expected 58 passed persistent checks, got {len(checks)}")
    for key, path in tables.items():
        frame = pd.read_csv(path)
        if frame.empty:
            raise RuntimeError(f"Curated {key} table is empty: {path}")

    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"[{datetime.now(timezone.utc).isoformat()}] starting finalization\n")

        run(
            [
                str(python),
                "scripts/products/02_heating_main.py",
                "--root", str(root),
                "--model", "ft_iter7",
                "--variant", variant,
                "--tables-root", str(persistent),
                "--dpi", str(args.dpi),
            ],
            root,
            log,
        )

        rate_summary = root / "results/heating/ft_iter7" / variant / "parent_rate_summary.csv"
        rates = pd.read_csv(tables["rates"])
        summary = (
            rates.groupby(["material", "temperature_K"], as_index=False)
            .agg(
                **{
                    "mean_rate_ps^-1": ("rate_ps^-1", "mean"),
                    "std_rate_ps^-1": ("rate_ps^-1", "std"),
                    "mean_r_squared": ("r_squared", "mean"),
                    "replicas": ("seed", "nunique"),
                }
            )
        )
        summary.to_csv(rate_summary, index=False)

        npt_inputs = [
            npt_results / name
            for name in (
                "a_site_static.csv",
                "a_site_npt_summary.csv",
                "a_site_npt_frames.csv",
                "a_site_rotation.csv",
                "a_site_contacts.csv",
                "a_site_bond_geometry.csv",
                "a_site_sampling_convergence.csv",
                "a_site_block_convergence.csv",
                "a_site_equilibration.csv",
                "a_site_polyhedra_validation.json",
            )
        ]
        require_nonempty(npt_inputs)
        run(
            [
                str(python),
                "scripts/plot_a_site_chemistry.py",
                "--static", str(npt_results / "a_site_static.csv"),
                "--summary", str(npt_results / "a_site_npt_summary.csv"),
                "--frames", str(npt_results / "a_site_npt_frames.csv"),
                "--rotation", str(npt_results / "a_site_rotation.csv"),
                "--contacts", str(npt_results / "a_site_contacts.csv"),
                "--bonds", str(npt_results / "a_site_bond_geometry.csv"),
                "--sampling-convergence", str(npt_results / "a_site_sampling_convergence.csv"),
                "--block-convergence", str(npt_results / "a_site_block_convergence.csv"),
                "--equilibration", str(npt_results / "a_site_equilibration.csv"),
                "--polyhedra-validation", str(npt_results / "a_site_polyhedra_validation.json"),
                "--parent-arrhenius", str(tables["arrhenius"]),
                "--parent-rates", str(rate_summary),
                "--pathway-entropy", str(tables["entropy"]),
                "--pathway-branching", str(tables["branching"]),
                "--site-propensity", str(tables["propensity"]),
                "--integrated-output", str(npt_results / "a_site_integrated.csv"),
                "--site-output", str(npt_results / "paph2_site_structure_reactivity.csv"),
                "--bond-output", str(npt_results / "paph2_bond_structure_reactivity.csv"),
                "--figures-dir", str(npt_figures),
                "--dpi", str(args.dpi),
            ],
            root,
            log,
        )

    outputs = [
        heating_figures / "heating_main/heating_main.png",
        heating_figures / "heating_main/heating_main.pdf",
        heating_figures / "heating_main/heating_main.svg",
        heating_figures / "persistent_initiation_kinetics/persistent_initiation_kinetics.png",
        heating_figures / "persistent_initiation_landscape/persistent_initiation_landscape.png",
        npt_figures / "a_site_structure_dynamics.png",
        npt_figures / "a_site_reactivity_map.png",
        npt_figures / "a_site_convergence.png",
    ]
    require_nonempty(outputs)
    payload = {
        "status": "success",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "producer_success": str(producer_success),
        "persistent_checks": len(checks),
        "outputs": [str(path) for path in outputs],
    }
    tmp = success_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, success_path)
    print(success_path)


if __name__ == "__main__":
    main()
