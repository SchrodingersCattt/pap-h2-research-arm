#!/usr/bin/env python3
"""Check the final isotope postprocessing environment without processing trajectories."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import shutil
import sys

from preflight_isotope_heating import sha256
from process_isotope_reacnet import source_tree_sha256


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-postprocess-config/v1":
        raise ValueError("unsupported isotope postprocessing configuration")
    reacnet_path = Path(config["reacnet_config"]).resolve()
    reacnet = json.loads(reacnet_path.read_text(encoding="utf-8"))
    if reacnet.get("schema") != "pap-h2.isotope-reacnet-config/v1" or reacnet["model"] != config["model"]:
        raise ValueError("ReacNet and postprocessing model configurations differ")
    output = args.output_root.resolve()
    allowed = Path(reacnet["runtime_model_root"]).resolve() / reacnet["samples"]["DAP-2_nh-d"] / "_cpu_resource_preflight"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("CPU preflight output must be a new child of the full-D ReacNet variant")
    output.mkdir(parents=True, exist_ok=False)
    status = {"schema": "pap-h2.isotope-cpu-environment-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "config": record(config_path),
              "reacnet_config": record(reacnet_path), "software": record(Path(__file__)),
              "scope": "environment and baseline evidence only; no production trajectories are processed"}
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    try:
        if Path(sys.executable).resolve() != Path(config["python"]).resolve():
            raise ValueError("CPU task is not using the explicitly configured Python")
        versions = {}
        for name in ("numpy", "pandas", "scipy", "ase", "networkx", "rdkit", "matplotlib"):
            module = importlib.import_module(name)
            versions[name] = getattr(module, "__version__", "unknown")
        source = Path(reacnet["reacnet_source_runtime"]).resolve()
        source_hash = source_tree_sha256(source)
        if source_hash != reacnet["reacnet_source_tree_sha256"]:
            raise ValueError("pinned ReacNet source tree changed")
        sys.path.insert(0, str(source))
        module = importlib.import_module("reacnetgenerator")
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise ValueError("ReacNet imported from an unexpected source")
        if not shutil.which("awk"):
            raise FileNotFoundError("the CPU image does not provide awk for explicit trajectory sampling")
        fixture_path = Path(config["verified_fixture"])
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        if fixture.get("status") != "complete" or fixture["reacnet_source"]["source_tree_sha256"] != source_hash:
            raise ValueError("the baseline-version producer fixture is not valid")
        for item in (fixture["trajectory"], *fixture["sidecars"].values()):
            if sha256(Path(item["path"])) != item["sha256"]:
                raise ValueError("baseline fixture artifact changed")
        from analyze_heating import verify_isotope_direct_coverage, verify_isotope_direct_source

        direct = Path(config["h_direct_root"])
        rates, direct_manifest = direct / "audit/asite_perchlorate_rates.csv", direct / "analysis_manifest.json"
        coverage = Path(config["h_direct_coverage_root"]) / "analysis_manifest.json"
        verify_isotope_direct_source(rates, direct_manifest)
        verify_isotope_direct_coverage(rates, direct_manifest, coverage)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axis = plt.subplots(figsize=(2, 1.5))
        axis.plot([0, 1], [0, 1])
        preview = output / "synthetic_environment_preview.png"
        fig.savefig(preview, dpi=100)
        plt.close(fig)
        status.update({"status": "passed", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "python": {"path": sys.executable, "version": sys.version.split()[0]},
                       "versions": versions, "reacnet": {"path": str(Path(module.__file__).resolve()),
                           "version": getattr(module, "__version__", "unknown"), "source_tree_sha256": source_hash},
                       "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
                       "awk": shutil.which("awk"), "fixture": record(fixture_path),
                       "h_direct_rates": record(rates), "h_direct_manifest": record(direct_manifest),
                       "h_direct_coverage": record(coverage), "synthetic_preview": record(preview)})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "passed", "output": str(output), "versions": versions}, indent=2))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
