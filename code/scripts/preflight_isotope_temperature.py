#!/usr/bin/env python3
"""Validate one completed isotope trajectory at an explicit temperature and seed."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from process_isotope_reacnet import verify_existing
from preflight_isotope_heating import sha256


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--record-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest_path = Path(config["simulation_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reacnet = json.loads(Path(config["reacnet_config"]).read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-postprocess-config/v1" or manifest.get("schema") != "pap-h2.isotope-heating-input/v1":
        raise ValueError("unsupported explicit postprocessing inputs")
    matching = [item for item in manifest["records"] if item["record_id"] == args.record_id]
    if len(matching) != 1:
        raise ValueError("record ID must identify one simulation")
    item = matching[0]
    verified = verify_existing(item, reacnet)
    receipt_path = Path(verified["success_receipt"])
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    sample, temperature, seed = item["sample_id"], int(item["temperature_K"]), int(item["seed"])
    expected_parent = Path(item["output_dir"]).resolve().parents[1] / "_analysis_preflight"
    output = args.output_root.resolve()
    if output != expected_parent / f"T{temperature}-seed-{seed}" or output.exists() or output.is_symlink():
        raise ValueError("single-record preflight must use its new sample/temperature/seed directory")
    output.mkdir(parents=True, exist_ok=False)
    input_path = output / "input.json"
    variant = reacnet["samples"][sample]
    entry = {"campaign": "heating", "model": config["model"], "variant": variant, "material": "DAP-2",
             "sample_id": sample, "temperature_K": temperature, "seed": seed,
             "trajectory": receipt["trajectory"]["path"], "isotope_map": receipt["isotope_map"],
             "sidecars": {key: value["path"] for key, value in receipt["sidecars"].items()}}
    input_path.write_text(json.dumps({"schema": "pap-h2.isotope-heating-analysis-input/v1", "campaign": "heating",
        "model": config["model"], "variant": variant, "sample_id": sample,
        "parameters": {"stepinterval": 1, "frame_fs": 10.0},
        "record_receipts": [{"path": str(receipt_path), "sha256": verified["success_sha256"]}],
        "scope": "single-seed analysis preflight; not an Arrhenius fit or KIE", "records": [entry]}, indent=2) + "\n", encoding="utf-8")
    status = {"schema": "pap-h2.isotope-temperature-preflight/v1", "status": "running", "record_id": item["record_id"],
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "config": {"path": str(config_path), "sha256": sha256(config_path)},
              "input_manifest": {"path": str(input_path), "sha256": sha256(input_path)},
              "reacnet_receipt": {"path": str(receipt_path), "sha256": verified["success_sha256"]},
              "software": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
              "scope": "single-seed quality check, no temperature trend or experimental KIE"}
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    base = [config["python"], ROOT / "scripts/analyze_heating.py", "--input-manifest", input_path,
            "--structures-manifest", config["structures_manifest"]]

    def invoke(name, command):
        with (output / f"{name}.log").open("x", encoding="utf-8") as log:
            subprocess.run([str(x) for x in command], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           timeout=int(config["timeout_seconds_per_command"]), check=True)

    try:
        analysis = output / "results"
        invoke("rates", base + ["--config", config["analysis_config"], "--output-dir", analysis,
                                 "--items", "persistent,channel_rates"])
        invoke("direct", base + ["--config", config["direct_config"], "--output-dir", output / "direct_transfer_all",
                                  "--items", "asite_perchlorate"])
        invoke("coverage", base + ["--config", config["analysis_config"], "--output-dir", output / "direct_coverage",
            "--items", "isotope_direct_coverage", "--isotope-comparison-config", config["comparison_config"],
            "--isotope-coverage-rates", output / "direct_transfer_all/audit/asite_perchlorate_rates.csv",
            "--isotope-coverage-manifest", output / "direct_transfer_all/analysis_manifest.json"])
        invoke("labels", base + ["--config", config["analysis_config"], "--output-dir", output / "isotope_labels",
            "--items", "isotope_labels", "--isotope-exit-ledger", analysis / "audit/channel_first_exits.csv",
            "--isotope-destination-ledger", analysis / "audit/h_destination_events.csv",
            "--isotope-event-analysis-manifest", analysis / "analysis_manifest.json"])
        import pandas as pd
        coverage = pd.read_csv(output / "direct_coverage/tables/isotope_direct_coverage_by_seed.csv")
        checks = pd.read_csv(analysis / "audit/persistent_checks.csv")
        if (len(coverage) != 1 or coverage.iloc[0]["status"] != "passed" or len(checks) != 1 or
                checks.iloc[0]["status"] != "passed" or int(checks.iloc[0]["site_count"]) != 192 or
                int(checks.iloc[0]["frame_count"]) != int(reacnet["expected_frames"])):
            raise ValueError("single-record direct coverage or persistent analysis check failed")
        manifests = [analysis / "analysis_manifest.json", output / "direct_transfer_all/analysis_manifest.json",
                     output / "direct_coverage/analysis_manifest.json", output / "isotope_labels/analysis_manifest.json"]
        status.update({"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "analysis_manifests": [{"path": str(path), "sha256": sha256(path)} for path in manifests]})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / "SUCCESS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "complete", "record_id": item["record_id"], "output": str(output)}))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
