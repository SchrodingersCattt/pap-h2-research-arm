#!/usr/bin/env python3
"""Compare three completed H/D seeds at one explicit temperature without fitting Arrhenius."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from preflight_isotope_heating import sha256
from process_isotope_reacnet import verify_existing


ROOT = Path(__file__).resolve().parents[1]


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--temperature", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-postprocess-config/v1":
        raise ValueError("unsupported explicit isotope postprocessing config")
    manifest_path = Path(config["simulation_manifest"]).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reacnet_path = Path(config["reacnet_config"]).resolve()
    reacnet = json.loads(reacnet_path.read_text(encoding="utf-8"))
    comparison_path = Path(config["comparison_config"]).resolve()
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    if (manifest.get("schema") != "pap-h2.isotope-heating-input/v1" or
            reacnet.get("schema") != "pap-h2.isotope-reacnet-config/v1" or
            manifest["model"] != config["model"] or reacnet["model"] != config["model"] or
            args.temperature not in comparison["temperatures_K"]):
        raise ValueError("temperature or model does not match the explicit study inputs")
    records = sorted([r for r in manifest["records"] if r["sample_id"] == "DAP-2_nh-d" and
                      int(r["temperature_K"]) == args.temperature], key=lambda x: int(x["seed"]))
    if len(records) != 3 or len({int(r["seed"]) for r in records}) != 3:
        raise ValueError("single-temperature comparison requires exactly three explicit full-D seeds")
    verified = []
    for item in records:
        success = Path(item["output_dir"]) / "SUCCESS.json"
        if not success.is_file():
            raise FileNotFoundError(f"simulation is not complete: {item['record_id']}")
        receipt = json.loads(success.read_text(encoding="utf-8"))
        if receipt.get("status") != "complete" or receipt["record"]["record_id"] != item["record_id"]:
            raise ValueError("simulation success receipt does not match its record")
        verified.append(verify_existing(item, reacnet))
    if args.check_inputs:
        print(json.dumps({"status": "ready", "temperature_K": args.temperature, "records": len(verified)}))
        return
    output = args.output_root.resolve()
    allowed = Path(records[0]["output_dir"]).resolve().parents[1] / "_temperature_interim" / f"T{args.temperature}"
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("single-temperature output must be a new child of its full-D temperature directory")
    output.mkdir(parents=True, exist_ok=False)
    variant = reacnet["samples"]["DAP-2_nh-d"]
    entries, receipt_records = [], []
    for item, check in zip(records, verified):
        receipt_path = Path(check["success_receipt"])
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt_records.append({"path": str(receipt_path), "sha256": check["success_sha256"]})
        entries.append({"campaign": "heating", "model": config["model"], "variant": variant, "material": "DAP-2",
            "sample_id": item["sample_id"], "temperature_K": args.temperature, "seed": item["seed"],
            "trajectory": receipt["trajectory"]["path"], "isotope_map": receipt["isotope_map"],
            "sidecars": {key: value["path"] for key, value in receipt["sidecars"].items()}})
    input_path = output / "input.json"
    input_path.write_text(json.dumps({"schema": "pap-h2.isotope-heating-analysis-input/v1", "campaign": "heating",
        "model": config["model"], "variant": variant, "sample_id": "DAP-2_nh-d",
        "parameters": {"stepinterval": 1, "frame_fs": 10.0}, "record_receipts": receipt_records,
        "scope": "three-seed single-temperature check; no Arrhenius fit or experimental KIE", "records": entries}, indent=2) + "\n", encoding="utf-8")
    derived = dict(comparison)
    derived["temperatures_K"] = [args.temperature]
    derived["mixed_isotope_model"] = {**comparison["mixed_isotope_model"], "temperature_K": args.temperature}
    derived_path = output / "comparison_config.json"
    derived_path.write_text(json.dumps(derived, indent=2) + "\n", encoding="utf-8")
    status = {"schema": "pap-h2.isotope-single-temperature-interim/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "temperature_K": args.temperature,
              "config": record(config_path), "base_comparison_config": record(comparison_path),
              "derived_comparison_config": record(derived_path), "input_manifest": record(input_path),
              "source_receipts": receipt_records, "software": record(Path(__file__)),
              "scope": "three-seed high-temperature classical comparison; no Arrhenius fit or experimental KIE"}
    status_path = output / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    logs = output / "logs"
    logs.mkdir()
    base = [config["python"], ROOT / "scripts/analyze_heating.py", "--input-manifest", input_path,
            "--structures-manifest", config["structures_manifest"]]

    def invoke(name, command):
        print(f"starting {name}", flush=True)
        with (logs / f"{name}.log").open("x", encoding="utf-8") as stream:
            subprocess.run([str(x) for x in command], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                           timeout=int(config["timeout_seconds_per_command"]), check=True)
        print(f"completed {name}", flush=True)

    try:
        analysis, direct, coverage = output / "results", output / "direct_transfer_all", output / "direct_coverage"
        invoke("rates", base + ["--config", config["analysis_config"], "--output-dir", analysis,
                                "--items", "persistent,channel_rates"])
        invoke("direct", base + ["--config", config["direct_config"], "--output-dir", direct,
                                 "--items", "asite_perchlorate"])
        invoke("coverage", base + ["--config", config["analysis_config"], "--output-dir", coverage,
            "--items", "isotope_direct_coverage", "--isotope-comparison-config", derived_path,
            "--isotope-coverage-rates", direct / "audit/asite_perchlorate_rates.csv",
            "--isotope-coverage-manifest", direct / "analysis_manifest.json"])
        invoke("labels", base + ["--config", config["analysis_config"], "--output-dir", output / "isotope_labels",
            "--items", "isotope_labels", "--isotope-exit-ledger", analysis / "audit/channel_first_exits.csv",
            "--isotope-destination-ledger", analysis / "audit/h_destination_events.csv",
            "--isotope-event-analysis-manifest", analysis / "analysis_manifest.json"])
        h, hd = Path(config["h_control_root"]), Path(config["h_direct_root"])
        result = output / "comparison"
        invoke("compare", base + ["--config", config["analysis_config"], "--output-dir", result,
            "--items", "isotope_single_temperature", "--isotope-comparison-config", derived_path,
            "--isotope-control-rates", h / "audit/channel_rates_by_seed.csv",
            "--isotope-control-rate-manifest", h / "analysis_manifest.json",
            "--isotope-test-rates", analysis / "audit/channel_rates_by_seed.csv",
            "--isotope-test-rate-manifest", analysis / "analysis_manifest.json",
            "--isotope-control-direct-rates", hd / "audit/asite_perchlorate_rates.csv",
            "--isotope-control-direct-manifest", hd / "analysis_manifest.json",
            "--isotope-test-direct-rates", direct / "audit/asite_perchlorate_rates.csv",
            "--isotope-test-direct-manifest", direct / "analysis_manifest.json",
            "--isotope-control-direct-coverage", Path(config["h_direct_coverage_root"]) / "analysis_manifest.json",
            "--isotope-test-direct-coverage", coverage / "analysis_manifest.json"])
        result_manifest = result / "analysis_manifest.json"
        direct_status = json.loads(result_manifest.read_text(encoding="utf-8"))["outputs"].get("isotope_direct_transfer")
        unavailable = isinstance(direct_status, dict) and direct_status.get("status") == "unavailable"
        status.update({"status": "complete_with_direct_unavailable" if unavailable else "complete",
                       "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "direct_transfer_status": direct_status or "available", "comparison_manifest": record(result_manifest)})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (output / ("PARTIAL.json" if unavailable else "SUCCESS.json")).write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": status["status"], "temperature_K": args.temperature, "output": str(output)}))
    except Exception as error:
        status.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
