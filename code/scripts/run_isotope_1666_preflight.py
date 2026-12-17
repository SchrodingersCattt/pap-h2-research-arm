#!/usr/bin/env python3
"""Compare the three completed 1666 K seeds without fitting Arrhenius lines."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from process_isotope_reacnet import verify_existing

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--check-inputs", action="store_true")
    args = p.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest_path = Path(config["simulation_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reacnet_path = Path(config["reacnet_config"])
    reacnet = json.loads(reacnet_path.read_text(encoding="utf-8"))
    comparison = json.loads(Path(config["comparison_config"]).read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-postprocess-config/v1" or manifest.get("schema") != "pap-h2.isotope-heating-input/v1":
        raise ValueError("unsupported preflight configuration or simulation manifest")
    if manifest.get("model") != config["model"] or reacnet.get("model") != config["model"]:
        raise ValueError("interim model provenance does not match")
    samples = ("DAP-2_nh-d", "DAP-2_nh-d50-random")
    temperature = int(comparison["mixed_isotope_model"]["temperature_K"])
    if temperature != 1666:
        raise ValueError("this explicit interim preflight is scoped to 1666 K")
    records = [r for r in manifest["records"] if r["sample_id"] in samples and int(r["temperature_K"]) == temperature]
    seed_sets = [{int(r["seed"]) for r in records if r["sample_id"] == s} for s in samples]
    if len(records) != 6 or any(len(s) != 3 for s in seed_sets) or seed_sets[0] != seed_sets[1]:
        raise ValueError("expected three explicit 1666 K records for each isotope sample")
    for record in records:
        success = Path(record["output_dir"]) / "SUCCESS.json"
        if not success.is_file():
            raise FileNotFoundError(f"1666 K production is incomplete: {record['record_id']}")
        data = json.loads(success.read_text(encoding="utf-8"))
        if data.get("status") != "complete" or data["record"]["record_id"] != record["record_id"]:
            raise ValueError("invalid 1666 K production receipt")
    if args.check_inputs:
        print(json.dumps({"status": "ready", "records": len(records)}))
        return 0
    # The allowed study runtime is explicit in the first simulation record.
    full_record = next(r for r in records if r["sample_id"] == "DAP-2_nh-d")
    allowed = Path(full_record["output_dir"]).resolve().parents[1] / "_1666_preflight"
    out = args.output_root.resolve()
    if out == allowed or not out.is_relative_to(allowed):
        raise ValueError("interim output must be a new child of the full-D 1666 preflight directory")
    out.mkdir(parents=True, exist_ok=False)
    logs = out / "logs"
    logs.mkdir()
    status = {"schema": "pap-h2.isotope-1666-preflight/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "config": {"path": str(config_path), "sha256": sha256(config_path)},
              "scope": "three-seed 1666 K classical comparison; no Arrhenius fit or experimental KIE"}
    status_path = out / "status.json"
    atomic_json(status_path, status)
    python = config["python"]
    timeout = int(config["timeout_seconds_per_command"])

    def invoke(name, command):
        print(f"starting {name}", flush=True)
        with (logs / f"{name}.log").open("x", encoding="utf-8") as log:
            subprocess.run([str(x) for x in command], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           timeout=timeout, check=True)
        print(f"completed {name}", flush=True)

    try:
        pending = []
        for record in records:
            variant = reacnet["samples"][record["sample_id"]]
            receipt = Path(reacnet["runtime_model_root"]) / variant / "inputs" / f"T{record['temperature_K']}" / f"seed-{record['seed']}" / "SUCCESS.json"
            if receipt.is_file():
                verify_existing(record, reacnet)
            else:
                pending.append(record)
        iterator = iter(pending)
        with ThreadPoolExecutor(max_workers=2) as pool:
            active = {}
            def submit_next():
                try:
                    record = next(iterator)
                except StopIteration:
                    return False
                name = "record-" + hashlib.sha256(record["record_id"].encode()).hexdigest()[:16]
                command = [python, ROOT / "scripts/process_isotope_reacnet.py", "--input-manifest", manifest_path,
                           "--config", reacnet_path, "--record-id", record["record_id"]]
                active[pool.submit(invoke, name, command)] = record
                return True
            for _ in range(2):
                if not submit_next():
                    break
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    active.pop(future)
                    future.result()
                for _ in range(len(done)):
                    if not submit_next():
                        break
        inputs, roots = {}, {}
        for sample in samples:
            variant = reacnet["samples"][sample]
            selected = [r for r in records if r["sample_id"] == sample]
            entries, receipts = [], []
            for record in selected:
                verified = verify_existing(record, reacnet)
                receipt = json.loads(Path(verified["success_receipt"]).read_text(encoding="utf-8"))
                receipts.append({"path": verified["success_receipt"], "sha256": verified["success_sha256"]})
                entries.append({"campaign": "heating", "model": config["model"], "variant": variant,
                    "material": "DAP-2", "sample_id": sample, "temperature_K": 1666, "seed": record["seed"],
                    "trajectory": receipt["trajectory"]["path"], "isotope_map": receipt["isotope_map"],
                    "sidecars": {k: v["path"] for k, v in receipt["sidecars"].items()}})
            input_path = out / f"{sample}.input.json"
            with input_path.open("x", encoding="utf-8") as f:
                json.dump({"schema": "pap-h2.isotope-heating-analysis-input/v1", "campaign": "heating",
                    "model": config["model"], "variant": variant, "sample_id": sample,
                    "parameters": {"stepinterval": 1, "frame_fs": 10.0},
                    "record_receipts": receipts, "scope": "three-seed 1666 K interim analysis only", "records": entries}, f, indent=2)
                f.write("\n")
            output = out / sample
            base = [python, ROOT / "scripts/analyze_heating.py", "--input-manifest", input_path,
                    "--structures-manifest", config["structures_manifest"]]
            invoke("rates-" + sample, base + ["--config", config["analysis_config"],
                   "--output-dir", output, "--items", "persistent,channel_rates"])
            invoke("direct-" + sample, base + ["--config", config["direct_config"],
                   "--output-dir", output / "direct_transfer_all", "--items", "asite_perchlorate"])
            invoke("coverage-" + sample, base + ["--config", config["analysis_config"],
                   "--output-dir", output / "direct_coverage", "--items", "isotope_direct_coverage",
                   "--isotope-comparison-config", config["comparison_config"],
                   "--isotope-coverage-rates", output / "direct_transfer_all/audit/asite_perchlorate_rates.csv",
                   "--isotope-coverage-manifest", output / "direct_transfer_all/analysis_manifest.json"])
            invoke("labels-" + sample, base + ["--config", config["analysis_config"],
                   "--output-dir", output / "isotope_labels", "--items", "isotope_labels",
                   "--isotope-exit-ledger", output / "audit/channel_first_exits.csv",
                   "--isotope-destination-ledger", output / "audit/h_destination_events.csv",
                   "--isotope-event-analysis-manifest", output / "analysis_manifest.json"])
            inputs[sample], roots[sample] = input_path, output
        h, hd = Path(config["h_control_root"]), Path(config["h_direct_root"])
        full, mixed = roots[samples[0]], roots[samples[1]]
        common = [python, ROOT / "scripts/analyze_heating.py", "--config", config["analysis_config"],
            "--structures-manifest", config["structures_manifest"], "--isotope-comparison-config", config["comparison_config"],
            "--isotope-control-rates", h / "audit/channel_rates_by_seed.csv", "--isotope-control-rate-manifest", h / "analysis_manifest.json",
            "--isotope-test-rates", full / "audit/channel_rates_by_seed.csv", "--isotope-test-rate-manifest", full / "analysis_manifest.json"]
        invoke("single-temperature-comparison", common + ["--input-manifest", inputs[samples[0]],
            "--output-dir", out / "single_temperature_comparison", "--items", "isotope_single_temperature",
            "--isotope-control-direct-rates", hd / "audit/asite_perchlorate_rates.csv",
            "--isotope-control-direct-manifest", hd / "analysis_manifest.json",
            "--isotope-test-direct-rates", full / "direct_transfer_all/audit/asite_perchlorate_rates.csv",
            "--isotope-test-direct-manifest", full / "direct_transfer_all/analysis_manifest.json",
            "--isotope-control-direct-coverage", Path(config["h_direct_coverage_root"]) / "analysis_manifest.json",
            "--isotope-test-direct-coverage", full / "direct_coverage/analysis_manifest.json"])
        invoke("mixture-null", common + ["--input-manifest", inputs[samples[1]],
            "--output-dir", out / "mixture_null", "--items", "isotope_mixture",
            "--isotope-mixed-rates", mixed / "audit/channel_rates_by_seed.csv",
            "--isotope-mixed-rate-manifest", mixed / "analysis_manifest.json"])
        single_manifest = out / "single_temperature_comparison/analysis_manifest.json"
        direct_status = json.loads(single_manifest.read_text(encoding="utf-8"))["outputs"].get("isotope_direct_transfer")
        unavailable = isinstance(direct_status, dict) and direct_status.get("status") == "unavailable"
        status.update({"status": "complete_with_direct_unavailable" if unavailable else "complete",
                       "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "direct_transfer_status": direct_status or "available",
                       "single_temperature_comparison": str(single_manifest),
                       "mixture_null": str(out / "mixture_null/analysis_manifest.json")})
        atomic_json(status_path, status)
        atomic_json(out / ("PARTIAL.json" if unavailable else "SUCCESS.json"), status)
    except Exception as exc:
        status.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        atomic_json(status_path, status)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
