#!/usr/bin/env python3
"""Run one isolated producer after every explicit isotope trajectory completes."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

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


def input_receipts(manifest, config, reacnet):
    records = manifest["records"]
    if len(records) != 18 or len({r["record_id"] for r in records}) != 18:
        raise ValueError("expected exactly 18 distinct explicitly listed trajectories")
    if dict(Counter(r["sample_id"] for r in records)) != config["expected_sample_counts"]:
        raise ValueError("isotope sample counts do not match the explicit producer configuration")
    if manifest["model"] != config["model"] or reacnet["model"] != config["model"]:
        raise ValueError("isotope model mismatch")
    fixture = Path(config["verified_fixture"])
    fixture_data = json.loads(fixture.read_text(encoding="utf-8"))
    if (fixture_data.get("status") != "complete" or
            fixture_data["reacnet_source"]["source_tree_sha256"] != reacnet["reacnet_source_tree_sha256"]):
        raise ValueError("the baseline-version producer fixture has not passed")
    for artifact in (fixture_data["trajectory"], *fixture_data["sidecars"].values()):
        if sha256(artifact["path"]) != artifact["sha256"]:
            raise ValueError("baseline-version producer fixture artifact changed")
    full_preflight = Path(config["full_d_reacnet_preflight"])
    full_data = json.loads(full_preflight.read_text(encoding="utf-8"))
    if (full_data.get("status") != "complete" or full_data.get("species_frames") != int(reacnet["expected_frames"]) or
            full_data.get("route_atoms") != int(reacnet["expected_atoms"]) or
            full_data["reacnet_source"]["source_tree_sha256"] != reacnet["reacnet_source_tree_sha256"]):
        raise ValueError("full-D real-trajectory ReacNet preflight has not passed")
    for artifact in (full_data["trajectory"], *full_data["sidecars"].values()):
        if sha256(artifact["path"]) != artifact["sha256"]:
            raise ValueError("full-D real-trajectory ReacNet preflight artifact changed")
    for preflight_key in ("real_analysis_preflight", "full_d_analysis_preflight"):
        preflight = Path(config[preflight_key])
        preflight_data = json.loads(preflight.read_text(encoding="utf-8"))
        if (preflight_data.get("status") != "passed" or preflight_data.get("site_count") != 192 or
                preflight_data.get("frame_count") != int(reacnet["expected_frames"]) or
                preflight_data.get("persistent_window_fs") != 500):
            raise ValueError(f"real-trajectory Heating analysis preflight has not passed: {preflight_key}")
        analysis_receipt = preflight_data["analysis_manifest"]
        if sha256(analysis_receipt["path"]) != analysis_receipt["sha256"]:
            raise ValueError("real-trajectory preflight analysis manifest changed")
    for label_key in ("real_isotope_labels_manifest", "full_d_isotope_labels_manifest"):
        label_manifest = Path(config[label_key])
        label_data = json.loads(label_manifest.read_text(encoding="utf-8"))
        if ("isotope_labels" not in label_data.get("items", []) or
                int(label_data.get("outputs", {}).get("isotope_initial_label_rows", 0)) < 1):
            raise ValueError(f"real-trajectory isotope-label preflight has not passed: {label_key}")
        label_root = Path(label_data["output_dir"])
        label_tables = {item["path"]: item for item in label_data["tables"]}
        for relative in ("audit/isotope_initial_first_exits.csv", "tables/isotope_initial_label_summary.csv"):
            if relative not in label_tables or sha256(label_root / relative) != label_tables[relative]["sha256"]:
                raise ValueError("real-trajectory isotope-label table changed")
    result = []
    for record in records:
        path = Path(record["output_dir"]) / "SUCCESS.json"
        if not path.is_file():
            raise FileNotFoundError(f"production trajectory has not completed: {record['record_id']}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("status") != "complete" or data["record"]["record_id"] != record["record_id"]:
            raise ValueError(f"production receipt is not complete: {record['record_id']}")
        for source_key in ("input_manifest", "config", "structure_manifest", "isotope_map"):
            source = data[source_key]
            if sha256(source["path"]) != source["sha256"]:
                raise ValueError(f"production provenance changed: {source_key} for {record['record_id']}")
        if Path(data["input_manifest"]["path"]).resolve() != Path(config["simulation_manifest"]).resolve():
            raise ValueError("production used a different simulation manifest")
        if int(data["trajectory"]["frames"]) != int(reacnet["expected_frames"]):
            raise ValueError("production frame count differs from analysis configuration")
        result.append({"record_id": record["record_id"], "path": str(path), "sha256": sha256(path)})
    return result


def existing_record_receipt(record, reacnet):
    variant = reacnet["samples"][record["sample_id"]]
    root = Path(reacnet["runtime_model_root"]) / variant
    path = root / "inputs" / f"T{record['temperature_K']}" / f"seed-{record['seed']}" / "SUCCESS.json"
    if not path.exists():
        return None
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if (receipt.get("status") != "complete" or receipt.get("record_id") != record["record_id"] or
            receipt["reacnet_source"]["source_tree_sha256"] != reacnet["reacnet_source_tree_sha256"]):
        raise ValueError(f"existing ReacNet receipt does not match: {record['record_id']}")
    for item in (receipt["trajectory"], *receipt["sidecars"].values()):
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError(f"existing ReacNet output changed: {item['path']}")
    return {"path": str(path), "sha256": sha256(path)}


def preflight_existing_reacnet(records, reacnet):
    """Reject partial/running sidecars before the final producer creates output."""
    from process_isotope_reacnet import verify_existing

    counts = {"verified_complete": 0, "not_started": 0}
    for record in records:
        variant = reacnet["samples"][record["sample_id"]]
        root = Path(reacnet["runtime_model_root"]).resolve() / variant
        key = Path(f"T{int(record['temperature_K'])}") / f"seed-{int(record['seed'])}"
        locations = [root / category / key for category in ("records", "views", "inputs")]
        success = locations[2] / "SUCCESS.json"
        if success.is_file():
            verify_existing(record, reacnet)
            counts["verified_complete"] += 1
        elif any(path.exists() or path.is_symlink() for path in locations):
            raise FileExistsError(f"ReacNet record has running or partial artifacts: {record['record_id']}")
        else:
            counts["not_started"] += 1
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--check-inputs", action="store_true")
    args = p.parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.isotope-postprocess-config/v1":
        raise ValueError("unsupported isotope postprocessing configuration")
    manifest_path = Path(config["simulation_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reacnet_path = Path(config["reacnet_config"])
    reacnet = json.loads(reacnet_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pap-h2.isotope-heating-input/v1" or reacnet.get("schema") != "pap-h2.isotope-reacnet-config/v1":
        raise ValueError("unsupported simulation or ReacNet manifest")
    receipts = input_receipts(manifest, config, reacnet)
    existing_reacnet = preflight_existing_reacnet(manifest["records"], reacnet)
    from analyze_heating import verify_isotope_direct_coverage, verify_isotope_direct_source

    h_direct = Path(config["h_direct_root"])
    h_rates = h_direct / "audit/asite_perchlorate_rates.csv"
    h_manifest = h_direct / "analysis_manifest.json"
    h_coverage = Path(config["h_direct_coverage_root"]) / "analysis_manifest.json"
    verify_isotope_direct_source(h_rates, h_manifest)
    verify_isotope_direct_coverage(h_rates, h_manifest, h_coverage)
    if args.check_inputs:
        print(json.dumps({"status": "ready", "records": len(receipts), "existing_reacnet": existing_reacnet}, indent=2))
        return 0
    out = args.output_root.resolve()
    expected_parent = Path(reacnet["runtime_model_root"]).resolve() / reacnet["samples"]["DAP-2_nh-d"]
    if out == expected_parent or not out.is_relative_to(expected_parent):
        raise ValueError("producer output must be an explicit child of the full-D variant runtime")
    out.mkdir(parents=True, exist_ok=False)
    status = {"schema": "pap-h2.isotope-postprocess/v1", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "config": {"path": str(config_path), "sha256": sha256(config_path)},
              "input_receipts": receipts, "records": {}, "claim_boundary": config["claim_boundary"]}
    status_path = out / "producer_status.json"
    atomic_json(status_path, status)
    logs = out / "logs"
    logs.mkdir()
    timeout = int(config["timeout_seconds_per_command"])
    python = config["python"]

    def invoke(name, command):
        print(f"starting {name}", flush=True)
        with (logs / f"{name}.log").open("x", encoding="utf-8") as log:
            subprocess.run([str(x) for x in command], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           timeout=timeout, check=True)
        print(f"completed {name}", flush=True)

    try:
        pending_records = []
        for record in manifest["records"]:
            existing = existing_record_receipt(record, reacnet)
            if existing:
                status["records"][record["record_id"]] = {"status": "reused", "receipt": existing}
            else:
                pending_records.append(record)
        atomic_json(status_path, status)
        workers = int(config["record_workers"])
        if workers < 1 or workers > 4:
            raise ValueError("record_workers must be between 1 and 4")
        iterator = iter(pending_records)
        with ThreadPoolExecutor(max_workers=workers) as pool:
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
            for _ in range(workers):
                if not submit_next():
                    break
            while active:
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    record = active.pop(future)
                    future.result()
                    receipt = existing_record_receipt(record, reacnet)
                    if not receipt:
                        raise ValueError("record completed without a validated receipt")
                    status["records"][record["record_id"]] = {"status": "complete", "receipt": receipt}
                    atomic_json(status_path, status)
                for _ in range(len(finished)):
                    if not submit_next():
                        break

        for sample in ("DAP-2_nh-d", "DAP-2_nh-d50-random"):
            invoke("aggregate-" + sample, [python, ROOT / "scripts/process_isotope_reacnet.py",
                "--input-manifest", manifest_path, "--config", reacnet_path, "--aggregate-sample", sample])

        analysis_roots = {}
        for sample in ("DAP-2_nh-d", "DAP-2_nh-d50-random"):
            variant = reacnet["samples"][sample]
            input_manifest = Path(reacnet["runtime_model_root"]) / variant / "analysis_input_manifest.json"
            analysis_root = Path(config["data_model_root"]) / variant
            if analysis_root.exists():
                raise FileExistsError(f"analysis output already exists: {analysis_root}")
            base = [python, ROOT / "scripts/analyze_heating.py", "--input-manifest", input_manifest,
                    "--structures-manifest", config["structures_manifest"]]
            invoke("rates-" + sample, base + ["--config", config["analysis_config"],
                   "--output-dir", analysis_root, "--items", "persistent,channel_rates"])
            invoke("direct-" + sample, base + ["--config", config["direct_config"],
                   "--output-dir", analysis_root / "direct_transfer_all", "--items", "asite_perchlorate"])
            invoke("coverage-" + sample, base + ["--config", config["analysis_config"],
                   "--output-dir", analysis_root / "direct_coverage", "--items", "isotope_direct_coverage",
                   "--isotope-comparison-config", config["comparison_config"],
                   "--isotope-coverage-rates", analysis_root / "direct_transfer_all/audit/asite_perchlorate_rates.csv",
                   "--isotope-coverage-manifest", analysis_root / "direct_transfer_all/analysis_manifest.json"])
            invoke("labels-" + sample, base + ["--config", config["analysis_config"],
                   "--output-dir", analysis_root / "isotope_labels", "--items", "isotope_labels",
                   "--isotope-exit-ledger", analysis_root / "audit/channel_first_exits.csv",
                   "--isotope-destination-ledger", analysis_root / "audit/h_destination_events.csv",
                   "--isotope-event-analysis-manifest", analysis_root / "analysis_manifest.json"])
            analysis_roots[sample] = analysis_root

        full = analysis_roots["DAP-2_nh-d"]
        mixed = analysis_roots["DAP-2_nh-d50-random"]
        h = Path(config["h_control_root"])
        hd = Path(config["h_direct_root"])
        full_input = Path(reacnet["runtime_model_root"]) / reacnet["samples"]["DAP-2_nh-d"] / "analysis_input_manifest.json"
        mixed_input = Path(reacnet["runtime_model_root"]) / reacnet["samples"]["DAP-2_nh-d50-random"] / "analysis_input_manifest.json"
        common = [python, ROOT / "scripts/analyze_heating.py", "--config", config["analysis_config"],
                  "--structures-manifest", config["structures_manifest"],
                  "--isotope-comparison-config", config["comparison_config"],
                  "--isotope-control-rates", h / "audit/channel_rates_by_seed.csv",
                  "--isotope-control-rate-manifest", h / "analysis_manifest.json",
                  "--isotope-test-rates", full / "audit/channel_rates_by_seed.csv",
                  "--isotope-test-rate-manifest", full / "analysis_manifest.json"]
        comparison = full / "isotope_comparison"
        invoke("compare-full", common + ["--input-manifest", full_input, "--output-dir", comparison,
            "--items", "isotope_compare", "--isotope-control-direct-rates", hd / "audit/asite_perchlorate_rates.csv",
            "--isotope-control-direct-manifest", hd / "analysis_manifest.json",
            "--isotope-test-direct-rates", full / "direct_transfer_all/audit/asite_perchlorate_rates.csv",
            "--isotope-test-direct-manifest", full / "direct_transfer_all/analysis_manifest.json",
            "--isotope-control-direct-coverage", Path(config["h_direct_coverage_root"]) / "analysis_manifest.json",
            "--isotope-test-direct-coverage", full / "direct_coverage/analysis_manifest.json"])
        invoke("compare-mixture", common + ["--input-manifest", mixed_input,
            "--output-dir", mixed / "isotope_mixture", "--items", "isotope_mixture",
            "--isotope-mixed-rates", mixed / "audit/channel_rates_by_seed.csv",
            "--isotope-mixed-rate-manifest", mixed / "analysis_manifest.json"])
        deviation_records = []
        seen_h = set()
        for record in manifest["records"]:
            baseline = Path(record["baseline_input_manifest"]).parent
            if baseline not in seen_h:
                seen_h.add(baseline)
                source, validation = baseline / "model_devi.out", baseline / "validation.json"
                deviation_records.append({"sample_id": "DAP-2", "temperature_K": record["temperature_K"],
                    "seed": record["seed"], "path": str(source), "sha256": sha256(source),
                    "verification": {"path": str(validation), "sha256": sha256(validation)}})
            run = Path(record["output_dir"])
            source, validation = run / "model_devi.out", run / "SUCCESS.json"
            deviation_records.append({"sample_id": record["sample_id"], "temperature_K": record["temperature_K"],
                "seed": record["seed"], "path": str(source), "sha256": sha256(source),
                "verification": {"path": str(validation), "sha256": sha256(validation)}})
        if len(deviation_records) != 33:
            raise ValueError("expected 15 unique H and 18 isotope model-deviation records")
        deviation_input = out / "model_deviation_input.json"
        with deviation_input.open("x", encoding="utf-8") as f:
            json.dump({"schema": "pap-h2.isotope-model-deviation-input/v1", "model": config["model"],
                       "records": deviation_records}, f, indent=2)
            f.write("\n")
        invoke("model-disagreement", [python, ROOT / "scripts/analyze_heating.py", "--input-manifest", full_input,
            "--config", config["analysis_config"], "--structures-manifest", config["structures_manifest"],
            "--output-dir", full / "isotope_model_disagreement", "--items", "isotope_deviation",
            "--isotope-deviation-input", deviation_input, "--isotope-deviation-config", config["model_deviation_config"]])
        figure_root = Path(config["figure_model_root"]) / reacnet["samples"]["DAP-2_nh-d"]
        invoke("plot-isotope", [python, ROOT / "scripts/plot_heating.py", "--data-dir", comparison,
                                 "--output-dir", figure_root, "--items", "isotope-comparison"])
        direct_status = json.loads((comparison / "analysis_manifest.json").read_text(encoding="utf-8"))["outputs"].get("isotope_direct_transfer")
        unavailable = isinstance(direct_status, dict) and direct_status.get("status") == "unavailable"
        status.update({"status": "rendered_with_direct_unavailable_pending_qa" if unavailable else "rendered_pending_strict_figure_qa",
                       "direct_transfer_status": direct_status or "available",
                       "finished_utc": datetime.now(timezone.utc).isoformat(),
                       "analysis_roots": {k: str(v) for k, v in analysis_roots.items()}, "figure_root": str(figure_root)})
        atomic_json(status_path, status)
    except Exception as exc:
        status.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                       "finished_utc": datetime.now(timezone.utc).isoformat()})
        atomic_json(status_path, status)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
