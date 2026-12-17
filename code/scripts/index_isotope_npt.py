#!/usr/bin/env python3
"""Index completed per-record NPT segments without moving production files."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import uuid


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = {"DAP-2_nh-d", "DAP-2_nh-d50-random"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    input_path, config_path = args.input_manifest.resolve(), args.config.resolve()
    inputs = json.loads(input_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (inputs.get("schema") != "pap-h2.isotope-heating-input/v1" or
            config.get("schema") != "pap-h2.isotope-heating-config/v1" or inputs["model"] != config["model"]):
        raise ValueError("incompatible explicit isotope inputs and heating configuration")
    output = args.output_root.resolve()
    if output != (ROOT / "runtime/npt300" / inputs["model"]).resolve():
        raise ValueError("output must be the specified model's runtime/npt300 directory")
    production_root = (ROOT / "runtime/heating" / inputs["model"]).resolve()
    results, pending = [], []
    for record in inputs["records"]:
        sample = record["sample_id"]
        temperature, seed = int(record["temperature_K"]), int(record["seed"])
        if sample not in SAMPLES or record["record_id"] != f"{sample}/T{temperature}/seed-{seed}":
            raise ValueError("record does not match the isotope directory contract")
        source = Path(record["output_dir"]).resolve()
        if source != production_root / sample / f"T{temperature}" / f"seed-{seed}":
            raise ValueError("production source is outside the expected sample/temperature/seed path")
        success = source / "SUCCESS.json"
        if not success.is_file():
            pending.append(record["record_id"])
            continue
        receipt = json.loads(success.read_text(encoding="utf-8"))
        if (receipt.get("status") != "complete" or receipt["record"]["record_id"] != record["record_id"] or
                receipt["input_manifest"]["sha256"] != sha256(input_path) or
                receipt["config"]["sha256"] != sha256(config_path)):
            raise ValueError(f"production receipt or provenance mismatch: {record['record_id']}")
        files = {name: source / name for name in ("restart.npt_final", "dump_npt_freq-1000.lammpstrj")}
        if not all(path.is_file() for path in files.values()):
            raise FileNotFoundError(f"completed record has missing NPT artifacts: {record['record_id']}")
        artifact_hashes = {name: sha256(path) for name, path in files.items()}
        destination = output / sample / f"seed-{seed}" / f"T{temperature}"
        if destination.exists() or destination.is_symlink():
            manifest = json.loads((destination / "npt_index_manifest.json").read_text(encoding="utf-8"))
            if (manifest.get("record_id") != record["record_id"] or
                    manifest.get("simulation_success_sha256") != sha256(success) or
                    any(not (destination/name).is_symlink() or (destination/name).resolve() != path or
                        manifest["artifacts"][name]["sha256"] != artifact_hashes[name] for name, path in files.items())):
                raise FileExistsError(f"existing NPT index differs; refusing to overwrite: {destination}")
            results.append({"record_id": record["record_id"], "status": "verified_existing", "path": str(destination)})
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"
        staging.mkdir(exist_ok=False)
        for name, path in files.items():
            os.symlink(path, staging / name)
        manifest = {"schema": "pap-h2.isotope-npt-index/v1", "record_id": record["record_id"],
                    "sample_id": sample, "temperature_K": temperature, "seed": seed,
                    "stage": "300 K and 1 bar NPT segment within this heating record",
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "input_manifest": {"path": str(input_path), "sha256": sha256(input_path)},
                    "config": {"path": str(config_path), "sha256": sha256(config_path)},
                    "simulation_success": str(success), "simulation_success_sha256": sha256(success),
                    "artifacts": {name: {"path": str(path), "sha256": artifact_hashes[name]} for name, path in files.items()},
                    "indexer": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
                    "note": "Symlinks index original files; each temperature has its own production NPT segment."}
        (staging / "npt_index_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)
        results.append({"record_id": record["record_id"], "status": "created", "path": str(destination)})
    print(json.dumps({"indexed": results, "pending": pending}, indent=2))


if __name__ == "__main__":
    main()
