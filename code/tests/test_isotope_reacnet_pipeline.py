"""Test immutable assembly of isotope ReacNet inputs."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import process_isotope_reacnet as pipeline


def test_disconnected_progress_stream_does_not_invalidate_results():
    class BrokenStream:
        def write(self, _):
            raise BrokenPipeError("observer disconnected")

        def flush(self):
            raise BrokenPipeError("observer disconnected")

    pipeline.progress("already completed", stream=BrokenStream())


def test_aggregate_requires_complete_untampered_receipts(tmp_path):
    sample, variant = "DAP-2_nh-d", "reacnet-si01-10fs-dap2-nh-d"
    config = {"samples": {sample: variant}, "runtime_model_root": str(tmp_path / "reacnet"),
              "model": "ft_iter7", "chemical_material": "DAP-2", "stepinterval": 1,
              "frame_fs": 10.0, "ase_cutoff_mult": 1.2, "claim_boundary": "test"}
    records = [{"record_id": f"{sample}/T1666/seed-{seed}", "sample_id": sample,
                "temperature_K": 1666, "seed": seed} for seed in (1, 2)]
    manifest = tmp_path / "manifest.json"
    cfg = tmp_path / "config.json"
    manifest.write_text("{}", encoding="utf-8")
    cfg.write_text("{}", encoding="utf-8")
    artifact = tmp_path / "view"
    artifact.write_text("original", encoding="utf-8")
    info = {"path": str(artifact), "sha256": pipeline.sha256(artifact)}
    sidecars = {role: info for role in ("species", "reactions", "route", "moname", "reactionevent")}
    for record in records:
        directory = tmp_path / "reacnet" / variant / "inputs" / pipeline.record_key(record)
        directory.mkdir(parents=True)
        receipt = {"status": "complete", "record_id": record["record_id"], "trajectory": info,
                   "sidecars": sidecars, "isotope_map": {"path": "map", "sha256": "hash"}}
        (directory / "SUCCESS.json").write_text(json.dumps(receipt), encoding="utf-8")
    artifact.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed after processing"):
        pipeline.aggregate(records, config, sample, manifest, cfg)
    artifact.write_text("original", encoding="utf-8")
    pipeline.aggregate(records, config, sample, manifest, cfg)
    result = json.loads((tmp_path / "reacnet" / variant / "analysis_input_manifest.json").read_text())
    assert len(result["records"]) == 2
    assert all(row["material"] == "DAP-2" and row["sample_id"] == sample for row in result["records"])
    with pytest.raises(FileExistsError):
        pipeline.aggregate(records, config, sample, manifest, cfg)


def test_verify_existing_checks_receipt_coverage_and_hashes(tmp_path, monkeypatch):
    root, variant = tmp_path / "runtime", "variant"
    directory = root / variant / "inputs/T1666/seed-1"
    directory.mkdir(parents=True)
    simulation = tmp_path / "simulation"
    simulation.mkdir()
    success = simulation / "SUCCESS.json"
    success.write_text("simulation", encoding="utf-8")
    isotope_map = tmp_path / "map.json"
    isotope_map.write_text("map", encoding="utf-8")
    artifact = tmp_path / "artifact"
    artifact.write_text("data", encoding="utf-8")
    info = lambda p: {"path": str(p), "sha256": pipeline.sha256(p)}
    roles = ("species", "reactions", "route", "moname", "reactionevent")
    record = {"record_id": "x", "sample_id": "D", "temperature_K": 1666, "seed": 1,
              "isotope_map": str(isotope_map), "output_dir": str(simulation)}
    receipt = {"status": "complete", "record_id": "x", "species_frames": 2, "route_atoms": 3,
               "reacnet_source": {"source_tree_sha256": "source"}, "trajectory": info(artifact),
               "isotope_map": info(isotope_map), "simulation_success": info(success),
               "view_manifest": info(artifact), "reacnet_manifest": info(artifact),
               "sidecars": {role: info(artifact) for role in roles}}
    (directory / "SUCCESS.json").write_text(json.dumps(receipt), encoding="utf-8")
    config = {"runtime_model_root": str(root), "samples": {"D": variant}, "expected_frames": 2,
              "expected_atoms": 3, "reacnet_source_tree_sha256": "source", "reacnet_source_runtime": str(tmp_path)}
    monkeypatch.setattr(pipeline, "source_tree_sha256", lambda _: "source")
    assert pipeline.verify_existing(record, config)["status"] == "verified_complete"
    artifact.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        pipeline.verify_existing(record, config)
