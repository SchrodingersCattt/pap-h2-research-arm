import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_isotope_postprocessing import input_receipts, preflight_existing_reacnet


def test_producer_detects_partial_reacnet_before_output_is_created(tmp_path):
    record = {"record_id": "sample/T1666/seed-1", "sample_id": "sample", "temperature_K": 1666, "seed": 1}
    reacnet = {"runtime_model_root": str(tmp_path), "samples": {"sample": "variant"}}
    assert preflight_existing_reacnet([record], reacnet) == {"verified_complete": 0, "not_started": 1}
    partial = tmp_path / "variant/views/T1666/seed-1"
    partial.mkdir(parents=True)
    with pytest.raises(FileExistsError, match="running or partial artifacts"):
        preflight_existing_reacnet([record], reacnet)
    assert partial.is_dir()


def test_producer_refuses_incomplete_trajectory_set(tmp_path):
    fixture = tmp_path / "fixture.json"
    artifact = tmp_path / "fixture-artifact"
    artifact.write_text("fixture", encoding="utf-8")
    import hashlib
    artifact_record = {"path": str(artifact), "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}
    fixture.write_text(json.dumps({"status": "complete", "reacnet_source": {"source_tree_sha256": "source"},
                                   "species_frames": 10001, "route_atoms": 7296,
                                   "trajectory": artifact_record, "sidecars": {"species": artifact_record}}))
    preflight = tmp_path / "preflight.json"
    preflight.write_text(json.dumps({"status": "passed", "site_count": 192, "frame_count": 10001,
                                     "persistent_window_fs": 500, "analysis_manifest": artifact_record}))
    labels = tmp_path / "labels.json"
    label_root = tmp_path / "labels"
    (label_root / "audit").mkdir(parents=True)
    (label_root / "tables").mkdir()
    label_tables = []
    for rel in ("audit/isotope_initial_first_exits.csv", "tables/isotope_initial_label_summary.csv"):
        path = label_root / rel
        path.write_text("table", encoding="utf-8")
        label_tables.append({"path": rel, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    labels.write_text(json.dumps({"items": ["isotope_labels"], "output_dir": str(label_root),
                                  "tables": label_tables, "outputs": {"isotope_initial_label_rows": 1}}))
    records = []
    source = tmp_path / "source.json"
    source.write_text("{}", encoding="utf-8")
    source_record = {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    for i in range(18):
        folder = tmp_path / f"seed-{i}"
        folder.mkdir()
        record = {"record_id": f"record-{i}", "sample_id": "full" if i < 15 else "mixed", "output_dir": str(folder)}
        records.append(record)
        if i < 17:
            (folder / "SUCCESS.json").write_text(json.dumps({"status": "complete", "record": record,
                "trajectory": {"frames": 10001}, **{k: source_record for k in ("input_manifest", "config", "structure_manifest", "isotope_map")}}))
    manifest = {"model": "ft_iter7", "records": records}
    config = {"model": "ft_iter7", "verified_fixture": str(fixture), "real_analysis_preflight": str(preflight),
              "full_d_analysis_preflight": str(preflight), "real_isotope_labels_manifest": str(labels),
              "full_d_isotope_labels_manifest": str(labels),
              "full_d_reacnet_preflight": str(fixture), "simulation_manifest": str(source),
              "expected_sample_counts": {"full": 15, "mixed": 3}}
    reacnet = {"model": "ft_iter7", "expected_frames": 10001, "expected_atoms": 7296, "reacnet_source_tree_sha256": "source"}
    with pytest.raises(FileNotFoundError, match="has not completed"):
        input_receipts(manifest, config, reacnet)
    (tmp_path / "seed-17/SUCCESS.json").write_text(json.dumps({"status": "complete", "record": records[-1],
        "trajectory": {"frames": 10001}, **{k: source_record for k in ("input_manifest", "config", "structure_manifest", "isotope_map")}}))
    assert len(input_receipts(manifest, config, reacnet)) == 18
