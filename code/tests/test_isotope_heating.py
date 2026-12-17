"""Validate production dump gates and event fixture isotope identities."""
from io import StringIO
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preflight_isotope_event import extract_frames, species_counts
import run_isotope_heating as heating
from run_isotope_heating import validate_dump


def frame(step, label=2, n=3):
    rows = [f"1 {7 if label == 1 else 1} H 0 0 0\n",
            f"2 {7 if label == 2 else 1} H 1 0 0\n", "3 3 N 2 0 0\n"]
    return (f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{n}\n"
            "ITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n"
            "ITEM: ATOMS id type element x y z\n" + "".join(rows))


def test_production_dump_checks_frame_count_and_label_at_both_boundaries(tmp_path):
    path = tmp_path / "dump.lammpstrj"
    path.write_text(frame(0) + frame(100) + frame(200), encoding="utf-8", newline="\n")
    result = validate_dump(path, expected_atoms=3, expected_frames=3, final_step=200, isotope_ids={2})
    assert result["frames"] == 3
    assert result["first_timestep"] == 0 and result["last_timestep"] == 200
    path.write_text(frame(0) + frame(100) + frame(200, label=1), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="isotope types|D labels"):
        validate_dump(path, expected_atoms=3, expected_frames=3, final_step=200, isotope_ids={2})


def test_fixture_extracts_real_frames_and_marks_only_requested_h():
    source = StringIO(frame(0, label=None) + frame(100, label=None) + frame(200, label=None))
    original, labeled = StringIO(), StringIO()
    extract_frames(source, original, labeled, [1, 2], label_id=2, expected_atoms=3)
    assert "ITEM: TIMESTEP\n0\n" not in original.getvalue()
    assert original.getvalue().count("2 1 H 1 0 0") == 2
    assert labeled.getvalue().count("2 7 H 1 0 0") == 2


def test_baseline_species_comparison_ignores_order_but_not_counts():
    assert species_counts("Timestep 0: A 2 B 3") == species_counts("Timestep 100: B 3 A 2")
    assert species_counts("Timestep 0: A 2 B 3") != species_counts("Timestep 0: A 3 B 2")


def test_startup_failure_writes_a_durable_status(tmp_path, monkeypatch):
    import json
    model_root = tmp_path / "heating" / "ft_iter7"
    data = tmp_path / "conf.lmp"
    data.write_text("structure", encoding="utf-8")
    digest = heating.sha256(data)
    structure = tmp_path / "structure.json"
    structure.write_text(json.dumps({"materials": {"DAP-2": {"lammps_data_sha256": digest}}}), encoding="utf-8")
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"output": {"sha256": digest}, "sample_id": "DAP-2_nh-d",
                                  "trajectory_seed": None, "selected_atom_ids_one_based": [2]}), encoding="utf-8")
    models = []
    for index in range(4):
        path = tmp_path / f"model-{index}"
        path.write_text(str(index), encoding="utf-8")
        models.append({"path": str(path), "sha256": heating.sha256(path)})
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"model_id": "ft_iter7", "material": "DAP-2", "temperature_K": 1666,
                                    "seed": 1, "models": models}), encoding="utf-8")
    input_manifest, config_path = tmp_path / "input.json", tmp_path / "config.json"
    input_manifest.write_text("{}", encoding="utf-8")
    config_path.write_text("{}", encoding="utf-8")
    output = model_root / "DAP-2_nh-d" / "T1666" / "seed-1"
    record = {"record_id": "test", "sample_id": "DAP-2_nh-d", "temperature_K": 1666, "seed": 1,
              "structure_manifest": str(structure), "isotope_map": str(labels), "lammps_data": str(data),
              "baseline_input_manifest": str(baseline), "output_dir": str(output)}
    config = {"output_model_root": str(model_root), "chemical_material": "DAP-2", "model": "ft_iter7",
              "claim_boundary": "test", "renderer": "unused", "validator": "unused"}
    monkeypatch.setattr(heating, "repository_head", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("git unavailable")))
    with pytest.raises(RuntimeError, match="git unavailable"):
        heating.run_record(record, config, input_manifest, config_path, {})
    status = json.loads((output / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "failed" and "git unavailable" in status["error"]
