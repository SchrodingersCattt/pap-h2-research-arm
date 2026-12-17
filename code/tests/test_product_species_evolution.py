"""Check connectivity counts and provenance at the MD-to-figure boundary."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _lib.product_species_evolution import read_species, run  # noqa: E402
from products.plot_product_evidence import log_display_bounds  # noqa: E402


GRAPHS = {"NH3": "[H][N]([H])[H]", "NH4": "[H][N]([H])([H])[H]",
          "HNCO": "[H][N][C][O]", "NCO": "[N][C][O]"}


def test_log_plot_masks_zero_and_only_nonpositive_lower_bounds():
    mean, lower, upper = log_display_bounds([0, 1 / 3, 2, 10], [0, 1, 1, 0])
    assert np.isnan(mean[0]) and np.isnan(lower[0]) and np.isnan(upper[0])
    assert mean[1] == pytest.approx(1 / 3)
    assert np.isnan(lower[1]) and upper[1] == pytest.approx(4 / 3)
    np.testing.assert_allclose(lower[2:], [1, 10])
    np.testing.assert_allclose(upper[2:], [3, 10])


def test_read_species_keeps_similar_connectivities_separate(tmp_path):
    path = tmp_path / "species"
    path.write_text(
        "Timestep 0: [H][N]([H])([H])[H] 9 [N][C][O] 4\n"
        "Timestep 100: [H][N]([H])[H] 2 [H][N][C][O] 3 [N][C][O] 7\n",
        encoding="utf-8",
    )
    steps, values = read_species(path, GRAPHS)
    np.testing.assert_array_equal(steps, [0, 100])
    np.testing.assert_array_equal(values, [[0, 9, 0, 4], [2, 0, 3, 7]])


def test_rejects_malformed_or_duplicate_graph_rows(tmp_path):
    path = tmp_path / "species"
    path.write_text("Timestep 0: [N][C][O] 1 [N][C][O] 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate graph"):
        read_species(path, GRAPHS)
    path.write_text("Timestep 0: [N][C][O]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unpaired"):
        read_species(path, GRAPHS)


def test_run_records_seed_mean_sd_and_input_hashes(tmp_path):
    seeds = [1, 2, 3]
    materials = ["DAP-2", "PAP-2", "PAP-H2"]
    records = []
    for material_index, material in enumerate(materials):
        for seed in seeds:
            sidecar = tmp_path / material / f"seed-{seed}" / "species"
            sidecar.parent.mkdir(parents=True)
            sidecar.write_text(f"Timestep 0: [H][N]([H])([H])[H] 4\n"
                               f"Timestep 100: [H][N]([H])[H] {seed + material_index}\n", encoding="utf-8")
            digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
            records.append({"material": material, "temperature_K": 1666, "seed": seed,
                            "model": "model", "variant": "variant", "returncode": 0,
                            "sidecars": {"species": {"path": str(sidecar), "sha256": digest}}})
    source = tmp_path / "run.json"
    source.write_text(json.dumps({"campaign": "heating", "model": "model", "variant": "variant",
                                  "output_root": str(tmp_path), "records": records}), encoding="utf-8")
    (tmp_path / "runtime.yaml").write_text("runtime_path: /example\nsource_repository: example\nsource_commit: deadbeef\n", encoding="utf-8")
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"schema": "pap-h2.product-species-selection/v2", "materials": materials,
                                     "temperature_K": 1666, "seeds": seeds, "timestep_fs": 0.1,
                                     "expected_frame_count": 2, "expected_step_interval": 100,
                                     "reacnet_runtime_manifest": "runtime.yaml",
                                     "species": GRAPHS, "claim_boundary": "Connectivity only."}), encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("variants:\n  variant:\n    model: model\n", encoding="utf-8")
    structures = tmp_path / "structures.yaml"
    structures.write_text("structures: []\n", encoding="utf-8")
    output = tmp_path / "plots"
    kwargs = dict(input_manifest=source, selection_config=selection, analysis_config=config,
                  structures_manifest=structures, output_dir=output,
                  entry_script=Path(__file__), repo_root=tmp_path)
    run(**kwargs)
    with (output / "product_species_evolution.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert float(rows[0]["NH3_mean"]) == 0
    assert float(rows[0]["NH4_mean"]) == 4
    assert float(rows[1]["time_ps"]) == 0.01
    assert float(rows[1]["NH3_mean"]) == 2
    assert float(rows[1]["NH3_sd"]) == 1
    assert float(rows[5]["NH3_mean"]) == 4
    assert rows[5]["material"] == "PAP-H2"
    manifest = json.loads((output / "product_species_evolution.analysis_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["inputs"]["species_sidecars"]) == 9
    assert manifest["materials"] == materials
    assert manifest["numbers"]["DAP-2"]["HNCO"]["peak_mean_time_ps"] is None
    assert manifest["output"]["sha256"] == hashlib.sha256((output / "product_species_evolution.csv").read_bytes()).hexdigest()
    (tmp_path / "DAP-2" / "seed-2" / "species").write_text("Timestep 0: [N][C][O] 4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        run(**kwargs)

    records.pop()
    source.write_text(json.dumps({"campaign": "heating", "model": "model", "variant": "variant",
                                  "output_root": str(tmp_path), "records": records}), encoding="utf-8")
    with pytest.raises(ValueError, match="material/seed pairs"):
        run(**kwargs)
