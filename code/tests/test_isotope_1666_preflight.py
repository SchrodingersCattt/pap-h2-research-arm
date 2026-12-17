import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_interim_check_refuses_missing_seed_without_writing_output(tmp_path):
    records = []
    for sample in ("DAP-2_nh-d", "DAP-2_nh-d50-random"):
        for seed in (1, 2, 3):
            folder = tmp_path / sample / "T1666" / f"seed-{seed}"
            folder.mkdir(parents=True)
            record = {"record_id": f"{sample}/T1666/seed-{seed}", "sample_id": sample,
                      "temperature_K": 1666, "seed": seed, "output_dir": str(folder)}
            records.append(record)
            if not (sample.endswith("random") and seed == 3):
                (folder / "SUCCESS.json").write_text(json.dumps({"status": "complete", "record": record}))
    manifest = tmp_path / "simulation.json"
    manifest.write_text(json.dumps({"schema": "pap-h2.isotope-heating-input/v1", "model": "ft_iter7", "records": records}))
    reacnet = tmp_path / "reacnet.json"
    reacnet.write_text(json.dumps({"model": "ft_iter7"}))
    comparison = tmp_path / "comparison.json"
    comparison.write_text(json.dumps({"mixed_isotope_model": {"temperature_K": 1666}}))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"schema": "pap-h2.isotope-postprocess-config/v1", "model": "ft_iter7",
        "simulation_manifest": str(manifest), "reacnet_config": str(reacnet), "comparison_config": str(comparison)}))
    output = tmp_path / "never-created"
    command = [sys.executable, str(ROOT / "scripts/run_isotope_1666_preflight.py"), "--config", str(config),
               "--output-root", str(output), "--check-inputs"]
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert not output.exists()
    last = records[-1]
    (Path(last["output_dir"]) / "SUCCESS.json").write_text(json.dumps({"status": "complete", "record": last}))
    assert subprocess.run(command, capture_output=True).returncode == 0
    assert not output.exists()
