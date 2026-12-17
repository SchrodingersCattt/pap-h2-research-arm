"""Exercise isotope outputs through the public Heating analysis entrance."""
import json
import hashlib
import math
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_scenario_and_rate_comparison_use_explicit_inputs(tmp_path):
    variant = "isotope-test"
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps({"records": [{"campaign": "heating", "model": "ft_iter7",
        "variant": variant, "material": "DAP-2", "temperature_K": 1666, "seed": 1,
        "trajectory": "/unused/table-only.lammpstrj"}]}), encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"materials": {"DAP-2": {}}, "variants": {
        variant: {"model": "ft_iter7", "persistent": {"persistence_fs": 500}}}}), encoding="utf-8")
    structures = tmp_path / "structures.json"
    structures.write_text("{}", encoding="utf-8")
    scenario_config = ROOT / "configs/dap2_isotope_comparison.json"
    base = [sys.executable, str(ROOT / "scripts/analyze_heating.py"), "--input-manifest", str(manifest),
            "--config", str(config), "--structures-manifest", str(structures),
            "--isotope-comparison-config", str(scenario_config)]
    scenario_output = tmp_path / "scenario"
    subprocess.run(base + ["--output-dir", str(scenario_output), "--items", "isotope_scenario"], check=True)
    scenarios = pd.read_csv(scenario_output / "tables/reactant_vibrational_scenarios.csv")
    assert len(scenarios) == 9 and scenarios["scope"].str.contains("not a KIE").all()
    receipt = json.loads((scenario_output / "analysis_manifest.json").read_text())
    assert receipt["isotope_comparison_config"]["sha256"]
    assert "not an experimental KIE" in receipt["scientific_contract"]["isotope_claim_limit"]

    rows = []
    for temperature in (1666, 1818, 2000, 2222, 2500):
        for seed in (1, 2, 3):
            rows.append({"material": "DAP-2", "method": "persistent_first_exit", "window_frames": 50,
                         "channel_id": "PX-NH", "temperature_K": temperature, "seed": seed,
                         "events": 10, "rate_s^-1": math.exp(30 - 80 / (0.008314462618 * temperature))})
    h_root, d_root = tmp_path / "h_analysis", tmp_path / "d_analysis"
    (h_root / "audit").mkdir(parents=True)
    (d_root / "audit").mkdir(parents=True)
    control, isotope = h_root / "audit/channel_rates_by_seed.csv", d_root / "audit/channel_rates_by_seed.csv"
    pd.DataFrame(rows).to_csv(control, index=False)
    pd.DataFrame(rows).assign(**{"rate_s^-1": lambda frame: frame["rate_s^-1"] / 2}).to_csv(isotope, index=False)
    for root, rate in ((h_root, control), (d_root, isotope)):
        (root / "analysis_manifest.json").write_text(json.dumps({"output_dir": str(root),
            "items": ["channel_rates"], "scientific_contract": {"persistent_window_fs": 500},
            "tables": [{"path": "audit/channel_rates_by_seed.csv", "sha256": hashlib.sha256(rate.read_bytes()).hexdigest()}]}), encoding="utf-8")
    output = tmp_path / "comparison"
    subprocess.run(base + ["--output-dir", str(output), "--items", "isotope_compare",
        "--isotope-control-rates", str(control), "--isotope-test-rates", str(isotope),
        "--isotope-control-rate-manifest", str(h_root / "analysis_manifest.json"),
        "--isotope-test-rate-manifest", str(d_root / "analysis_manifest.json")], check=True)
    observed = pd.read_csv(output / "tables/isotope_kie_by_temperature.csv")
    assert len(observed) == 5 and (abs(observed["h_over_d"] - 2) < 1e-10).all()

    isotope_map = tmp_path / "isotope_map.json"
    isotope_map.write_text(json.dumps({"selected_atom_ids_one_based": [12]}), encoding="utf-8")
    map_hash = hashlib.sha256(isotope_map.read_bytes()).hexdigest()
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["records"][0]["isotope_map"] = {"path": str(isotope_map), "sha256": map_hash}
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    source = tmp_path / "events"
    (source / "audit").mkdir(parents=True)
    common = {"material": "DAP-2", "temperature_K": 1666, "seed": 1, "site": 0, "exit_frame": 4}
    exits = source / "audit/channel_first_exits.csv"
    destinations = source / "audit/h_destination_events.csv"
    pd.DataFrame([{**common, "pathway": "n_h"}]).to_csv(exits, index=False)
    pd.DataFrame([{**common, "channels": "PX-NH", "h_atom": 12}]).to_csv(destinations, index=False)
    event_manifest = source / "analysis_manifest.json"
    event_manifest.write_text(json.dumps({"output_dir": str(source), "items": ["channel_rates"],
        "tables": [{"path": "audit/" + path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                   for path in (exits, destinations)]}), encoding="utf-8")
    labels_output = tmp_path / "labels"
    subprocess.run(base + ["--output-dir", str(labels_output), "--items", "isotope_labels",
        "--isotope-exit-ledger", str(exits), "--isotope-destination-ledger", str(destinations),
        "--isotope-event-analysis-manifest", str(event_manifest)], check=True)
    labels = pd.read_csv(labels_output / "audit/isotope_initial_first_exits.csv")
    assert labels.iloc[0]["initial_isotope_label"] == "initial-D"


def test_direct_comparison_requires_hashed_all_occurrence_sources(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_heating as analysis
    source = tmp_path / "direct"
    (source / "audit").mkdir(parents=True)
    rate = source / "audit/asite_perchlorate_rates.csv"
    rate.write_text("a,b\n1,2\n", encoding="utf-8")
    direct_config = tmp_path / "direct.yaml"
    direct_config.write_text("rates:\n  minimum_path_occurrence: 1\n", encoding="utf-8")
    manifest = source / "analysis_manifest.json"
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({"output_dir": str(source), "items": ["asite_perchlorate"],
        "tables": [{"path": "audit/asite_perchlorate_rates.csv", "sha256": digest(rate)}],
        "config": {"path": str(direct_config), "sha256": digest(direct_config)}}), encoding="utf-8")
    analysis.verify_isotope_direct_source(rate, manifest)
    rate.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        analysis.verify_isotope_direct_source(rate, manifest)


def test_direct_comparison_requires_complete_occurrence_coverage(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_heating as analysis
    rate = tmp_path / "rate.csv"
    rate.write_text("rate\n1\n", encoding="utf-8")
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"input_identity": ["DAP-2|1666|1"]}), encoding="utf-8")
    coverage_root = tmp_path / "coverage"
    (coverage_root / "tables").mkdir(parents=True)
    summary = coverage_root / "tables/isotope_direct_coverage_by_seed.csv"
    summary.write_text("status\npassed\n", encoding="utf-8")
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    coverage = coverage_root / "analysis_manifest.json"
    payload = {"items": ["isotope_direct_coverage"], "output_dir": str(coverage_root),
        "input_identity": ["DAP-2|1666|1"], "isotope_direct_coverage_sources": {
            "rates": {"sha256": digest(rate)}, "analysis_manifest": {"sha256": digest(source)}},
        "tables": [{"path": "tables/isotope_direct_coverage_by_seed.csv", "sha256": digest(summary)}]}
    coverage.write_text(json.dumps(payload), encoding="utf-8")
    analysis.verify_isotope_direct_coverage(rate, source, coverage)
    summary.write_text("status\nincomplete\n", encoding="utf-8")
    payload["tables"][0]["sha256"] = digest(summary)
    coverage.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unmatched raw occurrences"):
        analysis.verify_isotope_direct_coverage(rate, source, coverage)


def test_mixture_entry_uses_seed_specific_initial_composition(tmp_path):
    analysis_config = tmp_path / "config.yaml"
    analysis_config.write_text(yaml.safe_dump({"materials": {"DAP-2": {}}, "variants": {
        "mixed": {"model": "ft_iter7", "persistent": {"persistence_fs": 500}}}}), encoding="utf-8")
    structures = tmp_path / "structures.json"
    structures.write_text("{}", encoding="utf-8")
    records = []
    for seed in (1, 2, 3):
        isotope_map = tmp_path / f"map-{seed}.json"
        isotope_map.write_text(json.dumps({"initial_isotopologue_counts": {"H2": 48, "HD": 96, "D2": 48}}), encoding="utf-8")
        records.append({"campaign": "heating", "model": "ft_iter7", "variant": "mixed", "material": "DAP-2",
            "temperature_K": 1666, "seed": seed, "trajectory": "/unused/table-only.lammpstrj",
            "isotope_map": {"path": str(isotope_map), "sha256": hashlib.sha256(isotope_map.read_bytes()).hexdigest()}})
    input_manifest = tmp_path / "input.json"
    input_manifest.write_text(json.dumps({"records": records}), encoding="utf-8")
    sources = []
    for name, nh, total in (("h", 1e10, 2e10), ("d", 2e10, 3e10), ("mixed", 1.4e10, 2.5e10)):
        root = tmp_path / name
        (root / "audit").mkdir(parents=True)
        rate = root / "audit/channel_rates_by_seed.csv"
        pd.DataFrame([{"material": "DAP-2", "method": "persistent_first_exit", "window_frames": 50,
            "channel_id": channel, "temperature_K": 1666, "seed": seed, "rate_s^-1": value, "events": 5}
            for seed in (1, 2, 3) for channel, value in (("PX-NH", nh), ("PX-TOTAL", total))]).to_csv(rate, index=False)
        manifest = root / "analysis_manifest.json"
        manifest.write_text(json.dumps({"output_dir": str(root), "items": ["channel_rates"],
            "scientific_contract": {"persistent_window_fs": 500}, "tables": [{"path": "audit/channel_rates_by_seed.csv",
            "sha256": hashlib.sha256(rate.read_bytes()).hexdigest()}]}), encoding="utf-8")
        sources.append((rate, manifest))
    out = tmp_path / "mixture-result"
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_heating.py"), "--input-manifest", str(input_manifest),
        "--config", str(analysis_config), "--structures-manifest", str(structures), "--output-dir", str(out),
        "--items", "isotope_mixture", "--isotope-comparison-config", str(ROOT / "configs/dap2_isotope_comparison_v2.json"),
        "--isotope-control-rates", str(sources[0][0]), "--isotope-control-rate-manifest", str(sources[0][1]),
        "--isotope-test-rates", str(sources[1][0]), "--isotope-test-rate-manifest", str(sources[1][1]),
        "--isotope-mixed-rates", str(sources[2][0]), "--isotope-mixed-rate-manifest", str(sources[2][1])], check=True)
    result = pd.read_csv(out / "tables/isotope_mixture_null.csv")
    assert len(result) == 1 and result.iloc[0]["temperature_K"] == 1666
    composition = pd.read_csv(out / "audit/isotope_mixture_initial_composition.csv")
    assert len(composition) == 3 and (composition["HD_fraction"] == 0.5).all()


def test_deviation_entry_requires_hashed_completed_trajectory(tmp_path):
    source = tmp_path / "model_devi.out"
    source.write_text("# step maxv minv avgv maxf minf avgf\n"
                      "0 0 0 0 0.9 0 0\n1000 0 0 0 0.9 0 0\n"
                      "0 0 0 0 0.1 0 0\n1000 0 0 0 0.3 0 0\n2000 0 0 0 0.6 0 0\n")
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps({"passed": True}), encoding="utf-8")
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    deviation_input = tmp_path / "deviation_input.json"
    deviation_input.write_text(json.dumps({"schema": "pap-h2.isotope-model-deviation-input/v1", "model": "ft_iter7",
        "records": [{"sample_id": "H", "temperature_K": 1666, "seed": 1, "path": str(source),
                     "sha256": digest(source), "verification": {"path": str(validation), "sha256": digest(validation)}}]}))
    deviation_config = tmp_path / "deviation_config.json"
    deviation_config.write_text(json.dumps({"schema": "pap-h2.isotope-model-deviation-config/v1", "model": "ft_iter7",
        "production_last_step": 2000, "production_interval_steps": 1000, "lower_reference_threshold": 0.2,
        "upper_reference_threshold": 0.5, "claim_boundary": "not an accuracy test"}))
    input_manifest = tmp_path / "input.json"
    input_manifest.write_text(json.dumps({"records": [{"campaign": "heating", "model": "ft_iter7", "variant": "v",
        "material": "DAP-2", "temperature_K": 1666, "seed": 1, "trajectory": "/unused"}]}))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"materials": {"DAP-2": {}}, "variants": {"v": {"model": "ft_iter7"}}}))
    structures = tmp_path / "structures.json"
    structures.write_text("{}")
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_heating.py"), "--input-manifest", str(input_manifest),
        "--config", str(config), "--structures-manifest", str(structures), "--output-dir", str(out),
        "--items", "isotope_deviation", "--isotope-deviation-input", str(deviation_input),
        "--isotope-deviation-config", str(deviation_config)], check=True)
    table = pd.read_csv(out / "tables/isotope_model_disagreement_by_seed.csv")
    assert table.iloc[0]["fraction_at_or_above_upper"] == pytest.approx(1 / 3)
