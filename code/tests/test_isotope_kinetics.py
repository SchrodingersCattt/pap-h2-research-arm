import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _lib import isotope_kinetics as ik


def config():
    return {"material": "DAP-2", "method": "persistent_first_exit", "window_frames": 50,
            "channel_id": "PX-NH", "temperatures_K": [1666, 1818, 2000, 2222, 2500],
            "minimum_fit_temperatures": 4, "bootstrap_seed": 42, "bootstrap_replicates": 200,
            "extrapolation_temperatures_K": [630, 650, 680],
            "reactant_vibration_scenario": {"nitrogen_mass_u": 14.003074, "hydrogen_mass_u": 1.007825,
                "deuterium_mass_u": 2.014102, "temperatures_K": [650], "n_h_wavenumbers_cm-1": [2800],
                "source_doi": "example"}}


def sample(ea, ln_a):
    rows = []
    for temperature in config()["temperatures_K"]:
        for seed in (1, 2, 3):
            rows.append({"material": "DAP-2", "method": "persistent_first_exit", "window_frames": 50,
                         "channel_id": "PX-NH", "temperature_K": temperature, "seed": seed,
                         "rate_s^-1": math.exp(ln_a - ea / (ik.R_KJ_MOL_K * temperature)), "events": 10})
    return pd.DataFrame(rows)


def test_arrhenius_comparison_preserves_isotope_fit_parameters():
    result = ik.compare_persistent_rates(sample(80, 30), sample(82, 29.8), config())
    fits = result["fits"].set_index("isotope")
    assert fits.loc["H", "ea_kJ_mol"] == pytest.approx(80)
    assert fits.loc["D", "ea_kJ_mol"] == pytest.approx(82)
    expected = math.exp(0.2 + 2 / (ik.R_KJ_MOL_K * 650))
    row = result["extrapolation"].set_index("temperature_K").loc[650]
    assert row["h_over_d"] == pytest.approx(expected)
    assert row["ln_bootstrap_2p5"] == pytest.approx(math.log(expected))
    assert "not an experimental KIE" in row["scope"]


def test_incomplete_seed_temperature_blocks_fit():
    data = sample(80, 30).iloc[:-1]
    with pytest.raises(ValueError, match="every temperature"):
        ik.compare_persistent_rates(data, sample(82, 29.8), config())


def test_isotope_fits_require_a_common_temperature_window():
    h, d = sample(80, 30), sample(82, 29.8)
    h.loc[h.temperature_K == 1666, "rate_s^-1"] = 0
    d.loc[d.temperature_K == 1818, "rate_s^-1"] = 0
    with pytest.raises(ValueError, match="insufficient positive-temperature"):
        ik.compare_persistent_rates(h, d, config())


def test_reactant_only_harmonic_scenario_is_not_an_experimental_kie():
    row = ik.vibrational_scenarios(config()).iloc[0]
    assert row["frequency_d_over_h"] == pytest.approx(0.730704, rel=1e-5)
    assert row["reactant_only_quantum_classical_factor"] == pytest.approx(1.6982, rel=1e-4)
    assert "not a KIE" in row["scope"]


def test_direct_transfer_rejects_competing_or_extra_reactant_channels():
    c = config()
    c["direct_transfer"] = {"operation": "H-:N", "pathway": "n_h_to_perchlorate",
        "perchlorate_smiles": "[O][Cl]([O])([O])[O]",
        "protonated_perchlorate_smiles": "[H][O][Cl]([O])([O])[O]"}
    perc = c["direct_transfer"]["perchlorate_smiles"]
    acid = c["direct_transfer"]["protonated_perchlorate_smiles"]
    common = {"material": "DAP-2", "operation": "H-:N", "pathway": "n_h_to_perchlorate",
              "temperature_K": 1666, "seed": 1, "rate_unit": "cm^3 mol^-1 s^-1", "occurrence": 3}
    data = pd.DataFrame([
        {**common, "reaction": f"A+{perc}->B+{acid}", "rate_constant": 2.0},
        {**common, "reaction": f"A+{perc}+X->B+{acid}", "rate_constant": 100.0},
        {**common, "operation": "H-:N;break:C-N", "reaction": f"A+{perc}->B+{acid}", "rate_constant": 100.0},
    ])
    result = ik.direct_transfer_seed_rates(data, c)
    assert len(result) == 1 and result.iloc[0]["rate_constant"] == 2.0
    compared = ik.compare_direct_transfer(data, data, c)["observed"]
    assert compared.iloc[0]["h_over_d"] == 1.0
    assert compared.iloc[1]["h_seed_count"] == 0  # missing is not converted to zero rate
    assert np.isnan(compared.iloc[1]["h_mean_rate"])
    missing = ik.compare_direct_transfer(data, data.iloc[0:0], c)["observed"]
    assert missing.iloc[0]["d_seed_count"] == 0 and np.isnan(missing.iloc[0]["h_over_d"])


def test_direct_transfer_bootstrap_resamples_independent_seed_rates_reproducibly():
    c = config()
    c["direct_transfer"] = {"operation": "H-:N", "pathway": "n_h_to_perchlorate",
        "perchlorate_smiles": "[O][Cl]([O])([O])[O]",
        "protonated_perchlorate_smiles": "[H][O][Cl]([O])([O])[O]"}
    perc = c["direct_transfer"]["perchlorate_smiles"]
    acid = c["direct_transfer"]["protonated_perchlorate_smiles"]
    common = {"material": "DAP-2", "operation": "H-:N", "pathway": "n_h_to_perchlorate",
              "temperature_K": 1666, "rate_unit": "cm^3 mol^-1 s^-1", "occurrence": 3,
              "reaction": f"A+{perc}->B+{acid}"}
    h = pd.DataFrame([{**common, "seed": seed, "rate_constant": rate}
                      for seed, rate in enumerate([1.0, 2.0, 4.0], start=1)])
    d = pd.DataFrame([{**common, "seed": seed, "rate_constant": rate}
                      for seed, rate in enumerate([1.0, 3.0, 9.0], start=1)])
    first = ik.compare_direct_transfer(h, d, c)["observed"].iloc[0]
    second = ik.compare_direct_transfer(h, d, c)["observed"].iloc[0]
    assert first["h_over_d"] == pytest.approx(7 / 13)
    assert first["bootstrap_valid"] == c["bootstrap_replicates"]
    assert first["bootstrap_2p5"] < first["h_over_d"] < first["bootstrap_97p5"]
    assert first["bootstrap_2p5"] == second["bootstrap_2p5"]
    assert first["bootstrap_97p5"] == second["bootstrap_97p5"]
    one_seed = ik.compare_direct_transfer(h.iloc[:1], d, c)["observed"].iloc[0]
    assert one_seed["bootstrap_valid"] == 0 and np.isnan(one_seed["bootstrap_2p5"])


def test_initial_isotope_annotations_preserve_ambiguous_events():
    exits = pd.DataFrame([
        {"material": "DAP-2", "temperature_K": 1666, "seed": 1, "site": 0, "exit_frame": 4, "pathway": "n_h"},
        {"material": "DAP-2", "temperature_K": 1666, "seed": 1, "site": 1, "exit_frame": 6, "pathway": "n_h"},
        {"material": "DAP-2", "temperature_K": 1666, "seed": 1, "site": 2, "exit_frame": 8, "pathway": "n_h"},
    ])
    destinations = pd.DataFrame([
        {"material": "DAP-2", "temperature_K": 1666, "seed": 1, "site": 0, "exit_frame": 4, "h_atom": 12, "channels": "PX-NH"},
        {"material": "DAP-2", "temperature_K": 1666, "seed": 1, "site": 1, "exit_frame": 6, "h_atom": 13, "channels": "PX-NH"},
        {"material": "DAP-2", "temperature_K": 1666, "seed": 1, "site": 1, "exit_frame": 6, "h_atom": 14, "channels": "PX-NH"},
    ])
    result = ik.annotate_first_exit_isotopes(exits, destinations, {(1666, 1): {12, 14}})
    assert result["initial_isotope_label"].tolist() == ["initial-D", "unresolved-multiple-initial-H", "unresolved-no-initial-H"]
    assert result.iloc[1]["candidate_initial_h_atom_ids_one_based"] == "13;14"
    empty = ik.annotate_first_exit_isotopes(exits.iloc[0:0], destinations.iloc[0:0], {(1666, 1): {12}})
    assert empty.empty and "initial_isotope_label" in empty.columns


def test_mixture_null_accounts_for_survivor_selection():
    fractions = [0.25, 0.5, 0.25]
    assert ik.mixed_null_rate(2, 3, 2, 3, fractions, 1.0) == pytest.approx(2)
    null = ik.mixed_null_rate(1, 2, 3, 4, fractions, 1.0)
    assert null < 2.0  # a mixture of independent hazards need not equal the endpoint mean
    with pytest.raises(ValueError):
        ik.mixed_null_rate(3, 2, 3, 4, fractions, 1.0)


def test_mixture_comparison_uses_actual_per_seed_isotopologues():
    c = config()
    c["mixed_isotope_model"] = {"temperature_K": 1666, "trajectory_duration_fs": 1e15}
    def rates(nh, total):
        return pd.DataFrame([{"material": "DAP-2", "method": "persistent_first_exit", "window_frames": 50,
            "channel_id": channel, "temperature_K": 1666, "seed": seed, "rate_s^-1": value, "events": 5}
            for seed in (1, 2, 3) for channel, value in (("PX-NH", nh), ("PX-TOTAL", total))])
    counts = {seed: {"H2": 1, "HD": 2, "D2": 1} for seed in (1, 2, 3)}
    result = ik.compare_mixed_isotope_rates(rates(1, 2), rates(3, 4), rates(1.8, 3), counts, c)
    assert result["summary"].iloc[0]["mixed_null_rate_s-1"] == pytest.approx(
        ik.mixed_null_rate(1, 2, 3, 4, [0.25, 0.5, 0.25], 1.0))
    assert len(result["initial_composition"]) == 3


def test_single_temperature_ratio_does_not_fit_arrhenius():
    c = config()
    c["mixed_isotope_model"] = {"temperature_K": 1666}
    h, d = sample(80, 30), sample(80, 30)
    d["rate_s^-1"] /= 2
    result = ik.compare_single_temperature(h, d, c).iloc[0]
    assert result["h_over_d"] == pytest.approx(2.0)
    assert result["h_seed_count"] == result["d_seed_count"] == 3
    assert "no Arrhenius fit" in result["scope"]
    with pytest.raises(ValueError, match="at least two"):
        ik.compare_single_temperature(h[h.seed == 1], d, c)
