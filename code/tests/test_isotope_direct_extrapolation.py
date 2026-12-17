"""Check direct-transfer Arrhenius extrapolation and seed-block handling."""
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _lib.isotope_direct_extrapolation import IncompleteDirectTransfer, compare_direct_extrapolation
from _lib.isotope_kinetics import R_KJ_MOL_K


CONFIG = {"temperatures_K": [1666, 1818, 2000, 2222, 2500], "minimum_fit_temperatures": 4,
          "bootstrap_replicates": 200, "bootstrap_seed": 42, "extrapolation_temperatures_K": [630, 650, 680]}


def seed_rates(ea, ln_a):
    return pd.DataFrame([
        {"temperature_K": t, "seed": seed, "rate_unit": "cm^3 mol^-1 s^-1",
         "rate_constant": scale * math.exp(ln_a - ea / (R_KJ_MOL_K * t))}
        for seed, scale in [(1, 0.8), (2, 1.0), (3, 1.2)] for t in CONFIG["temperatures_K"]
    ])


def test_direct_extrapolation_recovers_known_arrhenius_ratio_and_independent_uncertainty():
    result = compare_direct_extrapolation(seed_rates(80, 30), seed_rates(82, 29.8), CONFIG)
    fits = result["fits"].set_index("isotope")
    assert fits.loc["H", "ea_kJ_mol"] == pytest.approx(80)
    assert fits.loc["D", "ea_kJ_mol"] == pytest.approx(82)
    row = result["extrapolation"].set_index("temperature_K").loc[650]
    expected = math.exp(0.2 + 2 / (R_KJ_MOL_K * 650))
    assert row["h_over_d"] == pytest.approx(expected)
    assert row["bootstrap_2p5"] < expected < row["bootstrap_97p5"]
    assert row["bootstrap_valid"] == CONFIG["bootstrap_replicates"]
    assert "not an experimental KIE" in row["scope"]


def test_direct_extrapolation_rejects_missing_rows_without_zero_imputation():
    with pytest.raises(IncompleteDirectTransfer, match="every temperature"):
        compare_direct_extrapolation(seed_rates(80, 30).iloc[:-1], seed_rates(82, 29.8), CONFIG)


def test_direct_extrapolation_is_order_independent_and_validates_rate_units():
    h, d = seed_rates(80, 30), seed_rates(82, 29.8)
    first = compare_direct_extrapolation(h, d, CONFIG)["extrapolation"]
    shuffled = compare_direct_extrapolation(h.sample(frac=1, random_state=3), d.sample(frac=1, random_state=4), CONFIG)["extrapolation"]
    assert np.allclose(first["bootstrap_2p5"], shuffled["bootstrap_2p5"])
    d["rate_unit"] = "s^-1"
    with pytest.raises(ValueError, match="different units"):
        compare_direct_extrapolation(h, d, CONFIG)
