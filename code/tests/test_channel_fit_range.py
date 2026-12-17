"""Scientific checks for the canonical first-exit fit-window sensitivity."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from _lib.channel_fit_range import calculate, FAMILIES, MATERIALS, TEMPERATURES


def synthetic():
    return pd.DataFrame([
        {'material': material, 'channel_id': family, 'temperature_K': temperature,
         'log_rate': 30.0 - 10000.0 / temperature}
        for material in MATERIALS for family in FAMILIES for temperature in TEMPERATURES
    ])


def test_exact_arrhenius_recovers_slope_and_holdout():
    result = calculate(synthetic())
    assert len(result) == 27
    assert result.ea_kJ_mol.to_numpy() == pytest.approx([83.1446261815] * 27)
    held = result.dropna(subset=['held_out_temperature_K'])
    assert held.held_out_residual_log_rate.to_numpy() == pytest.approx([0.0] * 18, abs=1e-11)


def test_missing_or_duplicate_temperature_fails():
    frame = synthetic()
    with pytest.raises(ValueError, match='exactly five'):
        calculate(frame.iloc[1:])
    with pytest.raises(ValueError, match='exactly five'):
        calculate(pd.concat([frame, frame.iloc[[0]]], ignore_index=True))
