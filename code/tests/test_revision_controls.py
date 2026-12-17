"""Validation of revision-control table preparation."""
from pathlib import Path
import sys
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from _lib.revision_controls import prepare, MATERIALS, FAMILIES


def fixture_tables():
    threshold=pd.DataFrame([
        {'material':m,'temperature_K':1666,'shell':shell,'quantile':q,
         'persistence_fs':duration,'seed':seed,'fraction_collapsed':seed/100}
        for m in MATERIALS for shell in ('A-X12','B-X6')
        for q in (.95,.99,.999,.9999) for duration in (100,500,1000) for seed in (1,2,3)])
    rates=pd.DataFrame([
        {'material':m,'channel_id':family,'temperature_K':t,'log_rate':2.0,'fit_log_rate':1.75}
        for m in MATERIALS for family in FAMILIES for t in (1666,1818,2000,2222,2500)])
    return threshold,rates


def test_seed_mean_and_residual_are_preserved():
    threshold,rates=fixture_tables(); flags,residuals=prepare(threshold,rates)
    assert len(flags)==72 and len(residuals)==45
    assert flags.percent_flagged.to_numpy()==pytest.approx([2.0]*72)
    assert residuals.residual_log_rate.to_numpy()==pytest.approx([0.25]*45)


def test_incomplete_seed_group_is_rejected():
    threshold,rates=fixture_tables()
    with pytest.raises(ValueError,match='three seeds'):
        prepare(threshold.iloc[1:],rates)
