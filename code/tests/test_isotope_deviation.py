from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _lib.isotope_deviation import summarize_model_deviation


def test_only_nvt_segment_is_summarized(tmp_path):
    path = tmp_path / "model_devi.out"
    path.write_text("# step maxv minv avgv maxf minf avgf\n"
                    "0 0 0 0 0.9 0 0\n1000 0 0 0 0.9 0 0\n"
                    "0 0 0 0 0.1 0 0\n1000 0 0 0 0.3 0 0\n2000 0 0 0 0.6 0 0\n")
    config = {"production_last_step": 2000, "production_interval_steps": 1000,
              "lower_reference_threshold": 0.2, "upper_reference_threshold": 0.5,
              "claim_boundary": "not accuracy"}
    records = [{"path": str(path), "sample_id": "D", "temperature_K": 1666, "seed": 1}]
    row = summarize_model_deviation(records, config).iloc[0]
    assert row["production_samples"] == 3
    assert row["max_relative_force_deviation"] == pytest.approx(0.6)
    assert row["fraction_at_or_above_upper"] == pytest.approx(1 / 3)
    config["production_last_step"] = 3000
    with pytest.raises(ValueError, match="coverage is incomplete"):
        summarize_model_deviation(records, config)
