"""Summarize production ensemble disagreement without treating it as accuracy."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def summarize_model_deviation(records, config):
    rows = []
    for record in records:
        values = np.loadtxt(Path(record["path"]), comments="#", ndmin=2)
        if values.shape[1] != 7 or not np.isfinite(values).all():
            raise ValueError(f"invalid model-deviation table: {record['path']}")
        resets = np.flatnonzero(np.diff(values[:, 0]) < 0)
        if len(resets) != 1:
            raise ValueError("expected one timestep reset between NPT and NVT")
        production = values[resets[0] + 1:]
        expected = np.arange(0, int(config["production_last_step"]) + 1,
                             int(config["production_interval_steps"]))
        if not np.array_equal(production[:, 0], expected):
            raise ValueError("production model-deviation timestep coverage is incomplete")
        deviations = production[:, 4]
        if (deviations < 0).any():
            raise ValueError("relative force deviation cannot be negative")
        lower, upper = float(config["lower_reference_threshold"]), float(config["upper_reference_threshold"])
        if not 0 <= lower < upper:
            raise ValueError("invalid reference thresholds")
        rows.append({"sample_id": record["sample_id"], "temperature_K": int(record["temperature_K"]),
                     "seed": int(record["seed"]), "production_samples": len(production),
                     "max_relative_force_deviation": float(deviations.max()),
                     "p50_relative_force_deviation": float(np.percentile(deviations, 50)),
                     "p95_relative_force_deviation": float(np.percentile(deviations, 95)),
                     "p99_relative_force_deviation": float(np.percentile(deviations, 99)),
                     "fraction_below_lower": float(np.mean(deviations < lower)),
                     "fraction_between_thresholds": float(np.mean((deviations >= lower) & (deviations < upper))),
                     "fraction_at_or_above_upper": float(np.mean(deviations >= upper)),
                     "lower_reference_threshold": lower, "upper_reference_threshold": upper,
                     "scope": config["claim_boundary"]})
    return pd.DataFrame(rows)
