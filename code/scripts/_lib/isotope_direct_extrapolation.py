"""Formal direct-transfer isotope extrapolation from complete seed blocks."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from _lib.isotope_kinetics import R_KJ_MOL_K, _fit, _representable_exp


class IncompleteDirectTransfer(ValueError):
    """Direct-transfer rows do not cover every temperature in each seed block."""


def _seed_matrix(frame: pd.DataFrame, temperatures: list[int]) -> tuple[np.ndarray, str]:
    required = {"temperature_K", "seed", "rate_unit", "rate_constant"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"direct seed rates are missing columns: {sorted(missing)}")
    data = frame.copy()
    if data.empty:
        raise IncompleteDirectTransfer("direct-transfer seed table is empty")
    data["temperature_K"] = pd.to_numeric(data["temperature_K"], errors="raise").astype(int)
    data["seed"] = pd.to_numeric(data["seed"], errors="raise").astype(int)
    data["rate_constant"] = pd.to_numeric(data["rate_constant"], errors="raise")
    if data.duplicated(["temperature_K", "seed"]).any():
        raise ValueError("direct-transfer seed rows are duplicated")
    if set(data["temperature_K"]) != set(temperatures):
        raise IncompleteDirectTransfer("direct-transfer seed rows do not cover every temperature")
    units = data["rate_unit"].dropna().unique()
    if len(units) != 1 or data["rate_unit"].isna().any():
        raise ValueError("direct-transfer seed rows require one consistent rate unit")
    matrix = data.pivot(index="seed", columns="temperature_K", values="rate_constant").reindex(columns=temperatures)
    if len(matrix) < 2 or matrix.isna().any().any():
        raise IncompleteDirectTransfer("each direct-transfer seed block must cover every temperature")
    values = matrix.to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("observed direct-transfer rates must be finite and positive")
    return values, str(units[0])


def compare_direct_extrapolation(control: pd.DataFrame, isotope: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    """Fit log mean rates and independently bootstrap H and D seed blocks.

    Missing seed-temperature rows are not filled with zero. The result is a
    formal extrapolation of classical high-temperature data, not an
    experimental kinetic isotope effect.
    """
    temperatures = list(map(int, config["temperatures_K"]))
    if len(set(temperatures)) != len(temperatures) or any(t <= 0 for t in temperatures):
        raise ValueError("fit temperatures must be unique and positive")
    h, h_unit = _seed_matrix(control, temperatures)
    d, d_unit = _seed_matrix(isotope, temperatures)
    if h_unit != d_unit:
        raise ValueError("H and D direct-transfer rates use different units")
    minimum = int(config["minimum_fit_temperatures"])
    fit_h, fit_d = _fit(temperatures, h.mean(axis=0), minimum), _fit(temperatures, d.mean(axis=0), minimum)
    if fit_h is None or fit_d is None:
        raise ValueError("insufficient positive temperatures for direct-transfer fits")
    replicates = int(config["bootstrap_replicates"])
    if replicates < 100:
        raise ValueError("bootstrap requires at least 100 replicates")
    seed = np.random.SeedSequence(int(config["bootstrap_seed"])).spawn(3)[2]
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = []
    for index in range(replicates):
        hb = h[rng.integers(0, len(h), size=len(h))].mean(axis=0)
        db = d[rng.integers(0, len(d), size=len(d))].mean(axis=0)
        fh, fd = _fit(temperatures, hb, minimum), _fit(temperatures, db, minimum)
        if fh is not None and fd is not None:
            boot.append({"replicate": index, "ea_h_kJ_mol": fh["ea_kJ_mol"], "ln_A_h": fh["ln_A"],
                         "ea_d_kJ_mol": fd["ea_kJ_mol"], "ln_A_d": fd["ln_A"]})
    bootstrap = pd.DataFrame(boot)
    if len(bootstrap) < 0.8 * replicates:
        raise ValueError("too few valid direct-transfer bootstrap fits")
    rows = []
    for temperature in config["extrapolation_temperatures_K"]:
        temperature = float(temperature)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("extrapolation temperatures must be positive and finite")
        central = (fit_h["ln_A"] - fit_d["ln_A"] +
                   (fit_d["ea_kJ_mol"] - fit_h["ea_kJ_mol"]) / (R_KJ_MOL_K * temperature))
        sample = (bootstrap["ln_A_h"] - bootstrap["ln_A_d"] +
                  (bootstrap["ea_d_kJ_mol"] - bootstrap["ea_h_kJ_mol"]) / (R_KJ_MOL_K * temperature))
        lower, upper = np.percentile(sample, [2.5, 97.5])
        rows.append({"temperature_K": temperature, "ln_h_over_d": central, "h_over_d": _representable_exp(central),
                     "ln_bootstrap_2p5": float(lower), "ln_bootstrap_97p5": float(upper),
                     "bootstrap_2p5": _representable_exp(lower), "bootstrap_97p5": _representable_exp(upper),
                     "bootstrap_valid": len(bootstrap),
                     "scope": "formal classical direct-transfer high-temperature extrapolation; not an experimental KIE"})
    fits = pd.DataFrame([{"isotope": "H", **fit_h}, {"isotope": "D", **fit_d}])
    return {"extrapolation": pd.DataFrame(rows), "fits": fits, "bootstrap": bootstrap}
