"""Pure helpers for matched isotope-rate comparisons and vibrational scenarios."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import linregress

R_KJ_MOL_K = 8.31446261815324e-3
HC_OVER_K_CM_K = 1.438776877


def frequency_ratio(nitrogen_mass_u, hydrogen_mass_u, deuterium_mass_u):
    values = (nitrogen_mass_u, hydrogen_mass_u, deuterium_mass_u)
    if any(not math.isfinite(float(x)) or float(x) <= 0 for x in values):
        raise ValueError("isotope masses must be positive and finite")
    reduced_h = nitrogen_mass_u * hydrogen_mass_u / (nitrogen_mass_u + hydrogen_mass_u)
    reduced_d = nitrogen_mass_u * deuterium_mass_u / (nitrogen_mass_u + deuterium_mass_u)
    return math.sqrt(reduced_h / reduced_d)


def reactant_harmonic_quantum_classical_ratio(wavenumber_h_cm, temperature_K, frequency_d_over_h):
    if wavenumber_h_cm <= 0 or temperature_K <= 0 or not 0 < frequency_d_over_h <= 1:
        raise ValueError("frequency, temperature and isotope frequency ratio must be physical")
    x = HC_OVER_K_CM_K * wavenumber_h_cm / temperature_K
    return frequency_d_over_h * math.sinh(x / 2) / math.sinh(frequency_d_over_h * x / 2)


def vibrational_scenarios(config):
    scenario = config["reactant_vibration_scenario"]
    ratio = frequency_ratio(float(scenario["nitrogen_mass_u"]), float(scenario["hydrogen_mass_u"]),
                            float(scenario["deuterium_mass_u"]))
    rows = []
    for temperature in scenario["temperatures_K"]:
        for frequency in scenario["n_h_wavenumbers_cm-1"]:
            rows.append({"temperature_K": int(temperature), "assumed_n_h_wavenumber_cm-1": float(frequency),
                         "assumed_n_d_wavenumber_cm-1": float(frequency) * ratio,
                         "frequency_d_over_h": ratio,
                         "reactant_only_quantum_classical_factor":
                            reactant_harmonic_quantum_classical_ratio(float(frequency), float(temperature), ratio),
                         "source_doi": scenario["source_doi"],
                         "scope": "illustrative reactant-only harmonic factor; not a KIE prediction or bound"})
    return pd.DataFrame(rows)


def rate_matrix(frame, config):
    required = {"material", "method", "window_frames", "channel_id", "temperature_K", "seed", "rate_s^-1", "events"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"rate table missing columns: {sorted(missing)}")
    selected = frame[(frame["material"] == config["material"]) & (frame["method"] == config["method"]) &
                     (frame["window_frames"] == config["window_frames"]) & (frame["channel_id"] == config["channel_id"])].copy()
    if selected.empty or selected.duplicated(["temperature_K", "seed"]).any():
        raise ValueError("selected isotope rate rows are empty or duplicated")
    temperatures = list(map(int, config["temperatures_K"]))
    selected["temperature_K"] = selected["temperature_K"].astype(int)
    selected["seed"] = selected["seed"].astype(int)
    if set(selected["temperature_K"]) != set(temperatures):
        raise ValueError("rate temperatures do not match the explicit comparison scope")
    matrix = selected.pivot(index="seed", columns="temperature_K", values="rate_s^-1").reindex(columns=temperatures)
    if matrix.isna().any().any() or len(matrix) < 2 or not np.isfinite(matrix.to_numpy(float)).all():
        raise ValueError("all seed clusters must contain finite rates at every temperature")
    if (matrix.to_numpy(float) < 0).any():
        raise ValueError("rates cannot be negative")
    return selected, matrix


def _fit(temperatures, rates, minimum):
    rates = np.asarray(rates, dtype=float)
    temperatures = np.asarray(temperatures, dtype=float)
    valid = np.isfinite(rates) & (rates > 0)
    if int(valid.sum()) < minimum:
        return None
    fit = linregress(1000.0 / temperatures[valid], np.log(rates[valid]))
    return {"ea_kJ_mol": -fit.slope * 8.31446261815324, "ln_A": fit.intercept,
            "ea_regression_se_kJ_mol": fit.stderr * 8.31446261815324,
            "ln_A_regression_se": fit.intercept_stderr, "r2": fit.rvalue ** 2,
            "valid_temperatures": int(valid.sum())}


def _representable_exp(value):
    """Keep log estimates when extrapolation exceeds float representation."""
    if not math.isfinite(float(value)) or value > math.log(np.finfo(float).max):
        return np.nan
    return float(math.exp(value))


def compare_persistent_rates(control, isotope, config):
    h_rows, h_matrix = rate_matrix(control, config)
    d_rows, d_matrix = rate_matrix(isotope, config)
    temperatures = np.asarray(config["temperatures_K"], dtype=float)
    h_values, d_values = h_matrix.to_numpy(float), d_matrix.to_numpy(float)
    h_means, d_means = h_values.mean(axis=0), d_values.mean(axis=0)
    minimum = int(config["minimum_fit_temperatures"])
    common = (h_means > 0) & (d_means > 0)
    fit_h, fit_d = _fit(temperatures[common], h_means[common], minimum), _fit(temperatures[common], d_means[common], minimum)
    if fit_h is None or fit_d is None:
        raise ValueError("insufficient positive-temperature rates for an Arrhenius comparison")
    rng = np.random.Generator(np.random.PCG64(int(config["bootstrap_seed"])))
    replicates = int(config["bootstrap_replicates"])
    if replicates < 100:
        raise ValueError("bootstrap requires at least 100 replicates")
    boot_observed = []
    boot_fit = []
    for index in range(replicates):
        hb = h_values[rng.integers(0, len(h_values), size=len(h_values))].mean(axis=0)
        db = d_values[rng.integers(0, len(d_values), size=len(d_values))].mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot_observed.append(np.divide(hb, db, out=np.full_like(hb, np.nan), where=db > 0))
        common_boot = (hb > 0) & (db > 0)
        fh, fd = _fit(temperatures[common_boot], hb[common_boot], minimum), _fit(temperatures[common_boot], db[common_boot], minimum)
        if fh is not None and fd is not None:
            boot_fit.append({"replicate": index, "ea_h_kJ_mol": fh["ea_kJ_mol"], "ln_A_h": fh["ln_A"],
                             "ea_d_kJ_mol": fd["ea_kJ_mol"], "ln_A_d": fd["ln_A"]})
    bootstrap = pd.DataFrame(boot_fit)
    if len(bootstrap) < 0.8 * replicates:
        raise ValueError("too few valid bootstrap fits; report sparse rates without extrapolation")
    boot_observed = np.asarray(boot_observed)
    observed = []
    for i, temperature in enumerate(temperatures):
        valid = boot_observed[:, i][np.isfinite(boot_observed[:, i])]
        ratio = h_means[i] / d_means[i] if d_means[i] > 0 else np.nan
        observed.append({"temperature_K": int(temperature), "mean_h_rate_s-1": h_means[i],
                         "mean_d_rate_s-1": d_means[i], "h_over_d": ratio,
                         "bootstrap_2p5": float(np.percentile(valid, 2.5)) if len(valid) else np.nan,
                         "bootstrap_97p5": float(np.percentile(valid, 97.5)) if len(valid) else np.nan,
                         "bootstrap_valid": len(valid),
                         "h_events": int(h_rows[h_rows.temperature_K == temperature]["events"].sum()),
                         "d_events": int(d_rows[d_rows.temperature_K == temperature]["events"].sum()),
                         "definition": "same-temperature ratio of apparent persistent first-exit channel rates"})
    fits = pd.DataFrame([{"isotope": "H", **fit_h}, {"isotope": "D", **fit_d}])
    plot_rates = []
    for label, matrix, means, fit in (("H", h_values, h_means, fit_h), ("D", d_values, d_means, fit_d)):
        for i, temperature in enumerate(temperatures):
            mean = means[i]
            sem = float(matrix[:, i].std(ddof=1) / math.sqrt(len(matrix)))
            plot_rates.append({"isotope": label, "temperature_K": int(temperature),
                "x_1000_over_T_K": 1000.0 / temperature, "mean_rate_s-1": mean,
                "log_rate": math.log(mean) if mean > 0 else np.nan,
                "log_rate_sem": sem / mean if mean > 0 else np.nan,
                "fit_log_rate": fit["ln_A"] - fit["ea_kJ_mol"] / (R_KJ_MOL_K * temperature),
                "fit_ea_kJ_mol": fit["ea_kJ_mol"], "fit_ln_A": fit["ln_A"]})
    extrapolation = []
    for temperature in config["extrapolation_temperatures_K"]:
        ln_ratio = fit_h["ln_A"] - fit_d["ln_A"] + (fit_d["ea_kJ_mol"] - fit_h["ea_kJ_mol"]) / (R_KJ_MOL_K * float(temperature))
        ln_boot = (bootstrap["ln_A_h"] - bootstrap["ln_A_d"] +
                   (bootstrap["ea_d_kJ_mol"] - bootstrap["ea_h_kJ_mol"]) / (R_KJ_MOL_K * float(temperature)))
        limits = np.percentile(ln_boot, [2.5, 97.5])
        extrapolation.append({"temperature_K": int(temperature), "ln_h_over_d": ln_ratio,
                              "h_over_d": _representable_exp(ln_ratio), "ln_bootstrap_2p5": float(limits[0]),
                              "ln_bootstrap_97p5": float(limits[1]),
                              "bootstrap_2p5": _representable_exp(limits[0]),
                              "bootstrap_97p5": _representable_exp(limits[1]), "bootstrap_valid": len(bootstrap),
                              "scope": "formal classical high-temperature extrapolation; not an experimental KIE"})
    return {"observed": pd.DataFrame(observed), "fits": fits, "plot_rates": pd.DataFrame(plot_rates),
            "extrapolation": pd.DataFrame(extrapolation), "bootstrap": bootstrap,
            "vibrational_scenarios": vibrational_scenarios(config)}


def direct_transfer_seed_rates(frame, config):
    """Retain the exact canonical N–H-to-perchlorate reaction scope."""
    from _lib.legacy_heating import split_reaction_side

    required = {"material", "operation", "pathway", "reaction", "temperature_K", "seed",
                "rate_constant", "rate_unit", "occurrence"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"direct-transfer table missing columns: {sorted(missing)}")
    policy = config["direct_transfer"]
    selected = frame[(frame["material"] == config["material"]) &
                     (frame["operation"] == policy["operation"]) &
                     (frame["pathway"] == policy["pathway"])].copy()

    def exact(reaction):
        if not isinstance(reaction, str) or reaction.count("->") != 1:
            return False
        left, right = reaction.split("->", 1)
        reactants, products = split_reaction_side(left), split_reaction_side(right)
        return (len(reactants) == 2 and reactants.count(policy["perchlorate_smiles"]) == 1 and
                len(products) == 2 and products.count(policy["protonated_perchlorate_smiles"]) == 1)

    selected = selected[selected["reaction"].map(exact)].copy()
    if selected.empty:
        return pd.DataFrame(columns=["temperature_K", "seed", "rate_unit", "rate_constant", "occurrence", "exact_reactions"])
    selected["rate_constant"] = pd.to_numeric(selected["rate_constant"], errors="raise")
    if not np.isfinite(selected["rate_constant"]).all() or (selected["rate_constant"] < 0).any():
        raise ValueError("direct-transfer rates must be finite and nonnegative")
    units = selected["rate_unit"].dropna().unique()
    if len(units) != 1:
        raise ValueError("direct-transfer rows must have a single rate unit")
    result = selected.groupby(["temperature_K", "seed", "rate_unit"], as_index=False).agg(
        rate_constant=("rate_constant", "sum"), occurrence=("occurrence", "sum"),
        exact_reactions=("reaction", "nunique"))
    return result


def compare_direct_transfer(control, isotope, config):
    h, d = direct_transfer_seed_rates(control, config), direct_transfer_seed_rates(isotope, config)
    h_units, d_units = set(h["rate_unit"]), set(d["rate_unit"])
    if h_units and d_units and h_units != d_units:
        raise ValueError("H and D direct-transfer rates use different units")
    rate_unit = next(iter(h_units or d_units), None)
    rows = []
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(int(config["bootstrap_seed"])).spawn(2)[1]))
    for temperature in config["temperatures_K"]:
        h_t = h[h["temperature_K"] == temperature]
        d_t = d[d["temperature_K"] == temperature]
        h_rate = float(h_t["rate_constant"].mean()) if not h_t.empty else np.nan
        d_rate = float(d_t["rate_constant"].mean()) if not d_t.empty else np.nan
        h_values, d_values = h_t["rate_constant"].to_numpy(float), d_t["rate_constant"].to_numpy(float)
        bootstrap = []
        if len(h_values) >= 2 and len(d_values) >= 2:
            for _ in range(int(config["bootstrap_replicates"])):
                hb = h_values[rng.integers(0, len(h_values), size=len(h_values))].mean()
                db = d_values[rng.integers(0, len(d_values), size=len(d_values))].mean()
                if db > 0:
                    bootstrap.append(float(hb / db))
        limits = np.percentile(bootstrap, [2.5, 97.5]) if bootstrap else [np.nan, np.nan]
        rows.append({"temperature_K": int(temperature), "h_mean_rate": h_rate, "d_mean_rate": d_rate,
                     "h_over_d": h_rate / d_rate if np.isfinite(d_rate) and d_rate > 0 else np.nan,
                     "bootstrap_2p5": limits[0], "bootstrap_97p5": limits[1], "bootstrap_valid": len(bootstrap),
                     "rate_unit": rate_unit, "h_seed_count": int(h_t["seed"].nunique()),
                     "d_seed_count": int(d_t["seed"].nunique()), "h_occurrences": int(h_t["occurrence"].sum()),
                     "d_occurrences": int(d_t["occurrence"].sum()),
                     "scope": "observed exact direct transfer; missing seed rows are not imputed as zero"})
    result = pd.DataFrame(rows)
    fits = []
    common = (np.isfinite(result["h_mean_rate"]) & np.isfinite(result["d_mean_rate"]) &
              (result["h_mean_rate"] > 0) & (result["d_mean_rate"] > 0))
    for label in ("h", "d"):
        fit = _fit(result.loc[common, "temperature_K"], result.loc[common, f"{label}_mean_rate"],
                   int(config["minimum_fit_temperatures"]))
        if fit is not None:
            fits.append({"isotope": label.upper(), **fit,
                         "scope": "descriptive full-trajectory exact direct-transfer rate; not first exit"})
    fit_columns = ["isotope", "ea_kJ_mol", "ln_A", "ea_regression_se_kJ_mol",
                   "ln_A_regression_se", "r2", "valid_temperatures", "scope"]
    return {"observed": result, "fits": pd.DataFrame(fits, columns=fit_columns), "h_seed_rates": h, "d_seed_rates": d}


def annotate_first_exit_isotopes(exits, destinations, isotope_ids_by_seed):
    """Attach initial isotope identity where the existing H-destination ledger resolves it.

    This is not a bond-resolved primary KIE. The existing ledger follows H
    atoms initially belonging to a site, so exchange can leave events unresolved.
    """
    exit_columns = {"material", "temperature_K", "seed", "site", "exit_frame", "pathway"}
    destination_columns = {"material", "temperature_K", "seed", "site", "exit_frame", "h_atom", "channels"}
    if exit_columns - set(exits.columns) or destination_columns - set(destinations.columns):
        raise ValueError("first-exit or H-destination ledger is missing required fields")
    keys = ["material", "temperature_K", "seed", "site", "exit_frame"]
    if exits.duplicated(keys).any():
        raise ValueError("first-exit ledger contains duplicate site events")
    nh_mask = destinations["channels"].fillna("").map(
        lambda text: "PX-NH" in str(text).split(";")).astype(bool)
    nh_events = destinations.loc[nh_mask]
    grouped = {tuple(key): group for key, group in nh_events.groupby(keys, sort=False)}
    rows = []
    for row in exits[exits["pathway"] == "n_h"].to_dict("records"):
        key = tuple(row[k] for k in keys)
        map_key = (int(row["temperature_K"]), int(row["seed"]))
        if map_key not in isotope_ids_by_seed:
            raise ValueError(f"missing isotope map for {map_key}")
        candidates = grouped.get(key)
        atoms = sorted(set(int(x) for x in candidates["h_atom"])) if candidates is not None else []
        if len(atoms) == 1:
            atom_id = atoms[0]
            label = "initial-D" if atom_id in isotope_ids_by_seed[map_key] else "initial-H"
        else:
            atom_id = None
            label = "unresolved-no-initial-H" if not atoms else "unresolved-multiple-initial-H"
        rows.append({**row, "candidate_initial_h_atom_ids_one_based": ";".join(map(str, atoms)),
                     "resolved_atom_id_one_based": atom_id, "initial_isotope_label": label,
                     "scope": "initial-site atom tracking only; exchange or multiple candidates remain unresolved"})
    return pd.DataFrame(rows, columns=list(exits.columns) + ["candidate_initial_h_atom_ids_one_based",
        "resolved_atom_id_one_based", "initial_isotope_label", "scope"])


def mixed_null_rate(h_nh, h_total, d_nh, d_total, fractions, duration_s):
    """Pooled first-exit rate under an explicit independent-hazard mixture null."""
    values = np.asarray([h_nh, h_total, d_nh, d_total, duration_s], dtype=float)
    proportions = np.asarray(fractions, dtype=float)
    if (not np.isfinite(values).all() or (values < 0).any() or duration_s <= 0 or
            h_nh > h_total or d_nh > d_total):
        raise ValueError("invalid endpoint first-exit hazards or duration")
    if proportions.shape != (3,) or (proportions < 0).any() or not np.isclose(proportions.sum(), 1):
        raise ValueError("H2/HD/D2 fractions must be nonnegative and sum to one")
    channel = np.asarray([h_nh, (h_nh + d_nh) / 2, d_nh])
    total = np.asarray([h_total, (h_total + d_total) / 2, d_total])
    exposure = np.full(3, duration_s, dtype=float)
    nonzero = total > 0
    exposure[nonzero] = -np.expm1(-total[nonzero] * duration_s) / total[nonzero]
    return float(np.dot(proportions, channel * exposure) / np.dot(proportions, exposure))


def compare_mixed_isotope_rates(control, isotope, mixed, isotope_counts_by_seed, config):
    model = config["mixed_isotope_model"]
    temperature = int(model["temperature_K"])
    duration_s = float(model["trajectory_duration_fs"]) * 1e-15

    def select(frame):
        required = {"material", "method", "window_frames", "channel_id", "temperature_K", "seed", "rate_s^-1", "events"}
        if required - set(frame.columns):
            raise ValueError("mixed isotope rate table lacks required columns")
        x = frame[(frame["material"] == config["material"]) & (frame["method"] == config["method"]) &
                  (frame["window_frames"] == config["window_frames"]) & (frame["temperature_K"] == temperature) &
                  frame["channel_id"].isin(["PX-NH", "PX-TOTAL"])].copy()
        if x.empty or x.duplicated(["seed", "channel_id"]).any():
            raise ValueError("missing or duplicate mixed-isotope rate rows")
        matrix = x.pivot(index="seed", columns="channel_id", values="rate_s^-1")
        if set(matrix.columns) != {"PX-NH", "PX-TOTAL"} or matrix.isna().any().any() or len(matrix) < 2:
            raise ValueError("each seed needs both N–H and total first-exit rates")
        return x, matrix.sort_index()

    _, h = select(control)
    _, d = select(isotope)
    _, m = select(mixed)
    fractions = []
    for seed in m.index:
        counts = isotope_counts_by_seed.get(int(seed))
        if not counts or not {"H2", "HD", "D2"}.issubset(counts):
            raise ValueError(f"missing initial isotopologue counts for seed {seed}")
        vals = np.asarray([counts["H2"], counts["HD"], counts["D2"]], dtype=float)
        if (vals < 0).any() or vals.sum() <= 0:
            raise ValueError("invalid initial isotopologue counts")
        fractions.append(vals / vals.sum())
    fractions = np.asarray(fractions)
    h_mean, d_mean = h.mean(), d.mean()
    predicted = np.asarray([mixed_null_rate(h_mean["PX-NH"], h_mean["PX-TOTAL"],
        d_mean["PX-NH"], d_mean["PX-TOTAL"], p, duration_s) for p in fractions])
    rng = np.random.Generator(np.random.PCG64(int(config["bootstrap_seed"])))
    bootstrap = []
    for _ in range(int(config["bootstrap_replicates"])):
        hb = h.iloc[rng.integers(0, len(h), size=len(h))].mean()
        db = d.iloc[rng.integers(0, len(d), size=len(d))].mean()
        indices = rng.integers(0, len(m), size=len(m))
        mb = m.iloc[indices]["PX-NH"].mean()
        null = np.mean([mixed_null_rate(hb["PX-NH"], hb["PX-TOTAL"], db["PX-NH"], db["PX-TOTAL"],
                                        fractions[index], duration_s) for index in indices])
        if null > 0:
            bootstrap.append(float(mb / null))
    if not bootstrap:
        raise ValueError("mixture null has no positive bootstrap predictions")
    observed = float(m["PX-NH"].mean())
    mean_null = float(predicted.mean())
    limits = np.percentile(bootstrap, [2.5, 97.5])
    summary = pd.DataFrame([{"temperature_K": temperature, "h_mean_rate_s-1": h_mean["PX-NH"],
        "d_mean_rate_s-1": d_mean["PX-NH"], "mixed_mean_rate_s-1": observed,
        "mixed_null_rate_s-1": mean_null, "mixed_over_null": observed / mean_null if mean_null > 0 else np.nan,
        "bootstrap_2p5": limits[0], "bootstrap_97p5": limits[1], "bootstrap_valid": len(bootstrap),
        "scope": "constant-hazard, no-exchange mixture null; deviation alone does not prove cooperation"}])
    details = pd.DataFrame([{"seed": int(seed), "H2_fraction": p[0], "HD_fraction": p[1],
                             "D2_fraction": p[2], "predicted_null_rate_s-1": rate}
                            for seed, p, rate in zip(m.index, fractions, predicted)])
    return {"summary": summary, "initial_composition": details}


def compare_single_temperature(control, isotope, config):
    """Compare independently sampled seed means without making an Arrhenius fit."""
    temperature = int(config["mixed_isotope_model"]["temperature_K"])

    def select(frame):
        required = {"material", "method", "window_frames", "channel_id", "temperature_K", "seed", "rate_s^-1", "events"}
        if required - set(frame.columns):
            raise ValueError("single-temperature rate table lacks required columns")
        x = frame[(frame["material"] == config["material"]) & (frame["method"] == config["method"]) &
                  (frame["window_frames"] == config["window_frames"]) & (frame["channel_id"] == config["channel_id"]) &
                  (frame["temperature_K"] == temperature)].copy()
        if len(x) < 2 or x["seed"].duplicated().any():
            raise ValueError("single-temperature comparison requires at least two distinct seeds per isotope")
        values = x["rate_s^-1"].to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("single-temperature rates must be finite and nonnegative")
        return x, values

    h_rows, h = select(control)
    d_rows, d = select(isotope)
    h_mean, d_mean = float(h.mean()), float(d.mean())
    rng = np.random.Generator(np.random.PCG64(int(config["bootstrap_seed"])))
    boot = []
    for _ in range(int(config["bootstrap_replicates"])):
        hb = h[rng.integers(0, len(h), size=len(h))].mean()
        db = d[rng.integers(0, len(d), size=len(d))].mean()
        if db > 0:
            boot.append(float(hb / db))
    if d_mean <= 0 or not boot:
        raise ValueError("D rate is zero; a finite H/D ratio is not supported")
    limits = np.percentile(boot, [2.5, 97.5])
    return pd.DataFrame([{"temperature_K": temperature, "mean_h_rate_s-1": h_mean,
        "mean_d_rate_s-1": d_mean, "h_over_d": h_mean / d_mean,
        "bootstrap_2p5": limits[0], "bootstrap_97p5": limits[1], "bootstrap_valid": len(boot),
        "h_seed_count": len(h), "d_seed_count": len(d), "h_events": int(h_rows["events"].sum()),
        "d_events": int(d_rows["events"].sum()),
        "scope": "single simulated temperature, classical apparent first-exit ratio; no Arrhenius fit or experimental KIE"}])
