"""Persistent first-exit channel rates, window sensitivity and H destinations.

Every frame-zero A site is followed with the route machinery shared by the
persistent analysis (``legacy_heating.initial_a_sites``, ``read_routes`` and
``site_absence_runs``); each non-parent absence run is labelled with
``classify_pathway_details``.  For a persistence window ``w`` (frames) an
*event* is an absence run lasting at least ``w`` frames and a site's *first
exit* is its earliest event.  Three rate estimators share these runs:

``graph_count_lifetime_filter``
    every event is counted, re-exits included; ``k = n / intact exposure``.
``persistent_first_exit``
    ``k_channel = n_first(channel) / sum(first-exit times)``; sites that never
    exit contribute the full trajectory.  This is the competing-risks split of
    the first-order decay of the intact A-site population.
``first_order_decay``
    slope of ``ln S(t)`` for the intact-site survival curve over the configured
    fraction window (``legacy_heating.fit_seed``).

Arrhenius fits regress ln(mean seed rate) on 1000/T.  H destinations follow
each H atom that leaves its site at an N-H or C-H first exit and record the
species holding that H a fixed delay after the exit.  All O atoms in these
systems belong to perchlorate, so H/O-only destinations are perchlorate-derived.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import linregress

from _lib import legacy_heating as legacy
from pathway_classifier import classify_pathway_details, counts, smiles_graph


@dataclass(frozen=True)
class Channel:
    channel_id: str
    label: str
    family: str
    pathways: frozenset[str] | None  # None selects every first exit


CHANNELS = (
    Channel("PX-NH", "N-H", "N-H", frozenset({"n_h"})),
    Channel("PX-CH", "C-H", "C-H", frozenset({
        "c_h_equivalent", "c_h_short_alpha", "c_h_long_alpha", "c_h_long_beta",
    })),
    Channel("PX-C2a", "C2-alpha C-H", "C-H", frozenset({"c_h_short_alpha"})),
    Channel("PX-C3a", "C3-alpha C-H", "C-H", frozenset({"c_h_long_alpha"})),
    Channel("PX-C3b", "C3-beta C-H", "C-H", frozenset({"c_h_long_beta"})),
    Channel("PX-CN", "C-N", "C-N", frozenset({
        "c_n_bridge", "c_n_equivalent", "c_n_short_arc", "c_n_long_arc",
    })),
    Channel("PX-CN2", "C2-N", "C-N", frozenset({"c_n_short_arc"})),
    Channel("PX-CN3", "C3-N", "C-N", frozenset({"c_n_long_arc"})),
    Channel("PX-TOTAL", "total A-site", "total", None),
)
CHANNEL_BY_ID = {channel.channel_id: channel for channel in CHANNELS}
H_EXIT_CHANNELS = ("PX-NH", "PX-CH", "PX-C2a", "PX-C3a", "PX-C3b")
H_DESTINATIONS = (
    "HClO4 (intact ClO4)", "ClOx", "water/OH", "own site", "other organic",
    "H/H2", "other",
)
METHODS = ("graph_count_lifetime_filter", "persistent_first_exit", "first_order_decay")
R_KJ = legacy.R_KJ
UNCLASSIFIED = "unclassified"


def in_channel(channel: Channel, pathway: str) -> bool:
    return channel.pathways is None or pathway in channel.pathways


def species_at(changes: list[tuple[int, str]], frame: int) -> str:
    """Return the route species of one atom at ``frame``."""
    index = bisect_right([start for start, _ in changes], frame) - 1
    if index < 0:
        raise ValueError(f"route has no entry at or before frame {frame}")
    return changes[index][1]


def h_destination(smiles: str, own_species: set[str]) -> str:
    """Classify the species that holds a transferred H atom."""
    if smiles in own_species:
        return "own site"
    graph = smiles_graph(smiles)
    elements = counts(graph) if graph is not None else Counter()
    if elements["C"] or elements["N"]:
        return "other organic"
    if elements["Cl"]:
        return "HClO4 (intact ClO4)" if elements["Cl"] == 1 and elements["O"] == 4 else "ClOx"
    if elements["O"] and set(elements) <= {"H", "O"}:
        return "water/OH"
    if elements and set(elements) == {"H"}:
        return "H/H2"
    return "other"


def classify_runs(parent, runs, material_config, cache):
    rows = []
    for start, length, descendant in runs:
        key = (parent, descendant)
        if key not in cache:
            try:
                cache[key] = classify_pathway_details(
                    f"{parent}->{descendant}",
                    material_config["parent_formula"],
                    material_config["topology"],
                    material_config["b_site"],
                    parent_smiles={parent},
                )["pathway"]
            except Exception:  # unmappable descendants stay in the total only
                cache[key] = UNCLASSIFIED
        rows.append((int(start), int(length), cache[key]))
    return rows


def trajectory_site_runs(payload: dict[str, Any]) -> dict[str, Any]:
    """Classified absence runs of every frame-zero A site plus H destinations."""
    material_config = payload["material_config"]
    frame_count = int(payload["frame_count"])
    window = int(payload["primary_window_frames"])
    delay = int(payload["h_destination_delay_frames"])
    sites, symbols = legacy.initial_a_sites(
        Path(payload["dump"]), material_config["parent_formula"], float(payload["cutoff_mult"])
    )
    wanted = {atom for site in sites for atom in site if symbols[atom] in {"C", "N", "H"}}
    routes = legacy.read_routes(Path(payload["route"]), wanted)
    cn_cache: dict[str, int] = {}
    class_cache: dict[tuple[str, str], str] = {}
    site_rows = []
    h_rows = []
    for index, site in enumerate(sites):
        heavy, parent, runs = legacy.site_absence_runs(site, symbols, routes, frame_count, cn_cache)
        classified = classify_runs(parent, runs, material_config, class_cache)
        site_rows.append((parent, classified))
        first = next((run for run in classified if run[1] >= window), None)
        if first is None:
            continue
        exit_frame, _, pathway = first
        channels = [cid for cid in H_EXIT_CHANNELS if in_channel(CHANNEL_BY_ID[cid], pathway)]
        if not channels:
            continue
        own_at_exit = {species_at(routes[atom], exit_frame) for atom in heavy}
        target = exit_frame + delay
        censored = target >= frame_count
        own_at_target = set() if censored else {species_at(routes[atom], target) for atom in heavy}
        for atom in site:
            if symbols[atom] != "H" or species_at(routes[atom], exit_frame) in own_at_exit:
                continue
            acceptor = species_at(routes[atom], exit_frame)
            destination = None if censored else species_at(routes[atom], target)
            h_rows.append({
                "material": payload["material"],
                "temperature_K": int(payload["temperature"]),
                "seed": int(payload["seed"]),
                "site": index,
                "pathway": pathway,
                "channels": ";".join(channels),
                "exit_frame": int(exit_frame),
                "h_atom": int(atom) + 1,
                "acceptor_smiles": acceptor,
                "acceptor": h_destination(acceptor, own_at_exit),
                "delay_frames": delay,
                "censored": censored,
                "destination_smiles": destination,
                "destination": (
                    "censored" if censored else h_destination(destination, own_at_target)
                ),
            })
    return {
        "material": payload["material"],
        "temperature_K": int(payload["temperature"]),
        "seed": int(payload["seed"]),
        "sites": site_rows,
        "h_rows": h_rows,
    }


def survival_decay_rate(exit_frames, site_count, frame_count, frame_fs, lower, upper, minimum_points):
    """Pipeline survival fit (``legacy.fit_seed``) on first-exit frames."""
    grid = np.arange(frame_count)
    exits = np.sort(np.asarray(exit_frames, dtype=float))
    remaining = site_count - np.searchsorted(exits, grid, side="right")
    curve = pd.DataFrame({"time_ps": grid * frame_fs / 1000.0, "count": remaining})
    fit = legacy.fit_seed(curve, lower, upper, minimum_points)
    return np.nan if fit is None else float(fit["rate_s^-1"])


def seed_rates(result: dict[str, Any], windows: Iterable[int], settings: dict[str, Any]) -> list[dict]:
    """Rates of every method, window and channel for one trajectory."""
    frame_count = int(settings["frame_count"])
    frame_fs = float(settings["frame_fs"])
    sites = result["sites"]
    key = {k: result[k] for k in ("material", "temperature_K", "seed")}
    seconds = frame_fs * 1e-15
    rows = []
    for window in windows:
        events: Counter = Counter()
        firsts: Counter = Counter()
        absent_frames = 0
        first_exposure = 0
        exit_frames = []
        for _, runs in sites:
            first = None
            for start, length, pathway in runs:
                if length >= window:
                    events[pathway] += 1
                    absent_frames += length
                    if first is None:
                        first = (start, pathway)
            if first is None:
                first_exposure += frame_count
            else:
                first_exposure += first[0]
                firsts[first[1]] += 1
                exit_frames.append(first[0])
        exposure = {
            "graph_count_lifetime_filter": (len(sites) * frame_count - absent_frames) * seconds,
            "persistent_first_exit": first_exposure * seconds,
        }
        tallies = {"graph_count_lifetime_filter": events, "persistent_first_exit": firsts}
        common = {**key, "window_frames": int(window), "window_fs": window * frame_fs}
        for channel in CHANNELS:
            for method, tally in tallies.items():
                count = sum(n for pathway, n in tally.items() if in_channel(channel, pathway))
                rows.append({**common, "method": method, "channel_id": channel.channel_id,
                             "events": count, "rate_s^-1": count / exposure[method]})
        rows.append({**common, "method": "first_order_decay", "channel_id": "PX-TOTAL",
                     "events": len(exit_frames),
                     "rate_s^-1": survival_decay_rate(
                         exit_frames, len(sites), frame_count, frame_fs,
                         settings["survival_lower_fraction"],
                         settings["survival_upper_fraction"],
                         settings["survival_minimum_points"])})
    return rows


def arrhenius_fits(rates: pd.DataFrame, minimum_temperatures: int) -> pd.DataFrame:
    """Fit ln(mean seed rate) against 1000/T for every method/window/channel."""
    rows = []
    keys = ["method", "window_frames", "window_fs", "material", "channel_id"]
    for key, group in rates.groupby(keys, sort=True):
        per_t = group.groupby("temperature_K").agg(
            rate=("rate_s^-1", "mean"), seeds=("seed", "nunique"), events=("events", "sum")
        ).reset_index()
        valid = per_t[np.isfinite(per_t["rate"]) & (per_t["rate"] > 0)]
        row = dict(zip(keys, key))
        channel = CHANNEL_BY_ID[row["channel_id"]]
        row.update({
            "channel": channel.label, "family": channel.family,
            "temperatures": int(len(valid)), "seeds_per_temperature": int(per_t["seeds"].min()),
            "events": int(per_t["events"].sum()),
            "ea_kJ_mol": np.nan, "ea_se_kJ_mol": np.nan, "ln_A": np.nan, "ln_A_se": np.nan,
            "r2": np.nan,
        })
        if len(valid) >= minimum_temperatures:
            fit = linregress(1000.0 / valid["temperature_K"].to_numpy(float),
                             np.log(valid["rate"].to_numpy(float)))
            row.update({
                "ea_kJ_mol": -fit.slope * R_KJ, "ea_se_kJ_mol": fit.stderr * R_KJ,
                "ln_A": fit.intercept, "ln_A_se": fit.intercept_stderr, "r2": fit.rvalue ** 2,
            })
        rows.append(row)
    fits = pd.DataFrame(rows)
    # Channels absent from a material (e.g. C2-alpha in DAP-2) carry no events.
    present = fits.groupby(["material", "channel_id"])["events"].transform("max") > 0
    return fits[present].reset_index(drop=True)


def canonical_plot_table(rates: pd.DataFrame, fits: pd.DataFrame, window: int) -> pd.DataFrame:
    """Primary-window first-exit fits in the canonical A-site Arrhenius schema."""
    method = "persistent_first_exit"
    selected = rates[(rates["method"] == method) & (rates["window_frames"] == window)]
    fit_rows = fits[(fits["method"] == method) & (fits["window_frames"] == window)]
    rows = []
    for fit in fit_rows.itertuples(index=False):
        group = selected[(selected["material"] == fit.material)
                         & (selected["channel_id"] == fit.channel_id)]
        slope = -fit.ea_kJ_mol / R_KJ
        for temperature, by_t in group.groupby("temperature_K"):
            values = by_t["rate_s^-1"].to_numpy(float)
            mean = float(values.mean())
            sem = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan
            x = 1000.0 / float(temperature)
            rows.append({
                "material": fit.material, "channel_id": fit.channel_id,
                "display_label": fit.channel, "reaction_class": fit.family,
                "temperature_K": int(temperature), "x_1000_over_T_K": x,
                "mean_rate": mean, "rate_unit": "s^-1",
                "log_rate": np.log(mean) if mean > 0 else np.nan,
                "log_rate_sem": sem / mean if mean > 0 else np.nan,
                "fit_log_rate": fit.ln_A + slope * x,
                "fit_ea_kJ_mol": fit.ea_kJ_mol, "fit_ea_se_kJ_mol": fit.ea_se_kJ_mol,
                "fit_r2": fit.r2, "fit_intercept": fit.ln_A, "fit_ln_A_se": fit.ln_A_se,
                "reaction_count": int(by_t["events"].sum()),
                "reaction_occurrence_total": int(fit.events),
                "valid_temperature_count": int(fit.temperatures),
                "window_fs": float(fit.window_fs), "method": method,
            })
    return pd.DataFrame(rows)


def h_destination_table(h_rows: pd.DataFrame, frame_fs: float) -> pd.DataFrame:
    """Fractions of transferred H atoms by holder species, per material/channel.

    ``time_after_exit_fs`` is 0 for the immediate acceptor at the exit frame and
    the configured delay for the destination reported in the manuscript.
    """
    columns = ["material", "channel_id", "channel", "temperature_K", "time_after_exit_fs",
               "exits", "transferred_h", "censored_h", "destination", "h_atoms", "fraction"]
    if h_rows.empty:
        return pd.DataFrame(columns=columns)
    exploded = h_rows.assign(channel_id=h_rows["channels"].str.split(";")).explode("channel_id")
    scopes = [("all", exploded)] + [
        (str(int(t)), group) for t, group in exploded.groupby("temperature_K")
    ]
    delays = sorted({float(d) * frame_fs for d in h_rows["delay_frames"]})
    stages = [(0.0, "acceptor", None)] + [(d, "destination", d) for d in delays]
    rows = []
    for scope, frame in scopes:
        for (material, channel_id), group in frame.groupby(["material", "channel_id"]):
            exits = group.drop_duplicates(["temperature_K", "seed", "site"]).shape[0]
            for time_fs, column, delay_fs in stages:
                subset = group if delay_fs is None else group[
                    group["delay_frames"].astype(float) * frame_fs == delay_fs
                ]
                censored = subset["censored"].astype(bool) if delay_fs is not None else (
                    pd.Series(False, index=subset.index)
                )
                observed = subset[~censored]
                tally = Counter(observed[column])
                for destination in H_DESTINATIONS:
                    rows.append({
                        "material": material, "channel_id": channel_id,
                        "channel": CHANNEL_BY_ID[channel_id].label, "temperature_K": scope,
                        "time_after_exit_fs": time_fs, "exits": exits,
                        "transferred_h": int(len(observed)), "censored_h": int(censored.sum()),
                        "destination": destination, "h_atoms": int(tally[destination]),
                        "fraction": (
                            tally[destination] / len(observed) if len(observed) else np.nan
                        ),
                    })
    return pd.DataFrame(rows, columns=columns)


def channel_rate_settings(variant: dict[str, Any]) -> dict[str, Any]:
    """Resolve the variant's ``channel_rates`` block against its persistent block."""
    persistent = variant.get("persistent", {})
    config = dict(variant.get("channel_rates") or {})
    if not config:
        raise ValueError("variant has no channel_rates configuration")
    windows = sorted(int(w) for w in config["windows_frames"])
    primary = int(config.get("primary_window_frames", persistent.get("persistence_frames", 50)))
    if primary not in windows:
        raise ValueError("channel_rates primary window must be one of windows_frames")
    lower, upper = (float(v) for v in config.get("survival_fraction_window", [0.15, 0.90]))
    return {
        "windows_frames": windows,
        "primary_window_frames": primary,
        "h_destination_delay_frames": int(config.get("h_destination_delay_frames", primary)),
        "survival_lower_fraction": lower,
        "survival_upper_fraction": upper,
        "survival_minimum_points": int(config.get("survival_minimum_points", 5)),
        "minimum_temperatures": int(config.get("minimum_temperatures", 3)),
        "workers": int(config.get("workers", 1)),
        "frame_count": int(persistent.get("frame_count", 10001)),
        "frame_fs": float(persistent.get("frame_fs", 10.0)),
        "cutoff_mult": float(variant.get("reacnet", {}).get("ase_cutoff_mult", 1.2)),
    }


def analyse_channel_rates(trajectories, science, variant) -> dict[str, pd.DataFrame]:
    """Return channel-rate tables keyed by path relative to the output root."""
    settings = channel_rate_settings(variant)
    payloads = [{
        "material": t.material, "temperature": t.temperature, "seed": t.seed,
        "dump": str(t.dump), "route": str(t.dump.with_name(f"{t.dump.name}.route")),
        "material_config": science["materials"][t.material],
        "cutoff_mult": settings["cutoff_mult"], "frame_count": settings["frame_count"],
        "primary_window_frames": settings["primary_window_frames"],
        "h_destination_delay_frames": settings["h_destination_delay_frames"],
    } for t in trajectories]
    workers = max(1, min(settings["workers"], len(payloads)))
    if workers == 1:
        results = [trajectory_site_runs(p) for p in payloads]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(trajectory_site_runs, payloads))
    rates = pd.DataFrame([
        row for r in results for row in seed_rates(r, settings["windows_frames"], settings)
    ]).sort_values(
        ["method", "window_frames", "material", "channel_id", "temperature_K", "seed"]
    ).reset_index(drop=True)
    fits = arrhenius_fits(rates, settings["minimum_temperatures"])
    primary = settings["primary_window_frames"]
    first_exit = fits[(fits["method"] == "persistent_first_exit")
                      & (fits["window_frames"] == primary)].reset_index(drop=True)
    exits = pd.DataFrame([
        {"material": r["material"], "temperature_K": r["temperature_K"], "seed": r["seed"],
         "site": index, "parent_smiles": parent, "exit_frame": first[0],
         "exit_fs": first[0] * settings["frame_fs"], "pathway": first[2]}
        for r in results
        for index, (parent, runs) in enumerate(r["sites"])
        for first in [next((run for run in runs if run[1] >= primary), None)]
        if first is not None
    ])
    h_rows = pd.DataFrame([row for r in results for row in r["h_rows"]])
    return {
        "audit/channel_rates_by_seed.csv": rates,
        "audit/channel_first_exits.csv": exits,
        "audit/h_destination_events.csv": h_rows,
        "tables/si_ea_window_sensitivity.csv": fits,
        "tables/persistent_channel_arrhenius.csv": first_exit,
        "tables/h_destination.csv": h_destination_table(h_rows, settings["frame_fs"]),
        "plots/persistent_channel_arrhenius.csv": canonical_plot_table(rates, fits, primary),
    }
