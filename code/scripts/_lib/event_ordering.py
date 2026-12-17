"""Chemistry-before-collapse ordering of A-site events and local K-Cl6 support.

For every A site the chemistry time ``t_chem`` is its persistent first exit
(the parent must stay absent for the chemistry window, 500 fs = 50 frames at
10 fs in the primary analysis).  The support time ``t_support`` is the median,
over the fixed neighboring K-Cl6 units, of the onset of persistent local
support loss on the 100 fs geometry grid; loss must span the framework window
with both endpoints observed (500 fs -> six consecutive 100 fs samples, see
``kcl6_geometry.persistence_samples``).  Right-censored K units count as
``inf``, so a median involving them is ``inf`` when censoring reaches the
middle of the neighborhood.

An event is *chemistry-first* when ``t_support - t_chem > 0``; ties count as
not chemistry-first.  Random-pairing nulls (other A site, random non-neighbor
K units, shuffled chemistry times) are supplementary controls only.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from _lib.kcl6_geometry import persistence_samples, persistent_loss_onsets

NULL_KINDS = ("other_site", "non_neighbor", "time_shuffle")


def neighborhood_endpoint(onsets: np.ndarray, neighbors: np.ndarray, kind: str = "median") -> np.ndarray:
    """Collapse per-K onsets onto A sites through their fixed K neighborhoods.

    ``onsets`` holds one value per K row (``inf`` = right-censored) and
    ``neighbors`` is an (A, n) array of K rows.  ``median`` is the order-
    statistic median (mean of the two central values for even ``n``), which
    stays ``inf`` when a central value is censored; ``min`` is the first
    neighboring loss.
    """
    ordered = np.sort(np.asarray(onsets, dtype=float)[np.asarray(neighbors)], axis=1)
    if kind == "min":
        return ordered[:, 0]
    if kind != "median":
        raise ValueError(f"unknown neighborhood endpoint {kind!r}")
    size = ordered.shape[1]
    if size % 2:
        return ordered[:, size // 2]
    return 0.5 * (ordered[:, size // 2 - 1] + ordered[:, size // 2])


def chemistry_first(t_chem: np.ndarray, t_support: np.ndarray) -> float:
    """Fraction of events whose support loss starts strictly after the chemistry."""
    lag = np.asarray(t_support, dtype=float) - np.asarray(t_chem, dtype=float)
    return float(np.mean(lag > 0.0))


def random_pairing_nulls(
    onsets: np.ndarray,
    neighbors: np.ndarray,
    t_chem: np.ndarray,
    rng: np.random.Generator,
    replicates: int,
    kind: str = "median",
) -> dict[str, np.ndarray]:
    """Chemistry-first fractions under three random pairings.

    * ``other_site``: each event is compared with the neighborhood of a
      uniformly drawn *different* A site;
    * ``non_neighbor``: each event gets an equal-size random set of K rows
      drawn without replacement from outside its own neighborhood;
    * ``time_shuffle``: the true neighborhoods are kept and the chemistry
      times are permuted across sites.
    """
    neighbors = np.asarray(neighbors)
    t_chem = np.asarray(t_chem, dtype=float)
    if not np.all(np.isfinite(t_chem)):
        raise ValueError("random-pairing nulls require an uncensored chemistry time for every A site")
    sites, size = neighbors.shape
    k_rows = len(onsets)
    outside = np.ones((sites, k_rows), dtype=bool)
    outside[np.arange(sites)[:, None], neighbors] = False
    true_support = neighborhood_endpoint(onsets, neighbors, kind)
    results = {name: np.empty(replicates) for name in NULL_KINDS}
    for replicate in range(replicates):
        other = rng.integers(0, sites - 1, sites)
        other = other + (other >= np.arange(sites))
        results["other_site"][replicate] = chemistry_first(
            t_chem, neighborhood_endpoint(onsets, neighbors[other], kind)
        )
        keys = np.where(outside, rng.random((sites, k_rows)), np.inf)
        drawn = np.argsort(keys, axis=1)[:, :size]
        results["non_neighbor"][replicate] = chemistry_first(
            t_chem, neighborhood_endpoint(onsets, drawn, kind)
        )
        results["time_shuffle"][replicate] = chemistry_first(rng.permutation(t_chem), true_support)
    return results


def trajectory_ordering(
    exits: pd.DataFrame,
    ledger: dict[str, np.ndarray],
    chemistry_windows_frames: dict[int, int],
    framework_windows_fs: Iterable[int],
    sample_interval_fs: float,
    frame_fs: float,
    endpoint: str = "median",
) -> tuple[list[dict[str, Any]], dict[tuple[int, int], dict[str, np.ndarray]]]:
    """Evaluate one trajectory on the chemistry x framework window grid.

    ``exits`` are the persistent-exit rows of one trajectory (all windows);
    ``chemistry_windows_frames`` maps a chemistry window in fs to its
    persistence frame count.  Returns one summary row per window pair and the
    per-site arrays keyed by ``(chemistry_fs, framework_fs)``.
    """
    neighbors = ledger["neighborhood_k_rows"].astype(int)
    onsets_by_window = {
        int(window): persistent_loss_onsets(
            ledger["complete"], ledger["sample_frames"],
            persistence_samples(window, sample_interval_fs),
        )
        for window in framework_windows_fs
    }
    rows: list[dict[str, Any]] = []
    sites: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for chemistry_fs, frames in chemistry_windows_frames.items():
        selected = exits[exits["persistence_frames"] == frames].sort_values("site")
        if len(selected) != len(neighbors) or not np.array_equal(selected["site"].to_numpy(), np.arange(len(neighbors))):
            raise ValueError(f"expected one persistent exit per A site for the {chemistry_fs} fs window")
        censored = selected["censored"].astype(bool).to_numpy()
        t_chem = np.where(censored, np.nan, selected["exit_frame"].to_numpy(float))
        for framework_fs, onsets in onsets_by_window.items():
            t_support = neighborhood_endpoint(onsets, neighbors, endpoint)
            valid = ~censored
            lag_ps = (t_support - t_chem) * frame_fs / 1000.0
            finite = valid & np.isfinite(t_support)
            rows.append({
                "chemistry_window_fs": int(chemistry_fs),
                "framework_window_fs": int(framework_fs),
                "framework_samples": persistence_samples(framework_fs, sample_interval_fs),
                "events": int(valid.sum()),
                "chemistry_censored_events": int(censored.sum()),
                "chemistry_first_fraction": chemistry_first(t_chem[valid], t_support[valid]),
                "tie_fraction": float(np.mean(lag_ps[valid] == 0.0)),
                "support_censored_fraction": float(np.mean(~np.isfinite(t_support[valid]))),
                "lag_median_ps": float(np.median(lag_ps[valid])),
                "lag_q25_ps": float(np.percentile(lag_ps[valid], 25)),
                "lag_q75_ps": float(np.percentile(lag_ps[valid], 75)),
                "t_chem_median_ps": float(np.median(t_chem[valid]) * frame_fs / 1000.0),
                "t_support_median_ps": (
                    float(np.median(t_support[finite]) * frame_fs / 1000.0) if finite.any() else np.nan
                ),
            })
            sites[(int(chemistry_fs), int(framework_fs))] = {
                "t_chem_frame": t_chem, "t_support_frame": t_support, "lag_ps": lag_ps,
                "onsets": onsets, "neighbors": neighbors,
            }
    return rows, sites


def censor_aware_trajectory_ordering(
    exits: pd.DataFrame,
    ledger: dict[str, np.ndarray],
    chemistry_frames: int,
    framework_window_fs: int,
    sample_interval_fs: float,
    frame_fs: float,
    observation_frames: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare first exits with median support using conservative censoring bounds.

    A right-censored K shell has an unknown onset after its last fully observed
    persistence window.  Its finite lower bound is propagated through the same
    median-of-eight definition as the production analysis.  This matters when
    only one of the two central K onsets is censored: the actual median is not
    necessarily later than every observed chemical event.
    """
    selected = exits[exits["persistence_frames"] == chemistry_frames].sort_values("site")
    neighbors = np.asarray(ledger["neighborhood_k_rows"], dtype=int)
    frames = np.asarray(ledger["sample_frames"], dtype=float)
    if len(selected) != len(neighbors) or not np.array_equal(selected["site"].to_numpy(), np.arange(len(neighbors))):
        raise ValueError("expected one chemical-exit record per A site")
    if observation_frames <= chemistry_frames or frames.size == 0 or frames[-1] != observation_frames - 1:
        raise ValueError("chemical and framework observation windows do not agree")
    required_samples = persistence_samples(framework_window_fs, sample_interval_fs)
    if frames.size < required_samples:
        raise ValueError("trajectory is shorter than the framework persistence window")
    onsets = persistent_loss_onsets(ledger["complete"], frames, required_samples)
    framework_censor_frame = float(frames[-required_samples])
    lower_per_k = np.where(np.isfinite(onsets), onsets, framework_censor_frame)
    support_lower = neighborhood_endpoint(lower_per_k, neighbors)
    support_upper = neighborhood_endpoint(onsets, neighbors)
    chemistry_censor_frame = float(observation_frames - chemistry_frames)
    chemical_censored = selected["censored"].astype(bool).to_numpy()
    chemical = selected["exit_frame"].to_numpy(dtype=float)
    scale = frame_fs / 1000.0
    rows = []
    for site in range(len(neighbors)):
        chem_is_censored = bool(chemical_censored[site])
        support_is_censored = not np.isfinite(support_upper[site])
        if not chem_is_censored and not support_is_censored:
            if chemical[site] < support_upper[site]:
                order = "chemistry_first"
            elif chemical[site] > support_upper[site]:
                order = "support_first"
            else:
                order = "tie"
        elif not chem_is_censored and support_lower[site] > chemical[site]:
            order = "chemistry_first"
        elif chem_is_censored and not support_is_censored and support_upper[site] <= chemistry_censor_frame:
            order = "support_first"
        else:
            order = "unresolved"
        rows.append({
            "site": site,
            "chemistry_right_censored": chem_is_censored,
            "chemistry_time_ps": chemical[site] * scale if not chem_is_censored else np.nan,
            "chemistry_lower_bound_ps": (chemistry_censor_frame if chem_is_censored else chemical[site]) * scale,
            "support_right_censored": support_is_censored,
            "support_time_ps": support_upper[site] * scale if not support_is_censored else np.nan,
            "support_lower_bound_ps": support_lower[site] * scale,
            "ordering": order,
        })
    sites = pd.DataFrame(rows)
    counts = sites["ordering"].value_counts()
    observed = sites[~sites["chemistry_right_censored"]]
    observed_count = len(observed)
    observed_first = int((observed["ordering"] == "chemistry_first").sum())
    observed_unresolved = int((observed["ordering"] == "unresolved").sum())
    summary = {
        "sites": len(sites),
        "chemistry_observed": observed_count,
        "chemistry_right_censored": int(sites["chemistry_right_censored"].sum()),
        "support_right_censored": int(sites["support_right_censored"].sum()),
        **{f"{name}_count": int(counts.get(name, 0)) for name in
           ("chemistry_first", "support_first", "tie", "unresolved")},
        "observed_chemistry_first_fraction_lower": observed_first / observed_count if observed_count else np.nan,
        "observed_chemistry_first_fraction_upper": ((observed_first + observed_unresolved) / observed_count
                                                     if observed_count else np.nan),
        "chemistry_observed_through_ps": chemistry_censor_frame * scale,
        "framework_start_observed_through_ps": framework_censor_frame * scale,
    }
    return sites, summary


def summarize_by_group(by_seed: pd.DataFrame, keys: list[str], all_label: str = "all") -> pd.DataFrame:
    """Seed-equal summaries per material and over all materials.

    The seed is the independent unit: every statistic is the mean (or min/max)
    of per-seed values.
    """
    value_columns = [
        column for column in (
            "chemistry_first_fraction", "tie_fraction", "support_censored_fraction",
            "lag_median_ps", "t_chem_median_ps", "t_support_median_ps",
            *[f"null_{name}_{stat}" for name in NULL_KINDS for stat in ("mean", "lo", "hi")],
        ) if column in by_seed
    ]
    frames = []
    for grouped in (by_seed, by_seed.assign(material=all_label)):
        summary = grouped.groupby([*keys, "material"], sort=True).agg(
            trajectories=("seed", "size"),
            events=("events", "sum"),
            chemistry_first_seed_min=("chemistry_first_fraction", "min"),
            chemistry_first_seed_max=("chemistry_first_fraction", "max"),
            chemistry_first_seed_sem=("chemistry_first_fraction", "sem"),
            **{column: (column, "mean") for column in value_columns},
        ).reset_index()
        frames.append(summary)
    return pd.concat(frames, ignore_index=True)


def window_grid(summary: pd.DataFrame) -> pd.DataFrame:
    """Pivot chemistry-first percentages to chemistry x framework window rows."""
    table = summary.pivot_table(
        index=["temperature_K", "chemistry_window_fs", "framework_window_fs"],
        columns="material", values="chemistry_first_fraction",
    ) * 100.0
    table.columns.name = None
    return table.reset_index()
