#!/usr/bin/env python3
"""Draw the 1200 K PAP-H2 low-temperature validation figure for the SI."""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from products.common import A4_WIDTH_IN, apply_a4_style, atomic_write_json, input_records, sha256_file  # noqa: E402

# The authors asked for this SI figure on a half-A4 canvas; the contract gate
# carries the matching per-figure width override.
HALF_A4_WIDTH_IN = 105.0 / 25.4
PNG_WIDTH_PX = 2480

PLOTS = ROOT / "data" / "heating" / "ft_iter7" / "reacnet-si01-10fs" / "plots"
LOWT = ROOT / "data" / "heating" / "ft_iter7" / "reacnet-si01-10fs-paph2-1200k-200ps"

TOTAL_EXITS_1200 = 312
NH_EXITS_1200 = 208
CHEMISTRY_FIRST_1200 = 304
NH_CHEMISTRY_FIRST_1200 = 204
CARBON_EXITS_1200 = 73
CARBON_CHEMISTRY_FIRST_1200 = 69

# The 1200 K campaign integrates 200 ps on a 10 fs grid (20001 frames) with three
# seeds, so the first-exit exposure follows the same estimator as the
# five-temperature table: censored sites contribute their full trajectory.
FRAME_FS_1200 = 10.0
FRAME_COUNT_1200 = 20001
SECONDS_PER_FS = 1.0e-15
# Two-sided 95% Student t for five fit points (three degrees of freedom).
T95_DF3 = 3.182446
# In ln k against 1000/T the slope is -Ea/(1000 R); Ea in kJ/mol paired with
# R in J/(mol K) gives the same number, which is what the rate table stores.
R_GAS = 8.314462618

COLORS = {
    "N-H": "#4A90C4",
    "C-H": "#3DA882",
    "C-N": "#C97A50",
    "other": "#8A8A8A",
    "fit": "#333333",
    "1200": "#B45551",
}
BAND_ALPHA = 0.18


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures" / "heating" / "ft_iter7" / "reacnet-si01-10fs" / "si_low_temperature_check")
    return parser.parse_args()


def read_inputs():
    arr = pd.read_csv(PLOTS / "persistent_channel_arrhenius.csv")
    nh = arr[(arr.material == "PAP-H2") & (arr.channel_id == "PX-NH")].sort_values("temperature_K")
    if len(nh) != 5:
        raise ValueError("Expected five PAP-H2 N-H Arrhenius points")
    events = pd.read_csv(LOWT / "audit" / "event_ordering_censored_sites.csv")
    exits = pd.read_csv(LOWT / "audit" / "persistent_exits.csv")
    return nh, events, exits


def classify_exit(row: pd.Series) -> str:
    pathway = str(row.get("pathway", ""))
    operation = str(row.get("operation", ""))
    if bool(row.get("censored", False)):
        return "censored"
    if pathway == "n_h" or operation == "H-:N":
        return "N-H"
    if pathway in {"c_h_short_alpha", "c_h_long_alpha", "c_h_long_beta"}:
        return "C-H"
    if pathway in {"c_n_short_arc", "c_n_long_arc"}:
        return "C-N"
    return "other"


def low_temperature_rates(exits: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Per-channel 1200 K rates from the same first-exit estimator as 1666-2500 K.

    Each seed contributes one exposure, the summed time of its 576 A sites up to
    the persistent first exit or to the end of the 200 ps trajectory, and the
    channel rate is its exit count divided by that exposure. The seed rates are
    averaged, matching the five-temperature table, and the seed scatter is
    reported as the standard error of the mean.
    """
    classified = exits.copy()
    classified["class"] = classified.apply(classify_exit, axis=1)
    per_seed = {}
    for seed, group in classified.groupby("seed"):
        censored = int(group["censored"].astype(bool).sum())
        exit_frames = group.loc[~group["censored"].astype(bool), "exit_frame"].astype(float)
        exposure = (censored * FRAME_COUNT_1200 + float(exit_frames.sum())) * FRAME_FS_1200 * SECONDS_PER_FS
        per_seed[seed] = {
            family: int((group["class"] == family).sum()) / exposure
            for family in ("N-H", "C-H", "C-N", "other")
        }
    rates = {}
    for family in ("N-H", "C-H", "C-N", "other"):
        values = np.array([per_seed[seed][family] for seed in sorted(per_seed)])
        rates[family] = {
            "mean": float(values.mean()),
            "sem": float(values.std(ddof=1) / math.sqrt(len(values))),
            "seeds": [round(float(value), 3) for value in values],
        }
    return rates


def fit_statistics(table: pd.DataFrame):
    """Ordinary-least-squares fit of ln k against 1000/T with its covariance.

    The slope, intercept and their standard errors are read from the rate table
    and the residual variance is rebuilt from the five published points, so the
    covariance term used for the confidence band is the one belonging to that
    fit. Assertions keep the reconstruction tied to the stored uncertainties.
    """
    x = table["x_1000_over_T_K"].to_numpy(dtype=float)
    y = np.log(table["mean_rate"].to_numpy(dtype=float))
    slope = -float(table["fit_ea_kJ_mol"].iloc[0]) / R_GAS
    intercept = float(table["fit_intercept"].iloc[0])
    n = len(x)
    xbar = float(x.mean())
    sxx = float(((x - xbar) ** 2).sum())
    residual = y - (intercept + slope * x)
    sigma2 = float((residual ** 2).sum() / (n - 2))
    var_intercept = sigma2 * (1.0 / n + xbar ** 2 / sxx)
    var_slope = sigma2 / sxx
    covariance = -sigma2 * xbar / sxx
    for value, expected, label in (
        (math.sqrt(var_slope), float(table["fit_ea_se_kJ_mol"].iloc[0]) / R_GAS, "slope"),
        (math.sqrt(var_intercept), float(table["fit_ln_A_se"].iloc[0]), "intercept"),
    ):
        if abs(value - expected) > 1e-4 * max(1.0, abs(expected)):
            raise ValueError(f"rebuilt {label} S.E. {value:.6f} disagrees with the rate table {expected:.6f}")
    return {
        "slope": slope, "intercept": intercept, "n": n, "xbar": xbar,
        "sigma2": sigma2, "var_intercept": var_intercept, "var_slope": var_slope,
        "covariance": covariance, "points_x": x, "points_y": y,
    }


def predict(stats: dict, x: np.ndarray | float):
    """Fitted mean and its 95% confidence half-width at 1000/T = x."""
    mean = stats["intercept"] + stats["slope"] * np.asarray(x, dtype=float)
    variance = (
        stats["var_intercept"]
        + 2.0 * np.asarray(x, dtype=float) * stats["covariance"]
        + np.asarray(x, dtype=float) ** 2 * stats["var_slope"]
    )
    return mean, T95_DF3 * np.sqrt(variance)


def draw_arrhenius(ax, nh, ch, rates_1200):
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    xs_all = np.linspace(float(nh["x_1000_over_T_K"].min()), 1000 / 1200, 200)
    series = (
        ("N-H", "N–H", nh, COLORS["N-H"], "o"),
        ("C-H", "C–H", ch, COLORS["C-H"], "s"),
    )
    handles: list = [[], []]
    for family, label, table, colour, marker in series:
        stats = fit_statistics(table)
        fit_x = np.linspace(float(table["x_1000_over_T_K"].min()), float(table["x_1000_over_T_K"].max()), 60)
        mean, half = predict(stats, fit_x)
        ax.fill_between(fit_x, mean - half, mean + half, color=colour, alpha=BAND_ALPHA, linewidth=0, zorder=1)
        ext_x = np.linspace(float(table["x_1000_over_T_K"].max()), 1000 / 1200, 60)
        ext_mean, ext_half = predict(stats, xs_all)
        ax.fill_between(xs_all, ext_mean - ext_half, ext_mean + ext_half, color=colour,
                        alpha=BAND_ALPHA, linewidth=0, zorder=1)
        ax.plot(fit_x, mean, color=colour, lw=1.2, zorder=3)
        ax.plot(ext_x, stats["intercept"] + stats["slope"] * ext_x, color=colour, lw=1.2,
                ls=(0, (4, 2)), zorder=3)
        points = ax.errorbar(table["x_1000_over_T_K"], np.log(table["mean_rate"]), yerr=table["log_rate_sem"],
                             fmt=marker, color=colour, mfc="white", mew=0.9, ms=4.6, lw=0.9, capsize=2, zorder=4)
        handles[0].append(points)
        x1200 = 1000 / 1200
        observed = math.log(rates_1200[family]["mean"])
        observed_sem = rates_1200[family]["sem"] / rates_1200[family]["mean"]
        extrapolated, _ = predict(stats, x1200)
        filled = ax.errorbar([x1200], [observed], yerr=[observed_sem], fmt=marker, ms=5.4,
                             color=colour, lw=0.9, capsize=2, zorder=6)
        handles[1].append(filled)
        ax.vlines(x1200, observed, extrapolated, color=colour, lw=0.9, ls=":", zorder=5)
    ax.set_xlabel(r"1000/$T$ / K$^{-1}$")
    ax.set_ylabel(r"ln $k$ (s$^{-1}$)")
    ax.set_xlim(0.385, 0.862)
    ax.set_ylim(19.9, 27.1)
    ax.legend(handles=[Line2D([], [], color=COLORS["N-H"], lw=1.2), Line2D([], [], color=COLORS["C-H"], lw=1.2),
                       tuple(handles[0]), tuple(handles[1]),
                       Patch(facecolor="#6E6E6E", alpha=BAND_ALPHA, edgecolor="none"),
                       (Line2D([], [], color=COLORS["fit"], lw=1.1), Line2D([], [], color=COLORS["fit"], lw=1.1, ls=(0, (4, 2))))],
              labels=["N–H", "C–H", "1666–2500 K", "1200 K", "95% confidence band", "fit / extrapolation"],
              loc="lower left", fontsize=10, frameon=False, ncol=2, handlelength=1.7,
              columnspacing=1.0, labelspacing=0.35,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.35)})
    top = ax.secondary_xaxis("top", functions=(lambda x: 1000.0 / np.asarray(x, dtype=float),
                                               lambda t: 1000.0 / np.asarray(t, dtype=float)))
    top.set_xticks([2500, 2000, 1666, 1400, 1200])
    top.set_xticklabels(["2500", "2000", "1666", "1400", "1200"])
    top.set_xlabel(r"$T$ / K", labelpad=2)
    return fit_statistics(nh)


def render(nh, ch, rates_1200):
    apply_a4_style()
    plt.rcParams["savefig.bbox"] = None
    fig = plt.figure(figsize=(HALF_A4_WIDTH_IN, 3.05), dpi=150)
    ax = fig.add_axes((0.115, 0.137, 0.870, 0.749))
    nh_stats = draw_arrhenius(ax, nh, ch, rates_1200)
    return fig, nh_stats


def validate_numbers(events, exits, rates_1200):
    observed = exits[~exits["censored"].astype(bool)].copy()
    observed["class"] = observed.apply(classify_exit, axis=1)
    if len(observed) != TOTAL_EXITS_1200:
        raise ValueError(f"Observed first exits changed: {len(observed)}")
    counts = observed["class"].value_counts()
    if {name: int(counts.get(name, 0)) for name in ("N-H", "C-H", "C-N", "other")} != {
        "N-H": NH_EXITS_1200, "C-H": 65, "C-N": 8, "other": 31,
    }:
        raise ValueError("First-exit branch counts changed")
    if int((events["ordering"] == "chemistry_first").sum()) != CHEMISTRY_FIRST_1200:
        raise ValueError("Chemistry-first count changed")
    exact_carbon = observed[observed["class"].isin(["C-H", "C-N"])].merge(
        events[["seed", "site", "ordering"]], on=["seed", "site"], validate="one_to_one"
    )
    if (len(exact_carbon) != CARBON_EXITS_1200 or
            int((exact_carbon["ordering"] == "chemistry_first").sum()) != CARBON_CHEMISTRY_FIRST_1200):
        raise ValueError("Exact carbon-branch timing does not match its denominator")
    both_onsets = events[events["chemistry_time_ps"].notna() & events["support_time_ps"].notna()]
    if len(both_onsets) != 138:
        raise ValueError("Uncensored timing count changed")
    # The published 1200 K N-H rate is reproduced by the first-exit estimator.
    if abs(rates_1200["N-H"]["mean"] - 2.34e9) > 0.05e9:
        raise ValueError(f"1200 K N-H rate changed: {rates_1200['N-H']['mean']:.4g}")


def write_manifest(output_dir: Path, outputs: list[Path], inputs: list[Path], nh: pd.DataFrame,
                   ch: pd.DataFrame, rates_1200: dict[str, dict[str, float]]):
    nh_stats = fit_statistics(nh)
    ch_stats = fit_statistics(ch)
    nh_rate = rates_1200["N-H"]["mean"]
    ch_rate = rates_1200["C-H"]["mean"]
    x1200 = 1000 / 1200
    nh_fit = math.exp(nh_stats["intercept"] + nh_stats["slope"] * x1200)
    ch_fit = math.exp(ch_stats["intercept"] + ch_stats["slope"] * x1200)
    manifest = {
        "schema": "pap-h2.figure-manifest/v1",
        "version": 2,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "figure": {"canonical_stem": "si_low_temperature_check"},
        "canonical_stem": "si_low_temperature_check",
        "target": {"width_mm": 105, "font": "Arial", "min_text_pt": 10, "png_dpi": 600},
        "inputs": input_records(inputs),
        "outputs": [{"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in outputs],
        "quantitative": {
            "rate_1200_simulation_s^-1": nh_rate,
            "rate_1200_extrapolated_s^-1": nh_fit,
            "extrapolation_ratio": round(nh_fit / nh_rate, 2),
            "rate_1200_nh_s^-1": nh_rate,
            "rate_1200_nh_seed_sem_s^-1": rates_1200["N-H"]["sem"],
            "rate_1200_nh_seed_rates_s^-1": rates_1200["N-H"]["seeds"],
            "rate_1200_ch_s^-1": ch_rate,
            "rate_1200_ch_seed_sem_s^-1": rates_1200["C-H"]["sem"],
            "rate_1200_ch_seed_rates_s^-1": rates_1200["C-H"]["seeds"],
            "rate_1200_cn_s^-1": rates_1200["C-N"]["mean"],
            "rate_1200_other_s^-1": rates_1200["other"]["mean"],
            "rate_1200_ratio_nh_over_ch_observed": round(nh_rate / ch_rate, 2),
            "rate_1200_nh_extrapolated_s^-1": nh_fit,
            "rate_1200_ch_extrapolated_s^-1": ch_fit,
            "rate_1200_ratio_nh_over_ch_extrapolated": round(nh_fit / ch_fit, 2),
            "ci95_halfwidth_ln_k_1200_nh": round(T95_DF3 * math.sqrt(
                nh_stats["var_intercept"] + 2 * x1200 * nh_stats["covariance"] + x1200 ** 2 * nh_stats["var_slope"]), 3),
            "ci95_halfwidth_ln_k_1200_ch": round(T95_DF3 * math.sqrt(
                ch_stats["var_intercept"] + 2 * x1200 * ch_stats["covariance"] + x1200 ** 2 * ch_stats["var_slope"]), 3),
            "seed_sem_ln_k_1200_nh": round(rates_1200["N-H"]["sem"] / nh_rate, 4),
            "seed_sem_ln_k_1200_ch": round(rates_1200["C-H"]["sem"] / ch_rate, 4),
            "first_exits_1200": TOTAL_EXITS_1200,
            "nh_exits_1200": NH_EXITS_1200,
            "chemistry_first_1200": CHEMISTRY_FIRST_1200,
            "nh_chemistry_first_1200": NH_CHEMISTRY_FIRST_1200,
            "carbon_chemistry_first_1200": CARBON_CHEMISTRY_FIRST_1200,
            "carbon_observed_1200": CARBON_EXITS_1200,
        },
        "confidence_band": {
            "definition": "Two-sided 95% Student-t confidence band for the fitted mean ln k, t=3.182446 with three degrees of freedom.",
            "variance": "Var[b0] + 2 x Var-bracket Cov[b0,b1] + x^2 Var[b1] with x = 1000/T and Cov[b0,b1] = -sigma^2 xbar / Sxx, sigma^2 from the five published residuals.",
            "extrapolation": "The band is drawn over the extrapolated range without adding a new-observation term; it is the uncertainty of the fitted line, not a prediction interval.",
            "low_temperature_points": "Error bars on the 1200 K markers are the seed standard error of the mean over three seeds.",
        },
        "claim_boundary": "The 1200 K comparison uses the deterministic five-temperature point-fit extrapolation. The 2.2-fold N-H offset is 0.79 in ln k, slightly beyond the 0.65 half-width of the fitted line's 95% confidence band, whereas the 1.2-fold C-H offset of 0.22 lies inside its 0.59 half-width. Censored support-loss events are not assigned deterministic times.",
    }
    for name in ("figure_manifest.json", "figure.manifest.json"):
        path = output_dir / name
        atomic_write_json(path, manifest)
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))


def main() -> int:
    args = parse_args()
    nh, events, exits = read_inputs()
    ch = (pd.read_csv(PLOTS / "persistent_channel_arrhenius.csv")
          .pipe(lambda frame: frame[(frame.material == "PAP-H2") & (frame.channel_id == "PX-CH")])
          .sort_values("temperature_K"))
    if len(ch) != 5:
        raise ValueError("Expected five PAP-H2 C-H Arrhenius points")
    rates_1200 = low_temperature_rates(exits)
    validate_numbers(events, exits, rates_1200)
    fig, _ = render(nh, ch, rates_1200)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for ext in ("png", "pdf", "svg"):
        path = args.output_dir / f"si_low_temperature_check.{ext}"
        fig.savefig(path, dpi=600.05 if ext == "png" else None, facecolor="white")
        if ext == "svg":
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_bytes(("\n".join(line.rstrip() for line in lines) + "\n").encode("utf-8"))
        outputs.append(path)
    plt.close(fig)
    with Image.open(outputs[0]) as image:
        if image.size[0] != PNG_WIDTH_PX:
            raise ValueError(f"Unexpected PNG width: {image.size}")
    write_manifest(args.output_dir, outputs, [
        PLOTS / "persistent_channel_arrhenius.csv",
        LOWT / "audit" / "event_ordering_censored_sites.csv",
        LOWT / "audit" / "persistent_exits.csv",
        Path(__file__),
    ], nh, ch, rates_1200)
    print(json.dumps({"outputs": [str(path) for path in outputs],
                      "rates_1200": {key: round(value["mean"], 3) for key, value in rates_1200.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
