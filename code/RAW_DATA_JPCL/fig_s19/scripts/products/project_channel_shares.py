#!/usr/bin/env python3
"""Residual diagnostics and isothermal projection of the channel share.

Reviewer requests covered here: report linearity diagnostics for ``ln k`` versus
``1/T`` (R2 and residuals), and show what the fitted channel competition implies
when extrapolated downwards, with an explicit boundary.

Input is the persistent-first-exit Arrhenius table, whose family channels are
mutually exclusive aggregates (``PX-NH`` / ``PX-CH`` / ``PX-CN``), so the share
of a family is its rate divided by the sum over the three families.

Two quantities are produced:

1. Residual diagnostics per material and family: ``log_rate - fit_log_rate`` at
   each temperature, their RMS and maximum, and the R2 gain from allowing
   curvature (quadratic in ``1000/T``) relative to the two-parameter fit.
2. Isothermal projection of the family shares from the same two-parameter fits,
   with a Monte-Carlo interval that propagates the reported slope and intercept
   standard errors.  The projection is a formal extrapolation of apparent
   first-exit rates; it is not an elementary rate and not a DSC prediction.

    python scripts/products/project_channel_shares.py \
        --arrhenius data/heating/ft_iter7/reacnet-si01-10fs/plots/persistent_channel_arrhenius.csv \
        --output-dir data/heating/ft_iter7/reacnet-si01-10fs/plots \
        --figure-stem figures/heating/ft_iter7/reacnet-si01-10fs/si_channel_projection/si_channel_projection
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R_KJ = 8.31446261815324e-3  # kJ mol-1 K-1
FAMILIES = ("PX-NH", "PX-CH", "PX-CN")
FAMILY_LABELS = {"PX-NH": "N-H", "PX-CH": "C-H", "PX-CN": "C-N"}
COLORS = {"DAP-2": "#4A90C4", "PAP-2": "#C97A50", "PAP-H2": "#3DA882"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrhenius", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-stem", type=Path, default=None)
    parser.add_argument(
        "--project-temperatures",
        type=float,
        nargs="+",
        default=[1666.0, 1400.0, 1200.0, 1000.0, 850.0, 700.0, 600.0],
    )
    parser.add_argument("--mc-samples", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument(
        "--materials",
        nargs="+",
        default=["DAP-2", "PAP-2", "PAP-H2"],
        help=(
            "materials to analyse; PAP-H4 is excluded by default because the project contract does not "
            "report production results for it"
        ),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    frame = pd.read_csv(args.arrhenius)
    frame = frame[
        frame["channel_id"].isin(FAMILIES) & frame["material"].isin(args.materials)
    ].copy()
    frame["residual"] = frame["log_rate"] - frame["fit_log_rate"]

    rng = np.random.default_rng(args.seed)
    residual_rows: list[dict] = []
    projection_rows: list[dict] = []

    for material, subset in frame.groupby("material"):
        fits: dict[str, dict[str, float]] = {}
        for family, family_rows in subset.groupby("channel_id"):
            fits[family] = {
                "ea": float(family_rows["fit_ea_kJ_mol"].iloc[0]),
                "ea_se": float(family_rows["fit_ea_se_kJ_mol"].iloc[0]),
                "ln_a": float(family_rows["fit_intercept"].iloc[0]),
                "ln_a_se": float(family_rows["fit_ln_A_se"].iloc[0]),
                "r2": float(family_rows["fit_r2"].iloc[0]),
            }
            residuals = family_rows.sort_values("temperature_K")["residual"].to_numpy()
            rms = float(np.sqrt(np.mean(residuals**2)))
            quadratic_gain = _curvature_gain(family_rows)
            residual_rows.append(
                {
                    "material": material,
                    "family": FAMILY_LABELS[family],
                    "channel_id": family,
                    "n_temperatures": len(residuals),
                    "r2": fits[family]["r2"],
                    "residual_rms_log": rms,
                    "residual_max_abs_log": float(np.abs(residuals).max()),
                    "residuals_log": ";".join(f"{value:.4f}" for value in residuals),
                    "quadratic_r2_gain": quadratic_gain,
                    "ea_kJ_mol": fits[family]["ea"],
                    "ea_se_kJ_mol": fits[family]["ea_se"],
                    "ln_A": fits[family]["ln_a"],
                    "ln_A_se": fits[family]["ln_a_se"],
                }
            )
        if not set(FAMILIES).issubset(fits):
            continue

        # Slope and intercept from a fit over a narrow, off-origin x range are
        # strongly anti-correlated. Sampling them independently inflates the
        # projected-rate spread, so draw them jointly from the regression
        # covariance with cov(b, m) = -x_mean * Var(m).
        x_mean = float(np.mean(subset["x_1000_over_T_K"]))
        slopes = {family: -fits[family]["ea"] / (R_KJ * 1000.0) for family in FAMILIES}
        slope_ses = {family: fits[family]["ea_se"] / (R_KJ * 1000.0) for family in FAMILIES}
        draws = {}
        for family in FAMILIES:
            var_m = slope_ses[family] ** 2
            cov_bm = -x_mean * var_m
            cov = [[fits[family]["ln_a_se"] ** 2, cov_bm], [cov_bm, var_m]]
            sample = rng.multivariate_normal([fits[family]["ln_a"], slopes[family]], cov, args.mc_samples)
            draws[family] = {"ln_a": sample[:, 0], "slope": sample[:, 1]}
        for temperature in args.project_temperatures:
            rates = {
                family: np.exp(draws[family]["ln_a"] + draws[family]["slope"] * (1000.0 / temperature))
                for family in FAMILIES
            }
            total = sum(rates.values())
            row: dict[str, object] = {"material": material, "temperature_K": temperature}
            for family in FAMILIES:
                share = rates[family] / total
                row[f"{FAMILY_LABELS[family]}_share"] = float(np.mean(share))
                row[f"{FAMILY_LABELS[family]}_share_p05"] = float(np.quantile(share, 0.05))
                row[f"{FAMILY_LABELS[family]}_share_p95"] = float(np.quantile(share, 0.95))
                row[f"{FAMILY_LABELS[family]}_rate_s^-1"] = float(np.mean(rates[family]))
            row["measured"] = bool(temperature in set(frame["temperature_K"].unique()))
            projection_rows.append(row)

    residual_frame = pd.DataFrame(residual_rows)
    projection_frame = pd.DataFrame(projection_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    residual_csv = args.output_dir / "channel_fit_residuals.csv"
    projection_csv = args.output_dir / "channel_share_projection.csv"
    residual_frame.to_csv(residual_csv, index=False, float_format="%.6g", lineterminator="\n")
    projection_frame.to_csv(projection_csv, index=False, float_format="%.6g", lineterminator="\n")

    print("--- residual diagnostics ---")
    print(
        residual_frame[
            ["material", "family", "n_temperatures", "r2", "residual_rms_log", "residual_max_abs_log", "quadratic_r2_gain"]
        ].to_string(index=False)
    )
    print("--- projected family shares (mean [p05, p95]) ---")
    for material, subset in projection_frame.groupby("material"):
        print(material)
        for _, row in subset.iterrows():
            cells = []
            for family in FAMILIES:
                label = FAMILY_LABELS[family]
                cells.append(
                    f"{label} {row[f'{label}_share']:.3f} "
                    f"[{row[f'{label}_share_p05']:.3f}, {row[f'{label}_share_p95']:.3f}]"
                )
            flag = "measured" if row["measured"] else "projected"
            print(f"  {row['temperature_K']:6.0f} K ({flag:9s})  " + "  ".join(cells))

    if args.figure_stem is not None:
        render(args.figure_stem, residual_frame, projection_frame)

    manifest = {
        "schema": "pap-h2.channel-share-projection/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"arrhenius": str(args.arrhenius), "sha256": sha256(args.arrhenius)},
        "parameters": {
            "families": list(FAMILIES),
            "materials": list(args.materials),
            "project_temperatures_K": args.project_temperatures,
            "mc_samples": args.mc_samples,
            "seed": args.seed,
            "statistics": "share = k_family / sum_family k, k = exp(lnA + m*(1000/T)) with m = -Ea/(1000 R) and Ea in kJ/mol",
            "uncertainty": "Monte-Carlo from the reported fit_ea_se and fit_ln_A_se, drawn jointly from the regression covariance with cov(lnA, m) = -x_mean*Var(m); independent sampling would overstate the extrapolated spread",
        },
        "outputs": {
            "residual_csv": str(residual_csv),
            "residual_csv_sha256": sha256(residual_csv),
            "projection_csv": str(projection_csv),
            "projection_csv_sha256": sha256(projection_csv),
            "figure_stem": None if args.figure_stem is None else str(args.figure_stem),
        },
        "claim_boundary": (
            "Formal extrapolation of apparent persistent-first-exit fits, conditioned on the mutually "
            "exclusive family aggregates and on an unchanged two-parameter mechanism. The projected shares "
            "are not elementary rates, not a DSC prediction, and are not validated below 1666 K. Reported "
            "only to show how the fitted channel competition behaves away from the simulated window."
        ),
    }
    manifest_path = args.output_dir / "channel_share_projection.manifest.json"
    manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(f"wrote {residual_csv}, {projection_csv}, {manifest_path}")
    return 0


def _curvature_gain(family_rows: pd.DataFrame, cycles: int = 400) -> float:
    """Bootstrap-free curvature check: R2 gain of a quadratic in 1000/T."""

    x = family_rows["x_1000_over_T_K"].to_numpy(dtype=float)
    y = family_rows["log_rate"].to_numpy(dtype=float)
    if len(x) < 4:
        return float("nan")
    linear = np.polyfit(x, y, 1)
    quadratic = np.polyfit(x, y, 2)
    r2_linear = _r2(y, np.polyval(linear, x))
    r2_quadratic = _r2(y, np.polyval(quadratic, x))
    return float(r2_quadratic - r2_linear)


def _r2(y: np.ndarray, fitted: np.ndarray) -> float:
    residual = float(np.sum((y - fitted) ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - residual / total if total else float("nan")


def render(stem: Path, residual_frame: pd.DataFrame, projection_frame: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    materials = sorted(projection_frame["material"].unique())
    figure, axes = plt.subplots(1, len(FAMILIES) + 1, figsize=(13.4, 3.4))

    for material in materials:
        subset = residual_frame[residual_frame["material"] == material]
        for _, row in subset.iterrows():
            residuals = np.array([float(value) for value in str(row["residuals_log"]).split(";")])
            axes[0].plot(
                np.arange(1, len(residuals) + 1),
                residuals,
                marker="o",
                markersize=3.5,
                linewidth=1.0,
                color=COLORS.get(material, "#666666"),
                alpha=0.85 if row["family"] == "N-H" else 0.45,
            )
    axes[0].axhline(0.0, color="#888888", linewidth=0.8)
    axes[0].set_xlabel("temperature index (low to high)")
    axes[0].set_ylabel(r"residual of $\ln k$")
    axes[0].set_title("fit residuals", fontsize=9)

    for panel, family in enumerate(FAMILIES, start=1):
        label = FAMILY_LABELS[family]
        for material in materials:
            subset = projection_frame[projection_frame["material"] == material]
            axes[panel].plot(
                1000.0 / subset["temperature_K"],
                subset[f"{label}_share"],
                marker="o",
                markersize=3.5,
                linewidth=1.2,
                color=COLORS.get(material, "#666666"),
            )
            order = np.argsort(1000.0 / subset["temperature_K"])
            axes[panel].fill_between(
                (1000.0 / subset["temperature_K"]).to_numpy()[order],
                subset[f"{label}_share_p05"].to_numpy()[order],
                subset[f"{label}_share_p95"].to_numpy()[order],
                color=COLORS.get(material, "#666666"),
                alpha=0.12,
                linewidth=0,
            )
        axes[panel].set_title(f"{label} share", fontsize=9)
        axes[panel].set_xlabel(r"$1000/T$ / K$^{-1}$")
        axes[panel].set_ylim(0.0, 1.0)
    axes[1].set_ylabel("family share of persistent first exits")
    for axis in axes:
        axis.grid(alpha=0.25, linewidth=0.6)
    handles = [plt.Line2D([], [], color=COLORS[m], marker="o", linewidth=1.2, label=m) for m in materials]
    axes[2].legend(handles=handles, frameon=False, fontsize=8, loc="center right")
    figure.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        figure.savefig(stem.with_suffix(f".{suffix}"), dpi=600)
    plt.close(figure)
    print(f"wrote {stem}.png and {stem}.pdf")


if __name__ == "__main__":
    raise SystemExit(main())
