#!/usr/bin/env python3
"""Render the four-panel heating main-text candidate from curated tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress

PRODUCTS_DIR = Path(__file__).resolve().parent
if str(PRODUCTS_DIR) not in sys.path:
    sys.path.insert(0, str(PRODUCTS_DIR))

from common import (  # noqa: E402
    apply_jacs_style,
    atomic_write_json,
    input_records,
    resolve_target,
    sha256_file,
)


MATERIALS = ["DAP-2", "PAP-2", "PAP-H2", "PAP-H4"]
COLORS = {
    "DAP-2": "#4A90C4",
    "PAP-2": "#C97A50",
    "PAP-H2": "#3DA882",
    "PAP-H4": "#C490AA",
}
MARKERS = {"DAP-2": "o", "PAP-2": "s", "PAP-H2": "^", "PAP-H4": "D"}
LINESTYLES = {"DAP-2": "-", "PAP-2": "--", "PAP-H2": "-.", "PAP-H4": ":"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default="configs/figure_products.yaml")
    parser.add_argument("--model", default="zero-shot")
    parser.add_argument("--variant", default="reacnet-si01-10fs")
    parser.add_argument(
        "--tables-root",
        help="Curated persistent-table directory; defaults to legacy zero-shot tables",
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def mean_sem(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    return frame.groupby("temperature_K")[value].agg(["mean", "sem"]).reset_index()


def render(args: argparse.Namespace) -> Path:
    import matplotlib.pyplot as plt

    root = Path(args.root).resolve()
    config = Path(args.config)
    if not config.is_absolute():
        config = root / config
    target = resolve_target(root, config, "heating", args.model, args.variant)
    tables = (
        Path(args.tables_root).resolve()
        if args.tables_root
        else root / "results/heating" / args.variant / "persistent"
    )
    paths = {
        "rates": tables / "persistent_parent_rates.csv",
        "arrhenius": tables / "persistent_parent_arrhenius.csv",
        "entropy": tables / "persistent_parent_operation_entropy.csv",
        "propensity": tables / "persistent_parent_site_propensity.csv",
    }
    rates = pd.read_csv(paths["rates"])
    arrhenius = pd.read_csv(paths["arrhenius"])
    entropy = pd.read_csv(paths["entropy"])
    propensity = pd.read_csv(paths["propensity"])

    output_dir = target.figures_root / "heating_main"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "heating_main"
    apply_jacs_style()
    fig, axes = plt.subplots(2, 2, figsize=(6.75, 5.1))

    axis = axes[0, 0]
    low_temperature = int(rates["temperature_K"].min())
    for material in MATERIALS:
        group = rates[
            (rates["material"] == material)
            & (rates["temperature_K"] == low_temperature)
        ].sort_values("seed")
        axis.scatter(
            np.arange(1, len(group) + 1),
            group["rate_ps^-1"],
            color=COLORS[material],
            marker=MARKERS[material],
            label=material,
        )
        axis.hlines(
            group["rate_ps^-1"].mean(),
            0.7,
            len(group) + 0.3,
            color=COLORS[material],
            linestyle=LINESTYLES[material],
        )
    axis.set(
        xlabel="seed replicate",
        ylabel=r"persistent first-exit rate (ps$^{-1}$)",
        title=f"Persistent initiation clock at {low_temperature} K",
        xticks=[1, 2, 3],
    )
    axis.legend(ncol=2)

    axis = axes[0, 1]
    for material in MATERIALS:
        group = rates[rates["material"] == material]
        summary = mean_sem(group, "rate_s^-1")
        x = 1000.0 / summary["temperature_K"].to_numpy(float)
        y = np.log(summary["mean"].to_numpy(float))
        yerr = summary["sem"].fillna(0).to_numpy(float) / summary["mean"].to_numpy(float)
        axis.errorbar(
            x,
            y,
            yerr=yerr,
            fmt=MARKERS[material],
            color=COLORS[material],
            capsize=2,
        )
        fit = linregress(x, y)
        order = np.argsort(x)
        label_row = arrhenius[arrhenius["material"] == material]
        label = material
        if not label_row.empty:
            label += f" ({label_row.iloc[0]['activation_energy_kJ_mol']:.0f} kJ mol$^{{-1}}$)"
        axis.plot(
            x[order],
            (fit.intercept + fit.slope * x)[order],
            color=COLORS[material],
            linestyle=LINESTYLES[material],
            label=label,
        )
    axis.set(
        xlabel=r"1000/$T$ (K$^{-1}$)",
        ylabel=r"ln($k$/s$^{-1}$)",
        title="Apparent first-passage relation",
    )
    axis.legend(fontsize=7)

    axis = axes[1, 0]
    for material in MATERIALS:
        summary = mean_sem(
            entropy[entropy["material"] == material], "effective_operations"
        )
        axis.errorbar(
            summary["temperature_K"],
            summary["mean"],
            yerr=summary["sem"].fillna(0),
            marker=MARKERS[material],
            linestyle=LINESTYLES[material],
            color=COLORS[material],
            capsize=2,
            label=material,
        )
    axis.set(
        xlabel="temperature (K)",
        ylabel=r"effective operations, exp($H$)",
        title="Initiation-pathway bandwidth",
    )

    axis = axes[1, 1]
    sites = [
        "N",
        "C_short_alpha",
        "C_long_alpha",
        "C_long_beta",
        "C-N_short_arc",
        "C-N_long_arc",
        "C-C_short_arc",
        "C-C_long_arc",
    ]
    labels = ["N–H", "C–H sα", "C–H lα", "C–H lβ", "C–N s", "C–N l", "C–C s", "C–C l"]
    x = np.arange(len(sites))
    for offset, material in ((-0.12, "PAP-H2"), (0.12, "PAP-H4")):
        summary = (
            propensity[propensity["material"] == material]
            .groupby("site_label")["propensity"]
            .agg(["mean", "sem"])
            .reindex(sites)
        )
        axis.errorbar(
            x + offset,
            summary["mean"],
            yerr=summary["sem"].fillna(0),
            fmt=MARKERS[material],
            color=COLORS[material],
            capsize=2,
            label=material,
        )
    axis.set_xticks(x, labels, rotation=30, ha="right")
    axis.set(
        ylabel="site-normalized propensity",
        title="Seven-ring site fingerprint",
    )
    axis.legend()

    for label, axis in zip("abcd", axes.ravel()):
        axis.text(
            -0.18,
            1.05,
            f"({label})",
            transform=axis.transAxes,
            fontweight="bold",
            fontsize=9,
            va="bottom",
        )
    fig.tight_layout(pad=0.8)
    for extension in ("pdf", "svg"):
        fig.savefig(stem.with_suffix(f".{extension}"))
    fig.savefig(stem.with_suffix(".png"), dpi=args.dpi)
    plt.close(fig)

    manifest = {
        "schema_version": 1,
        "canonical_stem": "heating_main",
        "target": {
            "campaign": target.campaign,
            "model": target.model,
            "variant": target.variant,
        },
        "scientific_scope": "persistent first-passage clock and operation bandwidth",
        "limitations": [
            "Arrhenius values are apparent first-passage slopes, not elementary barriers or DSC activation energies.",
            "This renderer consumes curated tables and performs no trajectory analysis.",
        ],
        "inputs": input_records(list(paths.values())),
        "outputs": input_records(
            [stem.with_suffix(".pdf"), stem.with_suffix(".svg"), stem.with_suffix(".png")]
        ),
        "renderer_sha256": sha256_file(Path(__file__)),
    }
    atomic_write_json(output_dir / "figure.manifest.json", manifest)
    return stem.with_suffix(".png")


def main() -> None:
    output = render(parse_args())
    print(output)


if __name__ == "__main__":
    main()
