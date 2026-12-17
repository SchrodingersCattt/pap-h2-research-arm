#!/usr/bin/env python3
"""Plot canonical initial A-site product branching from the audited ledger."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MATERIALS = ["DAP-2", "PAP-2", "PAP-H2", "PAP-H4"]
LABELS = {
    "H-:N": r"N-H$^{-}$",
    "H-:C": r"C-H$^{-}$",
    "H-:C_short_alpha": r"C2-$\alpha$-H$^{-}$",
    "H-:C_long_alpha": r"C3-$\alpha$-H$^{-}$",
    "H-:C_long_beta": r"C3-$\beta$-H$^{-}$",
    "break:C-N_equivalent": "C-N-open",
    "break:C-N_bridge": "C-N-open",
    "break:C-N_short_arc": "C2-CN-open",
    "break:C-N_long_arc": "C3-CN-open",
    "break:C-C_equivalent": "C-C-open",
    "break:C-C_bridge": "C-C-open",
    "break:C-C_short_arc": "C2-CC-open",
    "break:C-C_long_arc": "C3-CC-open",
}
COLORS = {
    "H-:N": "#7F7F7F",
    "H-:C": "#D55E00",
    "H-:C_short_alpha": "#009E73",
    "H-:C_long_alpha": "#E69F00",
    "H-:C_long_beta": "#F0E442",
    "break:C-N_equivalent": "#CC79A7",
    "break:C-N_bridge": "#CC79A7",
    "break:C-N_short_arc": "#0072B2",
    "break:C-N_long_arc": "#56B4E9",
    "break:C-C_equivalent": "#984EA3",
    "break:C-C_bridge": "#984EA3",
    "break:C-C_short_arc": "#D55E00",
    "break:C-C_long_arc": "#CC79A7",
}
MATERIAL_OPERATIONS = {
    "DAP-2": ["H-:N", "H-:C", "break:C-N_bridge", "break:C-C_bridge"],
    "PAP-2": ["H-:N", "H-:C", "break:C-N_equivalent", "break:C-C_equivalent"],
    "PAP-H2": [
        "H-:N", "H-:C_short_alpha", "H-:C_long_alpha", "H-:C_long_beta",
        "break:C-N_short_arc", "break:C-N_long_arc",
        "break:C-C_short_arc", "break:C-C_long_arc",
    ],
    "PAP-H4": [
        "H-:N", "H-:C_short_alpha", "H-:C_long_alpha", "H-:C_long_beta",
        "break:C-N_short_arc", "break:C-N_long_arc",
        "break:C-C_short_arc", "break:C-C_long_arc",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "data/heating/ft_iter7/reacnet-si01-10fs/audit/persistent/"
            "persistent_parent_operations.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures/init_decomp/initial_product_branching"),
    )
    return parser.parse_args()


def canonical_table(source: Path) -> pd.DataFrame:
    frame = pd.read_csv(source)
    required = {"material", "temperature_K", "seed", "operation", "site_count"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{source}: missing columns {sorted(missing)}")
    frame = frame[frame["material"].isin(MATERIALS)].copy()
    cells = frame[["material", "temperature_K", "seed"]].drop_duplicates()
    frame = frame[frame.apply(
        lambda row: row["operation"] in MATERIAL_OPERATIONS[row["material"]],
        axis=1,
    )].copy()
    grouped = frame.groupby(
        ["material", "temperature_K", "seed", "operation"], as_index=False
    )["site_count"].sum()
    catalog = pd.DataFrame(
        [
            (material, operation)
            for material in MATERIALS
            for operation in MATERIAL_OPERATIONS[material]
        ],
        columns=["material", "operation"],
    )
    complete = cells.merge(catalog, on="material", how="left").merge(
        grouped,
        on=["material", "temperature_K", "seed", "operation"],
        how="left",
    )
    complete["site_count"] = complete["site_count"].fillna(0.0)
    totals = complete.groupby(
        ["material", "temperature_K", "seed"]
    )["site_count"].transform("sum")
    complete["fraction"] = np.divide(
        complete["site_count"], totals, out=np.zeros(len(complete)), where=totals.gt(0)
    )
    complete["label"] = complete["operation"].map(LABELS)
    return complete


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.pad_inches": 0.02,
    })


def main() -> None:
    args = parse_args()
    frame = canonical_table(args.source)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), sharex=True, sharey=True)
    for axis, material in zip(axes.flat, MATERIALS):
        subset = frame[frame["material"] == material]
        for operation in MATERIAL_OPERATIONS[material]:
            group = subset[subset["operation"] == operation]
            means = group.groupby("temperature_K")["fraction"].mean().sort_index()
            axis.plot(
                means.index, means.to_numpy(), "o-", lw=0.9, ms=2.7,
                color=COLORS[operation], label=LABELS[operation],
            )
        axis.set_title(material, weight="bold")
        axis.set_ylim(0, 1)
        axis.set_xlabel(r"temperature, $T$ (K)")
        axis.set_ylabel("canonical initial-product fraction")
        axis.legend(
            frameon=False, loc="upper left", ncol=2, fontsize=5.5,
            title="initial operation", title_fontsize=6,
        )
    fig.suptitle(
        r"Canonical initial $A$-site products by operation",
        weight="bold", fontsize=9,
    )
    fig.text(
        0.5, 0.012,
        "Fractions are conditional on the displayed single-operation catalog; "
        "complex and inventory-changing exits are excluded.",
        ha="center", va="bottom", fontsize=6.5,
    )
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.10, top=0.91, wspace=0.28, hspace=0.48)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(args.output_dir / f"initial_product_branching.{extension}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
