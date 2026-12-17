#!/usr/bin/env python3
"""Plot temperature-dependent initial-pathway branching fractions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def truth(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def summarize_branching(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame[frame["statistically_sufficient"].map(truth)]
    excluded = {"unclassified", "not_parent_initiated"}
    frame = frame[~frame["pathway"].isin(excluded)]
    grouped = (
        frame.groupby(
            ["material", "temperature_K", "seed", "pathway"],
            as_index=False,
        )["occurrence"]
        .sum()
    )
    trajectories = grouped[
        ["material", "temperature_K", "seed"]
    ].drop_duplicates()
    pathways = grouped[
        ["material", "temperature_K", "pathway"]
    ].drop_duplicates()
    frame = (
        trajectories.merge(
            pathways, on=["material", "temperature_K"], how="inner"
        )
        .merge(
            grouped,
            on=["material", "temperature_K", "seed", "pathway"],
            how="left",
        )
    )
    frame["occurrence"] = frame["occurrence"].fillna(0)
    totals = frame.groupby(
        ["material", "temperature_K", "seed"]
    )["occurrence"].transform("sum")
    frame = frame[totals > 0].copy()
    frame["branching_fraction"] = frame["occurrence"] / totals[totals > 0]
    return frame.groupby(
        ["material", "temperature_K", "pathway"], as_index=False
    ).agg(
        branching_fraction=("branching_fraction", "mean"),
        branching_std=("branching_fraction", "std"),
        occurrence=("occurrence", "sum"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/pathway_counts.csv")
    parser.add_argument("--output", default="results/pathway_branching.csv")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--maximum-pathways", type=int, default=8)
    args = parser.parse_args()
    summary = summarize_branching(pd.read_csv(args.input))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    if summary.empty:
        return
    import matplotlib.pyplot as plt

    materials = ["DAP-2", "PAP-H2", "PAP-2", "PAP-H4"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for axis, material in zip(axes.flat, materials):
        subset = summary[summary["material"] == material]
        ranking = (
            subset.groupby("pathway")["occurrence"].sum().sort_values(ascending=False)
        )
        retained = list(ranking.head(args.maximum_pathways).index)
        subset = subset.copy()
        subset["shown_pathway"] = np.where(subset["pathway"].isin(retained), subset["pathway"], "other")
        pivot = subset.groupby(["temperature_K", "shown_pathway"])["branching_fraction"].sum().unstack(fill_value=0)
        pivot.plot(kind="bar", stacked=True, ax=axis, width=0.82, colormap="tab20")
        axis.set_title(material)
        axis.set_xlabel("Temperature (K)")
        axis.set_ylabel("Branching fraction")
        axis.legend(frameon=False, fontsize=7, title=None)
    fig.tight_layout()
    output_dir = Path(args.figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "pathway_branching.png", dpi=300)
    fig.savefig(output_dir / "pathway_branching.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

