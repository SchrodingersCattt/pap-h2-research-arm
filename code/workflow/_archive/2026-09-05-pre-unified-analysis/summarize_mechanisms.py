#!/usr/bin/env python3
"""Create compact scientific summaries from exact-identity ReacNet results."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


EXCLUDED = {"unclassified", "not_parent_initiated"}
MATERIALS = ["DAP-2", "PAP-2", "PAP-H2", "PAP-H4"]


def truth(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def coverage_rows(frame: pd.DataFrame, scope: str) -> list[dict]:
    grouped = (
        frame.groupby(["material", "pathway"])["occurrence"]
        .sum()
        .unstack(fill_value=0)
    )
    rows = []
    for material, values in grouped.iterrows():
        total = int(values.sum())
        not_parent = int(values.get("not_parent_initiated", 0))
        unclassified = int(values.get("unclassified", 0))
        classified = total - not_parent - unclassified
        candidate = classified + unclassified
        rows.append(
            {
                "scope": scope,
                "material": material,
                "all_occurrence": total,
                "not_parent_initiated": not_parent,
                "unclassified": unclassified,
                "classified_initial": classified,
                "not_parent_fraction_all": not_parent / total,
                "unclassified_fraction_all": unclassified / total,
                "unclassified_fraction_candidate": (
                    unclassified / candidate if candidate else np.nan
                ),
                "classified_fraction_candidate": (
                    classified / candidate if candidate else np.nan
                ),
            }
        )
    return rows


def entropy_summary(frame: pd.DataFrame, scope: str) -> pd.DataFrame:
    selected = frame[~frame["pathway"].isin(EXCLUDED)].copy()
    if scope == "A_conditional":
        selected = selected[selected["pathway"] != "ammonium_h_transfer"]
    grouped = (
        selected.groupby(
            ["material", "temperature_K", "seed", "pathway"],
            as_index=False,
        )["occurrence"]
        .sum()
    )
    grouped["total"] = grouped.groupby(
        ["material", "temperature_K", "seed"]
    )["occurrence"].transform("sum")
    grouped["fraction"] = grouped["occurrence"] / grouped["total"]
    entropy = (
        grouped.groupby(["material", "temperature_K", "seed"])["fraction"]
        .apply(lambda values: -(values * np.log(values)).sum())
        .reset_index(name="pathway_entropy")
    )
    entropy["effective_pathways"] = np.exp(entropy["pathway_entropy"])
    summary = entropy.groupby(
        ["material", "temperature_K"], as_index=False
    ).agg(
        pathway_entropy=("pathway_entropy", "mean"),
        pathway_entropy_std=("pathway_entropy", "std"),
        effective_pathways=("effective_pathways", "mean"),
        effective_pathways_std=("effective_pathways", "std"),
        replicas=("seed", "nunique"),
    )
    summary.insert(0, "scope", scope)
    return summary


def plot_summary(
    parent: pd.DataFrame,
    entropy: pd.DataFrame,
    branching: pd.DataFrame,
    figures_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    colors = dict(zip(MATERIALS, plt.get_cmap("tab10").colors))

    axis = axes[0, 0]
    for material in MATERIALS:
        group = parent[parent["material"] == material].sort_values(
            "temperature_K"
        )
        axis.errorbar(
            1000.0 / group["temperature_K"],
            group["mean_rate_ps^-1"],
            yerr=group["std_rate_ps^-1"],
            marker="o",
            capsize=2,
            label=material,
            color=colors[material],
        )
    axis.set_yscale("log")
    axis.set_xlabel(r"1000/$T$ (K$^{-1}$)")
    axis.set_ylabel(r"parent loss rate (ps$^{-1}$)")
    axis.set_title("a  Parent disappearance")
    axis.legend(frameon=False, fontsize=8)

    axis = axes[0, 1]
    conditional = entropy[entropy["scope"] == "A_conditional"]
    for material in MATERIALS:
        group = conditional[conditional["material"] == material]
        axis.errorbar(
            group["temperature_K"],
            group["effective_pathways"],
            yerr=group["effective_pathways_std"],
            marker="o",
            capsize=2,
            label=material,
            color=colors[material],
        )
    axis.set_xlabel("temperature (K)")
    axis.set_ylabel("effective A-site pathways")
    axis.set_title("b  A-site pathway multiplicity")

    axis = axes[1, 0]
    paph2 = branching[branching["material"] == "PAP-H2"].copy()
    pivot = paph2.pivot(
        index="temperature_K",
        columns="pathway",
        values="branching_fraction",
    ).fillna(0)
    order = list(pivot.sum().sort_values(ascending=False).index)
    bottom = np.zeros(len(pivot))
    for pathway in order:
        values = pivot[pathway].to_numpy()
        axis.bar(
            pivot.index.astype(str),
            values,
            bottom=bottom,
            label=pathway,
        )
        bottom += values
    axis.set_ylim(0, 1)
    axis.set_xlabel("temperature (K)")
    axis.set_ylabel("classified initial-event fraction")
    axis.set_title("c  PAP-H2 pathway branching")
    axis.legend(frameon=False, fontsize=6, ncol=2)

    axis = axes[1, 1]
    paph4 = branching[branching["material"] == "PAP-H4"]
    ammonium = (
        paph4[paph4["pathway"] == "ammonium_h_transfer"]
        .set_index("temperature_K")["branching_fraction"]
        .sort_index()
    )
    x = np.arange(len(ammonium))
    axis.bar(x, ammonium.values, label=r"NH$_4^+$ to NH$_3$")
    axis.bar(
        x,
        1.0 - ammonium.values,
        bottom=ammonium.values,
        label="all A-site pathways",
    )
    axis.set_xticks(x, ammonium.index.astype(str))
    axis.set_ylim(0, 1)
    axis.set_xlabel("temperature (K)")
    axis.set_ylabel("classified initial-event fraction")
    axis.set_title("d  PAP-H4 B-site masking")
    axis.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(figures_dir / "mechanism_summary.png", dpi=300)
    fig.savefig(figures_dir / "mechanism_summary.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-rates", default="results/parent_rates.csv")
    parser.add_argument(
        "--pathway-counts", default="results/pathway_counts.csv"
    )
    parser.add_argument(
        "--pathway-branching", default="results/pathway_branching.csv"
    )
    parser.add_argument(
        "--parent-output", default="results/parent_rate_summary.csv"
    )
    parser.add_argument(
        "--coverage-output", default="results/pathway_coverage.csv"
    )
    parser.add_argument(
        "--entropy-output", default="results/pathway_entropy.csv"
    )
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()

    parent_rates = pd.read_csv(args.parent_rates)
    parent = parent_rates.groupby(
        ["material", "temperature_K"], as_index=False
    ).agg(
        **{
            "mean_rate_ps^-1": ("rate_ps^-1", "mean"),
            "std_rate_ps^-1": ("rate_ps^-1", "std"),
            "mean_r_squared": ("r_squared", "mean"),
            "replicas": ("seed", "nunique"),
        }
    )
    Path(args.parent_output).parent.mkdir(parents=True, exist_ok=True)
    parent.to_csv(args.parent_output, index=False)

    pathways = pd.read_csv(args.pathway_counts)
    sufficient = pathways[
        pathways["statistically_sufficient"].map(truth)
    ].copy()
    coverage = pd.DataFrame(
        coverage_rows(pathways, "all")
        + coverage_rows(sufficient, "statistically_sufficient")
    )
    coverage.to_csv(args.coverage_output, index=False)

    entropy = pd.concat(
        [
            entropy_summary(sufficient, "all_classified"),
            entropy_summary(sufficient, "A_conditional"),
        ],
        ignore_index=True,
    )
    entropy.to_csv(args.entropy_output, index=False)

    branching = pd.read_csv(args.pathway_branching)
    plot_summary(parent, entropy, branching, Path(args.figures_dir))


if __name__ == "__main__":
    main()
