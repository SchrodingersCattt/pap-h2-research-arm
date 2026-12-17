#!/usr/bin/env python3
"""Join 300 K A-site structure/dynamics with high-T kinetics and experiment."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


MATERIALS = ["DAP-2", "PAP-2", "PAP-H2", "PAP-H4"]
COLORS = {
    "DAP-2": "#2878B5",
    "PAP-2": "#F28522",
    "PAP-H2": "#2AA02A",
    "PAP-H4": "#D62F2F",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--static", default="results/a_site_static.csv")
    parser.add_argument("--summary", default="results/a_site_npt_summary.csv")
    parser.add_argument("--frames", default="results/a_site_npt_frames.csv")
    parser.add_argument("--rotation", default="results/a_site_rotation.csv")
    parser.add_argument("--contacts", default="results/a_site_contacts.csv")
    parser.add_argument("--bonds", default="results/a_site_bond_geometry.csv")
    parser.add_argument(
        "--sampling-convergence",
        default="results/a_site_sampling_convergence.csv",
    )
    parser.add_argument(
        "--block-convergence", default="results/a_site_block_convergence.csv"
    )
    parser.add_argument(
        "--equilibration", default="results/a_site_equilibration.csv"
    )
    parser.add_argument(
        "--polyhedra-validation",
        default="results/a_site_polyhedra_validation.json",
    )
    parser.add_argument("--parent-arrhenius", default="results/parent_arrhenius.csv")
    parser.add_argument("--parent-rates", default="results/parent_rate_summary.csv")
    parser.add_argument("--pathway-entropy", default="results/pathway_entropy.csv")
    parser.add_argument("--pathway-branching", default="results/pathway_branching.csv")
    parser.add_argument("--site-propensity", default="")
    parser.add_argument(
        "--experimental", default="data/a_site_experimental_properties.csv"
    )
    parser.add_argument("--integrated-output", default="results/a_site_integrated.csv")
    parser.add_argument(
        "--site-output", default="results/paph2_site_structure_reactivity.csv"
    )
    parser.add_argument(
        "--bond-output", default="results/paph2_bond_structure_reactivity.csv"
    )
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--rotation-sampling-interval-fs", type=float, default=10.0)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def read(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def pathway_site(pathway: str) -> str | None:
    value = str(pathway)
    if value.endswith("_to_perchlorate"):
        value = value[: -len("_to_perchlorate")]
    valid = {"n_h", "c_h_short_alpha", "c_h_long_alpha", "c_h_long_beta"}
    return value if value in valid else None


def build_integrated(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    static = read(args.static)
    summary = read(args.summary)
    parent = read(args.parent_arrhenius).rename(
        columns={"activation_energy_kJ_mol": "md_parent_Ea_kJ_mol"}
    )
    rates = read(args.parent_rates)
    if "mean_rate_ps^-1" not in rates.columns and "rate_ps^-1" in rates.columns:
        rates = (
            rates.groupby(["material", "temperature_K"], as_index=False)
            .agg(
                **{
                    "mean_rate_ps^-1": ("rate_ps^-1", "mean"),
                    "std_rate_ps^-1": ("rate_ps^-1", "std"),
                    "replicas": ("seed", "nunique"),
                }
            )
        )
    rate_pivot = rates.pivot(
        index="material", columns="temperature_K", values="mean_rate_ps^-1"
    ).reset_index()
    rate_pivot = rate_pivot.rename(
        columns={column: f"parent_rate_{column}K_ps^-1" for column in rate_pivot if column != "material"}
    )
    entropy = read(args.pathway_entropy)
    if "effective_operations" in entropy.columns:
        entropy_mean = entropy.groupby("material", as_index=False).agg(
            effective_A_pathways=("effective_operations", "mean"),
            effective_A_pathways_temperature_std=("effective_operations", "std"),
        )
    else:
        entropy = entropy[entropy["scope"] == "A_conditional"]
        entropy_mean = entropy.groupby("material", as_index=False).agg(
            effective_A_pathways=("effective_pathways", "mean"),
            effective_A_pathways_temperature_std=("effective_pathways", "std"),
        )
    experiment = read(args.experimental)
    integrated = (
        static.merge(summary, on="material", how="inner", suffixes=("_static", "_npt"))
        .merge(parent, on="material", how="left")
        .merge(rate_pivot, on="material", how="left")
        .merge(entropy_mean, on="material", how="left")
        .merge(experiment, on="material", how="left")
    )
    integrated["rotation_mobility_10ps"] = 1.0 - integrated["rotation_c2_10ps"]
    integrated["thermal_minus_PAPH2_C"] = (
        integrated["thermal_temperature_C"]
        - float(integrated.loc[integrated["material"] == "PAP-H2", "thermal_temperature_C"].iloc[0])
    )
    Path(args.integrated_output).parent.mkdir(parents=True, exist_ok=True)
    integrated.to_csv(args.integrated_output, index=False)

    contacts = read(args.contacts)
    paph2_contacts = contacts[contacts["material"] == "PAP-H2"]
    contact_summary = paph2_contacts.groupby("site", as_index=False).agg(
        nearest_O_A=("mean_nearest_O_A", "mean"),
        nearest_O_A_between_frame_std=("mean_nearest_O_A", "std"),
        q10_nearest_O_A=("q10_nearest_O_A", "mean"),
        close_contact_fraction=("close_contact_fraction", "mean"),
    )
    branching = read(args.pathway_branching)
    paph2_branching = branching[branching["material"] == "PAP-H2"].copy()
    if args.site_propensity:
        propensity = read(args.site_propensity)
        paph2_propensity = propensity[propensity["material"] == "PAP-H2"].copy()
        label_map = {
            "N": "n_h",
            "C_short_alpha": "c_h_short_alpha",
            "C_long_alpha": "c_h_long_alpha",
            "C_long_beta": "c_h_long_beta",
            "C-N_short_arc": "c_n_short_arc",
            "C-N_long_arc": "c_n_long_arc",
            "C-C_short_arc": "c_c_short_arc",
            "C-C_long_arc": "c_c_long_arc",
        }
        paph2_propensity["site"] = paph2_propensity["site_label"].map(label_map)
        branch_summary = (
            paph2_propensity.dropna(subset=["site"])
            .groupby("site", as_index=False)
            .agg(
                high_T_branch_fraction=("propensity", "mean"),
                high_T_branch_temperature_std=("propensity", "std"),
                total_occurrence=("events", "sum"),
            )
        )
    elif "pathway" in paph2_branching.columns:
        paph2_branching["site"] = paph2_branching["pathway"].map(pathway_site)
        branch_summary = (
            paph2_branching.dropna(subset=["site"])
            .groupby("site", as_index=False)
            .agg(
                high_T_branch_fraction=("branching_fraction", "mean"),
                high_T_branch_temperature_std=("branching_fraction", "std"),
                total_occurrence=("occurrence", "sum"),
            )
        )
    else:
        branch_summary = pd.DataFrame(
            columns=["site", "high_T_branch_fraction", "high_T_branch_temperature_std", "total_occurrence"]
        )
    site = contact_summary.merge(branch_summary, on="site", how="outer")
    site.to_csv(args.site_output, index=False)

    bonds = read(args.bonds)
    paph2_bonds = bonds[bonds["material"] == "PAP-H2"]
    bond_geometry = paph2_bonds.groupby("bond_class", as_index=False).agg(
        mean_length_A=("mean_length_A", "mean"),
        q95_length_A=("q95_length_A", "mean"),
        length_fluctuation_A=("std_length_A", "mean"),
    )
    if args.site_propensity:
        bond_branch = branch_summary[
            branch_summary["site"].isin(bond_geometry["bond_class"])
        ].rename(columns={"site": "bond_class"})
    elif "pathway" in branching.columns:
        bond_branch = (
            branching[
                (branching["material"] == "PAP-H2")
                & branching["pathway"].isin(bond_geometry["bond_class"])
            ]
            .groupby("pathway", as_index=False)
            .agg(
                high_T_branch_fraction=("branching_fraction", "mean"),
                high_T_branch_temperature_std=("branching_fraction", "std"),
                total_occurrence=("occurrence", "sum"),
            )
            .rename(columns={"pathway": "bond_class"})
        )
    else:
        bond_branch = pd.DataFrame(
            columns=["bond_class", "high_T_branch_fraction", "high_T_branch_temperature_std", "total_occurrence"]
        )
    bond = bond_geometry.merge(bond_branch, on="bond_class", how="left")
    bond["q95_strain_fraction"] = bond["q95_length_A"] / bond["mean_length_A"] - 1.0
    bond.to_csv(args.bond_output, index=False)
    return integrated, site, bond


def plot_structure_dynamics(
    args: argparse.Namespace,
    integrated: pd.DataFrame,
    site: pd.DataFrame,
    bond: pd.DataFrame,
) -> None:
    import matplotlib.pyplot as plt

    rotation = read(args.rotation)
    frames = read(args.frames)
    figures = Path(args.figures_dir)
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.0))

    axis = axes[0, 0]
    x = np.arange(len(MATERIALS))
    ordered = integrated.set_index("material").loc[MATERIALS]
    axis.plot(x, ordered["I1_over_I3"], "o-", label=r"$I_1/I_3$")
    axis.plot(x, ordered["I2_over_I3"], "s-", label=r"$I_2/I_3$")
    axis.set_xticks(x, MATERIALS, rotation=25)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("normalized principal moment")
    axis.set_title("a  A-cation inertia fingerprint")
    axis.legend(frameon=False)

    axis = axes[0, 1]
    for material in MATERIALS:
        group = rotation[
            (rotation["material"] == material)
            & np.isclose(rotation["sampling_interval_fs"], args.rotation_sampling_interval_fs)
        ]
        curve = group.groupby("lag_ps")["c2"].agg(["mean", "std"]).reset_index()
        axis.plot(curve["lag_ps"], curve["mean"], color=COLORS[material], label=material)
        axis.fill_between(
            curve["lag_ps"],
            curve["mean"] - curve["std"].fillna(0),
            curve["mean"] + curve["std"].fillna(0),
            color=COLORS[material],
            alpha=0.18,
            linewidth=0,
        )
    axis.axhline(0, color="0.75", linewidth=0.8)
    axis.set_xlabel("lag time (ps)")
    axis.set_ylabel(r"$C_2(t)$")
    axis.set_title("b  A-cation rotational memory at 300 K")
    axis.legend(frameon=False, fontsize=8)

    axis = axes[0, 2]
    conform = [
        frames.loc[frames["material"] == material, "conformational_rmsd_A"].to_numpy()
        for material in MATERIALS
    ]
    box = axis.boxplot(
        conform, tick_labels=MATERIALS, showfliers=False, patch_artist=True
    )
    for patch, material in zip(box["boxes"], MATERIALS):
        patch.set_facecolor(COLORS[material])
        patch.set_alpha(0.65)
    axis.tick_params(axis="x", rotation=25)
    axis.set_ylabel("heavy-atom aligned RMSD (A)")
    axis.set_title("c  Intramolecular flexibility at 300 K")

    axis = axes[1, 0]
    cage = [
        frames.loc[
            frames["material"] == material, "cage_angular_rmsd_deg"
        ].dropna().to_numpy()
        for material in MATERIALS
    ]
    box = axis.boxplot(
        cage, tick_labels=MATERIALS, showfliers=False, patch_artist=True
    )
    for patch, material in zip(box["boxes"], MATERIALS):
        patch.set_facecolor(COLORS[material])
        patch.set_alpha(0.65)
    axis.tick_params(axis="x", rotation=25)
    axis.set_ylabel("A-X12 angular RMSD (deg)")
    validation = json.loads(Path(args.polyhedra_validation).read_text())
    labels: dict[str, list[str]] = {material: [] for material in MATERIALS}
    for record in validation["records"]:
        labels[record["material"]].append(record["mck_cshm"]["primary_label"])
    y_top = max(float(np.nanmax(values)) for values in cage)
    for position, material in enumerate(MATERIALS, start=1):
        counts = Counter(labels[material])
        label = "/".join(
            f"{name[:4]}.{count}" for name, count in counts.most_common()
        )
        axis.text(position, y_top + 0.035, label, ha="center", va="bottom", fontsize=7)
    axis.set_ylim(top=y_top + 0.16)
    axis.set_title("d  A-X12 angular distortion; MCK CShM labels")

    site_order = ["n_h", "c_h_short_alpha", "c_h_long_alpha", "c_h_long_beta"]
    site_labels = ["N-H", "C-H short-alpha", "C-H long-alpha", "C-H long-beta"]
    axis = axes[1, 1]
    site_plot = site.set_index("site").reindex(site_order)
    xpos = np.arange(len(site_order))
    axis.bar(
        xpos - 0.18,
        site_plot["close_contact_fraction"],
        width=0.36,
        color="#4C78A8",
        label="300 K H-O contact",
    )
    axis.bar(
        xpos + 0.18,
        site_plot["high_T_branch_fraction"],
        width=0.36,
        color="#E45756",
        label="high-T H-loss branch",
    )
    axis.set_xticks(xpos, site_labels, rotation=30, ha="right")
    axis.set_ylabel("fraction")
    axis.set_title("e  PAP-H2 site exposure vs reaction")
    axis.legend(frameon=False, fontsize=7)

    axis = axes[1, 2]
    bond_plot = bond.dropna(subset=["high_T_branch_fraction"]).copy()
    for _, row in bond_plot.iterrows():
        axis.scatter(
            row["q95_strain_fraction"],
            row["high_T_branch_fraction"],
            s=80,
            color="#59A14F" if row["bond_class"].startswith("c_n") else "#B279A2",
        )
        axis.annotate(
            row["bond_class"].replace("_", " "),
            (row["q95_strain_fraction"], row["high_T_branch_fraction"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
        )
    axis.set_xlabel("300 K q95 bond strain fraction")
    axis.set_ylabel("mean high-T branch fraction")
    axis.set_title("f  PAP-H2 ring-bond strain vs cleavage")

    fig.tight_layout()
    fig.savefig(figures / "a_site_structure_dynamics.png", dpi=args.dpi)
    fig.savefig(figures / "a_site_structure_dynamics.pdf")
    plt.close(fig)


def plot_integrated(args: argparse.Namespace, integrated: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    figures = Path(args.figures_dir)
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))

    axis = axes[0]
    label_offsets = {
        "DAP-2": (7, 7),
        "PAP-2": (-48, 6),
        "PAP-H2": (8, 15),
        "PAP-H4": (8, -24),
    }
    for _, row in integrated.iterrows():
        axis.scatter(
            row["md_parent_Ea_kJ_mol"],
            row["thermal_temperature_C"],
            s=85,
            color=COLORS[row["material"]],
        )
        axis.annotate(row["material"], (row["md_parent_Ea_kJ_mol"], row["thermal_temperature_C"]), xytext=(5, 4), textcoords="offset points")
    axis.set_xlabel(r"high-T MD parent-loss $E_a$ (kJ mol$^{-1}$)")
    axis.set_ylabel("reported decomposition temperature (C)")
    axis.set_title("a  Different observables, not a calibration")

    axis = axes[1]
    finite_t = integrated["thermal_temperature_C"].dropna()
    norm = plt.Normalize(float(finite_t.min()), float(finite_t.max()))
    for _, row in integrated.iterrows():
        rate = row.get("parent_rate_1666K_ps^-1", np.nan)
        size = 60 + 250 * np.sqrt(rate / integrated["parent_rate_1666K_ps^-1"].max())
        axis.scatter(
            row["rotation_mobility_10ps"],
            row["effective_A_pathways"],
            s=size,
            color=plt.cm.viridis(norm(row["thermal_temperature_C"])),
            edgecolor="black",
            linewidth=0.6,
        )
        axis.annotate(
            row["material"],
            (row["rotation_mobility_10ps"], row["effective_A_pathways"]),
            xytext=label_offsets[row["material"]],
            textcoords="offset points",
        )
    axis.set_xlabel(r"A rotational mobility, $1-C_2(10\,ps)$")
    axis.set_ylabel("effective A-site pathways")
    axis.set_xlim(0.05, 0.82)
    axis.set_ylim(2.85, 6.85)
    axis.set_title("b  Packing dynamics and pathway multiplicity")
    scalar = plt.cm.ScalarMappable(norm=norm, cmap="viridis")
    scalar.set_array([])
    colorbar = fig.colorbar(scalar, ax=axis, pad=0.02)
    colorbar.set_label("reported decomposition temperature (C)")
    fig.tight_layout()
    fig.savefig(figures / "a_site_reactivity_map.png", dpi=args.dpi)
    fig.savefig(figures / "a_site_reactivity_map.pdf")
    plt.close(fig)


def plot_convergence(args: argparse.Namespace) -> None:
    """Plot sampling, production-block, and NPT-equilibration diagnostics."""
    import matplotlib.pyplot as plt

    sampling = read(args.sampling_convergence)
    blocks = read(args.block_convergence)
    equilibration = read(args.equilibration)
    figures = Path(args.figures_dir)
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))

    axis = axes[0]
    intervals = sorted(sampling["sampling_interval_fs"].unique())
    for material in MATERIALS:
        material_sampling = sampling[sampling["material"] == material]
        reference = material_sampling[
            np.isclose(
                material_sampling["sampling_interval_fs"],
                args.rotation_sampling_interval_fs,
            )
        ][["seed", "rotation_c2_10ps"]].rename(
            columns={"rotation_c2_10ps": "reference_c2_10ps"}
        )
        paired = material_sampling.merge(reference, on="seed", how="inner")
        paired["delta_c2_10ps"] = (
            paired["rotation_c2_10ps"] - paired["reference_c2_10ps"]
        )
        curve = (
            paired.groupby("sampling_interval_fs", as_index=False)
            .agg(
                delta_mean=("delta_c2_10ps", "mean"),
                delta_std=("delta_c2_10ps", "std"),
            )
        )
        axis.errorbar(
            curve["sampling_interval_fs"],
            curve["delta_mean"],
            yerr=curve["delta_std"].fillna(0),
            marker="o",
            capsize=2.5,
            color=COLORS[material],
            label=material,
        )
    axis.axhline(0, color="0.65", linewidth=0.8)
    axis.set_xscale("log")
    axis.set_xticks(intervals, [f"{value:g}" for value in intervals])
    axis.set_xlabel("orientation sampling interval (fs)")
    axis.set_ylabel(r"$\Delta C_2(10\,ps)$ vs 10 fs")
    axis.set_title("a  Sampling-interval invariance")
    axis.legend(frameon=False, fontsize=7)

    axis = axes[1]
    block_summary = (
        blocks.assign(mid_ps=0.5 * (blocks["start_ps"] + blocks["stop_ps"]))
        .groupby(["material", "block"], as_index=False)
        .agg(
            mid_ps=("mid_ps", "mean"),
            c2_mean=("rotation_c2", "mean"),
            c2_std=("rotation_c2", "std"),
        )
    )
    for material in MATERIALS:
        curve = block_summary[block_summary["material"] == material]
        axis.errorbar(
            curve["mid_ps"],
            curve["c2_mean"],
            yerr=curve["c2_std"].fillna(0),
            marker="o",
            capsize=2.5,
            color=COLORS[material],
            label=material,
        )
    axis.set_xlabel("production-block midpoint (ps)")
    axis.set_ylabel(r"block $C_2(10\,ps)$")
    axis.set_title("b  Four-block rotational stability")

    axis = axes[2]
    reference = equilibration[
        equilibration["phase"] == "production_reference"
    ][["material", "seed", "volume_A3_mean"]].rename(
        columns={"volume_A3_mean": "production_volume_A3"}
    )
    equil = equilibration[equilibration["phase"] == "equilibration"].merge(
        reference, on=["material", "seed"], how="inner"
    )
    equil["mid_ps"] = 0.5 * (equil["start_ps"] + equil["stop_ps"])
    equil["volume_deviation_pct"] = 100.0 * (
        equil["volume_A3_mean"] / equil["production_volume_A3"] - 1.0
    )
    equil_summary = (
        equil.groupby(["material", "block"], as_index=False)
        .agg(
            mid_ps=("mid_ps", "mean"),
            deviation_mean=("volume_deviation_pct", "mean"),
            deviation_std=("volume_deviation_pct", "std"),
        )
    )
    for material in MATERIALS:
        curve = equil_summary[equil_summary["material"] == material]
        axis.errorbar(
            curve["mid_ps"],
            curve["deviation_mean"],
            yerr=curve["deviation_std"].fillna(0),
            marker="o",
            capsize=2.5,
            color=COLORS[material],
            label=material,
        )
    axis.axhline(0, color="0.65", linewidth=0.8)
    axis.set_xlabel("NPT pre-equilibration midpoint (ps)")
    axis.set_ylabel("volume deviation from production mean (%)")
    axis.set_title("c  NPT volume equilibration")

    fig.tight_layout()
    fig.savefig(figures / "a_site_convergence.png", dpi=args.dpi)
    fig.savefig(figures / "a_site_convergence.pdf")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    integrated, site, bond = build_integrated(args)
    plot_structure_dynamics(args, integrated, site, bond)
    plot_integrated(args, integrated)
    plot_convergence(args)
    print(integrated[["material", "rotation_mobility_10ps", "effective_A_pathways", "md_parent_Ea_kJ_mol", "thermal_temperature_C"]].to_string(index=False))


if __name__ == "__main__":
    main()
