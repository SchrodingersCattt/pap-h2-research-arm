#!/usr/bin/env python3
"""Render NPT300 products from ``data/.../plots`` CSV files only."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from _lib.contracts import atomic_write_json, file_record, parse_items, repository_root, sha256_file


PRODUCTS = {"main", "si", "all"}
MATERIALS = ["DAP-2", "PAP-2", "PAP-H2", "PAP-H4"]
COLORS = {"DAP-2": "#0072B2", "PAP-2": "#D55E00", "PAP-H2": "#009E73", "PAP-H4": "#CC79A7"}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--items", default="all")
    return p


def style() -> None:
    from matplotlib import font_manager
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.pad_inches": 0.02,
    })


def label_panel(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.18, 1.05, f"({label})", transform=axis.transAxes,
        ha="left", va="bottom", fontsize=9, weight="bold",
    )


def table(data: Path, name: str) -> pd.DataFrame:
    path = data / "plots" / name
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def save(fig: plt.Figure, directory: Path, stem: str) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("png", "pdf", "svg"):
        path = directory / f"{stem}.{suffix}"
        fig.savefig(path)
        paths.append(str(path))
    plt.close(fig)
    return paths


def draw_main(data: Path, output: Path) -> list[str]:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5), squeeze=False)
    for axis, label in zip(axes.flat, ("a", "b", "c", "d")):
        label_panel(axis, label)
    inertia = table(data, "inertia.csv")
    ax = axes[0][0]
    for material, group in inertia.groupby("material", sort=False) if not inertia.empty and "material" in inertia else []:
        group = group.sort_values("time_ps").groupby("time_ps", as_index=False).mean(numeric_only=True)
        cols = [c for c in ("moment_I1_amu_A2_mean", "moment_I2_amu_A2_mean", "moment_I3_amu_A2_mean") if c in group]
        if cols:
            ax.plot(group["time_ps"], group[cols].mean(axis=1), lw=1.0, label=material, color=COLORS.get(material))
    ax.set(xlabel="time (ps)", ylabel="mean principal moment (amu Å²)", title="A-site inertia scale")
    if ax.lines:
        pass

    rotation = table(data, "rotation.csv")
    ax = axes[0][1]
    for material, group in rotation.groupby("material", sort=False) if not rotation.empty and "material" in rotation else []:
        group = group.sort_values("lag_ps").copy()
        group["lag_bin_ps"] = (group["lag_ps"] / 0.25).round() * 0.25
        binned = group.groupby("lag_bin_ps", as_index=False).agg(
            c2=("c2_mean", "mean"), sem=("c2_sem", "mean"), n=("c2_n", "sum")
        )
        ax.plot(binned["lag_bin_ps"], binned["c2"], lw=1.0, label=material, color=COLORS.get(material))
        ax.fill_between(binned["lag_bin_ps"], binned["c2"] - binned["sem"], binned["c2"] + binned["sem"], color=COLORS.get(material), alpha=0.10, linewidth=0)
    ax.set(xlabel="lag (ps; 0.25 ps bins)", ylabel=r"$C_2(t)$", title="A-site rotational memory")
    if ax.lines:
        pass

    shape = table(data, "shape.csv")
    ax = axes[1][0]
    for material, group in shape.groupby("material", sort=False) if not shape.empty and "material" in shape else []:
        group = group.sort_values("time_ps").groupby("time_ps", as_index=False).mean(numeric_only=True)
        metric = "ring_Q_A_mean" if group.get("ring_Q_A_mean", pd.Series(dtype=float)).notna().any() else "cage_radial_cv_mean"
        if metric in group:
            ax.plot(group["time_ps"], group[metric], lw=1.0, label=material, color=COLORS.get(material))
    ax.set(xlabel="time (ps)", ylabel="ring Q (Å)" if "ring_Q_A_mean" in shape else "cage radial CV", title="A-site ring conformation")
    if ax.lines:
        pass

    contacts = table(data, "contacts.csv")
    ax = axes[1][1]
    for material, group in contacts.groupby("material", sort=False) if not contacts.empty and "material" in contacts else []:
        group = group.sort_values("time_ps").groupby("time_ps", as_index=False).mean(numeric_only=True)
        mean_col = "mean_nearest_O_A_mean"
        q10_col = "q10_nearest_O_A_mean"
        if mean_col in group:
            ax.plot(group["time_ps"], group[mean_col], lw=0.9, label=material, color=COLORS.get(material))
            if q10_col in group:
                ax.plot(group["time_ps"], group[q10_col], color=COLORS.get(material),
                        lw=0.6, ls="--", alpha=0.65)
    ax.set(xlabel="time (ps)", ylabel="nearest O (Å)", title="A-site H–O contact distribution")
    if ax.lines:
        ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.20), title="solid mean; dashed q10")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 0.985),
               title="material")
    fig.subplots_adjust(left=0.14, right=0.92, bottom=0.24, top=0.84, wspace=0.32, hspace=0.40)
    return save(fig, output / "main", "main")


def draw_si(data: Path, output: Path) -> list[str]:
    contracts = [
        ("sampling_convergence.csv", "sampling_interval_fs", "rotation_c2_10ps", "sampling interval (fs)", "C2 at 10 ps"),
        ("block_convergence.csv", "block", "rotation_c2", "block", "block C2"),
        ("equilibration.csv", "block", "temperature_K_mean", "equilibration block", "temperature (K)"),
        ("seed_qa.csv", "material", "rotation_c2_10ps", "material", "C2 at 10 ps"),
        ("summary.csv", "material", "conformational_rmsd_A", "material", "RMSD (A)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), squeeze=False)
    for index, (axis, (source, x_name, y_name, xlabel, ylabel)) in enumerate(zip(axes.flat, contracts)):
        label_panel(axis, chr(ord("a") + index))
        frame = table(data, source)
        if frame.empty or x_name not in frame or y_name not in frame:
            axis.text(0.5, 0.5, f"{source}" + chr(10) + "unavailable", ha="center", va="center")
            axis.set_axis_off()
            continue
        if x_name == "material":
            materials = list(frame["material"].astype(str))
            values = pd.to_numeric(frame[y_name], errors="coerce")
            axis.bar(range(len(frame)), values, color=[COLORS.get(m) for m in materials])
            axis.set_xticks(range(len(frame)), materials, rotation=25, ha="right")
        elif "material" in frame:
            for material, group in frame.groupby("material", sort=False):
                group = group.sort_values(x_name)
                axis.plot(
                    group[x_name], pd.to_numeric(group[y_name], errors="coerce"),
                    "o-", ms=2, lw=0.7, label=material, color=COLORS.get(material),
                )
            axis.legend(frameon=False, fontsize=4)
        else:
            axis.plot(frame[x_name], frame[y_name], "o-", ms=2, lw=0.7)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.set_title(source.replace(".csv", ""), fontsize=8)
    axes[1][2].set_axis_off()
    fig.subplots_adjust(left=0.14, right=0.92, bottom=0.18, top=0.89, wspace=0.38, hspace=0.40)
    return save(fig, output / "si", "si")

def main() -> None:
    args = parser().parse_args()
    products = parse_items(args.items, PRODUCTS)
    products = set(products)
    if "all" in products:
        products = PRODUCTS - {"all"}
    data = Path(args.data_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if not (data / "plots").is_dir():
        raise FileNotFoundError(f"plot-ready directory not found: {data / 'plots'}")
    style()
    rendered = []
    if "main" in products:
        rendered += draw_main(data, output)
    if "si" in products:
        rendered += draw_si(data, output)
    atomic_write_json(output / "figure_manifest.json", {
        "schema_version": 1,
        "data_dir": str(data),
        "input_files": [file_record(path, root=repository_root()) for path in sorted((data / "plots").glob("*.csv"))],
        "products": sorted(products),
        "files": [file_record(Path(path), root=repository_root()) for path in rendered],
        "plotter": str(Path(__file__).resolve()),
        "plotter_sha256": sha256_file(Path(__file__).resolve()),
    })


if __name__ == "__main__":
    main()
