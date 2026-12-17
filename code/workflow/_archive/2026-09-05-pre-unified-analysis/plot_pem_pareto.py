#!/usr/bin/env python3
"""Create the 2 x 3 PEM Pareto figure from a provenance-rich CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


RELATIONS = {"exact", "le", "lt", "ge", "gt", "missing"}
BOOLEAN_TEXT = {"true": True, "false": False}
NUMERIC_COLUMNS = {
    "density_g_cm3": (0.0, 5.0),
    "thermal_temperature_C": (0.0, 1000.0),
    "detonation_heat_kJ_g": (0.0, 20.0),
    "detonation_velocity_km_s": (0.0, 20.0),
    "detonation_pressure_GPa": (0.0, 100.0),
    "impact_sensitivity_J": (0.0, 1000.0),
    "friction_sensitivity_N": (0.0, 10000.0),
}
RELATION_COLUMNS = {
    "thermal_temperature_C": "thermal_relation",
    "detonation_velocity_km_s": "detonation_velocity_relation",
    "detonation_pressure_GPa": "detonation_pressure_relation",
    "impact_sensitivity_J": "impact_relation",
    "friction_sensitivity_N": "friction_relation",
}
REQUIRED_COLUMNS = {
    "material_id",
    "material_name",
    "family",
    "material_class",
    "is_pem",
    "is_benchmark",
    "source_group",
    "source_doi",
    "source_locator",
    "density_g_cm3",
    "density_method",
    "thermal_temperature_C",
    "thermal_relation",
    "thermal_metric",
    "thermal_instrument",
    "detonation_heat_kJ_g",
    "detonation_velocity_km_s",
    "detonation_velocity_relation",
    "detonation_pressure_GPa",
    "detonation_pressure_relation",
    "impact_sensitivity_J",
    "impact_relation",
    "friction_sensitivity_N",
    "friction_relation",
    "detonation_method",
    "notes",
}

FAMILY_COLORS = {
    "DAP": "#0072B2",
    "PAP": "#E69F00",
    "DAN": "#009E73",
    "TAP": "#D55E00",
    "Benchmark": "#8C8C8C",
}
THERMAL_MARKERS = {"DSC": "o", "DTA": "s", "not_stated": "D"}
THERMAL_LABELS = {"DSC": "DSC", "DTA": "DTA", "not_stated": "Method not stated"}
K_SERIES_MATERIALS = {"DAP-2", "PAP-H2", "DAN-2", "TAP-2"}
FOCAL_MATERIALS = K_SERIES_MATERIALS | {"TAP-1", "TAP-3", "TAP-4"}
LABEL_OFFSETS = {
    "D_vs_Td": {
        "TAP-4": (8, 7),
        "TAP-2": (-8, 9),
        "TAP-3": (-8, 0),
        "TAP-1": (-8, -11),
        "DAP-6": (7, -12),
        "PAP-5": (-7, 10),
        "PAP-1": (-7, -12),
        "DAP-7": (8, 11),
        "DAP-2": (8, -8),
        "PAP-H2": (-7, -13),
        "DAN-2": (8, -10),
    },
    "D_vs_FS": {
        "TAP-4": (8, 8),
        "TAP-2": (8, -9),
        "TAP-3": (8, -9),
        "TAP-1": (-8, -10),
        "DAP-2": (-8, 8),
        "PAP-H2": (-8, 8),
        "DAN-2": (-8, -10),
    },
    "D_vs_IS": {
        "TAP-4": (8, 7),
        "TAP-2": (-8, 9),
        "TAP-3": (8, -11),
        "TAP-1": (8, -10),
        "DAP-6": (8, -9),
        "PAP-1": (8, 8),
        "DAP-7": (8, -9),
        "PAP-M4": (-8, 11),
        "DAP-2": (8, 10),
        "PAP-H2": (-8, -11),
        "DAN-2": (-8, 8),
    },
    "P_vs_Td": {
        "TAP-4": (8, 7),
        "TAP-2": (-8, 8),
        "TAP-3": (8, 8),
        "TAP-1": (8, -9),
        "PAP-5": (8, -9),
        "PAP-1": (-8, -12),
        "DAP-7": (8, 8),
        "DAP-2": (8, -10),
        "PAP-H2": (-8, -12),
        "DAN-2": (8, 8),
    },
    "P_vs_FS": {
        "TAP-4": (8, 8),
        "TAP-2": (8, -9),
        "TAP-3": (-8, -9),
        "TAP-1": (-8, -10),
        "DAP-2": (-8, 8),
        "PAP-H2": (-8, 8),
        "DAN-2": (-8, 8),
    },
    "Td_vs_FS": {
        "TAP-4": (-8, 12),
        "TAP-2": (8, 12),
        "TAP-3": (-8, -10),
        "TAP-1": (-8, -16),
        "PAP-1": (8, 8),
        "DAP-2": (8, 8),
        "PAP-H2": (8, -10),
        "DAN-2": (-8, -14),
    },
}

PANELS = [
    {
        "panel_id": "D_vs_Td",
        "x": "thermal_temperature_C",
        "y": "detonation_velocity_km_s",
        "x_label": "Decomposition temperature (°C)",
        "y_label": "Detonation velocity (km s$^{-1}$)",
        "thermal": True,
        "log_x": False,
    },
    {
        "panel_id": "D_vs_FS",
        "x": "friction_sensitivity_N",
        "y": "detonation_velocity_km_s",
        "x_label": "Friction threshold (N)",
        "y_label": "Detonation velocity (km s$^{-1}$)",
        "thermal": False,
        "log_x": True,
    },
    {
        "panel_id": "D_vs_IS",
        "x": "impact_sensitivity_J",
        "y": "detonation_velocity_km_s",
        "x_label": "Impact threshold (J)",
        "y_label": "Detonation velocity (km s$^{-1}$)",
        "thermal": False,
        "log_x": False,
    },
    {
        "panel_id": "P_vs_Td",
        "x": "thermal_temperature_C",
        "y": "detonation_pressure_GPa",
        "x_label": "Decomposition temperature (°C)",
        "y_label": "Detonation pressure (GPa)",
        "thermal": True,
        "log_x": False,
    },
    {
        "panel_id": "P_vs_FS",
        "x": "friction_sensitivity_N",
        "y": "detonation_pressure_GPa",
        "x_label": "Friction threshold (N)",
        "y_label": "Detonation pressure (GPa)",
        "thermal": False,
        "log_x": True,
    },
    {
        "panel_id": "Td_vs_FS",
        "x": "friction_sensitivity_N",
        "y": "thermal_temperature_C",
        "x_label": "Friction threshold (N)",
        "y_label": "Decomposition temperature (°C)",
        "thermal": True,
        "log_x": True,
    },
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot six higher-is-better Pareto comparisons for PEMs."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input materials CSV")
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="Directory for figure files"
    )
    parser.add_argument("--basename", default="pem_pareto_2x3")
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("png", "svg", "pdf"),
        default=("png", "svg", "pdf"),
    )
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--points-output",
        type=Path,
        help="Optional long-form CSV containing plotted points and Pareto status",
    )
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be a positive integer")
    if Path(args.basename).name != args.basename:
        parser.error("--basename must be a filename stem, not a path")
    args.formats = list(dict.fromkeys(args.formats))
    return args


def _parse_boolean(series: pd.Series, column: str) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()
    invalid = sorted(set(normalized) - set(BOOLEAN_TEXT))
    if invalid:
        raise ValueError(f"{column} contains invalid boolean values: {invalid}")
    return normalized.map(BOOLEAN_TEXT)


def load_and_validate(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise ValueError(f"input CSV does not exist: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_columns = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing_columns:
        raise ValueError(f"input CSV is missing required columns: {missing_columns}")
    if frame.empty:
        raise ValueError("input CSV has no material rows")
    if frame["material_id"].eq("").any() or frame["material_name"].eq("").any():
        raise ValueError("material_id and material_name must be non-empty")
    duplicates = frame.loc[frame["material_id"].duplicated(), "material_id"].tolist()
    if duplicates:
        raise ValueError(f"material_id values must be unique: {duplicates}")

    frame["is_pem"] = _parse_boolean(frame["is_pem"], "is_pem")
    frame["is_benchmark"] = _parse_boolean(frame["is_benchmark"], "is_benchmark")
    if (frame["is_pem"] == frame["is_benchmark"]).any():
        raise ValueError("each row must be either a PEM or a benchmark, but not both")

    for column, (lower, upper) in NUMERIC_COLUMNS.items():
        raw = frame[column].str.strip()
        numeric = pd.to_numeric(raw.replace("", np.nan), errors="coerce")
        invalid_numeric = raw.ne("") & numeric.isna()
        if invalid_numeric.any():
            values = sorted(frame.loc[invalid_numeric, column].unique())
            raise ValueError(f"{column} contains non-numeric values: {values}")
        out_of_range = numeric.notna() & ~numeric.between(lower, upper, inclusive="both")
        if out_of_range.any():
            bad = frame.loc[out_of_range, ["material_id", column]].to_dict("records")
            raise ValueError(f"{column} values are outside ({lower}, {upper}): {bad}")
        frame[column] = numeric

    for value_column, relation_column in RELATION_COLUMNS.items():
        relation = frame[relation_column].str.strip().str.lower()
        invalid_relations = sorted(set(relation) - RELATIONS)
        if invalid_relations:
            raise ValueError(
                f"{relation_column} contains invalid relations: {invalid_relations}"
            )
        missing_value = frame[value_column].isna()
        if ((relation == "missing") != missing_value).any():
            bad = frame.loc[
                (relation == "missing") != missing_value,
                ["material_id", value_column, relation_column],
            ].to_dict("records")
            raise ValueError(
                f"{value_column} and {relation_column} disagree about missingness: {bad}"
            )
        frame[relation_column] = relation

    if not frame.loc[frame["is_pem"], "family"].isin(FAMILY_COLORS).all():
        unknown = sorted(
            set(frame.loc[frame["is_pem"], "family"]) - set(FAMILY_COLORS)
        )
        raise ValueError(f"PEM rows contain unsupported families: {unknown}")
    return frame


def metric_relation_column(metric: str) -> str:
    return RELATION_COLUMNS.get(metric, "")


def exact_relation(frame: pd.DataFrame, metric: str) -> pd.Series:
    relation_column = metric_relation_column(metric)
    if relation_column:
        return frame[relation_column].eq("exact")
    return frame[metric].notna()


def relation_values(frame: pd.DataFrame, metric: str) -> pd.Series:
    relation_column = metric_relation_column(metric)
    if relation_column:
        return frame[relation_column]
    return pd.Series("exact", index=frame.index)


def pareto_front_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    front = np.ones(len(x), dtype=bool)
    for i in range(len(x)):
        dominates = (x >= x[i]) & (y >= y[i]) & ((x > x[i]) | (y > y[i]))
        if dominates.any():
            front[i] = False
    return front


def build_panel_points(frame: pd.DataFrame, panel: dict[str, object]) -> pd.DataFrame:
    x_metric = str(panel["x"])
    y_metric = str(panel["y"])
    points = frame.copy()
    points["panel_id"] = str(panel["panel_id"])
    points["x_metric"] = x_metric
    points["y_metric"] = y_metric
    points["x_value"] = points[x_metric]
    points["y_value"] = points[y_metric]
    points["x_relation"] = relation_values(points, x_metric)
    points["y_relation"] = relation_values(points, y_metric)
    points["pareto_eligible"] = (
        points["is_pem"]
        & points["x_value"].notna()
        & points["y_value"].notna()
        & points["x_relation"].eq("exact")
        & points["y_relation"].eq("exact")
    )
    points["pareto_status"] = np.select(
        [
            points["is_benchmark"],
            points["x_value"].isna() | points["y_value"].isna(),
            ~points["pareto_eligible"],
        ],
        ["benchmark", "missing", "bounded"],
        default="dominated",
    )
    eligible = points["pareto_eligible"]
    if eligible.any():
        mask = pareto_front_mask(
            points.loc[eligible, "x_value"].to_numpy(float),
            points.loc[eligible, "y_value"].to_numpy(float),
        )
        points.loc[points.index[eligible][mask], "pareto_status"] = "front"
    return points


def choose_font() -> str:
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        return "Arial"
    except ValueError:
        return "DejaVu Sans"


def marker_for(row: pd.Series, panel: dict[str, object]) -> str:
    if row["is_benchmark"]:
        return "X"
    if panel["thermal"]:
        return THERMAL_MARKERS.get(str(row["thermal_instrument"]), "D")
    return "o"


def add_limit_arrow(
    ax: plt.Axes,
    x: float,
    y: float,
    relation: str,
    axis: str,
    color: str,
) -> None:
    direction = {"le": -1, "lt": -1, "ge": 1, "gt": 1}.get(relation)
    if direction is None:
        return
    offset = (12 * direction, 0) if axis == "x" else (0, 12 * direction)
    ax.annotate(
        "",
        xy=(x, y),
        xytext=offset,
        textcoords="offset points",
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.8},
        annotation_clip=True,
        zorder=2,
    )


def annotate_materials(ax: plt.Axes, plotted: pd.DataFrame, panel_id: str) -> None:
    labels = plotted[
        plotted["material_id"].isin(FOCAL_MATERIALS)
        | plotted["pareto_status"].eq("front")
    ].copy()
    labels = labels.sort_values(["y_value", "x_value"], ascending=[False, True])
    offsets = [(5, 5), (5, -10), (-5, 5), (-5, -10), (7, 12), (-7, 12)]
    panel_offsets = LABEL_OFFSETS.get(panel_id, {})
    for sequence, (_, row) in enumerate(labels.iterrows()):
        dx, dy = panel_offsets.get(
            row["material_id"], offsets[sequence % len(offsets)]
        )
        horizontal = "left" if dx > 0 else "right"
        ax.annotate(
            row["material_name"],
            (row["x_value"], row["y_value"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.5,
            fontweight="bold" if row["material_id"] == "PAP-H2" else "normal",
            ha=horizontal,
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.45},
            zorder=5,
        )


def plot_panel(
    ax: plt.Axes,
    points: pd.DataFrame,
    panel: dict[str, object],
    panel_letter: str,
) -> None:
    plotted = points[points["x_value"].notna() & points["y_value"].notna()].copy()
    front = plotted[plotted["pareto_status"].eq("front")].sort_values("x_value")
    if len(front) >= 2:
        ax.plot(
            front["x_value"],
            front["y_value"],
            color="#222222",
            lw=0.9,
            zorder=1,
        )

    for _, row in plotted.iterrows():
        color = FAMILY_COLORS.get(row["family"], "#7A5195")
        bounded = row["x_relation"] != "exact" or row["y_relation"] != "exact"
        facecolor = "white" if bounded else color
        edgecolor = "#555555" if row["is_benchmark"] else color
        linewidth = 1.1 if row["pareto_status"] == "front" else 0.8
        if row["material_id"] in FOCAL_MATERIALS:
            edgecolor = "#111111"
            linewidth = 1.25
        ax.scatter(
            row["x_value"],
            row["y_value"],
            s=31 if row["is_benchmark"] else 27,
            marker=marker_for(row, panel),
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=0.88,
            zorder=4,
        )
        if row["material_id"] in K_SERIES_MATERIALS:
            is_pap_h2 = row["material_id"] == "PAP-H2"
            ax.scatter(
                row["x_value"],
                row["y_value"],
                s=70 if is_pap_h2 else 56,
                marker=marker_for(row, panel),
                facecolor="none",
                edgecolor="#111111",
                linewidth=1.35 if is_pap_h2 else 0.9,
                zorder=4.5,
            )
        add_limit_arrow(
            ax,
            row["x_value"],
            row["y_value"],
            row["x_relation"],
            "x",
            color,
        )
        add_limit_arrow(
            ax,
            row["x_value"],
            row["y_value"],
            row["y_relation"],
            "y",
            color,
        )

    if panel["log_x"]:
        ax.set_xscale("log")
    ax.set_xlabel(str(panel["x_label"]))
    ax.set_ylabel(str(panel["y_label"]))
    ax.text(
        0.01,
        0.98,
        f"({panel_letter})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
    )
    exact_count = int(plotted["pareto_eligible"].sum())
    bounded_count = int((plotted["pareto_status"] == "bounded").sum())
    missing_count = int((points["pareto_status"] == "missing").sum())
    ax.text(
        0.98,
        0.02,
        f"PEM exact={exact_count}; limits={bounded_count}; missing={missing_count}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.8,
        color="#555555",
    )
    annotate_materials(ax, plotted, str(panel["panel_id"]))
    ax.grid(True, color="#E5E5E5", lw=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=7, direction="out", length=3)


def make_figure(frame: pd.DataFrame) -> tuple[plt.Figure, pd.DataFrame]:
    plt.rcParams.update(
        {
            "font.family": choose_font(),
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(2, 3, figsize=(8.27, 6.6))
    long_tables = []
    for index, (ax, panel) in enumerate(zip(axes.flat, PANELS, strict=True)):
        points = build_panel_points(frame, panel)
        long_tables.append(points)
        plot_panel(ax, points, panel, chr(ord("a") + index))

    family_handles = [
        Line2D(
            [0],
            [0],
            marker="o" if family != "Benchmark" else "X",
            color="none",
            markerfacecolor=color,
            markeredgecolor=color,
            markersize=5.5,
            label=family,
        )
        for family, color in FAMILY_COLORS.items()
    ]
    method_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="none",
            markerfacecolor="white",
            markeredgecolor="#333333",
            markersize=5.5,
            label=THERMAL_LABELS[instrument],
        )
        for instrument, marker in THERMAL_MARKERS.items()
    ]
    limit_handle = Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor="white",
        markeredgecolor="#333333",
        markersize=5.5,
        label="reported limit",
    )
    k_series_handle = Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor="none",
        markeredgecolor="#111111",
        markeredgewidth=1.1,
        markersize=8,
        label="K-containing 2 series",
    )
    figure.suptitle(
        "Performance-stability-safety Pareto maps for 24 PEMs (2020 set + TAP series)",
        fontsize=11,
        y=0.99,
    )
    figure.legend(
        handles=family_handles + method_handles + [limit_handle, k_series_handle],
        loc="lower center",
        ncol=10,
        frameon=False,
        fontsize=6.8,
        bbox_to_anchor=(0.5, 0.002),
        handletextpad=0.35,
        columnspacing=0.9,
    )
    figure.text(
        0.5,
        0.035,
        "Upper right is preferred. Black rings mark the K-containing 2 series; PAP-H2 is bold. "
        "Lines are strict PEM fronts from exact values only; gray benchmarks are excluded.",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color="#333333",
    )
    figure.subplots_adjust(left=0.09, right=0.985, top=0.94, bottom=0.12, wspace=0.31, hspace=0.31)
    return figure, pd.concat(long_tables, ignore_index=True)


def write_points(points: pd.DataFrame, path: Path) -> None:
    columns = [
        "panel_id",
        "material_id",
        "material_name",
        "family",
        "is_pem",
        "is_benchmark",
        "x_metric",
        "y_metric",
        "x_value",
        "y_value",
        "x_relation",
        "y_relation",
        "pareto_eligible",
        "pareto_status",
        "source_doi",
        "source_locator",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    points.loc[:, columns].to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def normalize_svg_whitespace(path: Path) -> None:
    """Remove renderer-added trailing spaces while preserving the SVG content."""
    text = path.read_text(encoding="utf-8")
    normalized = "\n".join(line.rstrip() for line in text.splitlines()) + "\n"
    path.write_text(normalized, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        frame = load_and_validate(args.input)
        figure, points = make_figure(frame)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for output_format in args.formats:
            output_path = args.output_dir / f"{args.basename}.{output_format}"
            figure.savefig(
                output_path,
                format=output_format,
                dpi=args.dpi if output_format == "png" else None,
                bbox_inches="tight",
                facecolor="white",
            )
            if output_format == "svg":
                normalize_svg_whitespace(output_path)
        if args.points_output:
            write_points(points, args.points_output)
        plt.close(figure)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
