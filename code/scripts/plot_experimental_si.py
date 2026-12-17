#!/usr/bin/env python3
"""Render audit-ready experimental SI figures for PAP-H2.

The plotter reads only curated CSV tables under data/experimental. It does not
refit kinetic models, normalize source curves, or infer missing DSC series.
DSC is the sole active nonisothermal DSC rate series.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.ticker import AutoMinorLocator
import numpy as np
from PIL import Image

for _font_root in (Path("/root/.local/share/fonts"), Path("/usr/share/fonts")):
    for _pattern in ("arial*.ttf", "ARIAL*.TTF"):
        for _font_path in sorted(_font_root.glob(_pattern)):
            font_manager.fontManager.addfont(str(_font_path))


COLORS = {
    "experimental": "#000000",
    "simulated": "#2F65A5",
    "dsc": "#000000",
    "fit": "#000000",
}
JACS_RC = {
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.bbox": None,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "lines.linewidth": 1.0,
    "legend.frameon": False,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path, required: Iterable[str], numeric: Iterable[str] | None = None) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = [field for field in required if field not in fields]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: empty table")
    for row_index, row in enumerate(rows, start=2):
        for field in (numeric or required):
            value = row.get(field, "")
            if value == "":
                raise ValueError(f"{path}:{row_index}: empty {field}")
            try:
                number = float(value)
            except ValueError as exc:
                raise ValueError(f"{path}:{row_index}: non-numeric {field}={value!r}") from exc
            if not math.isfinite(number):
                raise ValueError(f"{path}:{row_index}: non-finite {field}")
    return rows


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def descriptor(path: Path, root: Path, columns: list[str], note: str = "") -> dict:
    record = {
        "path": str(path.relative_to(root).as_posix()),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "columns": columns,
    }
    if note:
        record["note"] = note
    return record


def style_axes(ax) -> None:
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="both", direction="in")
    ax.grid(False)


def panel_label(ax, label: str) -> None:
    ax.text(-0.12, 1.04, f"({label})", transform=ax.transAxes, fontweight="bold", va="bottom")


def save_product(
    fig,
    out_dir: Path,
    stem: str,
    *,
    root: Path,
    inputs: list[dict],
    panels: list[dict],
    claim_boundary: str,
    transformations: list[str],
    units: dict[str, str],
    width_mm: float,
    height_mm: float,
    exclusions: list[str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = out_dir / "_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas_width, canvas_height = fig.canvas.get_width_height()
    scale = 600.0 / fig.dpi
    text_records = []
    for index, artist in enumerate(fig.findobj(match=lambda item: isinstance(item, Text))):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer=renderer)
        if box.x1 <= 0 or box.y1 <= 0 or box.x0 >= canvas_width or box.y0 >= canvas_height:
            continue
        if box.x0 < 0 or box.y0 < 0 or box.x1 > canvas_width or box.y1 > canvas_height:
            raise ValueError(f"text extends beyond the canvas: {artist.get_text()!r}, bbox={box.bounds}, position={artist.get_position()}, clip={artist.get_clip_on()}")
        text_records.append({"id": f"text-{index}", "text": artist.get_text(),
            "text_bbox_px": [box.x0 * scale, (canvas_height - box.y1) * scale,
                             box.x1 * scale, (canvas_height - box.y0) * scale],
            "container_bbox_px": [0, 0, canvas_width * scale, canvas_height * scale], "min_padding_px": 2})
    text_spec = qa_dir / "text_containment.json"
    text_spec.write_text(json.dumps({"panel": "figure", "image_size_px": [canvas_width * scale, canvas_height * scale],
                                     "records": text_records}, indent=2) + "\n", encoding="utf-8")
    bbox = None if stem == "si_thermal" else "tight"
    for suffix, kwargs in (
        (".png", {"dpi": 600, "bbox_inches": bbox, "pad_inches": 0}),
        (".pdf", {"bbox_inches": bbox, "pad_inches": 0}),
        (".svg", {"bbox_inches": bbox, "pad_inches": 0}),
    ):
        fig.savefig(out_dir / f"{stem}{suffix}", **kwargs)
    svg_path = out_dir / f"{stem}.svg"
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )
    plt.close(fig)
    outputs = []
    for suffix in (".png", ".pdf", ".svg"):
        path = out_dir / f"{stem}{suffix}"
        outputs.append(
            {
                "path": path.name,
                "repo_path": str(path.relative_to(root).as_posix()),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    count = len(panels)
    if stem == "si_thermal":
        with Image.open(out_dir / f"{stem}.png") as image:
            image_array = np.asarray(image.convert("RGB"))
        row_ink = np.any(image_array < 245, axis=2).sum(axis=1)
        height = len(row_ink)
        cuts = []
        for index in range(1, count):
            center = round(index * height / count)
            candidates = np.flatnonzero(row_ink[max(0, center - height // 10):min(height, center + height // 10)] == 0)
            if not len(candidates):
                raise ValueError("no blank safety band between DSC panels")
            candidates += max(0, center - height // 10)
            runs = [run for run in np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1) if len(run) >= 20]
            if not runs:
                raise ValueError("DSC panel gap is too narrow for clipping checks")
            chosen = min(runs, key=lambda run: abs((run[0] + run[-1]) / 2 - center))
            cuts.append(int((chosen[0] + chosen[-1]) // 2))
        edges = [0, *cuts, height]
        slots = [[0.0, edges[i] / height, 1.0, edges[i + 1] / height] for i in range(count)]
    else:
        slots = [[i / count, 0.0, (i + 1) / count, 1.0] for i in range(count)]
    if stem == "si_thermal":
        boundary_bands = [{"id": f"row-gap-{i + 1}", "rect": [0, (cut - 3) / height, 1, (cut + 3) / height],
                           "max_ink_pixels": 0} for i, cut in enumerate(cuts)]
        semantic_colors = [
            {"id": f"dsc-{panel}", "panel": panel, "color": COLORS["dsc"], "min_pixels": 100}
            for panel in ("a", "b", "c", "d")
        ]
    elif stem == "si_spectra":
        boundary_bands = [{"id": "column-gap", "rect": [0.495, 0.0, 0.505, 1.0], "max_ink_pixels": 1200}]
        semantic_colors = [
            {"id": "experimental", "panel": "a", "color": COLORS["experimental"], "min_pixels": 100},
            {"id": "simulated", "panel": "a", "color": COLORS["simulated"], "min_pixels": 100},
        ]
    else:
        count = len(panels)
        boundary_bands = [
            {"id": f"column-gap-{i}", "rect": [(i + 1) / count - 0.004, 0.0, (i + 1) / count + 0.004, 1.0], "max_ink_pixels": 1200}
            for i in range(max(0, count - 1))
        ]
        semantic_colors = [
            {"id": "dsc", "panel": "a", "color": COLORS["dsc"], "min_pixels": 100},
        ]
    panel_records = []
    for panel, slot in zip(panels, slots):
        record = dict(panel)
        record.setdefault("source", f"{stem}.png")
        record.setdefault("slot", slot)
        record.setdefault("rect", slot)
        record.setdefault("source_stage", "raw-render")
        record.setdefault("source_min_clearance_px", 8)
        record.setdefault("min_clearance_px", 8)
        record.setdefault("source_allow_touch_edges", [])
        record.setdefault("allow_touch_edges", [])
        panel_records.append(record)
    manifest = {
        "version": 1,
        "schema_version": 1,
        "figure": {"canonical_stem": stem},
        "product": stem,
        "canonical_stem": stem,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "target": {
            "width_mm": width_mm,
            "height_mm": height_mm,
            "qa_dpi": 600,
            "min_dpi": 599 if stem == "si_thermal" else 200,
            "max_dpi": 600,
            "min_text_pt": 7 if stem == "si_thermal" else 8,
            "base_text_pt": 10 if stem == "si_thermal" else 8,
            "font": "Arial",
        },
        "inputs": inputs,
        "software": {"plotter": {"path": "scripts/plot_experimental_si.py", "sha256": sha256(Path(__file__))}},
        "panels": panel_records,
        "quantitative": {"transformations": transformations, "units": units},
        "claim_boundary": claim_boundary,
        "exclusions": exclusions,
        "integrity": {"required_content": [], "evidence": {}, "scientific_changes": []},
        "consistency": {"constraints": [], "evidence": {}},
        "deviations": {"records": []},
        "outputs": outputs,
        "checks": {
            "whitespace": {
                "background_threshold": 245,
                "min_ink_fraction": 0.005,
                "min_panel_bbox_fill": 0.10,
                "grid_rows": 12,
                "grid_columns": 20,
            },
            "boundaries": {"bands": boundary_bands},
            "text_containment": {
                "applicable": True,
                "reason": "Renderer text extents are checked against the fixed canvas.",
                "spec": str(text_spec.relative_to(out_dir).as_posix()),
            },
            "annotations": {
                "applicable": False,
                "reason": "No leader annotations or text boxes are used.",
                "spec": "",
            },
            "geometry": {
                "applicable": False,
                "reason": "Axes geometry is declared by the plotter and reviewed at target size.",
                "metadata": "",
            },
            "colors": {"semantics": semantic_colors},
            "integrity": {"required_content": [], "evidence": {}, "scientific_changes": []},
            "consistency": {"constraints": [], "evidence": {}},
            "deviations": {"records": []},
        },
    }
    if stem == "si_thermal":
        manifest["review"] = {
            "reviewer": "pending visual inspection", "render_sha256": sha256(out_dir / f"{stem}.png"),
            "inspection": {"image": str(out_dir / f"{stem}.png"), "physical_width_mm": width_mm},
            "visual_status": "pending-agent-inspection", "stop_condition": "fixed",
            "action": "Keep the regenerated 210 mm canvas and inspect the current data and panel boundaries.",
            "problems": {
                "scientific_expression": "Four independent heating-rate traces retain their original scales and peak markers.",
                "geometry": "The fixed 210 mm canvas separates the four panels with verified blank row bands.",
                "annotations": "Heating rates and panel letters sit in unused upper corners of their respective panels.",
                "readability": "Arial body labels and ticks use 10 pt at the declared physical canvas width.",
                "submission_quality": "PNG, PDF and SVG share the same native canvas and recorded source-data hash.",
            },
        }
    (out_dir / "figure.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "status": "pending_visual_review",
        "canonical_stem": stem,
        "output_hashes": {item["path"]: item["sha256"] for item in outputs},
        "automated_checks": {
            "inputs_nonempty": True,
            "numeric_values_finite": True,
            "required_outputs": True,
        },
    }
    (qa_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    review = {
        "status": "pending",
        "render_sha256": outputs[0]["sha256"],
        "scientific_expression": "PENDING",
        "geometry": "PENDING",
        "annotations": "PENDING",
        "readability": "PENDING",
        "submission_quality": "PENDING",
    }
    (qa_dir / "self_review.json").write_text(
        json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def grouped(rows: list[dict[str, str]], key: str) -> dict[float, list[dict[str, str]]]:
    result: dict[float, list[dict[str, str]]] = {}
    for row in rows:
        result.setdefault(f(row, key), []).append(row)
    return dict(sorted(result.items()))


def plot_spectra(data_dir: Path, output_root: Path, root: Path) -> None:
    ftir = data_dir / "ftir" / "spectrum.csv"
    ftir_rows = read_csv(ftir, ["wavenumber_cm-1", "transmittance_percent", "source_row"])

    fig, ax = plt.subplots(figsize=(7.08, 3.35), constrained_layout=False)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.17, top=0.95)
    x = [f(row, "wavenumber_cm-1") for row in ftir_rows]
    y = [f(row, "transmittance_percent") for row in ftir_rows]
    ax.plot(x, y, color=COLORS["experimental"], linewidth=0.9)
    ax.invert_xaxis()
    minima = []
    for index in range(1, len(y) - 1):
        if y[index] <= y[index - 1] and y[index] <= y[index + 1]:
            minima.append(index)
    selected = []
    for index in sorted(minima, key=lambda item: y[item]):
        if all(abs(index - previous) > 180 for previous in selected):
            selected.append(index)
        if len(selected) >= 6:
            break
    selected = sorted(selected, key=lambda item: x[item], reverse=True)
    # Reserve a clean upper annotation band; labels are horizontal and connected
    # to the minima by short vertical leaders, so no label traverses the trace.
    y_floor = min(y)
    y_ceiling = max(y)
    label_levels = [y_ceiling + 2.1, y_ceiling + 3.6]
    for order, index in enumerate(selected):
        peak_x, peak_y = x[index], y[index]
        label_y = label_levels[order % len(label_levels)]
        ax.scatter([peak_x], [peak_y], s=18, facecolors="none", edgecolors="black", linewidths=0.8, zorder=3)
        ax.annotate(
            f"{peak_x:.0f}",
            xy=(peak_x, peak_y),
            xytext=(peak_x, label_y),
            textcoords="data",
            ha="center",
            va="bottom",
            fontsize=7,
            color="black",
            arrowprops={"arrowstyle": "-", "color": "black", "linewidth": 0.6, "shrinkA": 0, "shrinkB": 2},
            annotation_clip=True,
        )
    ax.set_ylim(y_floor - 1.0, y_ceiling + 4.8)
    ax.set_xlabel(r"Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Transmittance (%)")
    style_axes(ax)

    inputs = [
        descriptor(ftir, root, ["wavenumber_cm-1", "transmittance_percent", "source_row"]),
    ]
    save_product(
        fig,
        output_root / "si_spectra",
        "si_spectra",
        root=root,
        inputs=inputs,
        panels=[{"id": "a", "quantity": "FTIR with marked minima"}],
        claim_boundary="Room-temperature PAP-H2 FTIR trace; labels mark prominent minima only.",
        transformations=["no smoothing or intensity normalization"],
        units={"FTIR x": "cm^-1", "FTIR y": "%"},
        width_mm=180.0,
        height_mm=85.0,
        exclusions=[],
    )


def plot_thermal(data_dir: Path, output_root: Path, root: Path) -> None:
    dsc = data_dir / "nonisothermal_kinetics" / "dsc_curves.csv"
    dsc_rows = read_csv(dsc, ["heating_rate_K_min", "source_rate_label_K_min", "temperature_C", "heat_flow_W_g-1", "source_row"])
    fig, axes = plt.subplots(4, 1, figsize=(210.0 / 25.4, 210.0 / 25.4), sharex=True, constrained_layout=False)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.09, top=0.98, hspace=0.10)
    groups = list(grouped(dsc_rows, "heating_rate_K_min").items())
    for panel_index, (ax, (rate, group)) in enumerate(zip(axes, groups)):
        group = sorted(group, key=lambda row: f(row, "temperature_C"))
        gx = [f(row, "temperature_C") for row in group]
        gy = [f(row, "heat_flow_W_g-1") for row in group]
        ax.plot(gx, gy, color="black", linewidth=0.8)
        peak_i = max(range(len(gy)), key=gy.__getitem__)
        peak_x, peak_y = gx[peak_i], gy[peak_i]
        ax.scatter([peak_x], [peak_y], s=14, facecolors="none", edgecolors="black", linewidths=0.8, zorder=3)
        ax.text(
            0.98,
            0.90,
            rf"${rate:g}\,\mathrm{{K\,min^{{-1}}}}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
        )
        ax.text(
            0.01,
            0.95,
            f"({chr(ord('a') + panel_index)})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )
        ax.set_ylabel(r"Heat flow (W g$^{-1}$)")
        style_axes(ax)
    axes[-1].set_xlim(250, 450)
    axes[-1].set_xlabel("Temperature (°C)")
    fig.tight_layout(pad=0.3, h_pad=0.6)

    inputs = [
        descriptor(dsc, root, ["heating_rate_K_min", "source_rate_label_K_min", "temperature_C", "temperature_K", "heat_flow_W_g-1", "source_row"], "sole active DSC rate series"),
    ]
    save_product(
        fig,
        output_root / "si_thermal",
        "si_thermal",
        root=root,
        inputs=inputs,
        panels=[
            {"id": "a", "quantity": "DSC heat flow at 2.5 K min^-1"},
            {"id": "b", "quantity": "DSC heat flow at 5 K min^-1"},
            {"id": "c", "quantity": "DSC heat flow at 10 K min^-1"},
            {"id": "d", "quantity": "DSC heat flow at 20 K min^-1"},
        ],
        claim_boundary="Sole canonical PAP-H2 DSC rate series; each heating rate is shown in a separate panel on its original heat-flow axis, and positive heat-flow maxima are marked.",
        transformations=["separate panels by heating rate", "no vertical offset", "no amplitude normalization"],
        units={"x": "\u00b0C", "DSC y": "W g^-1", "rate": "K min^-1"},
        width_mm=210.0,
        height_mm=210.0,
        exclusions=[],
    )


def plot_kinetics(data_dir: Path, output_root: Path, root: Path) -> None:
    peaks = data_dir / "nonisothermal_kinetics" / "peak_temperatures.csv"
    fits = data_dir / "nonisothermal_kinetics" / "fit_summary.csv"
    peak_rows = read_csv(
        peaks,
        ["dataset_id", "heating_rate_K_min", "peak_temperature_C", "peak_temperature_K", "peak_heat_flow_W_g-1", "1000_over_Tp_K-1", "ln_beta_over_Tp2", "log10_beta", "source_row"],
        numeric=["heating_rate_K_min", "peak_temperature_C", "peak_temperature_K", "peak_heat_flow_W_g-1", "1000_over_Tp_K-1", "ln_beta_over_Tp2", "log10_beta", "source_row"],
    )
    fit_rows = read_csv(
        fits,
        ["dataset_id", "method", "slope", "intercept", "r_squared", "slope_standard_error", "activation_energy_kJ_mol", "activation_energy_standard_error_kJ_mol"],
        numeric=["slope", "intercept", "r_squared", "slope_standard_error", "activation_energy_kJ_mol", "activation_energy_standard_error_kJ_mol"],
    )
    if {row["dataset_id"] for row in peak_rows} != {"dsc"}:
        raise ValueError("peak_temperatures.csv must contain only the canonical DSC series")
    if {row["dataset_id"] for row in fit_rows} != {"dsc"}:
        raise ValueError("fit_summary.csv must contain only the canonical DSC series")
    fit_map = {row["method"]: row for row in fit_rows}
    ordered = sorted(peak_rows, key=lambda row: f(row, "1000_over_Tp_K-1"))
    fig, axes = plt.subplots(1, 2, figsize=(7.08, 3.5), constrained_layout=False)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.20, top=0.95, wspace=0.32)

    for ax, method, ykey, ylabel, label in (
        (axes[0], "Kissinger", "ln_beta_over_Tp2", r"$\ln(\beta/T_p^2)$", "a"),
        (axes[1], "Ozawa", "log10_beta", r"$\log_{10}(\beta)$", "b"),
    ):
        fit = fit_map[method]
        xs = [f(row, "1000_over_Tp_K-1") for row in ordered]
        ys = [f(row, ykey) for row in ordered]
        ax.scatter(xs, ys, s=28, facecolors="none", edgecolors="black", linewidths=0.9, zorder=3)
        xmin, xmax = min(xs), max(xs)
        ax.plot(
            [xmin, xmax],
            [f(fit, "slope") * xmin + f(fit, "intercept"), f(fit, "slope") * xmax + f(fit, "intercept")],
            color="black",
            linewidth=1.0,
        )
        info = (
            rf"$E_a = {f(fit, 'activation_energy_kJ_mol'):.3f} \pm "
            rf"{f(fit, 'activation_energy_standard_error_kJ_mol'):.3f}\ \mathrm{{kJ\,mol^{{-1}}}}$"
            "\n"
            rf"$R^2 = {f(fit, 'r_squared'):.3f}$"
            "\n"
            rf"$\ln A = {f(fit, 'intercept'):.3f}$"
        )
        ax.text(0.96, 0.96, info, transform=ax.transAxes, ha="right", va="top", fontsize=7, color="black")
        ax.set_xlabel(r"$1000/T_p$ (K$^{-1}$)")
        ax.set_ylabel(ylabel)
        style_axes(ax)
        panel_label(ax, label)

    inputs = [
        descriptor(peaks, root, ["dataset_id", "heating_rate_K_min", "peak_temperature_C", "peak_temperature_K", "peak_heat_flow_W_g-1", "1000_over_Tp_K-1", "ln_beta_over_Tp2", "log10_beta", "source_row"]),
        descriptor(fits, root, ["dataset_id", "method", "slope", "intercept", "r_squared", "slope_standard_error", "activation_energy_kJ_mol", "activation_energy_standard_error_kJ_mol"], "DSC fit lines are read from this table; no refit"),
    ]
    save_product(
        fig,
        output_root / "si_kinetics",
        "si_kinetics",
        root=root,
        inputs=inputs,
        panels=[{"id": "a", "quantity": "Kissinger fit"}, {"id": "b", "quantity": "Ozawa fit"}],
        claim_boundary="Canonical PAP-H2 DSC Kissinger and Ozawa regressions from the declared peak-temperature table.",
        transformations=["fit lines are evaluated from fit_summary.csv", "no additional fitting, smoothing, or normalization"],
        units={"x": "K^-1", "Kissinger y": "ln(beta/Tp^2)", "Ozawa y": "log10(beta)", "Ea": "kJ mol^-1"},
        width_mm=180.0,
        height_mm=80.0,
        exclusions=["only the two transformed fit panels are shown"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--product", choices=("si_thermal",), default="si_thermal")
    args = parser.parse_args()
    font_manager.findfont(font_manager.FontProperties(family="Arial"), fallback_to_default=False)
    plt.rcParams.update(JACS_RC)
    data_dir = args.data_dir.resolve()
    output_root = args.output_root.resolve()
    root = data_dir.parents[1]
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)
    plot_thermal(data_dir, output_root, root)
    print(output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
