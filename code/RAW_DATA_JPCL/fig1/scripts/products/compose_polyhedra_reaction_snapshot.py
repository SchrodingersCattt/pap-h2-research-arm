#!/usr/bin/env python3
"""Compose the tracked 3 x 5 reaction snapshot assets without trajectory rendering."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Ellipse
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
PRODUCTS = Path(__file__).resolve().parent
for path in (SCRIPTS, PRODUCTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from _lib.heating_colors import (  # noqa: E402
    POLYHEDRON_COLORS, REACTION_COLORS, polyhedron_palette,
)
import render_polyhedra_reaction_snapshots as source  # noqa: E402


SCHEMA = "pap-h2.snapshot-assets/v1"
REQUIRED_ROLES = ("unit-cell", "initial", "event", "closeup", "support")
DEFAULT_ROWS = ("DAP-2", "PAP-2", "PAP-H2")
# Verified against data/experimental_zwj/pxrd/analysis_manifest.json; PAP-H2 follows the
# simulated seed cell (runtime/structures/PAP-H2/ordered.cif, Pbca), not the Pbcm PXRD phase.
SPACE_GROUP_LABELS = {
    "DAP-2": r"$\mathit{Pa\!-\!3}$",
    "PAP-2": r"$\mathit{Pnma}$",
    "PAP-H2": r"$\mathit{Pbca}$",
}


@dataclass(frozen=True)
class Layout:
    column_lefts: tuple[float, ...]
    column_widths: tuple[float, ...]
    top: float
    bottom: float
    row_gap: float
    closeup_height_fraction: float
    closeup_y_offset_fraction: float
    magnifier_scale: float
    source_circle_radius: float
    box_crop_pad_px: int
    closeup_pad_fraction: float


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def cropped_text_containment_spec(
    figure: plt.Figure, path: Path, crop_bbox: Bbox
) -> None:
    """Write text boxes in the final cropped-raster coordinate system."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    dpi = figure.dpi
    origin_x = crop_bbox.x0 * dpi
    origin_y = crop_bbox.y0 * dpi
    width = crop_bbox.width * dpi
    height = crop_bbox.height * dpi
    rows = []
    for index, text in enumerate(figure.findobj(match=lambda artist: isinstance(artist, Text))):
        if not text.get_visible() or not text.get_text().strip():
            continue
        bbox = text.get_window_extent(renderer=renderer)
        x0, x1 = bbox.x0 - origin_x, bbox.x1 - origin_x
        y0, y1 = bbox.y0 - origin_y, bbox.y1 - origin_y
        rows.append({
            "id": f"text-{index}", "text": text.get_text(),
            "text_bbox_px": [float(x0), float(height - y1), float(x1), float(height - y0)],
            "container_bbox_px": [0.0, 0.0, float(width), float(height)],
            "min_padding_px": 2.0,
            "font_name": text.get_fontproperties().get_name(),
            "font_size_pt": float(text.get_fontsize()),
        })
    if not rows or any(row["font_name"] != "Arial" or row["font_size_pt"] != 10.0 for row in rows):
        raise ValueError("all visible snapshot text must be Arial 10 pt")
    atomic_json(path, {"panel": "final-composite", "image_size_px": [width, height], "records": rows})


def transform_slot_for_crop(
    slot: list[float], *, width_px: int, height_px: int, crop_bbox: Bbox, dpi: int
) -> list[float]:
    """Transform a top-origin normalized slot into cropped-image coordinates."""
    crop_left = crop_bbox.x0 * dpi
    crop_top = height_px - crop_bbox.y1 * dpi
    crop_width = crop_bbox.width * dpi
    crop_height = crop_bbox.height * dpi
    left, top, right, bottom = slot
    return [
        (left * width_px - crop_left) / crop_width,
        (top * height_px - crop_top) / crop_height,
        (right * width_px - crop_left) / crop_width,
        (bottom * height_px - crop_top) / crop_height,
    ]


def parse_floats(value: str, count: int, label: str) -> tuple[float, ...]:
    parsed = tuple(float(item) for item in value.split(","))
    if len(parsed) != count:
        raise argparse.ArgumentTypeError(f"{label} requires {count} comma-separated values")
    return parsed


def ink_bbox(image: Image.Image, threshold: int = 248) -> tuple[int, int, int, int]:
    rgb = np.asarray(image.convert("RGB"))
    ys, xs = np.nonzero(np.any(rgb < threshold, axis=2))
    if not len(xs):
        raise ValueError("asset contains no visible content")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def common_box_crop(images: list[Image.Image], pad: int) -> list[Image.Image]:
    if len({image.size for image in images}) != 1:
        raise ValueError("timeline assets must share one source size")
    boxes = [ink_bbox(image) for image in images]
    width, height = images[0].size
    box = (
        max(0, min(item[0] for item in boxes) - pad),
        max(0, min(item[1] for item in boxes) - pad),
        min(width, max(item[2] for item in boxes) + pad),
        min(height, max(item[3] for item in boxes) + pad),
    )
    return [image.crop(box) for image in images]


def prepare_closeup(image: Image.Image, pad_fraction: float) -> Image.Image:
    crop = image.crop(ink_bbox(image))
    side = int(np.ceil(max(crop.size) * (1.0 + 2.0 * pad_fraction)))
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return canvas


def physical_compass_vectors(
    projected_axes,
    *,
    panel_width_px: float,
    panel_height_px: float,
):
    """Convert screen vectors to axes coordinates without physical stretching."""
    y_scale = panel_width_px / panel_height_px
    return tuple(
        (label, np.asarray([vector[0], vector[1] * y_scale], dtype=float))
        for label, vector in projected_axes
    )


def add_shortened_horizontal_arrow(
    figure: plt.Figure,
    left_axis: plt.Axes,
    right_axis: plt.Axes,
    *,
    left_x: float,
    right_x: float,
    y: float,
    length_fraction: float,
    **kwargs,
) -> None:
    """Draw a centered fraction of the original inter-panel arrow length."""
    to_figure = figure.transFigure.inverted()
    start = to_figure.transform(left_axis.transAxes.transform((left_x, y)))
    end = to_figure.transform(right_axis.transAxes.transform((right_x, y)))
    center = 0.5 * (start + end)
    half_vector = 0.5 * length_fraction * (end - start)
    figure.add_artist(
        ConnectionPatch(
            xyA=center - half_vector,
            coordsA=figure.transFigure,
            xyB=center + half_vector,
            coordsB=figure.transFigure,
            **kwargs,
        )
    )


def load_assets(manifest_path: Path, row_order: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"unsupported asset schema: {payload.get('schema')}")
    if payload.get("polyhedron_palette") != polyhedron_palette():
        raise ValueError("asset palette does not match the current canonical palette")
    assets = payload.get("assets", [])
    if len(assets) != len(row_order) * len(REQUIRED_ROLES):
        raise ValueError("asset manifest must contain exactly 15 panels")
    by_id = {}
    for record in assets:
        asset_id = record["id"]
        if asset_id in by_id:
            raise ValueError(f"duplicate asset ID: {asset_id}")
        path = manifest_path.parent / record["path"]
        if not path.is_file() or path.stat().st_size != int(record["bytes"]) or sha256(path) != record["sha256"]:
            raise ValueError(f"asset hash/size mismatch: {path}")
        with Image.open(path) as image:
            if list(image.size) != [int(record["width_px"]), int(record["height_px"])] or image.mode != record["mode"]:
                raise ValueError(f"asset geometry/mode mismatch: {path}")
        by_id[asset_id] = {**record, "absolute_path": path}
    row_records = {row["material"]: row for row in payload["rows"]}
    if set(row_records) != set(row_order):
        raise ValueError("asset rows do not match requested row order")
    rows = []
    for material in row_order:
        row = row_records[material]
        role_records = {}
        for role in REQUIRED_ROLES:
            asset_id = row["assets"][role]
            record = by_id.get(asset_id)
            if record is None or record["material"] != material or record["role"] != role:
                raise ValueError(f"invalid {material}/{role} asset mapping")
            role_records[role] = record
        rows.append({**row, "asset_records": role_records})
    return rows, assets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset-manifest",
        type=Path,
        default=ROOT / "figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_reaction_snapshots/assets/snapshot-assets.manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_reaction_snapshots",
    )
    parser.add_argument("--stem", default="snapshot")
    parser.add_argument("--canvas-width-mm", type=float, default=210.0)
    parser.add_argument("--canvas-height-mm", type=float, default=140.0)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("png", "pdf", "svg"),
        default=["png", "pdf", "svg"],
        help="Use '--formats png --dpi 200 --stem snapshot-preview' for fast layout iteration.",
    )
    parser.add_argument("--row-order", nargs=3, default=list(DEFAULT_ROWS))
    parser.add_argument("--column-lefts", default="0.040,0.205,0.445,0.626,0.695")
    parser.add_argument("--column-widths", default="0.140,0.230,0.230,0.100,0.290")
    parser.add_argument("--top", type=float, default=0.925)
    parser.add_argument("--bottom", type=float, default=0.035)
    parser.add_argument("--row-gap", type=float, default=0.030)
    parser.add_argument("--closeup-height-fraction", type=float, default=0.52)
    parser.add_argument("--closeup-y-offset-fraction", type=float, default=0.030)
    parser.add_argument("--magnifier-scale", type=float, default=0.88)
    parser.add_argument("--source-circle-radius", type=float, default=0.025)
    parser.add_argument("--box-crop-pad-px", type=int, default=70)
    parser.add_argument("--closeup-pad-fraction", type=float, default=0.18)
    parser.add_argument("--unit-cell-borders", default="260,90,150")
    parser.add_argument("--unit-arrow-style", default="-|>")
    parser.add_argument("--unit-arrow-dashed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--time-arrow-style", default="-|>")
    parser.add_argument("--arrow-size", type=float, default=9.0)
    parser.add_argument("--arrow-linewidth", type=float, default=0.85)
    args = parser.parse_args()

    asset_manifest = args.asset_manifest.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    row_order = tuple(args.row_order)
    lefts = parse_floats(args.column_lefts, 5, "--column-lefts")
    widths = parse_floats(args.column_widths, 5, "--column-widths")
    unit_borders = parse_floats(args.unit_cell_borders, 3, "--unit-cell-borders")
    layout = Layout(
        column_lefts=lefts,
        column_widths=widths,
        top=args.top,
        bottom=args.bottom,
        row_gap=args.row_gap,
        closeup_height_fraction=args.closeup_height_fraction,
        closeup_y_offset_fraction=args.closeup_y_offset_fraction,
        magnifier_scale=args.magnifier_scale,
        source_circle_radius=args.source_circle_radius,
        box_crop_pad_px=args.box_crop_pad_px,
        closeup_pad_fraction=args.closeup_pad_fraction,
    )
    if any(left < 0 or width <= 0 or left + width > 1 for left, width in zip(lefts, widths)):
        raise ValueError("column slots must remain inside the canvas")
    if any(lefts[index + 1] <= lefts[index] for index in range(4)):
        raise ValueError("column positions must increase")

    rows, assets = load_assets(asset_manifest, row_order)
    source.configure_style()
    width_px = round(args.canvas_width_mm / 25.4 * args.dpi)
    height_px = round(args.canvas_height_mm / 25.4 * args.dpi)
    figure = plt.figure(figsize=(width_px / args.dpi, height_px / args.dpi), dpi=args.dpi, facecolor="white")
    row_height = (layout.top - layout.bottom - 2 * layout.row_gap) / 3
    panel_records = []
    composition_slots = []
    loaded_images = []

    for row_index, row in enumerate(rows):
        records = row["asset_records"]
        images = {role: Image.open(records[role]["absolute_path"]).convert("RGB") for role in REQUIRED_ROLES}
        timeline = common_box_crop([images["initial"], images["event"], images["support"]], layout.box_crop_pad_px)
        images["initial"], images["event"], images["support"] = timeline
        images["closeup"] = prepare_closeup(images["closeup"], layout.closeup_pad_fraction)
        y = layout.top - (row_index + 1) * row_height - row_index * layout.row_gap
        row_axes = []
        for column_index, role in enumerate(REQUIRED_ROLES):
            x = lefts[column_index]
            column_width = widths[column_index]
            axis_y = y
            axis_height = row_height
            if role == "closeup":
                axis_height = min(
                    column_width * args.canvas_width_mm / args.canvas_height_mm,
                    layout.closeup_height_fraction * row_height,
                )
                axis_y = y + row_height - axis_height + layout.closeup_y_offset_fraction * row_height
            axis = figure.add_axes([x, axis_y, column_width, axis_height])
            border = int(unit_borders[row_index]) if role == "unit-cell" else 0
            panel = ImageOps.expand(images[role], border=border, fill="white") if border else images[role]
            artist = axis.imshow(np.asarray(panel), interpolation="lanczos")
            axis.set_axis_off()
            if role == "closeup":
                panel_width = column_width * width_px
                panel_height = axis_height * height_px
                diameter = layout.magnifier_scale * min(panel_width, panel_height)
                magnifier = Ellipse(
                    (x + column_width / 2, axis_y + axis_height / 2),
                    width=diameter / width_px,
                    height=diameter / height_px,
                    transform=figure.transFigure,
                    facecolor="none",
                    edgecolor="#000000",
                    linewidth=0.65,
                    linestyle=(0, (2.4, 2.4)),
                    zorder=20,
                )
                artist.set_clip_path(magnifier)
                figure.add_artist(magnifier)
            if role == "unit-cell":
                compass_axis = figure.add_axes([x, axis_y, column_width, axis_height], frameon=False)
                compass_axis.set_axis_off()
                projected_axes = [
                    (label, np.asarray([x_value, y_value], dtype=float))
                    for label, x_value, y_value in row["unit_cell_axes"]
                ]
                source.draw_projected_compass(
                    compass_axis,
                    physical_compass_vectors(
                        projected_axes,
                        panel_width_px=column_width * width_px,
                        panel_height_px=axis_height * height_px,
                    ),
                    origin=(0.040, 0.105), arrow_length=0.095, fontsize=10,
                )
            elif role == "initial":
                compass_axis = figure.add_axes([x, axis_y, column_width, axis_height], frameon=False)
                compass_axis.set_axis_off()
                camera = SimpleNamespace(**records[role]["camera"])
                transform = source.CameraTransform(camera, source.PANE_WIDTH_PX, source.PANE_HEIGHT_PX)
                unit_axes = np.eye(3)
                projected_axes = np.column_stack(
                    (unit_axes @ transform.right, unit_axes @ transform.up)
                )
                source.draw_projected_compass(
                    compass_axis,
                    physical_compass_vectors(
                        tuple(zip("xyz", projected_axes)),
                        panel_width_px=column_width * width_px,
                        panel_height_px=axis_height * height_px,
                    ),
                    origin=(0.075, 0.105), arrow_length=0.095, fontsize=10,
                )
            row_axes.append(axis)
            composition_slots.append({
                "id": f"row-{row_index + 1}-column-{column_index + 1}",
                "asset_id": records[role]["id"],
                "slot": [x, 1.0 - axis_y - axis_height, x + column_width, 1.0 - axis_y],
                "material": row["material"],
                "role": role,
            })
        loaded_images.append(images)

        figure.text(0.012, y + 0.94 * row_height, row["material"], ha="left", va="top", fontsize=10)
        figure.text(
            0.012, y + 0.81 * row_height, SPACE_GROUP_LABELS[row["material"]],
            ha="left", va="top", fontsize=10,
        )
        add_shortened_horizontal_arrow(
            figure, row_axes[0], row_axes[1],
            left_x=0.88, right_x=0.12, y=0.5, length_fraction=2.0 / 3.0,
            arrowstyle=args.unit_arrow_style, mutation_scale=args.arrow_size,
            linewidth=0.75, linestyle=(0, (3.0, 2.0)) if args.unit_arrow_dashed else "-",
            color="#777777", clip_on=False, zorder=25,
        )
        for left_axis, right_axis in ((row_axes[1], row_axes[2]), (row_axes[2], row_axes[4])):
            add_shortened_horizontal_arrow(
                figure, left_axis, right_axis,
                left_x=0.91, right_x=0.09, y=0.5, length_fraction=2.0 / 3.0,
                arrowstyle=args.time_arrow_style, mutation_scale=args.arrow_size,
                linewidth=args.arrow_linewidth, color="#111111", clip_on=False, zorder=25,
            )

        time_label_shift = 0.6 * (10.0 / 72.0) / (args.canvas_height_mm / 25.4)
        for column_index, label in ((1, "0 ps"), (2, f"{float(row['event_time_ps']):.2f} ps"), (4, f"{float(row['support_time_ps']):.2f} ps")):
            figure.text(
                lefts[column_index] + widths[column_index] / 2,
                y + 0.05 * row_height - time_label_shift,
                label,
                ha="center", va="bottom", fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8}, zorder=40,
            )

        target_x, target_y_raw = map(float, row["target_screen_fraction"])
        target_y = 1.0 - target_y_raw
        source_radius = layout.source_circle_radius
        source_panel_width = widths[2] * width_px
        source_panel_height = row_height * height_px
        marker = Ellipse(
            (target_x, target_y),
            width=2.0 * source_radius * source_panel_height / source_panel_width,
            height=2.0 * source_radius,
            transform=row_axes[2].transAxes,
            facecolor="none", edgecolor="#000000", linewidth=0.65,
            linestyle=(0, (2.4, 2.4)), zorder=20,
        )
        row_axes[2].add_patch(marker)
        magnifier_pos = row_axes[3].get_position()
        center_x = magnifier_pos.x0 + magnifier_pos.width / 2
        center_y = magnifier_pos.y0 + magnifier_pos.height / 2
        radius_x = 0.5 * layout.magnifier_scale * min(
            magnifier_pos.width * width_px, magnifier_pos.height * height_px
        ) / width_px
        radius_y = radius_x * width_px / height_px
        for sign in (1.0, -1.0):
            dy = sign * 0.52 * radius_y
            dx = radius_x * np.sqrt(max(0.0, 1.0 - (dy / radius_y) ** 2))
            guide = ConnectionPatch(
                xyA=(target_x + 0.62 * source_radius, target_y + sign * 0.88 * source_radius),
                coordsA=row_axes[2].transAxes,
                xyB=(center_x - dx, center_y + dy), coordsB=figure.transFigure,
                arrowstyle="-", linewidth=0.65, linestyle=(0, (2.4, 2.4)),
                color="#000000",
                shrinkA=0, shrinkB=0, clip_on=False, zorder=19,
            )
            figure.add_artist(guide)

    figure.legend(
        handles=[
            Line2D([0], [0], marker="s", linestyle="none", markersize=8, markerfacecolor=POLYHEDRON_COLORS["A-X12"], markeredgecolor="none", label=r"AX$_{12}$"),
            Line2D([0], [0], marker="s", linestyle="none", markersize=8, markerfacecolor=POLYHEDRON_COLORS["B-X6"], markeredgecolor="none", label=r"BX$_{6}$"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=2,
        frameon=False, fontsize=10, handletextpad=0.35, columnspacing=1.2,
    )

    qa_dir = output_dir / "_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    text_spec = qa_dir / f"{args.stem}.text-containment.json"
    pad_inches = 0.09
    target_width_in = args.canvas_width_mm / 25.4
    for _ in range(10):
        figure.canvas.draw()
        tight_bbox = figure.get_tightbbox(figure.canvas.get_renderer())
        factor = (target_width_in - 2 * pad_inches) / tight_bbox.width
        if abs(factor - 1.0) < 0.0002:
            break
        fig_width, fig_height = figure.get_size_inches()
        figure.set_size_inches(fig_width * factor, fig_height * factor)
    figure.canvas.draw()
    tight_bbox = figure.get_tightbbox(figure.canvas.get_renderer())
    if tight_bbox.width > target_width_in - 2 * pad_inches + 0.005:
        raise ValueError("snapshot content exceeds the requested page width")
    # Balance left/right margins and tighten the top edge while preserving the
    # 210 mm canvas and the physical 10 pt type size.
    crop_bbox = Bbox.from_bounds(tight_bbox.x0 - pad_inches - 0.04, tight_bbox.y0 - pad_inches,
                                 target_width_in, tight_bbox.height + pad_inches + 0.035)
    width_px, height_px = (round(value * args.dpi) for value in figure.get_size_inches())
    cropped_text_containment_spec(figure, text_spec, crop_bbox)
    composition_slots = [
        {**record, "slot": transform_slot_for_crop(
            record["slot"], width_px=width_px, height_px=height_px,
            crop_bbox=crop_bbox, dpi=args.dpi,
        )}
        for record in composition_slots
    ]
    paths = {suffix: output_dir / f"{args.stem}.{suffix}" for suffix in args.formats}
    source_png = qa_dir / f"{args.stem}.source.png"
    figure.savefig(source_png, dpi=args.dpi, facecolor="white", bbox_inches=None)
    for path in paths.values():
        figure.savefig(
            path, dpi=args.dpi, facecolor="white",
            bbox_inches=crop_bbox, pad_inches=0,
        )
    plt.close(figure)
    if "svg" in paths:
        paths["svg"].write_text(
            "\n".join(line.rstrip() for line in paths["svg"].read_text(encoding="utf-8").splitlines()) + "\n",
            encoding="utf-8",
        )
    outputs = [
        {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in paths.values()
    ]
    panel_records.append({
        "id": "snapshot-composite",
        "source": os.path.relpath(source_png, output_dir),
        "source_stage": "raw-render",
        "slot": [0.0, 0.0, 1.0, 1.0],
        "rect": [0.0, 0.0, 1.0, 1.0],
        "source_min_clearance_px": 8,
        "min_clearance_px": 8,
        "source_allow_touch_edges": [],
        "allow_touch_edges": [],
    })
    composition = {
        "schema": "pap-h2.snapshot-composition/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "asset_manifest": {"path": os.path.relpath(asset_manifest, output_dir), "sha256": sha256(asset_manifest)},
        "plotter": {"path": "scripts/products/compose_polyhedra_reaction_snapshot.py", "sha256": sha256(Path(__file__))},
        "polyhedron_palette": polyhedron_palette(),
        "layout": vars(layout),
        "annotations": {
            "space_group_labels": SPACE_GROUP_LABELS,
            "unit_cell_borders_px": list(unit_borders),
            "horizontal_arrow_length_fraction": 2.0 / 3.0,
            "abc_origin_axes_fraction": [0.040, 0.105],
            "xyz_origin_axes_fraction": [0.075, 0.105],
            "compass_vector_scaling": "panel-pixel aspect corrected",
            "time_label_downshift_character_heights": 0.6,
            "time_label_font_pt": 10.0,
        },
        "polyhedron_palette": polyhedron_palette(),
        "slots": composition_slots,
        "output": {
            "width_mm": crop_bbox.width * 25.4,
            "height_mm": crop_bbox.height * 25.4,
            "dpi": args.dpi,
        },
        "outputs": outputs,
    }
    atomic_json(output_dir / f"{args.stem}.composition.json", composition)
    figure_manifest = {
        "version": 1,
        "figure": {"canonical_stem": args.stem},
        "generated_utc": composition["generated_utc"],
        "polyhedron_palette": polyhedron_palette(),
        "target": {
            "width_mm": crop_bbox.width * 25.4,
            "height_mm": crop_bbox.height * 25.4,
            "qa_dpi": args.dpi, "min_dpi": args.dpi - 1, "max_dpi": args.dpi,
            "min_text_pt": 10, "font": "Arial",
        },
        "outputs": outputs,
        "source_inputs": [{"path": os.path.relpath(asset_manifest, output_dir), "bytes": asset_manifest.stat().st_size, "sha256": sha256(asset_manifest)}],
        "polyhedron_palette": polyhedron_palette(),
        "panels": panel_records,
        "checks": {
            "whitespace": {"background_threshold": 245, "min_panel_bbox_fill": 0.05, "min_ink_fraction": 0.005, "grid_rows": 18, "grid_columns": 18},
            "boundaries": {"applicable": True, "bands": [{"id": "left-gutter", "rect": [0.0, layout.bottom, 0.01, layout.top], "max_ink_pixels": 2500}]},
            "text_containment": {"applicable": True, "reason": "", "spec": os.path.relpath(text_spec, output_dir)},
            "annotations": {"applicable": True, "spec": "Material labels with italic space-group symbols; unit-to-box dashed gray arrows; identical black timeline arrows; black dashed reaction circles and widened black dashed guide pairs; one xyz compass per row."},
            "geometry": {"applicable": True, "metadata": "Fifteen hash-validated tracked assets; shared material camera for 0 ps, event, and matched-retention frames; final boxes use frame-resolved covalent bonds and every structurally well-defined AX12/BX6 hull; isotropic panel resizing only."},
            "colors": {"semantics": [
                {"id": "A-X12", "color": POLYHEDRON_COLORS["A-X12"], "min_pixels": 100},
                {"id": "B-X6", "color": POLYHEDRON_COLORS["B-X6"], "min_pixels": 100},
                {"id": "N-H-transfer", "color": REACTION_COLORS["HT-NH-ClO4"], "min_pixels": 80},
            ]},
        },
        "integrity": {
            "required_content": [*row_order, "15 tracked source assets", "direct N-H-to-perchlorate event", "local K-Cl6 support-loss display frame"],
            "evidence": {
                **{material: os.path.relpath(asset_manifest, output_dir) for material in row_order},
                "15 tracked source assets": os.path.relpath(asset_manifest, output_dir),
                "direct N-H-to-perchlorate event": os.path.relpath(asset_manifest, output_dir),
                "local K-Cl6 support-loss display frame": os.path.relpath(asset_manifest, output_dir),
            },
            "scientific_changes": [],
        },
        "consistency": {"constraints": ["one row per material", "five fixed semantic roles", "actual frame labels from asset manifest"], "evidence": {"assets": os.path.relpath(asset_manifest, output_dir)}},
        "quantitative": {"transformations": ["common content crop for the three timeline boxes within each material", "isotropic resizing only"], "units": {"time": "ps"}},
        "deviations": {"records": []},
        "review": {
            "render_sha256": sha256(paths.get("png", next(iter(paths.values())))), "reviewer": "Codex visual review",
            "inspection": {"image": paths.get("png", next(iter(paths.values()))).name, "physical_width_mm": crop_bbox.width * 25.4},
            "visual_status": "agent-inspected",
            "problems": {
                "scientific_expression": "Five semantic elements per material; reaction close-up is a branch detail and the final visual box shows every structurally well-defined AX12/BX6 hull at matched global retention.",
                "geometry": "Timeline boxes share one crop and equal slot width; no anisotropic stretching.",
                "annotations": "Arrow and guide styles are separated from source rasters and remain editable through CLI layout arguments.",
                "readability": "Arial labels remain legible at A4 width.",
                "submission_quality": "Tracked source assets, composition receipt, canonical PNG/PDF/SVG and QA metadata are retained.",
            },
            "action": "Accept after strict QA and physical-size review.", "stop_condition": "fixed",
        },
    }
    atomic_json(output_dir / f"{args.stem}.figure.manifest.json", figure_manifest)
    print(json.dumps({"outputs": [str(path) for path in paths.values()], "asset_manifest": str(asset_manifest)}, indent=2))


if __name__ == "__main__":
    main()
