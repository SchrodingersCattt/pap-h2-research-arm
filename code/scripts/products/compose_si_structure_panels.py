#!/usr/bin/env python3
"""Build the structure-panel products for the electronic-structure comparison.

Two products share this script because they share their inputs, the MatterVis
renders of the matched configurations under one camera.

``contact-sheets`` rebuilds the page-size contact sheets, one row of panels per
coordinate series, exactly as they were first assembled outside the repository.
``panel-grid`` composes the single figure that the manuscript cites: five
columns by two rows, with the N-H transfer series on the first row and the C-N
opening series on the second, so that all ten configurations reach the figure
edges and the whole figure fits one page.

    python scripts/products/compose_si_structure_panels.py contact-sheets
    python scripts/products/compose_si_structure_panels.py panel-grid
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from datetime import datetime, timezone

PANEL_DIR = pathlib.Path(
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_dft_vs_dp/structure_panels"
)
GRID_STEM = "structure_panel_grid"
CONTACT_SHEETS = (
    (
        "xi_a4",
        (
            ("xi_000.png", "xi -1.0"),
            ("xi_003.png", "xi -0.4"),
            ("xi_007.png", "xi +0.4"),
            ("xi_009.png", "xi +1.0"),
            ("xi_010.png", "xi +1.4"),
        ),
    ),
    (
        "cn_short_a4",
        (
            ("cn_short_000.png", "C2-N 1.53 A"),
            ("cn_short_002.png", "C2-N 1.90 A"),
            ("cn_short_006.png", "C2-N 2.70 A"),
        ),
    ),
    (
        "cn_long_a4",
        (("cn_long_000.png", "C3-N 1.53 A"), ("cn_long_006.png", "C3-N 2.70 A")),
    ),
)
# Row-major layout: labels are the coordinate values printed under each panel.
GRID_ROWS = (
    (
        "(a) N-H transfer to perchlorate",
        (
            ("xi_000.png", "\u03be = -1.0"),
            ("xi_003.png", "\u03be = -0.4"),
            ("xi_007.png", "\u03be = +0.4"),
            ("xi_009.png", "\u03be = +1.0"),
            ("xi_010.png", "\u03be = +1.4"),
        ),
    ),
    (
        "(b) C-N opening on the C2 (short) and C3 (long) arcs",
        (
            ("cn_short_000.png", "C2-N 1.53"),
            ("cn_short_002.png", "C2-N 1.90"),
            ("cn_short_006.png", "C2-N 2.70"),
            ("cn_long_000.png", "C3-N 1.53"),
            ("cn_long_006.png", "C3-N 2.70"),
        ),
    ),
)
DPI = 600
WIDTH_MM = 210.0
FONT = "Arial"
FONT_SIZE_PT = 10.0


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("contact-sheets", "panel-grid"))
    parser.add_argument("--panel-dir", type=pathlib.Path, default=PANEL_DIR)
    parser.add_argument("--dpi", type=int, default=DPI)
    return parser.parse_args()


def contact_sheets(panel_dir: pathlib.Path, dpi: int) -> int:
    from PIL import Image, ImageDraw, ImageFont

    width = int(round(WIDTH_MM / 25.4 * dpi))
    height = int(round(95 / 25.4 * dpi))
    try:
        font = ImageFont.truetype("arial.ttf", int(round(FONT_SIZE_PT / 72 * dpi)))
    except Exception:
        font = ImageFont.truetype("DejaVuSans.ttf", int(round(FONT_SIZE_PT / 72 * dpi)))

    outputs = []
    for name, items in CONTACT_SHEETS:
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)
        count = len(items)
        gutter = int(0.012 * width)
        cell_w = (width - gutter * (count + 1)) // count
        top = int(0.045 * height)
        image_h = int(0.78 * height)
        label_y = top + image_h + int(0.025 * height)
        for index, (filename, label) in enumerate(items):
            panel = Image.open(panel_dir / filename).convert("RGB")
            panel.thumbnail((cell_w, image_h), Image.Resampling.LANCZOS)
            x = gutter + index * (cell_w + gutter) + (cell_w - panel.width) // 2
            canvas.paste(panel, (x, top + (image_h - panel.height) // 2))
            box = draw.textbbox((0, 0), label, font=font)
            text_x = gutter + index * (cell_w + gutter) + (cell_w - (box[2] - box[0])) // 2
            draw.text((text_x, label_y), label, fill=(25, 25, 25), font=font)
        out = panel_dir / f"{name}.png"
        canvas.save(out, dpi=(dpi, dpi))
        outputs.append(
            {
                "path": str(out).replace("\\", "/"),
                "bytes": out.stat().st_size,
                "sha256": sha256(out),
            }
        )
        print(f"wrote {out}")

    manifest = {
        "schema": "pap-h2.structure-contact-sheets/v3",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "width_mm": WIDTH_MM,
        "dpi": dpi,
        "font": FONT,
        "font_size_pt": FONT_SIZE_PT,
        "outputs": outputs,
        "inputs": [
            {"path": str(panel_dir / filename).replace("\\", "/"), "sha256": sha256(panel_dir / filename)}
            for _, items in CONTACT_SHEETS
            for filename, _ in items
        ],
    }
    path = panel_dir / "figure_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


def panel_grid(panel_dir: pathlib.Path, dpi: int) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    width_px = int(round(WIDTH_MM / 25.4 * dpi))
    gutter = int(round(0.01 * width_px))
    side = int(round(0.005 * width_px))
    cell_w = (width_px - 2 * side - 4 * gutter) // 5
    label_px = int(round(FONT_SIZE_PT / 72 * dpi * 1.4))
    panels_per_row = 5
    heights = []
    for _, items in GRID_ROWS:
        for filename, _ in items:
            with Image.open(panel_dir / filename) as image:
                heights.append(round(cell_w * image.height / image.width))
    panel_h = max(heights)
    unit_h = label_px + panel_h + label_px
    gap = int(round(0.55 * label_px))
    body_h = 2 * unit_h + gap
    pad_top = max(8, int(round(0.006 * body_h)))
    pad_bottom = max(10, int(round(0.006 * body_h)))
    height_px = body_h + pad_top + pad_bottom

    matplotlib.rcParams.update(
        {
            "font.family": FONT,
            "font.size": FONT_SIZE_PT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    figure = plt.figure(figsize=(WIDTH_MM / 25.4, height_px / dpi), dpi=dpi)

    def fx(pixels: float) -> float:
        return pixels / width_px

    def fy(pixels: float) -> float:
        return 1.0 - pixels / height_px

    for row_index, (row_label, items) in enumerate(GRID_ROWS):
        row_top = pad_top + row_index * (unit_h + gap)
        figure.text(
            fx(side),
            fy(row_top + label_px * 0.8),
            row_label,
            ha="left",
            va="baseline",
            fontsize=FONT_SIZE_PT,
            family=FONT,
        )
        for column, (filename, label) in enumerate(items[:panels_per_row]):
            left = side + column * (cell_w + gutter)
            image = Image.open(panel_dir / filename).convert("RGB")
            axes = figure.add_axes(
                [
                    fx(left),
                    fy(row_top + label_px + panel_h),
                    fx(cell_w),
                    panel_h / height_px,
                ]
            )
            axes.imshow(image, interpolation="lanczos")
            axes.set_axis_off()
            figure.text(
                fx(left + cell_w / 2),
                fy(row_top + label_px + panel_h + label_px * 0.8),
                label,
                ha="center",
                va="baseline",
                fontsize=FONT_SIZE_PT,
                family=FONT,
            )

    outputs = []
    for suffix in ("png", "pdf", "svg"):
        path = panel_dir / f"{GRID_STEM}.{suffix}"
        figure.savefig(path, dpi=dpi, facecolor="white")
        outputs.append(
            {
                "path": str(path).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
        print(f"wrote {path}")
    plt.close(figure)

    manifest = {
        "schema": "pap-h2.structure-panel-grid/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "width_mm": WIDTH_MM,
        "dpi": dpi,
        "font": FONT,
        "font_size_pt": FONT_SIZE_PT,
        "camera": "shared orthographic camera, view along c with b up",
        "layout": ("five columns by two rows: (a) N-H transfer, (b) C-N opening on the short and long arcs"),
        "outputs": outputs,
        "inputs": [
            {"path": str(panel_dir / filename).replace("\\", "/"), "sha256": sha256(panel_dir / filename)}
            for _, items in GRID_ROWS
            for filename, _ in items
        ],
        "claim_boundary": (
            "Structures of the configurations used for the fixed-cell electronic-structure comparison. "
            "Geometry only, rendered under one shared camera."
        ),
    }
    path = panel_dir / f"{GRID_STEM}.manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


def main() -> int:
    args = parse_args()
    panel_dir = args.panel_dir
    if args.command == "contact-sheets":
        return contact_sheets(panel_dir, args.dpi)
    return panel_grid(panel_dir, args.dpi)


if __name__ == "__main__":
    raise SystemExit(main())
