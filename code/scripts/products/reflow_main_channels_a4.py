#!/usr/bin/env python3
"""Reflow the existing Fig. 2 panels without reconstructing their chemistry.

The source is the accepted 4200 x 2790 bitmap and the original panel config.
The 15 image rectangles are copied from that bitmap. Original raster text and
the first-panel raster scale bars are replaced by 10 pt vector annotations.
No atom, frame, event, bond or camera is recalculated by this compositor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from PIL import Image


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-png", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", default="main-channels")
    args = parser.parse_args()
    if sha(args.source_png) != args.expected_source_sha256:
        raise ValueError("source bitmap does not match the explicitly supplied SHA-256")
    source = Image.open(args.source_png).convert("RGB")
    if source.size != (4200, 2790):
        raise ValueError("source must be the original 4200 x 2790 Fig. 2 bitmap")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    panels = {p["letter"]: p for p in config["panels"]}
    if set(panels) != set("abcde") or any(len(p["frames"]) != 3 for p in panels.values()):
        raise ValueError("original configuration must specify five groups of three frames")
    findfont("Arial", fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 10, "mathtext.fontset": "custom",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None,
    })

    # Exact positions from compose_main_channels.py, which produced the source.
    old_width, old_dpi = 7.0, 600
    old_margin, old_col_gap, old_frame_gap = 0.08, 0.18, 0.06
    old_title, old_time, old_top, old_row_gap = 0.22, 0.16, 0.06, 0.10
    old_cell = (old_width - 2 * old_margin - old_col_gap) / 2
    old_frame = (old_cell - 2 * old_frame_gap) / 3
    old_row = old_title + old_frame + old_time
    positions = {"a": (0, "center"), "b": (1, 0), "c": (1, 1), "d": (2, 0), "e": (2, 1)}

    width = 210.0 / 25.4
    margin, col_gap, frame_gap = 0.12, 0.26, 0.08
    title_h, time_h, top_pad, bottom_pad, row_gap = 0.25, 0.20, 0.08, 0.04, 0.10
    cell = (width - 2 * margin - col_gap) / 2
    frame = (cell - 2 * frame_gap) / 3
    row_h = title_h + frame + time_h
    height = top_pad + 3 * row_h + 2 * row_gap + bottom_pad
    fig = plt.figure(figsize=(width, height), dpi=600, facecolor="white")
    texts = []
    crops = []
    for letter in "abcde":
        row, col = positions[letter]
        old_x = old_margin + (old_width - 2 * old_margin - old_cell) / 2 if col == "center" else old_margin + col * (old_cell + old_col_gap)
        x = margin + (width - 2 * margin - cell) / 2 if col == "center" else margin + col * (cell + col_gap)
        old_y = old_top + row * (old_row + old_row_gap) + old_title
        top = height - top_pad - row * (row_h + row_gap)
        title = rf"$\mathbf{{({letter})}}$ {panels[letter]['title']}"
        texts.append(fig.text(x / width, (top - 0.015) / height, title, ha="left", va="top", fontsize=10))
        frame_bottom = top - title_h - frame
        for index, (_, time_ps) in enumerate(panels[letter]["frames"]):
            old_left = old_x + index * (old_frame + old_frame_gap)
            rect = tuple(round(v * old_dpi) for v in (old_left, old_y, old_left + old_frame, old_y + old_frame))
            crop = source.crop(rect)
            axis_x = x + index * (frame + frame_gap)
            ax = fig.add_axes([axis_x / width, frame_bottom / height, frame / width, frame / height])
            ax.imshow(crop, interpolation="lanczos", extent=(0, 1, 0, 1)); ax.set_axis_off()
            if index == 0:
                # Cover the source's raster 2 Å label and line, together with
                # any faint background below them, then redraw the same scale.
                ax.add_patch(plt.Rectangle((0.015, 0.015), 0.25, 0.17, color="white", zorder=3))
                scale_fraction = 2.0 / float(config["window_A"])
                ax.plot([0.04, 0.04 + scale_fraction], [0.045, 0.045], color="black", lw=0.9,
                        solid_capstyle="butt", transform=ax.transAxes, zorder=4)
                texts.append(ax.text(0.04 + scale_fraction / 2, 0.065, "2 Å", transform=ax.transAxes,
                                     ha="center", va="bottom", fontsize=10, zorder=5))
            texts.append(fig.text((axis_x + frame / 2) / width, (frame_bottom - 0.025) / height,
                                  rf"$t$ = {float(time_ps):.2f} ps", ha="center", va="top", fontsize=10))
            crops.append({"panel": letter, "image": index, "time_ps": float(time_ps),
                          "source_rect_px": list(rect), "source_size_px": list(crop.size),
                          "effective_source_ppi": crop.width / frame,
                          "scale_overlay_mask_fraction": [0.015, 0.015, 0.25, 0.17] if index == 0 else None})
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas_w, canvas_h = fig.canvas.get_width_height()
    records = []
    for index, text in enumerate(texts):
        box = text.get_window_extent(renderer)
        if text.get_fontproperties().get_name() != "Arial" or text.get_fontsize() != 10:
            raise ValueError("every visible title, time and scale label must be Arial 10 pt")
        records.append({"id": f"text-{index}", "text": text.get_text(),
                        "text_bbox_px": [float(box.x0), float(canvas_h-box.y1), float(box.x1), float(canvas_h-box.y0)],
                        "container_bbox_px": [0, 0, canvas_w, canvas_h], "min_padding_px": 2,
                        "font_name": "Arial", "font_size_pt": 10.0})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    qa = args.output_dir / "_qa"; qa.mkdir(exist_ok=True)
    (qa / f"{args.stem}.text-containment.json").write_text(json.dumps({"panel": args.stem, "records": records}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    paths = [args.output_dir / f"{args.stem}.{ext}" for ext in ("png", "pdf", "svg")]
    for path in paths:
        fig.savefig(path, dpi=600, bbox_inches=None, facecolor="white")
        if path.suffix == ".svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)
    manifest = {
        "schema": "pap-h2.figure-reflow/v1", "canonical_stem": args.stem,
        "inputs": [{"role": "original_figure_bitmap", "path": str(args.source_png), "sha256": sha(args.source_png)},
                   {"role": "original_panel_config", "path": str(args.config), "sha256": sha(args.config)},
                   {"role": "compositor", "path": str(Path(__file__)), "sha256": sha(Path(__file__))}],
        "canvas": {"width_mm": 210.0, "height_mm": height * 25.4, "nominal_png_dpi": 600,
                   "font": "Arial", "font_size_pt": 10.0},
        "panels": crops,
        "source_camera": "The original per-frame fr_r9 assets and their cameras are not available; no new camera was reconstructed.",
        "claim_boundary": "The molecular frames are crops of the original composed bitmap. No structure, connectivity, atom identity, event, frame time or camera was recomputed. A small white rectangle at each first-frame scale bar also covers any faint background beneath it; the foreground reactive structures are untouched. The 2 Å bars and all text are redrawn as vectors. Pixel resolution of embedded panels is recorded separately from nominal PNG dpi.",
        "outputs": [{"path": p.name, "sha256": sha(p), "bytes": p.stat().st_size} for p in paths],
        "text_containment": f"_qa/{args.stem}.text-containment.json",
    }
    (args.output_dir / "figure_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"outputs": [str(x) for x in paths], "effective_source_ppi": crops[0]["effective_source_ppi"], "source_sha256": sha(args.source_png)}))


if __name__ == "__main__":
    main()
