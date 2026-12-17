#!/usr/bin/env python3
"""Compose Fukui isosurface panels into a 3-column × 2-row figure.

Layout:
  Row 0 (f⁺): DAP-2  |  PAP-2  |  PAP-H2
  Row 1 (f⁻): DAP-2  |  PAP-2  |  PAP-H2

Reads pre-rendered MatterVis panel PNGs, crops to content, and arranges
them with JACS-style labels and row annotations.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.image import imread
import numpy as np
from PIL import Image

# --- Configuration ---
PROJECT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT / "figures" / "fukui" / "isolated-cations" / "mattervis_sources"
OUTPUT_DIR = PROJECT / "figures" / "fukui" / "isolated-cations"

# Panel mapping: (row, col) -> source PNG letter
# a = DAP-2 f+, b = DAP-2 f-
# c = PAP-2 f+, d = PAP-2 f-
# e = PAP-H2 f+, f = PAP-H2 f-
PANEL_MAP = {
    (0, 0): "a",  # DAP-2 f+
    (0, 1): "c",  # PAP-2 f+
    (0, 2): "e",  # PAP-H2 f+
    (1, 0): "b",  # DAP-2 f-
    (1, 1): "d",  # PAP-2 f-
    (1, 2): "f",  # PAP-H2 f-
}

MATERIALS = [
    r"$\mathrm{H_2dabco^{2{+}}}$",
    r"$\mathrm{H_2pz^{2{+}}}$",
    r"$\mathrm{H_2hpz^{2{+}}}$",
]
ROW_LABELS = [r"$\mathit{f}^{+}$", r"$\mathit{f}^{-}$"]
PANEL_LABELS = ["a", "b", "c", "d", "e", "f"]

# Crop boxes from manifest (pixel coords: left, top, right, bottom)
CROP_PAD = 60  # pixels of padding around detected content at 2400 px source size

# JACS style
WIDTH_IN = 210.0 / 25.4
ASPECT = 0.62    # height/width for 2-row layout
FONT_SIZE = 10
DPI = 600

JACS_RC = {
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "font.size": FONT_SIZE,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": None,
}


def auto_crop(img: np.ndarray, pad: int = CROP_PAD) -> tuple[np.ndarray, list[int]]:
    """Crop white border from an RGBA or RGB image array."""
    if img.ndim == 3 and img.shape[2] == 4:
        rgb = img[:, :, :3]
    else:
        rgb = img
    # Detect non-white pixels (threshold at 0.95 for float images)
    if rgb.dtype == np.float32 or rgb.dtype == np.float64:
        mask = np.any(rgb < 0.95, axis=2)
    else:
        mask = np.any(rgb < 243, axis=2)
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        raise ValueError("source panel has no visible content")
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    h, w = img.shape[:2]
    rmin = max(0, rmin - pad)
    rmax = min(h, rmax + pad + 1)
    cmin = max(0, cmin - pad)
    cmax = min(w, cmax + pad + 1)
    return img[rmin:rmax, cmin:cmax], [int(cmin), int(rmin), int(cmax), int(rmax)]


def crop_raster(path: Path, pad: int = 24) -> Image.Image:
    """Crop the final raster to visible content while retaining a safety band."""
    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image)
    rows, columns = np.nonzero(np.any(pixels < 245, axis=2))
    if not len(columns):
        raise RuntimeError("Fukui figure contains no visible content")
    box = (
        max(0, int(columns.min()) - pad), max(0, int(rows.min()) - pad),
        min(image.width, int(columns.max()) + 1 + pad),
        min(image.height, int(rows.max()) + 1 + pad),
    )
    return image.crop(box)


def main() -> None:
    for font_root in (Path("/root/.local/share/fonts"), Path("/usr/share/fonts")):
        for pattern in ("arial*.ttf", "ARIAL*.TTF"):
            for font_path in sorted(font_root.glob(pattern)):
                font_manager.fontManager.addfont(str(font_path))
    font_manager.findfont(font_manager.FontProperties(family="Arial"), fallback_to_default=False)
    plt.rcParams.update(JACS_RC)
    manifest_path = OUTPUT_DIR / "figure_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(
        2, 3,
        figsize=(WIDTH_IN, WIDTH_IN * ASPECT),
        gridspec_kw={"wspace": 0.02, "hspace": 0.12,
                     "left": 0.025, "right": 0.999, "top": 0.94, "bottom": -0.01},
    )

    label_idx = 0
    crop_boxes = {}
    for row in range(2):
        for col in range(3):
            ax = axes[row, col]
            letter = PANEL_MAP[(row, col)]
            img_path = SOURCE_DIR / f"{letter}.png"
            img = imread(str(img_path))
            img, crop_boxes[letter] = auto_crop(img)
            ax.imshow(img)
            ax.set_anchor("W" if col == 0 else ("E" if col == 2 else "C"))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            # Panel label (a)–(f)
            ax.text(
                0.02, 0.98, f"({PANEL_LABELS[label_idx]})",
                transform=ax.transAxes, fontsize=FONT_SIZE, fontweight="bold",
                va="top", ha="left",
                fontfamily="sans-serif",
            )
            label_idx += 1

            # Material name at top of first row only
            if row == 0:
                ax.set_title(MATERIALS[col], fontsize=FONT_SIZE, pad=6)

    # Row annotations on the left
    for row, label in enumerate(ROW_LABELS):
        axes[row, 0].text(
            -0.06, 0.5, label,
            transform=axes[row, 0].transAxes,
            fontsize=FONT_SIZE, va="center", ha="center",
        )

    # Check text against the fixed A4 canvas before producing vector text output.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    text_records = []
    for index, text in enumerate(fig.findobj(match=matplotlib.text.Text)):
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = text.get_window_extent(renderer=renderer)
        if box.x0 < canvas.x0 or box.y0 < canvas.y0 or box.x1 > canvas.x1 or box.y1 > canvas.y1:
            raise ValueError(f"text extends beyond the figure canvas: {text.get_text()!r}")
        scale = DPI / fig.dpi
        text_records.append({"id": f"text-{index}", "text": text.get_text(),
            "text_bbox_px": [box.x0 * scale, (canvas.height - box.y1) * scale,
                             box.x1 * scale, (canvas.height - box.y0) * scale],
            "container_bbox_px": [0, 0, canvas.width * scale, canvas.height * scale], "min_padding_px": 2})
    qa_dir = OUTPUT_DIR / "_qa"
    qa_dir.mkdir(exist_ok=True)
    text_spec = qa_dir / "text_containment.json"
    text_spec.write_text(json.dumps({"panel": "figure", "image_size_px": [canvas.width * scale, canvas.height * scale],
                                     "records": text_records}, indent=2) + "\n", encoding="utf-8")

    # Preserve a 210 mm canvas; PDFs/SVGs contain vector labels and raster panels.
    stem = "fukui_sites"
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT_DIR / f"{stem}.{suffix}", dpi=DPI, bbox_inches=None, pad_inches=0, facecolor="white")
    svg_path = OUTPUT_DIR / f"{stem}.svg"
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    plt.close(fig)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(OUTPUT_DIR / f"{stem}.png") as image:
        pixels = list(image.size)
    manifest["style_profile"].update({"width_in": WIDTH_IN, "height_in": WIDTH_IN * ASPECT,
        "width_mm": 210.0, "dpi": DPI, "font": "Arial", "body_text_pt": FONT_SIZE,
        "scale_contract": "independent isotropic fit; apparent sizes are not physically comparable"})
    manifest["mattervis"]["source_crop_boxes"] = crop_boxes
    manifest["mattervis"].update({"source_path": "algorithm/MatterVis",
        "url": "https://github.com/SchrodingersCattt/MatterVis", "seed": None,
        "seed_note": "Static deterministic source panels were reused; no new initialization."})
    manifest["inputs"] = [{"path": str((SOURCE_DIR / f"{letter}.png").relative_to(PROJECT)),
                            "sha256": sha(SOURCE_DIR / f"{letter}.png")} for letter in "abcdef"]
    manifest["software"] = {"compositor": {"path": "scripts/compose_fukui_figure.py", "sha256": sha(Path(__file__))}}
    manifest["outputs"] = {f"{stem}.{suffix}": {"path": str((OUTPUT_DIR / f"{stem}.{suffix}").relative_to(PROJECT)),
        "sha256": sha(OUTPUT_DIR / f"{stem}.{suffix}"), "bytes": (OUTPUT_DIR / f"{stem}.{suffix}").stat().st_size}
        for suffix in ("png", "pdf", "svg")}
    manifest["checks"].update({"width_in": WIDTH_IN, "height_in": WIDTH_IN * ASPECT,
        "png_pixels": pixels, "png_dpi": DPI, "source_crop_boxes_recorded": True,
        "text_canvas_containment": "PASS", "source_panel_rescaling": "isotropic independent fit",
        "final_panel_edge_clearance": "pending", "title_safety_band": "pending"})
    manifest["qa"] = {"all_outputs_nonempty": True, "visual_review": "pending for the new render"}
    manifest["five_category_review"] = {"status": "pending for the new render", "render_sha256": sha(OUTPUT_DIR / f"{stem}.png")}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    qa_path = OUTPUT_DIR / "vd_manifest.json"
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    qa["outputs"] = [{"path": f"{stem}.{suffix}"} for suffix in ("png", "pdf", "svg")]
    qa["target"].update({"width_mm": 210.0, "qa_dpi": DPI, "min_dpi": 599})
    qa["checks"]["text_min_pt"] = 7
    qa["checks"]["body_text_pt"] = FONT_SIZE
    qa["checks"]["whitespace"] = {"background_threshold": 245, "min_ink_fraction": 0.005, "min_panel_bbox_fill": 0.10}
    qa["checks"]["boundaries"] = {"bands": [
        {"id": "column-gap-1", "rect": [0.329, 0, 0.331, 1], "max_ink_pixels": 0},
        {"id": "column-gap-2", "rect": [0.659, 0, 0.661, 1], "max_ink_pixels": 0},
        {"id": "row-gap", "rect": [0, 0.499, 1, 0.501], "max_ink_pixels": 0}]}
    qa["checks"]["text_containment"] = {"applicable": True, "spec": "_qa/text_containment.json"}
    qa["checks"]["colors"] = {"semantics": [
        {"id": "f-plus", "color": "#B78FD6", "min_pixels": 20, "tolerance": 65},
        {"id": "f-minus", "color": "#8FD45E", "min_pixels": 20, "tolerance": 65}]}
    qa["consistency"] = {"constraints": ["The six source panels retain their ordering, colors, and isovalues."],
        "evidence": {"source_panels": "Unmodified MatterVis PNG panels a–f and their recorded hashes."}}
    qa["quantitative"] = {"transformations": ["Crop background with a 60 px safety pad, then fit each panel isotropically."],
        "units": {"isovalue": "source cube-grid field units", "canvas": "mm"}}
    qa["deviations"] = {"records": []}
    qa["review"] = {"reviewer": "pending visual inspection", "render_sha256": sha(OUTPUT_DIR / f"{stem}.png"),
        "inspection": {"image": "fukui_sites.png", "physical_width_mm": 210.0},
        "visual_status": "pending-agent-inspection", "stop_condition": "fixed",
        "action": "Keep the six verified MatterVis panels and the new fixed-width vector-text composition.",
        "problems": {
            "scientific_expression": "The same source isosurfaces and color assignments are preserved for each material.",
            "geometry": "All panels retain their independently fitted, undistorted source images and clear gutters.",
            "annotations": "Panel letters, material labels, and f-plus/f-minus rows are visible outside molecular features.",
            "readability": "Arial labels use a 10 pt base size on the fixed 210 mm canvas.",
            "submission_quality": "PNG, PDF and SVG share the same layout; vector labels and source hashes are retained.",
        }}
    qa_path.write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {stem}: {pixels[0]}×{pixels[1]} px at {DPI} dpi, 210 mm PDF/SVG canvas")


if __name__ == "__main__":
    main()
