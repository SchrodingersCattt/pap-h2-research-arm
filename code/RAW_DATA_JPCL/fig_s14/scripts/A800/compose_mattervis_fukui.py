#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageChops

ROOT = Path("/aisi-nas/researcher/personal/pap-h2")
OUT = ROOT / "figures/fukui/isolated-cations"
SRC = OUT / "mattervis_sources"
PANELS = [
    ("a", "DAP-2", "fplus", "N–H"),
    ("b", "DAP-2", "fminus", "C–H"),
    ("c", "PAP-2", "fplus", "N–H"),
    ("d", "PAP-2", "fminus", "C–H"),
    ("e", "PAP-H2", "fplus", "N2–H"),
    ("f", "PAP-H2", "fminus", "long-arc C–C"),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crop_panel(image: Image.Image, pad: int = 24) -> tuple[Image.Image, tuple[int, int, int, int]]:
    rgb = image.convert("RGB")
    diff = ImageChops.difference(rgb, Image.new("RGB", rgb.size, "white"))
    mask = diff.point(lambda value: 255 if value > 8 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return rgb, (0, 0, image.width, image.height)
    box = (
        max(0, bbox[0] - pad),
        max(0, bbox[1] - pad),
        min(image.width, bbox[2] + pad),
        min(image.height, bbox[3] + pad),
    )
    return rgb.crop(box), box


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8,
        "savefig.dpi": 600,
    })
    fig, axes = plt.subplots(3, 2, figsize=(6.75, 5.05), dpi=150)
    crop_boxes = {}
    for ax, (letter, material, descriptor, site) in zip(axes.flat, PANELS):
        img, crop_box = crop_panel(Image.open(SRC / f"{letter}.png"))
        crop_boxes[letter] = crop_box
        ax.imshow(img)
        ax.axis("off")
        display = "f⁺" if descriptor == "fplus" else "f⁻"
        ax.set_title(f"({letter})  {material}  {display} · {site}", fontsize=8, pad=2)
    fig.text(0.5, 0.012, "MatterVis CPU cube rendering · PBE0-D3BJ/def2-TZVP · fixed parent geometry",
             ha="center", va="bottom", fontsize=7)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.06, hspace=0.20, wspace=0.01)
    outputs = {
        "fukui_sites.png": OUT / "fukui_sites.png",
        "fukui_sites.pdf": OUT / "fukui_sites.pdf",
        "fukui_sites.svg": OUT / "fukui_sites.svg",
    }
    fig.savefig(outputs["fukui_sites.png"], dpi=600, facecolor="white")
    fig.savefig(outputs["fukui_sites.pdf"], facecolor="white")
    fig.savefig(outputs["fukui_sites.svg"], facecolor="white")
    manifest = {
        "figure": "fukui_sites",
        "style_profile": {
            "width_in": 6.75,
            "height_in": 5.05,
            "dpi": 600,
            "font": "Arial with Liberation Sans fallback",
            "layout": "MatterVis source panels composed externally under publication-layout contract",
            "cube_style": {"isovalue": 0.003, "opacity": 0.30, "positive_color": "#C97A50", "negative_color": "#4A90C4", "stride": 2},
        },
        "mattervis": {
            "commit": "95a59a3",
            "branch": "fix/cube-origin-frame",
            "fix": "CPU cube isosurfaces are translated into cube_to_raw_atoms scene origin frame",
            "source_manifest": str(SRC),
            "source_crop_boxes": crop_boxes,
        },
        "outputs": {
            name: {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}
            for name, path in outputs.items()
        },
        "qa": {"all_outputs_nonempty": all(path.stat().st_size > 0 for path in outputs.values())},
    }
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
