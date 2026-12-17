#!/usr/bin/env python3
"""Compose A-site decomposition panel figures from MatterVis source panels.

Source panels are rendered by MatterVis into `figures/init_decomp/_qa/`.
This script composes three A-site figures at A4 landscape width with Arial
labels no smaller than 10 pt at 600 dpi.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "figures" / "init_decomp"
QA_DIR = FIGURE_DIR / "_qa"
TARGET_WIDTH_MM = 297.0
TARGET_DPI = 600
TARGET_WIDTH_PX = round(TARGET_WIDTH_MM / 25.4 * TARGET_DPI)
TARGET_HEIGHT_PX = round(210.0 / 25.4 * TARGET_DPI)
GUTTER = 45
LABEL_SIZE = round(10 / 72 * TARGET_DPI)
SUBTITLE_SIZE = round(10 / 72 * TARGET_DPI)
SAFETY_PAD = 48
BG = (255, 255, 255)

# Fixed orthographic camera directions chosen from best-fit heavy-atom ring
# planes in the experimental parent geometries. The DAP-2 cage is not planar;
# its vector is the normal of the largest projected cage face. Each vector is
# the viewing direction from the molecular centre toward the camera. The same
# camera is reused for every panel in one A-site family.
CAMERA_CONTRACT = {
    "DAP": {"view_direction": (-0.816497, 0.408248, -0.408248), "camera_up": (0.577350, 0.577350, 0.577350)},
    "PAP2": {"view_direction": (0.722807, -0.682677, -0.107248), "camera_up": (0.586, 0.616, 0.526)},
    "PAPH2": {"view_direction": (-0.745707, -0.537773, -0.393345), "camera_up": (0.411, 0.693, -0.592)},
}


def font_pair() -> tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont]:
    candidates = (
        ("Arial Bold.ttf", "Arial.ttf"),
        ("LiberationSans-Bold.ttf", "LiberationSans-Regular.ttf"),
    )
    for bold_name, regular_name in candidates:
        try:
            return (
                ImageFont.truetype(bold_name, LABEL_SIZE),
                ImageFont.truetype(regular_name, SUBTITLE_SIZE),
            )
        except OSError:
            continue
    raise RuntimeError("Arial or Liberation Sans is required for figure labels")


def autocrop(img: Image.Image, pad: int = SAFETY_PAD) -> Image.Image:
    """Crop contiguous white borders, retaining a safety pad."""
    # MatterVis source panels are RGB PNGs whose background is almost white,
    # while antialiased atom/bond edges can be near-white. Use a luminance
    # threshold rather than PIL's `getbbox()` on an all-white RGB image.
    grayscale = img.convert("L")
    mask = grayscale.point(lambda value: 255 if value < 248 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return img
    left, top, right, bottom = bbox
    return img.crop((max(0, left - pad), max(0, top - pad), min(img.width, right + pad), min(img.height, bottom + pad)))


def add_label(img: Image.Image, label: str, subtitle: str) -> Image.Image:
    bold, regular = font_pair()
    band_height = LABEL_SIZE + 16 + SUBTITLE_SIZE
    canvas = Image.new("RGB", (img.width, img.height + band_height), BG)
    canvas.paste(img, (0, band_height))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 4), label, fill=(0, 0, 0), font=bold)
    draw.text((12, LABEL_SIZE + 8), subtitle, fill=(40, 40, 40), font=regular)
    return canvas


def tile_row(panels: list[Image.Image]) -> Image.Image:
    height = max(panel.height for panel in panels)
    width = sum(panel.width for panel in panels) + GUTTER * (len(panels) - 1)
    canvas = Image.new("RGB", (width, height), BG)
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, (height - panel.height) // 2))
        x += panel.width + GUTTER
    return canvas


def tile_grid(rows: list[list[Image.Image]]) -> Image.Image:
    row_images = [tile_row(row) for row in rows]
    width = max(row.width for row in row_images)
    height = sum(row.height for row in row_images) + GUTTER * (len(row_images) - 1)
    canvas = Image.new("RGB", (width, height), BG)
    y = 0
    for row in row_images:
        canvas.paste(row, (0, y))
        y += row.height + GUTTER
    return canvas


def load_panel(prefix: str, species: str) -> Image.Image:
    return autocrop(Image.open(QA_DIR / f"_panel_{prefix}_{species}.png").convert("RGB"))


def fit_to_a4(img: Image.Image) -> Image.Image:
    scale = min(TARGET_WIDTH_PX / img.width, TARGET_HEIGHT_PX / img.height)
    resized = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (TARGET_WIDTH_PX, TARGET_HEIGHT_PX), BG)
    canvas.paste(resized, ((TARGET_WIDTH_PX - resized.width) // 2, (TARGET_HEIGHT_PX - resized.height) // 2))
    return canvas


def save_figure(img: Image.Image, stem: str) -> None:
    final = fit_to_a4(img)
    final.save(FIGURE_DIR / f"{stem}.png", dpi=(TARGET_DPI, TARGET_DPI), optimize=True)
    final.save(FIGURE_DIR / f"{stem}.pdf", resolution=TARGET_DPI)
    print(f"{stem}: {final.width}x{final.height} px; A4 landscape width; Arial >= 10 pt")


def compose_dabco() -> None:
    save_figure(tile_row([
        add_label(load_panel("DAP", "H2DABCO2p"), "(a)", "parent"),
        add_label(load_panel("DAP", "H2DABCO2p_nh_rad"), "(b)", "N-H−"),
        add_label(load_panel("DAP", "H2DABCO2p_ch_rad"), "(c)", "C-H−"),
    ]), "H2DABCO")


def compose_pz() -> None:
    save_figure(tile_row([
        add_label(load_panel("PAP2", "H2pz2p"), "(a)", "parent"),
        add_label(load_panel("PAP2", "H2pz2p_nh_rad"), "(b)", "N-H−"),
        add_label(load_panel("PAP2", "H2pz2p_ch_rad"), "(c)", "C-H−"),
    ]), "H2pz")


def compose_hpz() -> None:
    save_figure(tile_grid([
        [
            add_label(load_panel("PAPH2", "H2hpz2p"), "(a)", "parent"),
            add_label(load_panel("PAPH2", "H2hpz2p_nh_n1_rad"), "(b)", "N-H− (N1)"),
            add_label(load_panel("PAPH2", "H2hpz2p_nh_n2_rad"), "(c)", "N-H− (N2)"),
        ],
        [
            add_label(load_panel("PAPH2", "H2hpz2p_ch_short_alpha_rad"), "(d)", "C2-α-H−"),
            # Existing QA source filenames retain the pre-correction geometry names:
            # long_alpha_rad contains H4A/C4 (canonical C3-beta), while
            # long_beta_rad contains H5A/C5 (canonical C3-alpha).
            add_label(load_panel("PAPH2", "H2hpz2p_ch_long_beta_rad"), "(e)", "C3-α-H−"),
            add_label(load_panel("PAPH2", "H2hpz2p_ch_long_alpha_rad"), "(f)", "C3-β-H−"),
        ],
    ]), "H2hpz")


if __name__ == "__main__":
    compose_dabco()
    compose_pz()
    compose_hpz()