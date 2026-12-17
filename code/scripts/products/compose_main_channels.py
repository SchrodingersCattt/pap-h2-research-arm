"""Fig.2 r11: MD-only 3×2. Row1 (a) N–H centered; row2 (b)|(c); row3 (d)|(e)."""
import json, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt
from PIL import Image
from scipy import ndimage

ROOT = "/workspace/paph2_jpcl/fig2"
for f in ["arial.ttf", "ariali.ttf", "arialbd.ttf", "arialbi.ttf"]:
    fm.fontManager.addfont(f"{ROOT}/fonts/{f}")
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "text.color": "black",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial",
})
CONFIG = json.load(open(sys.argv[1]))
TARGET_PXA = CONFIG["target_px_per_A"]
WIN_A = CONFIG["window_A"]
FADE_BAND = CONFIG.get("fade_band", 0.10)

def solid_bbox(a):
    x0, y0 = 890, 95
    reg = a[y0:1095, x0:1754].astype(int)
    mx = reg.max(2); mn = reg.min(2)
    m = ((mx - mn) > 110) | (mx < 100)
    m = ndimage.binary_opening(m, iterations=3)
    ys, xs = np.where(m)
    return (np.percentile(xs, 1)+x0, np.percentile(ys, 1)+y0,
            np.percentile(xs, 99)+x0, np.percentile(ys, 99)+y0)

def vignette(img):
    h, w = img.shape[:2]
    def ramp(n):
        d = np.minimum(np.arange(n), np.arange(n)[::-1]) / (FADE_BAND * n)
        t = np.clip(d, 0, 1)
        return t * t * (3 - 2 * t)
    wgt = np.outer(ramp(h), ramp(w))
    return (img.astype(float) * wgt[..., None] + 255 * (1 - wgt[..., None])).astype(np.uint8)

def crop_trio(r):
    src = [np.asarray(Image.open(f"{ROOT}/{p}").convert("RGB")) for p, _ in r["frames"]]
    pxa = r["px_per_A"]
    bbs = [solid_bbox(a) for a in src]
    cx = np.mean([(b[0] + b[2]) / 2 for b in bbs]) + r.get("dx_A", 0) * pxa
    cy = np.mean([(b[1] + b[3]) / 2 for b in bbs]) + r.get("dy_A", 0) * pxa
    half = WIN_A / 2 * pxa
    box = (int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half)))
    assert box[0] >= 880 and box[2] <= 1754 and box[1] >= 60 and box[3] <= 1180, (r["key"], box)
    out_px = int(round(WIN_A * TARGET_PXA))
    crops = []
    for (p, t), a in zip(r["frames"], src):
        crop = Image.fromarray(a[box[1]:box[3], box[0]:box[2]]).resize((out_px, out_px), Image.Resampling.LANCZOS)
        crops.append((vignette(np.asarray(crop)), t))
    return crops, box, out_px

panels = CONFIG["panels"]  # list of {letter, key, title, frames, px_per_A, ...} in a..e order
# layout slots: (row, col) with col in {0,1}; row0 col0 is centered (a), col1 blank
# row1: (b,c); row2: (d,e)
slots = {
    "a": (0, "center"),
    "b": (1, 0), "c": (1, 1),
    "d": (2, 0), "e": (2, 1),
}

W_in = 7.0
margin_x = 0.08
gap_col = 0.18
gap_fr = 0.06
title_h = 0.22
time_h = 0.16
top_pad = 0.06
bot_pad = 0.04
row_gap = 0.10
# usable width for one cell (half page minus margins/gap)
cell_w = (W_in - 2 * margin_x - gap_col) / 2
fr_side = (cell_w - 2 * gap_fr) / 3
row_h = title_h + fr_side + time_h
H_in = top_pad + 3 * row_h + 2 * row_gap + bot_pad

fig = plt.figure(figsize=(W_in, H_in), dpi=600)
crop_log = []
by_letter = {p["letter"]: p for p in panels}

def place_panel(letter, x_left, top):
    r = by_letter[letter]
    crops, box, out_px = crop_trio(r)
    crop_log.append({"letter": letter, "key": r["key"], "box": box})
    # title
    fig.text(x_left / W_in, (top - 0.02) / H_in,
             rf"$\mathbf{{({letter})}}$ {r['title']}",
             ha="left", va="top", fontsize=8)
    y0 = top - title_h - fr_side
    for j, (crop, t) in enumerate(crops):
        x0 = x_left + j * (fr_side + gap_fr)
        ax = fig.add_axes([x0 / W_in, y0 / H_in, fr_side / W_in, fr_side / H_in])
        ax.imshow(crop, interpolation="lanczos"); ax.axis("off")
        ax.text(0.5, -0.02, rf"$t$ = {t:.2f} ps", transform=ax.transAxes,
                ha="center", va="top", fontsize=7)
        if j == 0:
            L = 2.0 * TARGET_PXA
            xs, ys = 0.04 * out_px, 0.95 * out_px
            ax.plot([xs, xs + L], [ys, ys], color="black", lw=1.0, solid_capstyle="butt", clip_on=False)
            ax.text(xs + L / 2, ys - 0.02 * out_px, "2 Å", ha="center", va="bottom", fontsize=7)
            ax.set_xlim(0, out_px); ax.set_ylim(out_px, 0)

for letter, (row, col) in slots.items():
    top = H_in - top_pad - row * (row_h + row_gap)
    if col == "center":
        x_left = margin_x + (W_in - 2 * margin_x - cell_w) / 2
    else:
        x_left = margin_x + col * (cell_w + gap_col)
    place_panel(letter, x_left, top)

fig.savefig(CONFIG["out"], dpi=600, facecolor="white")
json.dump({"W_in": W_in, "H_in": H_in, "fr_side_in": fr_side, "cell_w_in": cell_w,
           "out_px": int(round(WIN_A * TARGET_PXA)), "dpi": 600, "crops": crop_log},
          open(CONFIG["out"].replace(".png", ".layout.json"), "w"), indent=1)
print("saved", CONFIG["out"], f"{W_in:.2f}x{H_in:.2f}in", f"fr={fr_side:.3f}in", f"px={int(round(WIN_A*TARGET_PXA))}")
