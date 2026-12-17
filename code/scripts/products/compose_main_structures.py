#!/usr/bin/env python3
"""Derive main Figure 1 (structures) and the SI N-H snapshot figure.

Input is the audited composite `polyhedra_reaction_snapshots/snapshot.png`.
Two pixel-exact derivations are written, without resampling:

* SI figure: the full composite, with the DAP-2 space-group label re-typeset
  as Pa(3-bar) (the composite rendered "Pa-3" with a minus sign; the composer
  source is fixed for future renders).
* Main Figure 1: the same composite minus only the N-H transfer panels
  (transfer-onset box and local close-up).
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "figures/heating/ft_iter7/reacnet-si01-10fs"
DPI = 600
# Pixel geometry of the audited composite (snapshot.png, 4586 x 3128 px).
DAP2_LABEL_BOX = (10, 330, 200, 402)       # x0, y0, x1, y1 to clear
DAP2_LABEL_ORIGIN = (16, 392)              # left, baseline
ONSET_COLUMNS = (2325, 3740)               # transfer-onset box + close-up, gutter to gutter
LEGEND_BOX = (2060, 30, 2860, 146)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_label(text: str, size_pt: float) -> np.ndarray:
    family = "Arial"
    try:
        font_manager.findfont(family, fallback_to_default=False)
    except ValueError:
        family = "DejaVu Sans"
    rc = {"font.family": family, "mathtext.fontset": "custom", "mathtext.rm": family,
          "mathtext.it": f"{family}:italic", "mathtext.bf": f"{family}:bold"}
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(3, 1), dpi=DPI)
        FigureCanvasAgg(fig)
        fig.text(0.05, 0.3, text, fontsize=size_pt, ha="left", va="baseline")
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    baseline = int(round((1 - 0.3) * rgb.shape[0]))
    ys, xs = np.where((rgb < 250).any(2))
    crop = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return crop, baseline - ys.min()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=BASE / "polyhedra_reaction_snapshots/snapshot.png")
    ap.add_argument("--si-out", type=Path, default=BASE / "si_nh_snapshots/si_nh_snapshots.png")
    ap.add_argument("--main-out", type=Path, default=BASE / "main-structures/main-structures.png")
    args = ap.parse_args()
    src = np.asarray(Image.open(args.source).convert("RGB")).copy()
    if src.shape[:2] != (3128, 4586):
        raise SystemExit(f"unexpected composite size {src.shape}; re-measure pixel geometry")
    x0, y0, x1, y1 = DAP2_LABEL_BOX
    region = src[y0:y1, x0:x1]
    if (region < 120).any(2).sum() == 0:
        raise SystemExit("DAP-2 space-group label not found at the expected position")
    src[y0:y1, x0:x1] = 255
    label, ascent = render_label(r"$\mathit{Pa}\bar{3}$", 8.0)
    lx, base = DAP2_LABEL_ORIGIN
    top = base - ascent
    src[top:top + label.shape[0], lx:lx + label.shape[1]] = np.minimum(
        src[top:top + label.shape[0], lx:lx + label.shape[1]], label)
    args.si_out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(src).save(args.si_out, dpi=(DPI, DPI))

    # Main Figure 1: the full composite minus only the N-H transfer panels
    # (transfer-onset box with its local close-up, x = ONSET_COLUMNS).  Unit
    # cell, 0 ps box, and late box keep their pixels and scale; the AX12/BX6
    # legend is re-centered over the narrower canvas.  No resampling or crop.
    lx0, ly0, lx1, ly1 = LEGEND_BOX
    legend = src[ly0:ly1, lx0:lx1].copy()
    body = src.copy()
    body[ly0:ly1, lx0:lx1] = 255
    c0, c1 = ONSET_COLUMNS
    if (body[200:, c0 - 100:c0] < 235).any() or (body[200:, c1 - 200:c1] < 235).any():
        raise SystemExit("onset-column gutters are not blank; re-measure ONSET_COLUMNS")
    canvas = np.concatenate([body[:, :c0], body[:, c1:]], axis=1)
    lx = (canvas.shape[1] - legend.shape[1]) // 2
    canvas[ly0:ly1, lx:lx + legend.shape[1]] = np.minimum(canvas[ly0:ly1, lx:lx + legend.shape[1]], legend)
    args.main_out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(args.main_out, dpi=(DPI, DPI))
    receipt = {
        "schema": "pap-h2.main-structures/v1", "source": str(args.source.relative_to(ROOT)),
        "source_sha256": sha(args.source),
        "outputs": {str(p.relative_to(ROOT)): sha(p) for p in (args.si_out, args.main_out)},
        "operations": ["DAP-2 space-group label re-typeset as Pa(3-bar) at 8 pt",
                       "main: composite minus the transfer-onset box and N-H close-up (x 2325-3740); legend re-centered; no resampling or crop"],
        "main_width_mm": canvas.shape[1] / DPI * 25.4,
    }
    (args.main_out.parent / "main-structures.manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
