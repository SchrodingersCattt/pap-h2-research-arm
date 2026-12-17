#!/usr/bin/env python3
"""Render every frame of a constrained scan as a local site view with MatterVis.

Each frame is cut down to the covalent fragments near the reactive site (whole
molecules only, no periodic faces), then drawn with a camera that looks along the
normal of the plane spanned by the donor nitrogen, the transferring hydrogen and the
acceptor oxygen, with the donor-to-acceptor axis horizontal.  The same camera rule for
every frame keeps the eleven pictures directly comparable, which is what an inset or a
filmstrip needs.

    python render_scan_frames.py \
        --scan nh_md_transfer_scan/nh-md-transfer.scan.extxyz \
        --site-manifest screen/md/o112/endpoint_manifest.json \
        --output-dir review/scan_frames
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write

REPO = Path("/aisi-nas/researcher/personal/pap-h2")
MATVIS_PY = "/root/miniconda3/bin/python3"


def camera_for(cut: Path, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    atoms = read(str(cut), index=0)
    pos = atoms.get_positions()
    loc = meta["site_atoms_local_indices"]
    n = pos[loc["donor_nitrogen"]]
    h = pos[loc["transferred_hydrogen"]]
    o = pos[loc["acceptor_oxygen"]]
    axis = o - n
    axis = axis / np.linalg.norm(axis)
    normal = np.cross(axis, h - n)
    if np.linalg.norm(normal) < 1e-6:
        normal = np.cross(axis, np.array([0.0, 0.0, 1.0]))
    normal = normal / np.linalg.norm(normal)
    return normal, axis


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan", type=Path, required=True)
    p.add_argument("--site-manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--radius", type=float, default=7.0)
    p.add_argument("--only-site-fragments", action="store_true",
                   help="keep only the fragments that contain the reactive site, so every "
                        "frame shows the same molecules and the transfer stays legible")
    p.add_argument("--atom-scale", type=float, default=0.76)
    p.add_argument("--bond-radius", type=float, default=0.15)
    p.add_argument("--width", type=int, default=700)
    p.add_argument("--height", type=int, default=700)
    p.add_argument("--thumb", type=int, default=330)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames = read(str(args.scan), index=":")
    print(f"{len(frames)} frames in {args.scan}")

    pngs = []
    for i, fr in enumerate(frames):
        src = args.output_dir / f"frame_{i:02d}.extxyz"
        write(str(src), fr, format="extxyz")
        cut = args.output_dir / f"site_{i:02d}.extxyz"
        cut_site = args.output_dir / f"site_{i:02d}.site.json"
        step = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "products" / "build_site_view.py"),
             "--source", str(src), "--site-manifest", str(args.site_manifest),
             "--radius", str(args.radius), "--output", str(cut),
             *(["--only-site-fragments"] if args.only_site_fragments else [])],
            capture_output=True, text=True)
        if step.returncode:
            print(f"frame {i:02d}: site cut failed\n{step.stderr[-600:]}")
            continue
        meta = json.loads(cut_site.read_text(encoding="utf-8")) if cut_site.is_file() else None
        if meta is None:
            print(f"frame {i:02d}: no site json written; skipped")
            continue
        normal, up = camera_for(cut, meta)
        out = args.output_dir / f"frame_{i:02d}.png"
        cmd = [MATVIS_PY, "-m", "mat_viewer", "render", str(cut), "-o", str(out),
               "--backend", "cpu", "--orthogonal", "--no-cell", "--no-axes",
               "--background", "#FFFFFF", "--style", "ball_stick", "--show-hydrogen",
               "--atom-scale", str(args.atom_scale), "--bond-radius", str(args.bond_radius),
               "--view-direction", *(f"{v:.6f}" for v in normal),
               "--camera-up", *(f"{v:.6f}" for v in up),
               "--width", str(args.width), "--height", str(args.height), "--scale", "1"]
        render = subprocess.run(cmd, capture_output=True, text=True)
        if render.returncode or not out.is_file():
            print(f"frame {i:02d}: render failed\n{render.stderr[-600:]}")
            continue
        pngs.append((i, out, meta["n_atoms"]))
        print(f"frame {i:02d}: {meta['n_atoms']} atoms kept -> {out.name}")

    from PIL import Image, ImageDraw
    cols = 4
    rows = (len(pngs) + cols - 1) // cols
    t = args.thumb
    sheet = Image.new("RGB", (cols * (t + 6), rows * (t + 34)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (i, path, natoms) in enumerate(pngs):
        im = Image.open(path).convert("RGB").resize((t, t), Image.LANCZOS)
        x = (k % cols) * (t + 6)
        y = (k // cols) * (t + 34)
        sheet.paste(im, (x, y))
        draw.text((x + 4, y + t + 6), f"frame {i}  ({natoms} atoms)", fill="black")
    sheet_path = args.output_dir / "contact_sheet.png"
    sheet.save(sheet_path)
    print("contact sheet:", sheet_path, sheet.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
