#!/usr/bin/env python3
"""Render Figure S20 structure panels by compositing two MatterVis layers.

A single MatterVis call cannot express "one molecule highlighted, everything else pale
wireframe" reliably: the selector cascade that hid all atoms did not restore the
highlighted molecule, which produced panels that were either all wireframe or full of
stray points from the K support net.

The panels are therefore built from two renders that share one camera:

* **background** - the whole cell, K atoms hidden, every bond drawn as a pale wireframe;
* **foreground** - only the reacting molecule(s) written to their own file, drawn as
  ball-and-stick.

Both use the same explicit ``--camera-axis c``, ``--camera-up``, ``--camera-target`` and
``--ortho-scale``, so the foreground lands exactly on its background position. The
foreground render is pasted over the background by taking its non-white pixels.

Molecule membership is a covalent radius-sum graph with K excluded: a K-O contact is a
support contact and must not merge the whole K-perchlorate net into one molecule, or the
highlighted selection stops identifying the reactive species.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
from datetime import datetime, timezone

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.io import read as ase_read
from ase.io import write as ase_write
from PIL import Image

CELL = np.array([9.7513254, 14.9251924, 21.2135428])
MATVIS = "/root/miniconda3/bin/mat-vis"
CANVAS = (1500, 1150)

# tag, scan (relative to work root), frame indices, labels, foreground atom indices
SERIES = [
    ("xi", "nh_xi_scan/nh-xi-o96.scan.extxyz",
     [0, 3, 7, 9, 10], ["xi -1.0", "xi -0.4", "xi +0.4", "xi +1.0", "xi +1.4"],
     [156, 172, 96], 2),
    ("cn_short", "cn_md/short/cn-short-md.scan.extxyz",
     [0, 2, 6], ["C2-N 1.53 A", "C2-N 1.90 A", "C2-N 2.70 A"], [129, 225], 1),
    ("cn_long", "cn_md/long/cn-long-md.scan.extxyz",
     [0, 6], ["C3-N 1.53 A", "C3-N 2.70 A"], [129, 201], 1),
]

CAMERA = {"axis": "c", "up": [0.0, 1.0, 0.0], "projection": "orthographic"}


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mic(v: np.ndarray) -> np.ndarray:
    return v - np.round(v / CELL) * CELL


def molecule_groups(atoms, scale: float = 1.25) -> list[list[int]]:
    """Covalent molecule groups, with K treated as a non-covalent support ion."""
    pos = atoms.get_positions()
    symbols = atoms.get_chemical_symbols()
    n = len(atoms)
    z = [atomic_numbers[s] for s in symbols]
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if "K" in (symbols[i], symbols[j]):
                continue
            d = float(np.linalg.norm(mic(pos[i] - pos[j])))
            if d <= scale * (covalent_radii[z[i]] + covalent_radii[z[j]]):
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: min(g))


def foreground_groups(atoms, selector: list[int]) -> list[list[int]]:
    """Molecules that contain any selector atom."""
    groups = molecule_groups(atoms)
    hits: list[list[int]] = []
    for target in selector:
        for group in groups:
            if target in group and group not in hits:
                hits.append(group)
                break
    return hits


def render(src: pathlib.Path, dst: pathlib.Path, extra: list[str]) -> dict:
    cmd = [MATVIS, "render", str(src), "-o", str(dst), "--backend", "cpu", "--json",
           "--orthogonal", "--background", "#FFFFFF", "--width", str(CANVAS[0]),
           "--height", str(CANVAS[1]), *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    result = {}
    for line in reversed(proc.stdout.strip().splitlines()):
        try:
            result = json.loads(line)
            break
        except Exception:                                                   # noqa: BLE001
            continue
    if proc.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        raise RuntimeError(f"{dst.name}: {proc.stderr[-800:] or proc.stdout[-800:]}")
    return result


def camera_from(result: dict) -> list[str]:
    """Reuse the exact camera of the background render for the foreground render.

    Re-fitting the camera on the reduced foreground atom set moves the molecule, so the
    foreground must inherit the background's projections verbatim instead of re-fitting.
    """
    cam = result.get("camera") or {}
    position, target = cam.get("position"), cam.get("target")
    up, scale = cam.get("up") or CAMERA["up"], cam.get("ortho_scale")
    if not position or not target or not scale:
        raise RuntimeError(f"background render gave no usable camera: {cam}")
    return ["--camera-position", *[f"{v:.6f}" for v in position],
            "--camera-target", *[f"{v:.6f}" for v in target],
            "--camera-up", *[f"{v:.6f}" for v in up],
            "--ortho-scale", f"{float(scale):.6f}"]


def cell_bounds(cell_png: pathlib.Path) -> tuple[int, int, int, int]:
    """Bounding box of the drawn cell, from a render that shows only the cell."""
    import numpy as np
    arr = np.array(Image.open(cell_png).convert("L"))
    mask = arr < 210
    ys, xs = np.where(mask)
    if not len(xs):
        raise RuntimeError(f"no cell lines found in {cell_png}")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def composite(background: pathlib.Path, foreground: pathlib.Path, out: pathlib.Path,
              crop: tuple[int, int, int, int] | None = None,
              margin: int = 12) -> None:
    """Paste the foreground over the background, optionally cropped to the cell box.

    Cropping to the cell removes the periodic bond lines that MatterVis draws just outside
    the lattice, which otherwise read as orphan sticks next to an otherwise clean panel.
    """
    bg = Image.open(background).convert("RGB")
    fg = Image.open(foreground).convert("RGB")
    if fg.size != bg.size:
        fg = fg.resize(bg.size, Image.Resampling.LANCZOS)
    canvas = np.array(bg)
    top = np.array(fg)
    mask = np.any(top < 245, axis=2)
    canvas[mask] = top[mask]
    image = Image.fromarray(canvas)
    if crop is not None:
        x0, y0, x1, y1 = crop
        image = image.crop((max(0, x0 - margin), max(0, y0 - margin),
                            min(image.width, x1 + margin), min(image.height, y1 + margin)))
    image.save(out, dpi=(600, 600))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=pathlib.Path,
                        default=pathlib.Path("_tmp/neb-reconstruct-20261122"))
    parser.add_argument("--output-dir", type=pathlib.Path,
                        default=pathlib.Path("_tmp/neb-reconstruct-20261122/review/structure_panels"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema": "pap-h2.structure-panels/v3",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "camera": {**CAMERA, "canvas_px": list(CANVAS)},
        "method": ("two MatterVis renders (background wireframe, foreground ball_stick) "
                   "composited under one shared camera"),
        "panels": [],
    }

    for tag, scan_rel, indices, labels, selector, expected_groups in SERIES:
        scan = args.work_root / scan_rel
        frames = ase_read(str(scan), index=":")
        first_pos = frames[indices[0]].get_positions()
        target = np.mean([first_pos[i] for i in selector], axis=0)
        ortho = 9.6 if tag == "xi" else 10.4
        cam = ["--view", "unit_cell", "--camera-axis", "c", "--camera-up", "0", "1", "0",
               "--camera-target", f"{target[0]:.4f}", f"{target[1]:.4f}", f"{target[2]:.4f}",
               "--ortho-scale", f"{ortho:.2f}"]

        for idx, label in zip(indices, labels):
            frame = frames[idx]
            groups = foreground_groups(frame, selector)
            fg_idx = sorted(i for group in groups for i in group)
            symbols = [frame.get_chemical_symbols()[i] for i in fg_idx]
            if "K" in symbols:
                raise SystemExit(f"{tag} frame {idx}: K leaked into the foreground")
            if len(groups) != expected_groups:
                raise SystemExit(
                    f"{tag} frame {idx}: {len(groups)} foreground molecules, "
                    f"expected {expected_groups}")

            bg_src = args.output_dir / f"{tag}_{idx:03d}_bg.extxyz"
            fg_src = args.output_dir / f"{tag}_{idx:03d}_fg.extxyz"
            bg_png = args.output_dir / f"{tag}_{idx:03d}_bg.png"
            fg_png = args.output_dir / f"{tag}_{idx:03d}_fg.png"
            cell_png = args.output_dir / f"{tag}_{idx:03d}_cell.png"
            out_png = args.output_dir / f"{tag}_{idx:03d}.png"

            ase_write(str(bg_src), frame, format="extxyz")
            ase_write(str(fg_src), frame[fg_idx], format="extxyz")

            bg_result = render(bg_src, bg_png, [
                "--style", "wireframe", "--show-hydrogen", "--show-cell",
                "--no-boundary-replicas",
                "--cell-color", "#666666", "--cell-width", "2",
                "--atom-scale", "0.30", "--bond-radius", "0.05",
                "--bond-group", "all", "color=#B8B8B8", "radius_scale=0.55",
                "--atom-group", "element:K", "visible=false",
                "--bond-group", "between:K,O", "visible=false", *cam,
            ])
            render(fg_src, fg_png, [
                "--style", "ball_stick", "--show-hydrogen", "--no-cell",
                "--no-boundary-replicas",
                "--atom-scale", "0.95", "--bond-radius", "0.16",
                *camera_from(bg_result),
            ])
            # A cell-only render gives the exact pixel box of the lattice, so the composite
            # can be cropped to it and no periodic bond line survives outside the cell.
            render(bg_src, cell_png, [
                "--style", "wireframe", "--show-cell", "--no-boundary-replicas",
                "--cell-color", "#666666", "--cell-width", "2",
                "--atom-group", "all", "visible=false",
                "--bond-group", "all", "visible=false",
                *camera_from(bg_result),
            ])
            composite(bg_png, fg_png, out_png, crop=cell_bounds(cell_png))

            print(f"{tag:9s} idx={idx:3d} {label:10s} fg_molecules={len(groups)} "
                  f"fg_atoms={len(fg_idx):3d} elements={sorted(set(symbols))}")
            manifest["panels"].append({
                "series": tag, "index": idx, "label": label,
                "source": str(scan), "background_xyz": str(bg_src),
                "foreground_xyz": str(fg_src), "image": str(out_png),
                "image_sha256": sha256(out_png), "n_atoms": len(frame),
                "foreground_molecules": len(groups), "foreground_atoms": len(fg_idx),
                "foreground_elements": sorted(set(symbols)),
            })

    path = args.output_dir / "structure_panels_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
