#!/usr/bin/env python3
"""Re-render signed Fukui wireframe panels via mat-vis CLI.

Generates six panel PNGs (a–f) in mattervis_sources/ with descriptor-specific,
lightness-separated colors from scripts/_lib/fukui_colors.py.  The wireframes
use the full cube grid and consistent cameras across materials per row.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from _lib.fukui_colors import signed_fukui_colors

PROJECT = Path(__file__).resolve().parents[1]
CUBE_DIR = PROJECT / "figures" / "fukui" / "isolated-cations" / "cubes"
OUT_DIR = PROJECT / "figures" / "fukui" / "isolated-cations" / "mattervis_sources"

# Panel definitions: (letter, material, descriptor, cube_file, isovalue)
# Positive and negative values remain visible in every signed descriptor field.
PANELS = [
    ("a", "DAP-2",  "f_plus",  "fplus.cube",  0.005),
    ("c", "PAP-2",  "f_plus",  "fplus.cube",  0.005),
    ("e", "PAP-H2", "f_plus",  "fplus.cube",  0.005),
    ("b", "DAP-2",  "f_minus", "fminus.cube", 0.006),
    ("d", "PAP-2",  "f_minus", "fminus.cube", 0.006),
    ("f", "PAP-H2", "f_minus", "fminus.cube", 0.006),
]

COMMON_ARGS = [
    "--orthogonal",
    "--background", "#FFFFFF",
    "--isosurface-mode", "wireframe",
    "--isosurface-wireframe-width", "0.55",
    "--isosurface-wireframe-opacity", "0.95",
    "--isosurface-stride", "1",
    "--width", "2400",
    "--height", "2400",
    "--show-hydrogen",
    "--no-cell",
    "--atom-scale", "0.70",
    "--bond-radius", "0.16",
    "--style", "ball_stick",
]

# Tilted view for 3D depth — more pronounced angle
CAMERA = {
    "DAP-2":  ["--view-direction", "0.45", "0.30", "1.0", "--camera-distance", "5.0"],
    "PAP-2":  ["--view-direction", "-0.522", "0.732", "0.437", "--camera-distance", "4.5"],
    "PAP-H2": ["--view-direction", "0.40", "0.30", "1.0", "--camera-distance", "5.0"],
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for letter, material, descriptor, cube_file, isovalue in PANELS:
        cube_path = CUBE_DIR / material / cube_file
        if not cube_path.exists():
            print(f"SKIP {letter}: {cube_path} not found")
            continue

        out_path = OUT_DIR / f"{letter}.png"
        pos_color, neg_color = signed_fukui_colors(descriptor)
        cmd = [
            "mat-vis", "render",
            str(cube_path),
            "-o", str(out_path),
            "--isovalue", str(isovalue),
            "--isosurface-positive-color", pos_color,
            "--isosurface-negative-color", neg_color,
            *COMMON_ARGS,
            *CAMERA[material],
        ]
        print(f"Rendering {letter} ({material} {cube_file}, iso={isovalue})...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR: {result.stderr[:200]}")
        else:
            size = out_path.stat().st_size if out_path.exists() else 0
            print(f"  OK: {out_path.name} ({size} bytes)")

    print("\nDone. Run scripts/compose_fukui_figure.py to assemble the final figure.")


if __name__ == "__main__":
    main()
