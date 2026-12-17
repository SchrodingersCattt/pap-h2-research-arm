#!/usr/bin/env python3
"""Render fixed-camera MatterVis source panels for init-decomp figures.

The camera vectors are declared in `plot_init_decomp.py` and are a figure
contract, not per-panel automatic framing choices. This keeps the maximum
ring/cage face toward the paper and makes all panels within an A-site family
comparable.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from plot_init_decomp import CAMERA_CONTRACT, QA_DIR, ROOT

BASE = ROOT / "runtime" / "init_decomp" / "species" / "opt"

PANELS = {
    "DAP": [
        ("DAP-2", "H2DABCO2p"),
        ("DAP-2", "H2DABCO2p_nh_rad"),
        ("DAP-2", "H2DABCO2p_ch_rad"),
    ],
    "PAP2": [
        ("PAP-2", "H2pz2p"),
        ("PAP-2", "H2pz2p_nh_rad"),
        ("PAP-2", "H2pz2p_ch_rad"),
    ],
    "PAPH2": [
        ("PAP-H2", "H2hpz2p"),
        ("PAP-H2", "H2hpz2p_nh_n1_rad"),
        ("PAP-H2", "H2hpz2p_nh_n2_rad"),
        ("PAP-H2", "H2hpz2p_ch_short_alpha_rad"),
        ("PAP-H2", "H2hpz2p_ch_long_alpha_rad"),
        ("PAP-H2", "H2hpz2p_ch_long_beta_rad"),
    ],
}


def render(prefix: str, material: str, species: str) -> dict:
    camera = CAMERA_CONTRACT[prefix]
    source = BASE / material / species / f"{species}.xyz"
    output = QA_DIR / f"_panel_{prefix}_{species}.png"
    command = [
        "mat-vis", "render", str(source), "-o", str(output),
        "--backend", "cpu", "--json", "--orthogonal",
        "--background", "#FFFFFF", "--style", "ball_stick",
        "--show-hydrogen", "--atom-scale", "0.4",
        "--view-direction", *(str(v) for v in camera["view_direction"]),
        "--camera-up", *(str(v) for v in camera["camera_up"]),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    if result.get("backend") != "cpu" or result.get("output", {}).get("path") != str(output):
        raise RuntimeError(f"Unexpected MatterVis result for {species}: {result}")
    return result


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for prefix, panels in PANELS.items():
        for material, species in panels:
            result = render(prefix, material, species)
            results.append({"prefix": prefix, "material": material, "species": species, "result": result})
            print(json.dumps({"prefix": prefix, "species": species, "output_sha256": result.get("output_sha256")}))
    (QA_DIR / "mattervis_render_results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
