#!/usr/bin/env python3
"""Animate per-material heating polyhedron metrics and shell collapse."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image

MATERIALS = ["DAP-2", "PAP-2", "PAP-H2", "PAP-H4"]
COLORS = {"A-X12": "#4A90C4", "B-X6": "#C97A50"}

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--temperature", type=int, default=1666)
    args = p.parse_args()
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 9})
    data = pd.read_csv(args.data)
    data = data[data["temperature_K"] == args.temperature].copy()
    data["A-X12 population fraction"] = data["eligible_fraction_mean"] * data["ax12_cn12_fraction_mean"]
    data["B-X6 population fraction"] = data["eligible_fraction_mean"] * data["bx6_cn6_fraction_mean"]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    frame_times = np.unique(np.concatenate([np.arange(0, 31, 1.0), np.arange(35, 101, 5.0)]))
    manifest = {"temperature_K": args.temperature, "frame_times_ps": frame_times.tolist(), "materials": {}}
    for material in MATERIALS:
        d = data[data["material"] == material].sort_values("time_ps")
        frames = []
        for current in frame_times:
            fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), dpi=110)
            for ax in axes:
                ax.axvline(current, color="#444444", ls=":", lw=0.9)
                ax.set_xlim(0, 100)
            shown = d[d["time_ps"] <= current]
            axes[0].plot(shown["time_ps"], shown["ax12_distortion_mean"], color=COLORS["A-X12"], lw=1.8, label="A-X12")
            axes[0].plot(shown["time_ps"], shown["bx6_distortion_mean"], color=COLORS["B-X6"], lw=1.8, label="B-X6")
            axes[0].set(xlabel="time (ps)", ylabel="radial distortion", title="Polyhedral distortion")
            axes[0].legend(frameon=False, loc="upper left")
            axes[1].plot(shown["time_ps"], shown["A-X12 population fraction"], color=COLORS["A-X12"], lw=1.8, label="A-X12")
            axes[1].plot(shown["time_ps"], shown["B-X6 population fraction"], color=COLORS["B-X6"], lw=1.8, label="B-X6")
            axes[1].set(xlabel="time (ps)", ylabel="complete-shell fraction", title="Population-level shell survival")
            axes[1].set_ylim(0, 1.05)
            axes[1].legend(frameon=False, loc="upper right")
            fig.suptitle(f"{material} heating polyhedra | {args.temperature} K | t = {current:g} ps", y=1.02, weight="bold")
            fig.tight_layout()
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            frames.append(Image.fromarray(rgba[:, :, :3]).convert("P", palette=Image.Palette.ADAPTIVE))
            plt.close(fig)
        path = out / f"{material.replace('-', '_')}_polyhedra.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=140, loop=0, optimize=False)
        manifest["materials"][material] = {"output": str(path), "frames": len(frames), "bytes": path.stat().st_size}
    (out / "animation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
