#!/usr/bin/env python3
"""Render small, hash-bound CVD previews of a delivered source-residence PNG."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1400)
    args = parser.parse_args()
    if args.width < 200:
        raise ValueError("preview width must be at least 200 px")
    from colorspacious import cspace_convert  # optional palette-QA dependency

    source = args.input.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        height = round(image.height * args.width / image.width)
        rgb = np.asarray(image.convert("RGB").resize((args.width, height), Image.Resampling.LANCZOS)) / 255
    normal_output = args.output_dir / "source_residence_normal.png"
    Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(normal_output)
    outputs = [{"path": normal_output.name, "sha256": sha256(normal_output)}]
    for name, kind in (("deutan", "deuteranomaly"), ("protan", "protanomaly"),
                       ("tritan", "tritanomaly")):
        simulated = np.clip(cspace_convert(
            rgb, {"name": "sRGB1+CVD", "cvd_type": kind, "severity": 100}, "sRGB1"
        ), 0, 1)
        output = args.output_dir / f"source_residence_{name}.png"
        Image.fromarray(np.rint(simulated * 255).astype(np.uint8)).save(output)
        outputs.append({"path": output.name, "sha256": sha256(output)})
    report = {
        "schema": "pap-h2.source-residence-cvd-preview/v1",
        "input": {"path": str(source), "sha256": sha256(source)},
        "preview_width_px": args.width,
        "severity": 100,
        "limitations": "Simulated full-deficiency previews; use labels and positions because species colors are not uniquely distinguishable under every vision condition. Water/hydronium and OH use different shades of the same hue. Explicitly selected minor groups contribute to other products, not discarded mass.",
        "outputs": outputs,
    }
    (args.output_dir / "cvd_preview_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
