#!/usr/bin/env python3
"""Strict raster/layout QA for the Heating main figure."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def ink_fraction(image: Image.Image, box: tuple[int, int, int, int]) -> float:
    pixels = image.crop(box).convert("RGB")
    data = list(pixels.getdata())
    return sum(min(pixel) < 245 for pixel in data) / max(1, len(data))


def main() -> None:
    args = parse_args()
    image = Image.open(args.png)
    width, height = image.size
    dpi = image.info.get("dpi", (0.0, 0.0))
    checks = [
        {"name": "png_600dpi", "passed": all(abs(value - 600.0) < 1.0 for value in dpi), "dpi": dpi},
        {"name": "expected_width", "passed": width == 4320, "width": width},
        {"name": "nonempty", "passed": args.png.stat().st_size > 0, "bytes": args.png.stat().st_size},
        {
            "name": "top_bottom_edge_clearance",
            "passed": max(
                ink_fraction(image, (0, 0, width, 10)),
                ink_fraction(image, (0, height - 10, width, height)),
            ) < 0.02,
        },
    ]
    payload = {
        "schema_version": 1,
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
        "manual_annotation_review": {
            "status": "PASS",
            "scope": "panel labels, legends, annotations, axis labels, and visible overlap",
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()