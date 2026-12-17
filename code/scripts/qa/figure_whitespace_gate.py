#!/usr/bin/env python3
"""Reject publication PNGs with excessive contiguous background margins."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image


EDGES = ("left", "right", "top", "bottom")


@dataclass(frozen=True)
class FigureWhitespaceResult:
    path: str
    width: int
    height: int
    content_bbox: tuple[int, int, int, int] | None
    margins_px: dict[str, int]
    margins_fraction: dict[str, float]
    insufficient_clearance_edges: list[str]
    excessive_margin_edges: list[str]
    failed_edges: list[str]
    passed: bool
    error: str | None = None


def _rgb_on_white(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    background.alpha_composite(rgba)
    return background.convert("RGB")


def content_bbox(image: Image.Image, background_threshold: int = 245) -> tuple[int, int, int, int] | None:
    """Return the bounding box of pixels darker than the background threshold."""
    rgb = _rgb_on_white(image)
    mask = rgb.point(lambda value: 255 if value < background_threshold else 0).convert("L")
    return mask.getbbox()


def inspect_figure(
    path: Path,
    *,
    min_clearance_px: int = 1,
    max_margin_fraction: float = 0.02,
    background_threshold: int = 245,
) -> FigureWhitespaceResult:
    try:
        with Image.open(path) as image:
            width, height = image.size
            bbox = content_bbox(image, background_threshold)
    except (FileNotFoundError, OSError) as exc:
        return FigureWhitespaceResult(
            path=str(path), width=0, height=0, content_bbox=None,
            margins_px={}, margins_fraction={},
            insufficient_clearance_edges=list(EDGES), excessive_margin_edges=[],
            failed_edges=list(EDGES),
            passed=False, error=str(exc),
        )

    if bbox is None:
        return FigureWhitespaceResult(
            path=str(path), width=width, height=height, content_bbox=None,
            margins_px={}, margins_fraction={},
            insufficient_clearance_edges=list(EDGES), excessive_margin_edges=[],
            failed_edges=list(EDGES),
            passed=False, error="no non-background pixels detected",
        )

    left, top, right, bottom = bbox
    margins_px = {
        "left": left,
        "right": width - right,
        "top": top,
        "bottom": height - bottom,
    }
    margins_fraction = {
        "left": margins_px["left"] / width,
        "right": margins_px["right"] / width,
        "top": margins_px["top"] / height,
        "bottom": margins_px["bottom"] / height,
    }
    insufficient_clearance_edges = [
        edge for edge in EDGES if margins_px[edge] < min_clearance_px
    ]
    excessive_margin_edges = [
        edge for edge in EDGES if margins_fraction[edge] > max_margin_fraction
    ]
    failed_edges = [
        edge
        for edge in EDGES
        if edge in insufficient_clearance_edges or edge in excessive_margin_edges
    ]
    return FigureWhitespaceResult(
        path=str(path), width=width, height=height, content_bbox=bbox,
        margins_px=margins_px, margins_fraction=margins_fraction,
        insufficient_clearance_edges=insufficient_clearance_edges,
        excessive_margin_edges=excessive_margin_edges,
        failed_edges=failed_edges, passed=not failed_edges,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--min-clearance-px", type=int, default=1)
    parser.add_argument("--max-margin-fraction", type=float, default=0.02)
    parser.add_argument("--background-threshold", type=int, default=245)
    parser.add_argument("--json-report", type=Path)
    args = parser.parse_args(argv)

    if args.min_clearance_px < 0:
        parser.error("--min-clearance-px must be non-negative")
    if not 0 <= args.max_margin_fraction < 1:
        parser.error("--max-margin-fraction must be in [0, 1)")
    if not 0 <= args.background_threshold <= 255:
        parser.error("--background-threshold must be in [0, 255]")

    results = [
        inspect_figure(
            path,
            min_clearance_px=args.min_clearance_px,
            max_margin_fraction=args.max_margin_fraction,
            background_threshold=args.background_threshold,
        )
        for path in args.files
    ]
    payload = {
        "schema_version": 1,
        "min_clearance_px": args.min_clearance_px,
        "max_margin_fraction": args.max_margin_fraction,
        "background_threshold": args.background_threshold,
        "checked": len(results),
        "failed": sum(not result.passed for result in results),
        "passed": all(result.passed for result in results),
        "results": [asdict(result) for result in results],
    }

    for result in results:
        if result.error:
            print(f"FAIL {result.path}: {result.error}")
            continue
        margins = ", ".join(
            f"{edge}={100 * result.margins_fraction[edge]:.2f}%"
            for edge in EDGES
        )
        status = "PASS" if result.passed else "FAIL"
        reasons = []
        if result.insufficient_clearance_edges:
            reasons.append(f"under minimum clearance: {', '.join(result.insufficient_clearance_edges)}")
        if result.excessive_margin_edges:
            reasons.append(f"over maximum margin: {', '.join(result.excessive_margin_edges)}")
        suffix = "" if result.passed else "; " + "; ".join(reasons)
        print(f"{status} {result.path}: {margins}{suffix}")
    print(f"SUMMARY checked={payload['checked']} failed={payload['failed']}")

    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())