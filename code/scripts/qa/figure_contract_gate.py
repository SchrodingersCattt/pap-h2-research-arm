#!/usr/bin/env python3
"""Validate manuscript figure export formats and the author-specified JPCL style."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image
from pypdf import PdfReader

WIDTH_PT = 210.0 * 72.0 / 25.4
WIDTH_TOLERANCE_PT = 0.3
# Figures the authors asked to export at a non-default physical width, in mm.
# Every other figure keeps the 210 mm project canvas.
WIDTH_MM_OVERRIDES = {
    "si_low_temperature_check": 105.0,
}
SIZE_RE = re.compile(r"^\s*([0-9.]+)(px|pt)\s*$")
STYLE_RE = re.compile(r"(?:^|;)\s*([\w-]+)\s*:\s*([^;]+)")


def expected_width(png: Path) -> tuple[float, float]:
    """Return the contracted (millimetres, points) width for one figure."""
    width_mm = WIDTH_MM_OVERRIDES.get(png.stem, 210.0)
    return width_mm, width_mm * 72.0 / 25.4


def _style(element: ET.Element) -> dict[str, str]:
    result = {key: value.strip() for key, value in STYLE_RE.findall(element.get("style", ""))}
    for key in ("font-size", "font-family"):
        if key in element.attrib:
            result[key] = element.attrib[key]
    return result


def _pdf_fonts(page) -> list[tuple[str, bool]]:
    resources = page.get("/Resources")
    if not resources:
        return []
    fonts = resources.get_object().get("/Font")
    if not fonts:
        return []
    found = []
    for ref in fonts.get_object().values():
        font = ref.get_object()
        name = str(font.get("/BaseFont", ""))
        descriptor = font.get("/FontDescriptor")
        descendants = font.get("/DescendantFonts")
        if descriptor is None and descendants:
            descendant = descendants.get_object()[0].get_object()
            descriptor = descendant.get("/FontDescriptor")
        descriptor = descriptor.get_object() if descriptor else {}
        embedded = any(k in descriptor for k in ("/FontFile", "/FontFile2", "/FontFile3"))
        found.append((name, embedded))
    return found


def check_figure(png: Path) -> list[str]:
    """Return independent, user-readable export violations for one PNG stem."""
    errors = []
    width_mm, width_pt = expected_width(png)
    pdf, svg = png.with_suffix(".pdf"), png.with_suffix(".svg")
    for path in (png, pdf, svg):
        if not path.is_file():
            errors.append(f"missing {path}")
    if errors:
        return errors

    try:
        with Image.open(png) as img:
            dpi = img.info.get("dpi", ())
            if len(dpi) != 2 or any(abs(v - 600.0) > 0.5 for v in dpi):
                errors.append(f"PNG resolution is {dpi}, expected 600 dpi")
            if abs(img.width / 600.0 * 72.0 - width_pt) > WIDTH_TOLERANCE_PT:
                errors.append(f"PNG width is {img.width} px, expected {width_mm:g} mm at 600 dpi")
    except Exception as exc:
        errors.append(f"cannot read PNG: {exc}")

    try:
        reader = PdfReader(str(pdf))
        if len(reader.pages) != 1:
            errors.append(f"PDF contains {len(reader.pages)} pages, expected one")
        page = reader.pages[0]
        width = float(page.mediabox.width)
        if abs(width - width_pt) > WIDTH_TOLERANCE_PT:
            errors.append(f"PDF width is {width:.3f} pt, expected {width_pt:.3f} pt ({width_mm:g} mm)")
        fonts = _pdf_fonts(page)
        if not fonts:
            errors.append("PDF has no inspectable text fonts")
        for name, embedded in fonts:
            if "Arial" not in name:
                errors.append(f"PDF contains non-Arial font {name}")
            if not embedded:
                errors.append(f"PDF font is not embedded: {name}")
    except Exception as exc:
        errors.append(f"cannot inspect PDF: {exc}")

    digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (png, pdf, svg)]
    manifests = list(png.parent.glob("*manifest*.json"))
    if not any(all(digest in manifest.read_text(encoding="utf-8", errors="replace") for digest in digests)
               for manifest in manifests):
        errors.append("no figure manifest records the current PNG, PDF, and SVG SHA-256 hashes")

    try:
        root = ET.parse(svg).getroot()
        match = SIZE_RE.fullmatch(root.get("width", ""))
        viewbox = root.get("viewBox", "").split()
        if not match or match.group(2) != "pt" or len(viewbox) != 4:
            errors.append("SVG must declare point width and four-value viewBox")
        else:
            width = float(match.group(1))
            view_width = float(viewbox[2])
            if abs(width - width_pt) > WIDTH_TOLERANCE_PT:
                errors.append(f"SVG width is {width:.3f} pt, expected {width_pt:.3f} pt ({width_mm:g} mm)")
            if abs(width - view_width) > 0.1:
                errors.append("SVG viewBox changes the physical font scale")
        text_nodes = [e for e in root.iter() if e.tag.split("}")[-1] == "text"]
        if not text_nodes:
            errors.append("SVG has no inspectable text objects")
        font_sizes = 0
        parents = {child: parent for parent in root.iter() for child in parent}
        for text_node in text_nodes:
            parent = text_node
            while parent is not None:
                transform = parent.get("transform", "")
                if re.search(r"\b(?:scale|matrix)\s*\(", transform):
                    errors.append("SVG text has an unverified scaling transform")
                    break
                parent = parents.get(parent)
            descendants = list(text_node.iter())
            styles = [_style(e) for e in descendants]
            has_base = any(
                (m := SIZE_RE.fullmatch(st.get("font-size", ""))) and abs(float(m.group(1)) - 10.0) < 0.01
                for st in styles
            )
            if not has_base:
                errors.append("SVG text object has no explicit 10 pt base text")
            if not any("font-family" in st for st in styles):
                errors.append("SVG text object has no explicit font family")
            for element, st in zip(descendants, styles):
                family = st.get("font-family")
                if family and not re.match(r"""^['"]?Arial(?:['", ]|$)""", family, re.I):
                    errors.append(f"SVG contains non-Arial font family {family}")
                raw_size = st.get("font-size")
                if not raw_size:
                    continue
                font_sizes += 1
                m = SIZE_RE.fullmatch(raw_size)
                if not m:
                    errors.append(f"SVG has unsupported font size {raw_size}")
                    continue
                value = float(m.group(1))
                is_math_script = element is not text_node and abs(value - 7.0) < 0.01 and has_base
                if abs(value - 10.0) >= 0.01 and not is_math_script:
                    errors.append(f"SVG text size {raw_size} is not 10 pt or a 7 pt mathematical script")
        if not font_sizes:
            errors.append("SVG contains no explicit font sizes")
    except Exception as exc:
        errors.append(f"cannot inspect SVG: {exc}")
    return list(dict.fromkeys(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="+", type=Path, help="PNG paths, with matching PDF and SVG")
    args = parser.parse_args()
    failures = 0
    for png in args.figures:
        errors = check_figure(png)
        if errors:
            failures += 1
            print(f"FAIL {png}")
            for error in errors:
                print(f"  {error}")
        else:
            width_mm_pass = expected_width(png)[0]
            print(f"PASS {png}: {width_mm_pass:g} mm, 600 dpi, embedded Arial, 10 pt text and output hashes")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

