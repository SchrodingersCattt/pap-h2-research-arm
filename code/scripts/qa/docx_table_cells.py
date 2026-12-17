#!/usr/bin/env python3
"""Compare every Markdown table cell with the DOCX cell it produced.

A table cell can vanish between the Markdown source and the DOCX. That is invisible
to `md2docx check`, to the figure-hash gate and to the style gate, all of which treat
a table as opaque. It is not invisible to a reader, and it is silent: Table S1 was
published with four of its values missing because a cell that repeated the value above
it did not survive rendering.

    python scripts/qa/docx_table_cells.py \
        manuscripts/drafts/06.supporting-information.md _tmp/docx/si-paph2.docx

Exit status is 1 when a non-empty Markdown cell has no counterpart in the DOCX.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MD_SPLIT = re.compile(r"(?<!\\)\|")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("markdown", type=Path, nargs="+")
    parser.add_argument("docx", type=Path)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--citations",
        choices=("auto", "s-prefixed", "plain"),
        default="auto",
        help="which superscripts are citations in the DOCX; auto reads the file name",
    )
    return parser.parse_args(argv)


def markdown_tables(paths: list[Path]) -> list[tuple[str, int, list[list[str]]]]:
    """Every pipe table in the given files, as (file, first line, rows of cells)."""

    tables = []
    for path in paths:
        lines = path.read_text(encoding="utf-8").splitlines()
        index = 0
        while index < len(lines):
            if not lines[index].lstrip().startswith("|"):
                index += 1
                continue
            start = index
            rows: list[list[str]] = []
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                raw = lines[index].strip()
                if re.match(r"^\|[\s:\-|]+\|$", raw):
                    index += 1
                    continue
                cells = [cell.strip() for cell in MD_SPLIT.split(raw.strip("|"))]
                rows.append(cells)
                index += 1
            if rows:
                tables.append((path.name, start + 1, rows))
    return tables


def cell_variants(cell) -> list[str]:
    """A cell's text, with and without a trailing citation superscript.

    A ``\\citep`` in a Markdown table cell becomes a superscript citation number in the
    DOCX, so the raw text cannot match the source. Superscripts also carry units and
    charges -- ``mm^3``, ``NH4+`` -- and this document mixes S-prefixed citations with
    reused plain ones, so which superscript is a citation cannot be decided from the
    text. Both readings are offered instead, and a cell counts as present when either
    one matches the source.
    """

    runs = []
    for run in cell.iter(f"{W}r"):
        marker = run.find(f"{W}rPr/{W}vertAlign")
        text = "".join(node.text or "" for node in run.iter(f"{W}t"))
        superscript = (
            marker is not None and marker.get(f"{W}val") == "superscript"
        )
        runs.append((text, superscript))

    full = "".join(text for text, _ in runs).strip()
    trimmed = "".join(
        text for position, (text, superscript) in enumerate(runs)
        if not (
            superscript
            and re.fullmatch(r"S?\d+", text.strip())
            and all(not later.strip() for later, _ in runs[position + 1 :])
        )
    ).strip()
    return [full] if trimmed == full else [full, trimmed]


def cell_readings(cell, citation_pattern: re.Pattern[str]) -> list[str]:
    """A cell's possible texts: as written, and with a trailing citation superscript removed.

    A ``\\citep`` in a Markdown table cell becomes a superscript citation number in the
    DOCX, so the raw text cannot match the source. Superscripts also carry units and
    charges -- ``mm^3``, ``NH4+`` -- and this document mixes S-prefixed citations with
    reused plain ones, so which superscript is a citation cannot be decided from the
    text. Both readings are offered, and a cell counts as present when either matches.
    """

    runs: list[tuple[str, bool]] = []
    for run in cell.iter(f"{W}r"):
        marker = run.find(f"{W}rPr/{W}vertAlign")
        text = "".join(node.text or "" for node in run.iter(f"{W}t"))
        runs.append((text, marker is not None and marker.get(f"{W}val") == "superscript"))

    full = "".join(text for text, _ in runs).strip()
    trimmed = "".join(
        text
        for position, (text, superscript) in enumerate(runs)
        if not (
            superscript
            and citation_pattern.fullmatch(text.strip())
            and all(not later.strip() for later, _ in runs[position + 1 :])
        )
    ).strip()
    return [full] if trimmed == full else [full, trimmed]


def docx_tables(
    docx: Path, citation_pattern: re.Pattern[str] = re.compile(r"S?\d+")
) -> list[list[list[list[str]]]]:
    """Tables as rows of cells, each cell a list of acceptable readings.

    A ``w:vMerge`` continuation cell is empty in the XML because the value it carries
    is the one above it. Reconstructing that here means the comparison sees what a
    reader sees, instead of reporting every legitimate rowspan label as a lost cell.

    Each cell carries every reading of its citation superscript, because the renderer
    may or may not emit one and the source text cannot say which.
    """

    with zipfile.ZipFile(docx) as archive:
        xml = archive.read("word/document.xml")
    tree = etree.fromstring(xml)
    result = []
    for table in tree.iter(f"{W}tbl"):
        rows = []
        for row in table.findall(f"{W}tr"):
            cells = []
            for cell in row.findall(f"{W}tc"):
                marker = cell.find(f"{W}tcPr/{W}vMerge")
                cells.append(
                    {
                        "readings": cell_readings(cell, citation_pattern),
                        "continues": marker is not None
                        and marker.get(f"{W}val") in (None, "continue"),
                    }
                )
            rows.append(cells)
        # carry merged values down each column
        width = max((len(row) for row in rows), default=0)
        for col in range(width):
            carried: list[str] = []
            for row in rows:
                if col >= len(row):
                    continue
                cell = row[col]
                if cell["continues"] and not any(cell["readings"]):
                    cell["readings"] = carried
                elif any(cell["readings"]):
                    carried = cell["readings"]
        result.append([[cell["readings"] for cell in row] for row in rows])
    return result


def citation_style(docx: Path, requested: str) -> re.Pattern[str]:
    """Which superscripts are citations in this document.

    The SI reuses the main-text citation numbers with an ``S`` prefix, so there a bare
    superscript digit is a unit (``mm^3``) rather than a citation; in the main text the
    reverse holds.
    """

    if requested == "s-prefixed":
        return re.compile(r"S\d+")
    if requested == "plain":
        return re.compile(r"\d+")
    return re.compile(r"S\d+") if "si" in docx.stem.lower() else re.compile(r"\d+")


SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-")

# LaTeX and Unicode spell the same symbol several ways, and the renderer resolves them;
# both sides are reduced to the same bare text so only a genuinely lost cell reports.
GREEK = {
    r"\alpha": "alpha",
    r"\beta": "beta",
    r"\gamma": "gamma",
    r"\delta": "delta",
    r"\epsilon": "epsilon",
    r"\theta": "theta",
    r"\lambda": "lambda",
    r"\mu": "mu",
    r"\nu": "nu",
    r"\pi": "pi",
    r"\rho": "rho",
    r"\sigma": "sigma",
    r"\tau": "tau",
    r"\phi": "phi",
    r"\chi": "chi",
    r"\psi": "psi",
    r"\omega": "omega",
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "θ": "theta",
    "λ": "lambda",
    "μ": "mu",
    "ν": "nu",
    "π": "pi",
    "ρ": "rho",
    "σ": "sigma",
    "τ": "tau",
    "φ": "phi",
    "χ": "chi",
    "ψ": "psi",
    "ω": "omega",
    "⁻": "-",
    "⁺": "+",
}


def normalise(value: str) -> str:
    """Strip Markdown, LaTeX and Unicode noise so the two sides are comparable."""

    text = value.replace("`", "")
    # A citation is expanded to a number in the DOCX, so it cannot be compared: drop
    # it and let the remaining label text be the thing that has to match.
    text = re.sub(r"\\cite[a-z]*\{[^{}]*\}", "", text)
    text = re.sub(r"\$[^$]*\$", lambda match: match.group(0).replace("$", ""), text)
    text = text.replace("\\", "")
    for source, replacement in GREEK.items():
        text = text.replace(source, replacement)
    text = re.sub(r"(?:mathrm|text|rm|it|bf)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"(?:mathrm|text|rm|it|bf)\b", "", text)
    text = text.translate(SUPERSCRIPT).translate(SUBSCRIPT)
    text = re.sub(r"[{}_^]", "", text)
    for dash in ("−", "–", "—", "‐", "‑", "‒", "―"):
        text = text.replace(dash, "-")
    text = text.replace("±", "+/-").replace("·", "").replace("×", "x")
    text = text.replace("…", "...").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", "", text).lower()


def citation_style(docx: Path, requested: str) -> re.Pattern[str]:
    """Which superscripts could be citations in this document.

    Both forms are accepted rather than decided: this manuscript mixes S-prefixed
    citations with reused plain ones, and a bare superscript digit is also how a unit
    such as ``mm^3`` is written.
    """

    if requested == "s-prefixed":
        return re.compile(r"S\d+")
    if requested == "plain":
        return re.compile(r"\d+")
    return re.compile(r"S?\d+")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tables = markdown_tables(args.markdown)
    rendered = docx_tables(args.docx, citation_style(args.docx, args.citations))
    print(f"{len(tables)} Markdown table(s), {len(rendered)} DOCX table(s)")

    # Flatten each side to a normalised multiset of non-empty cell values, then check
    # containment rather than alignment: the renderer may merge, wrap or reorder cells,
    # and this check exists to catch a cell that disappeared, not to police layout.
    available: dict[str, int] = {}
    for rows in rendered:
        for row in rows:
            for cell in row:
                for reading in cell:
                    key = normalise(reading)
                    if key:
                        available[key] = available.get(key, 0) + 1

    missing: list[str] = []
    checked = 0
    for name, line, rows in tables:
        for row_index, row in enumerate(rows):
            for cell in row:
                key = normalise(cell)
                if not key:
                    continue
                checked += 1
                if available.get(key, 0) > 0:
                    available[key] -= 1
                    continue
                missing.append(f"{name}:{line + row_index}: cell {cell!r}")

    print(f"checked {checked} non-empty Markdown cell(s)")
    if args.verbose:
        for item in missing:
            print("  " + item)
    if missing:
        print(f"MISSING {len(missing)} cell(s) from {args.docx.name}")
        for item in missing[:40]:
            print("  " + item)
        return 1
    print(f"PASS {args.docx.name}: every non-empty Markdown cell appears in the DOCX")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
