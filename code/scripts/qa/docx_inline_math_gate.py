#!/usr/bin/env python3
"""Verify scientifically significant inline logarithms in the SI DOCX."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document

# Distinct prose anchors remain stable if figure numbers are changed.
EXPECTED = (
    ("Entries are slopes in", 1),
    ("Identified A-site reaction channels and apparent Arrhenius fits", 2),
    ("Residuals of five-temperature linear fits", 1),
)
LN_K = re.compile(r"\bln\s*k\b")


def check_document(path: Path) -> list[str]:
    document = Document(path)
    paragraphs = [paragraph.text for paragraph in document.paragraphs]
    errors = []
    for anchor, expected in EXPECTED:
        matches = [text for text in paragraphs if anchor in text]
        if len(matches) != 1:
            errors.append(f"expected exactly one paragraph containing {anchor!r}; found {len(matches)}")
            continue
        found = len(LN_K.findall(matches[0]))
        if found != expected:
            errors.append(f"{anchor!r}: found {found} ln k expression(s), expected {expected}")
    for anchor, symbol in (
        ("is its directed neighbor set", "𝒩"),
        ("Weighted aggregation over", "𝒩"),
        ("fixed Gaunt tensor", "𝒞"),
    ):
        matches = [text for text in paragraphs if anchor in text]
        if len(matches) != 1 or symbol not in matches[0]:
            errors.append(f"{anchor!r}: calligraphic {symbol} was not preserved")
            continue
        paragraph = next(p for p in document.paragraphs if anchor in p.text)
        symbol_runs = [run for run in paragraph.runs if symbol in run.text]
        if not symbol_runs or any(run.font.name != "Cambria Math" for run in symbol_runs):
            errors.append(f"{anchor!r}: {symbol} is not in an explicit math font")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docx", type=Path)
    args = parser.parse_args()
    errors = check_document(args.docx)
    if errors:
        print(f"FAIL {args.docx}:")
        for error in errors:
            print(" ", error)
        return 1
    print(f"PASS {args.docx}: inline logarithms and calligraphic symbols retained")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

