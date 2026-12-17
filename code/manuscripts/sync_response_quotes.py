#!/usr/bin/env python3
"""Keep the quoted manuscript excerpts in the response letter verbatim.

Every ``*Manuscript changes.*`` line in the response letter names main-text
paragraph numbers and quotes the sentence that was changed.  The quotes drift as
soon as the manuscript is edited again, so this tool rebuilds them from the
current Markdown instead of trusting the hand-written text.

    python manuscripts/sync_response_quotes.py --check          # verify only
    python manuscripts/sync_response_quotes.py                  # rewrite mismatches

The submitted JPCL baseline is converted from its DOCX once and cached under
``_tmp``; it is used to report which paragraph changed, not to supply quotes,
because the quotes must match the current Markdown.
"""

from __future__ import annotations

import argparse
import difflib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAIN = (
    "manuscripts/drafts/02.introduction.md",
    "manuscripts/drafts/03.results-and-discussion.md",
    "manuscripts/drafts/04.conclusions.md",
    "manuscripts/drafts/06.supporting-information.md",
)
DEFAULT_LETTER = "manuscripts/drafts/response-letter-r1.md"
DEFAULT_BASELINE_DOCX = "manuscripts/docx_output/manuscript-jpcl.docx"
BASELINE_MD = "_tmp/response-quote-baseline.md"

QUOTE_RE = re.compile(r"\u201c(.+?)\u201d", re.DOTALL)
PARAGRAPH_RE = re.compile(r"paragraphs?\s+([0-9,\s\u2013and]*)", re.IGNORECASE)
SKIP_PREFIXES = ("#", "!", "|", "Figure ", "Table ")
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", nargs="*", default=list(DEFAULT_MAIN))
    parser.add_argument("--letter", default=DEFAULT_LETTER)
    parser.add_argument("--baseline-docx", default=DEFAULT_BASELINE_DOCX)
    parser.add_argument("--baseline-md", default=BASELINE_MD)
    parser.add_argument("--check", action="store_true", help="report mismatches without editing")
    parser.add_argument("--min-overlap", type=float, default=0.5)
    return parser.parse_args()


def main_paragraphs(paths: list[str]) -> list[str]:
    """Paragraphs numbered from the first Introduction paragraph, captions excluded."""

    paragraphs: list[str] = []
    for relative in paths:
        lines = (ROOT / relative).read_text(encoding="utf-8").splitlines()
        block: list[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                if block:
                    paragraphs.append(" ".join(block))
                    block = []
                continue
            if stripped.startswith(SKIP_PREFIXES):
                if block:
                    paragraphs.append(" ".join(block))
                    block = []
                continue
            block.append(stripped)
        if block:
            paragraphs.append(" ".join(block))
    return paragraphs


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def referenced_paragraphs(reference: str) -> list[int]:
    numbers: list[int] = []
    for match in PARAGRAPH_RE.finditer(reference):
        chunk = match.group(1)
        for piece in re.split(r",|\band\b", chunk):
            piece = piece.strip()
            if not piece:
                continue
            range_match = re.fullmatch(r"(\d+)\s*\u2013\s*(\d+)", piece)
            if range_match:
                start, end = int(range_match.group(1)), int(range_match.group(2))
                numbers.extend(range(start, end + 1))
            elif piece.isdigit():
                numbers.append(int(piece))
    return numbers


def letter_quotes(path: Path) -> list[dict]:
    entries = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if "*Manuscript changes.*" not in line:
            continue
        reference = " ".join(lines[index : index + 2])
        for quote in QUOTE_RE.findall(line):
            entries.append(
                {
                    "line": index + 1,
                    "reference": reference,
                    "quote": quote,
                    "paragraphs": referenced_paragraphs(reference),
                }
            )
    return entries


def best_sentence(quote: str, paragraphs: list[str], candidates: list[int]) -> tuple[str, float, int]:
    reference = quote.lower()
    best = ("", 0.0, 0)
    for number in candidates:
        if not 1 <= number <= len(paragraphs):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", paragraphs[number - 1]):
            sentence = sentence.strip()
            if len(sentence) < 40:
                continue
            ratio = difflib.SequenceMatcher(None, reference, sentence.lower()).ratio()
            if ratio > best[1] or (ratio == best[1] and best[0] and len(sentence) < len(best[0])):
                best = (sentence, ratio, number)
    return best


def baseline_paragraphs(path: Path, docx: Path) -> list[str]:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "manuscripts" / "md2docx.py"),
                "docx2md",
                str(ROOT / docx),
                "-o",
                str(path),
            ],
            check=True,
            cwd=ROOT,
        )
    text = path.read_text(encoding="utf-8")
    return [normalise(block) for block in re.split(r"\n\s*\n", text) if block.strip()]


def diff_hint(baseline: list[str], current: list[str], number: int, quote: str) -> str:
    tokens = set(TOKEN_RE.findall(quote.lower()))
    scored = [
        (len(tokens & set(TOKEN_RE.findall(paragraph.lower()))), index)
        for index, paragraph in enumerate(baseline)
    ]
    scored.sort(reverse=True)
    if not scored or scored[0][0] == 0:
        return "no baseline paragraph matches the quote"
    old = baseline[scored[0][1]]
    new = current[number - 1] if 1 <= number <= len(current) else ""
    matcher = difflib.SequenceMatcher(None, old.split(), new.split())
    changed = [
        " ".join(new.split()[i1:i2])
        for tag, _, _, i1, i2 in matcher.get_opcodes()
        if tag in ("replace", "insert") and i2 > i1
    ]
    return "changed wording: " + " / ".join(changed[:4]) if changed else "paragraph wording unchanged"


def main() -> int:
    args = parse_args()
    current = main_paragraphs(args.main)
    quotes = letter_quotes(ROOT / args.letter)
    if not quotes:
        raise SystemExit("no quoted manuscript excerpts found")

    letter_path = ROOT / args.letter
    text = letter_path.read_text(encoding="utf-8")
    failures = 0
    rewrites = 0
    for entry in quotes:
        quote = normalise(entry["quote"])
        if quote.lower() in normalise(" ".join(current)).lower():
            print(f"PASS line {entry['line']}: quote is verbatim")
            continue
        candidates = entry["paragraphs"] or list(range(1, len(current) + 1))
        sentence, overlap, number = best_sentence(entry["quote"], current, candidates)
        failures += 1
        print(f"FAIL line {entry['line']}: quote is not verbatim", file=sys.stderr)
        print(f"  quoted  : {quote[:160]}", file=sys.stderr)
        if args.check:
            print(f"  closest : {sentence[:160]} (paragraph {number}, overlap {overlap:.2f})", file=sys.stderr)
            continue
        if overlap < args.min_overlap:
            print(f"  no verbatim replacement above overlap {args.min_overlap:.2f}; left unchanged", file=sys.stderr)
            continue
        if sentence in text:
            print("  replacement already present elsewhere; left unchanged", file=sys.stderr)
            continue
        text = text.replace(entry["quote"], sentence, 1)
        rewrites += 1
        print(f"  rewrote from paragraph {number} (overlap {overlap:.2f})", file=sys.stderr)

    if rewrites:
        letter_path.write_text(text, encoding="utf-8")
        print(f"rewrote {rewrites} quoted excerpt(s) in {args.letter}")

    if args.check:
        if failures:
            try:
                baseline = baseline_paragraphs(ROOT / args.baseline_md, Path(args.baseline_docx))
            except Exception as exc:  # pandoc or the baseline DOCX may be unavailable
                print(f"  (baseline diff unavailable: {exc})", file=sys.stderr)
                baseline = []
            for entry in quotes:
                if normalise(entry["quote"]).lower() in normalise(" ".join(current)).lower():
                    continue
                for number in entry["paragraphs"][:1]:
                    if baseline:
                        print(f"  hint paragraph {number}: {diff_hint(baseline, current, number, entry['quote'])}", file=sys.stderr)
            print(f"FAIL: {failures} of {len(quotes)} quoted excerpts are not verbatim", file=sys.stderr)
            return 1
        print(f"PASS: all {len(quotes)} quoted excerpts are verbatim")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
