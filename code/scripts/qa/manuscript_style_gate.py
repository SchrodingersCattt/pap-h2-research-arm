#!/usr/bin/env python3
"""Low-false-positive style gate for Markdown manuscript sources.

The gate checks lexical and typographic rules that can be located reliably.
A committed count baseline makes the gate a ratchet: existing debt may
decrease, but a change may not add debt.
First-use definitions of the controlled-series material labels are strict
requirements and cannot be grandfathered by that count baseline.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


UNIT_PARTS = {
    "A",
    "C",
    "K",
    "Pa",
    "W",
    "atom",
    "atoms",
    "cm",
    "eV",
    "g",
    "h",
    "kg",
    "km",
    "m",
    "min",
    "mol",
    "nm",
    "ppm",
    "s",
}
ACRONYM_EXEMPTIONS = {
    "ACS",
    "AI",
    "API",
    "JACS",
    "CSD",
    "DOI",
    "FT-IR",
    "GPU",
    "LAMMPS",
    "NETZSCH",
    "ORCA",
    "OZM",
    "PDF",
    "QAFLOD",
    "RORWON",
    "TA",
    "URL",
    "XENFEE",
}
ACRONYM_SINGLE_USE_EXEMPTIONS = {"ADCH"}
# These are the active controlled-series compounds. Reserved exploration
# labels (such as PAP-H4 in the SI conditions table) are outside this check.
REQUIRED_MATERIAL_LABELS = {"DAP-2", "PAP-2", "PAP-H2"}
STRICT_RULES = {"MATERIAL_FIRST_USE"}
_MATERIAL_LABEL_PATTERN = r"[A-Z]{2,8}-(?:[A-Z]{1,2})?\d+"
_MATERIAL_LABEL_RE = re.compile(
    rf"(?<![\w-]){_MATERIAL_LABEL_PATTERN}(?![\w-])"
)
_MATERIAL_NAMING_RE = re.compile(
    r"(?i:\b(?:denoted|designated|abbreviated|defined|identified)(?:\s+(?:as|by))?"
    r"|\b(?:called|named|termed|labeled|known\s+as|referred\s+to\s+as))\s+"
    rf"(?P<labels>{_MATERIAL_LABEL_PATTERN}"
    rf"(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+){_MATERIAL_LABEL_PATTERN})*)"
    r"(?![\w-])"
)
HYPE_PATTERNS = (
    r"\bgroundbreaking\b",
    r"\brevolutionary\b",
    r"\btransformative\b",
    r"\bunprecedented\b",
    r"\bsynergized\b",
    r"赋能",
    r"解锁",
    r"抓手",
    r"杀手级",
    r"水到渠成",
)
DEFENSIVE_CONTRAST_PATTERN = re.compile(
    r"\bnot only\b.{0,180}\bbut also\b"
    r"|\brather than\b"
    r"|\bnot\b.{0,120}\b(?:but|rather)\b"
    r"|\b(?:does|did)\s+not\s+"
    r"(?:mean|imply|establish|represent|prove|validate|show|claim)\b",
    flags=re.IGNORECASE,
)
DO_NOT_PATTERN = re.compile(r"\bdo\s+not\b", flags=re.IGNORECASE)
ORPHAN_REFERENCE_PATTERN = re.compile(
    r"^(?:"
    r"(?:see|refer to)\s+(?:fig(?:ure)?s?\.?|tables?)\s+"
    r"|(?:fig(?:ure)?s?\.?|tables?)\s+S?\d+(?:\s*(?:–|—|--|-)\s*S?\d+)?\s+"
    r"(?:is|are)\s+(?:shown|listed|provided|presented|given|included|available)\b"
    r"|[^.!?]{1,140}\b(?:is|are)\s+(?:shown|listed|provided|presented|given|included|available)\s+in\s+"
    r"(?:fig(?:ure)?s?\.?|tables?)\s+S?\d+"
    r"|(?:software|data|details|methods?|results?|analysis|provenance)\b[^.!?]{0,120}\b"
    r"(?:fig(?:ure)?s?\.?|tables?)\s+S?\d+"
    r")",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class Finding:
    rule: str
    line: int
    message: str
    excerpt: str


def _plain_lines(text: str) -> list[tuple[int, str]]:
    """Return approximate visible prose, discarding Markdown structure."""
    output: list[tuple[int, str]] = []
    in_code_fence = False
    in_html_comment = False

    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()

        if in_html_comment:
            if "-->" in stripped:
                in_html_comment = False
            continue
        if stripped.startswith("<!--"):
            if "-->" not in stripped:
                in_html_comment = True
            continue

        if stripped.startswith(("!", "！")) and not stripped.startswith("!["):
            continue
        if stripped.startswith("|") and stripped.endswith("|") and all(re.fullmatch(r"\s*:?-{3,}:?\s*", cell) for cell in stripped.strip("|").split("|")):
            continue

        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue

        line = raw
        # Remove image tags: ![alt](path)
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", line)
        # Remove inline links but keep link text: [text](url)
        line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r" \1 ", line)
        # Remove inline math
        line = re.sub(r"\$[^$]*\$", " ", line)
        # Drop inline HTML sub/superscript tags but keep their text, so BX<sub>6</sub>
        # is read like BX6 rather than as a bare acronym.
        line = re.sub(r"</?su[bp]>", "", line, flags=re.IGNORECASE)
        # Remove URLs
        line = re.sub(r"https?://\S+|doi:\s*\S+", " ", line, flags=re.IGNORECASE)
        # Remove citations: \citep{...} \cite{...}
        line = re.sub(r"\\cite\w*\{[^}]*\}", " ", line)
        # Remove Markdown heading markers
        line = re.sub(r"^#{1,6}\s+", "", line)
        # Remove bold/italic markers
        line = line.replace("**", "").replace("__", "")
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            output.append((number, line))
    return output


def _local_findings(lines: list[tuple[int, str]]) -> list[Finding]:
    findings: list[Finding] = []
    rules: tuple[tuple[str, str, str], ...] = (
        ("PUNCT_EM_DASH", r"—|---", "Use an en dash for ranges/relations; do not use a sentence dash."),
        ("PUNCT_SEMICOLON", r"[;；]", "Rewrite prose without a semicolon."),
        ("NUMBER_HYPHEN_RANGE", r"(?<![\w.])\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?(?!\w)", "Use an en dash for a numeric range."),
        ("CIRCLED_NUMBER", r"[①②③④⑤⑥⑦⑧⑨⑩]", "Use prose or a normal list instead of a circled number."),
        ("UNICODE_SCRIPT", r"[⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉⁺⁻⁼⁽⁾ₐₑₒₓₔₕₖₗₘₙₚₛₜ]", "Use LaTeX $^{}$ / $_{}$ instead of Unicode super/subscript characters."),
    )

    for number, line in lines:
        for rule, pattern, message in rules:
            for _ in re.finditer(pattern, line):
                findings.append(Finding(rule, number, message, line))

        for match in re.finditer(r"\b[A-Za-z][A-Za-z-]*/[A-Za-z][A-Za-z-]*\b", line):
            left, right = match.group(0).split("/", 1)
            if left in UNIT_PARTS and right in UNIT_PARTS:
                continue
            findings.append(
                Finding(
                    "PROSE_SLASH",
                    number,
                    "Replace a prose slash with 'and', 'or', or an explicit relation.",
                    line,
                )
            )

        for pattern in HYPE_PATTERNS:
            for match in re.finditer(pattern, line, flags=re.IGNORECASE):
                findings.append(
                    Finding(
                        "UNSUPPORTED_HYPE",
                        number,
                        f"Replace unsupported capability language ({match.group(0)!r}) with a checkable statement.",
                        line,
                    )
                )

        for match in DO_NOT_PATTERN.finditer(line):
            findings.append(
                Finding(
                    "DO_NOT_CONSTRUCTION",
                    number,
                    "Consider an accurate direct reformulation of 'do not'; if it must remain, explicitly document why the meaning cannot be preserved by a direct formulation.",
                    line,
                )
            )

        for match in DEFENSIVE_CONTRAST_PATTERN.finditer(line):
            findings.append(
                Finding(
                    "DEFENSIVE_CONTRAST",
                    number,
                    "Rewrite formulaic contrast or defensive negation as a direct claim, scope, or evidence boundary.",
                    line,
                )
            )

        for match in re.finditer(r"\bHeating\b", line):
            prefix = line[: match.start()].rstrip()
            sentence_initial = not prefix or bool(
                re.search(r"""[.!?]["''\u2019")\]]*$""", prefix)
            )
            if not sentence_initial:
                findings.append(
                    Finding(
                        "CAPITALIZED_HEATING",
                        number,
                        "Use lowercase 'heating' except at sentence start.",
                        line,
                    )
                )
        if ORPHAN_REFERENCE_PATTERN.match(line):
            findings.append(
                Finding(
                    "ORPHAN_CROSS_REFERENCE",
                    number,
                    "Do not append an orphan figure/table reference sentence. Integrate the reference into the scientifically correct sentence where its result, method, or definition is first introduced.",
                    line,
                )
            )
    return findings


def _canonical_acronym(surface: str) -> str:
    """Strip English plural *s* and possessive suffixes from an acronym.

    Only a lowercase trailing ``s``, ``'s``/``\u2019s``, or ``s'``/``s\u2019``
    is removed.  An all-uppercase ``S`` is kept so that abbreviations like
    ``XPS``, ``ACS`` and ``RMS`` are not altered.
    """
    # possessive after plural: ABCs' / ABCs\u2019
    if re.fullmatch(r"[A-Z]{2,8}(?:(?:--|-)[A-Z]{2,8})*s['\u2019]", surface):
        return surface[:-2]
    # plural: ABCs
    if re.fullmatch(r"[A-Z]{2,8}(?:(?:--|-)[A-Z]{2,8})*s", surface):
        return surface[:-1]
    # possessive: ABC's / ABC\u2019s
    if re.fullmatch(r"[A-Z]{2,8}(?:(?:--|-)[A-Z]{2,8})*['\u2019]s", surface):
        return surface[:-2]
    return surface


# Pattern captures core uppercase acronym plus optional grammatical suffix.
_ACRONYM_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"([A-Z]{2,8}(?:(?:--|-)[A-Z]{2,8})*(?:s['\u2019]?|['\u2019]s)?)"
    r"(?![A-Za-z0-9])"
)


def _acronym_findings(lines: list[tuple[int, str]]) -> list[Finding]:
    # Each entry: canonical -> [(surface, line_number, char_offset, line_text)]
    families: dict[str, list[tuple[str, int, int, str]]] = {}
    full_text = "\n".join(line for _, line in lines)
    naming_spans = [match.span("labels") for match in _MATERIAL_NAMING_RE.finditer(full_text)]
    absolute_offsets: dict[int, int] = {}
    cursor = 0
    for number, line in lines:
        absolute_offsets[number] = cursor
        cursor += len(line) + 1
    for number, line in lines:
        for match in _ACRONYM_RE.finditer(line):
            surface = match.group(1)
            canonical = _canonical_acronym(surface)
            if canonical in ACRONYM_EXEMPTIONS or re.fullmatch(r"[IVX]+", canonical):
                continue
            families.setdefault(canonical, []).append(
                (surface, number, match.start(1), line)
            )

    findings: list[Finding] = []
    for canonical, uses in families.items():
        surface, number, offset, line = uses[0]
        stem_len = len(canonical)
        left = line[max(0, offset - 100) : offset]
        right = line[offset + len(surface) : offset + len(surface) + 4]
        # Check whether the first occurrence sits inside a definition like
        # "full name (ABBR)" or Chinese "全称，ABBR）".  Both the surface
        # form and the canonical form are accepted inside the parentheses so
        # that "(PEMs)" defines the PEM family and "(DFT)" defines DFT/DFTs.
        english_definition = bool(
            re.search(r"\(\s*$", left)
            and re.match(r"(?:-[A-Z]?\d+)?\s*\)", right)
        )
        chinese_definition = bool(
            re.search(r"[，,]\s*$", left) and re.match(r"\s*[）)]", right)
        )
        is_defined = english_definition or chinese_definition
        absolute_position = absolute_offsets[number] + offset
        # A naming sentence such as "the materials are denoted as DAP-2,
        # PAP-2, and PAP-H2" defines the family stem as well as each complete
        # material label. This keeps DAP/PAP out of the exemption list while
        # accepting the project's explicit naming convention.
        if any(start <= absolute_position < end for start, end in naming_spans):
            is_defined = True

        if not is_defined:
            findings.append(
                Finding(
                    "ABBR_FIRST_USE",
                    number,
                    f"Define abbreviation {canonical} at first use.",
                    line,
                )
            )
        elif len(uses) == 1 and canonical not in ACRONYM_SINGLE_USE_EXEMPTIONS:
            findings.append(
                Finding(
                    "ABBR_SINGLE_USE",
                    number,
                    f"Remove abbreviation {canonical}; it is defined but not reused.",
                    line,
                )
            )
    return findings


def _material_label_findings(lines: list[tuple[int, str]]) -> list[Finding]:
    """Check complete material labels at first use, in supplied reading order.

    Recognize parenthetical introductions and explicit naming lists such as
    "the salts are denoted as A-1, B-2, and C-3". A later naming sentence does
    not repair an earlier undefined comparison, nor does one label define
    another compound in the same family.
    """
    text = "\n".join(line for _, line in lines)
    naming_spans = [match.span("labels") for match in _MATERIAL_NAMING_RE.finditer(text)]
    findings: list[Finding] = []
    seen: set[str] = set()
    absolute_offset = 0
    for number, line in lines:
        for match in _MATERIAL_LABEL_RE.finditer(line):
            label = match.group(0)
            if label not in REQUIRED_MATERIAL_LABELS or label in seen:
                continue
            seen.add(label)
            position = absolute_offset + match.start()
            in_naming_list = any(start <= position < end for start, end in naming_spans)
            parenthetical = bool(
                re.search(r"\(\s*$", line[:match.start()])
                and re.match(r"\s*\)", line[match.end():])
            )
            if not (in_naming_list or parenthetical):
                findings.append(
                    Finding(
                        "MATERIAL_FIRST_USE",
                        number,
                        f"Introduce material label {label} at first use, before comparisons.",
                        line,
                    )
                )
        absolute_offset += len(line) + 1
    return findings


def check_text(text: str, *, check_acronyms: bool = True) -> list[Finding]:
    lines = _plain_lines(text)
    findings = _local_findings(lines)
    if check_acronyms:
        findings += _acronym_findings(lines)
        findings += _material_label_findings(lines)
    return findings


def check_output_acronyms(text: str) -> list[Finding]:
    """Check acronym and material-label definitions in supplied reading order."""
    lines = _plain_lines(text)
    return _acronym_findings(lines) + _material_label_findings(lines)


def _document_findings(path: Path, text: str) -> list[Finding]:
    """Return file-level manuscript requirements that cannot be checked linewise."""
    findings: list[Finding] = []
    if path.name == "01.abstract.md":
        if not re.search(r"\bcentur(?:y|ies)\b", text, flags=re.IGNORECASE):
            findings.append(
                Finding(
                    "ABSTRACT_CENTURY_FRAMING",
                    1,
                    "Abstract must state the verified century-scale problem.",
                    "Missing 'century/centuries' in abstract.",
                )
            )
    visible_text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith(("!", "！")))
    if path.name == "01.abstract.md" and re.search(r"\\mathrm\{KCl_6\}", visible_text):
        findings.append(Finding("CANONICAL_KCL6", 1, "Use the canonical [K(ClO4)6] shell notation.", "KCl_6"))
    if path.name == "06.supporting-information.md":
        for number, line in enumerate(text.splitlines(), start=1):
            if re.match(r"^\|-+(?:\|-+)+\|$", line.strip()) and not re.search(r"\|---", line):
                findings.append(Finding("MALFORMED_TABLE_SEPARATOR", number, "Use at least three hyphens per Markdown table cell.", line))
        lines = text.splitlines()
        visible = "\n".join(line for line in lines if not line.lstrip().startswith(("!", "！")))
        first_se = next((index for index, line in enumerate(lines, start=1) if re.search(r"(?<![A-Za-z])S\.E\.(?![A-Za-z])", line)), None)
        definition = re.search(r"standard errors?\s*\(S\.E\.\)", visible, flags=re.IGNORECASE)
        if first_se is not None and (definition is None or visible[:definition.start()].count("\n") + 1 > first_se):
            findings.append(Finding("STAT_ERROR_DEFINITION", first_se, "Define standard error (S.E.) before its first abbreviated use.", lines[first_se - 1]))
        for number, line in enumerate(lines, start=1):
            if "$E_a$" in line:
                findings.append(Finding("ARRHENIUS_SUBSCRIPT", number, "Use upright activation-energy subscript $E_{\\mathrm{a}}$.", line))
            if re.search(r"\$E_\{\\mathrm\{a\}\}\$\s*/", line):
                findings.append(Finding("ARRHENIUS_UNIT_FORMAT", number, "Place activation-energy units in parentheses.", line))
            if "± SE" in line or "±SE" in line:
                findings.append(Finding("STAT_ERROR_STYLE", number, "Use S.E. rather than SE.", line))
        for number, line in enumerate(lines, start=1):
            if re.search(r"(?<![A-Za-z0-9_])[^\s`]+\.(?:csv|json|ya?ml|npy|pt2?)(?![A-Za-z0-9_])", line, flags=re.IGNORECASE):
                findings.append(Finding("MANUSCRIPT_SOURCE_FILENAME", number, "Move internal source filenames to a manifest, data-availability record, or repository documentation.", line))
            if re.search(r"\b(?:is|are)\s+(?:shown|listed|provided)\s+in\s+(?:Fig\.|Figure\b|Table\b)", line, flags=re.IGNORECASE):
                findings.append(Finding("STOCK_CROSS_REFERENCE", number, "Attach the figure or table citation to an informative result or definition.", line))
        heading_lines = [
            (index, line)
            for index, line in enumerate(lines, start=1)
            if re.match(r"^#{2,3}\s+\S", line)
        ]
        for offset, (number, line) in enumerate(heading_lines):
            next_number = heading_lines[offset + 1][0] if offset + 1 < len(heading_lines) else len(lines) + 1
            body = [
                candidate.strip()
                for candidate in lines[number:next_number - 1]
                if candidate.strip() and not candidate.lstrip().startswith("<!--")
            ]
            if not body:
                findings.append(Finding("EMPTY_SI_HEADING", number, "Populate or remove empty Supporting Information headings.", line))
        for index, line in enumerate(lines):
            if not line.lstrip().startswith("| Field | Value |"):
                continue
            cursor = index + 2
            values: list[str] = []
            while cursor < len(lines) and lines[cursor].lstrip().startswith("|"):
                cells = [cell.strip() for cell in lines[cursor].strip().strip("|").split("|")]
                if len(cells) >= 2:
                    values.append(cells[1])
                cursor += 1
            if values and not any(values):
                findings.append(Finding("EMPTY_SI_TABLE", index + 1, "Remove or populate tables whose value column is entirely empty.", line))
    if path.name in {"03.results-and-discussion.md", "06.supporting-information.md"}:
        for number, line in enumerate(visible_text.splitlines(), start=1):
            if re.search(r"(?<!\\)(?<![A-Za-z])(?:alpha|beta)(?![A-Za-z])|C[23]-[αβ]", line, flags=re.IGNORECASE):
                findings.append(Finding("NONITALIC_ALPHA_BETA", number, "Use inline math for alpha/beta locants.", line))
            if re.search(r"(?:A|B|K)(?:-|–|—|\\text\{--\})X(?:_?12|_?6|_\{12\}|_\{6\})", line):
                findings.append(Finding("POLYHEDRON_NOTATION", number, "Use canonical $\\mathrm{AX_{12}}$ or $\\mathrm{BX_6}$ notation without a hyphen or dash.", line))
    return findings


def _counts(findings: list[Finding]) -> dict[str, int]:
    return dict(sorted(Counter(item.rule for item in findings).items()))


def _regressions(counts: dict[str, int], allowed: dict[str, int]) -> dict[str, int]:
    return {
        rule: count
        for rule, count in counts.items()
        if count > (0 if rule in STRICT_RULES else allowed.get(rule, 0))
    }


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--baseline", type=Path, help="JSON count baseline used as a no-regression ratchet")
    parser.add_argument("--output-baseline", type=Path, help="JSON acronym-count baseline for separately compiled outputs")
    parser.add_argument("--print-baseline", action="store_true", help="print current finding counts as JSON")
    parser.add_argument("--main-output", nargs="+", type=Path, help="Markdown sources compiled into the main manuscript")
    parser.add_argument("--si-output", nargs="+", type=Path, help="Markdown sources compiled into the Supporting Information")
    args = parser.parse_args(argv)

    baseline: dict[str, dict[str, int]] = {}
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    output_baseline: dict[str, dict[str, int]] = {}
    if args.output_baseline:
        output_baseline = json.loads(args.output_baseline.read_text(encoding="utf-8"))

    all_findings: dict[str, list[Finding]] = {}
    for name in args.files:
        path = Path(name)
        if path.suffix.lower() != ".md" or not path.exists():
            continue
        key = _display_path(path)
        text = path.read_text(encoding="utf-8")
        all_findings[key] = check_text(text, check_acronyms=False) + _document_findings(path, text)

    if args.print_baseline:
        print(json.dumps({key: _counts(items) for key, items in all_findings.items()}, indent=2, ensure_ascii=False))
        return 0

    failed = False
    for key, findings in all_findings.items():
        counts = _counts(findings)
        allowed = baseline.get(key, {}) if args.baseline else {}
        regressions = _regressions(counts, allowed)
        if not regressions:
            print(f"PASS {key}: no style-gate regression")
            continue

        failed = True
        print(f"FAIL {key}: style findings exceed the committed baseline", file=sys.stderr)
        for rule, count in regressions.items():
            print(f"  {rule}: {count} (baseline {allowed.get(rule, 0)})", file=sys.stderr)
            shown = 0
            for item in findings:
                if item.rule != rule or shown >= 5:
                    continue
                print(f"    line {item.line}: {item.message}\n      {item.excerpt[:180]}", file=sys.stderr)
                shown += 1

    project_paths = [
        Path(name)
        for name in args.files
        if Path(name).suffix.lower() == ".md"
        and Path(name).exists()
        and Path(name).name != "00.metadata.md"
    ]
    if project_paths:
        label = "manuscript project"
        text = "\n\n".join(path.read_text(encoding="utf-8") for path in project_paths)
        findings = check_output_acronyms(text)
        counts = _counts(findings)
        allowed = output_baseline.get(label, {})
        regressions = _regressions(counts, allowed)
        if not regressions:
            print(f"PASS {label}: material first-use definitions pass; no abbreviation regression")
        else:
            failed = True
            print(f"FAIL {label}: first-use or abbreviation checks failed", file=sys.stderr)
        for rule, count in regressions.items():
            allowance = 0 if rule in STRICT_RULES else allowed.get(rule, 0)
            print(f"  {rule}: {count} (baseline {allowance})", file=sys.stderr)
            shown = 0
            for item in findings:
                if item.rule != rule or shown >= 5:
                    continue
                print(f"    line {item.line}: {item.message}\n      {item.excerpt[:180]}", file=sys.stderr)
                shown += 1

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
