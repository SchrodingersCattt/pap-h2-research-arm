#!/usr/bin/env python3
"""Check that every declared figure and table is cited in main-text prose,
that figure/table numbering and first citations are ordered independently for
main and SI items, and that sub-panel citations first appear alphabetically.

Declarations are Markdown image tags ``![Figure N](path)`` and table headings
like ``Table S1.`` in bold or standalone.  Citations are prose mentions such as
``Fig. 2a``, ``Figure S1``, or ``Table S2``.

When both main and SI files are provided (via ``--main`` / ``--si``), every
declared figure and table, including SI items, must be cited from main-text
prose. SI self-citations do not satisfy this requirement.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# Matches inline image declarations: ![Figure 1](path) or ![Figure S2](path)
_IMG_DECL = re.compile(r"!\[(?:Figure|Fig\.?)\s+(S?\d+)\w?\]\(")
# Matches table heading declarations: **Table S1.** or Table S1. at line start
_TBL_DECL = re.compile(r"(?:^|\*\*)\s*Table\s+(S?\d+)\b")
# Matches prose citations: Fig. 2, Figure S1, Figures S10–S12,
# and Figure S10–Figure S12. Ranges are expanded before reference checks.
_FIG_CITE = re.compile(
    r"(?:Figures?|Figs?\.?)\s*(S?\d+)"
    r"(?:\s*(?:–|—|--|-)\s*"
    r"(?:(?:Figures?|Figs?\.?)\s*)?(S?\d+))?"
)
# Matches prose citations with subpanel: Fig. 2a, Fig. 2b, Figure 2c
_FIG_PANEL_CITE = re.compile(r"(?:Fig(?:ure|\.)\s*)(S?\d+)([a-z])")
# Matches prose citations: Table S1, Tables S10–S12, Table S10–Table S12
_TBL_CITE = re.compile(
    r"(?:Tables?\s+)(S?\d+)"
    r"(?:\s*(?:–|—|--|-)\s*"
    r"(?:(?:Tables?\s+))?(S?\d+))?"
)
_EQ_CITE = re.compile(r"(?:Eq(?:uation|\.)\s*\(?)(S?\d+)\)?")
_TABLE_CAPTION = re.compile(r"^Table\s*:\s*(.+)$", re.IGNORECASE)


@dataclass(frozen=True)
class Issue:
    label: str
    kind: str  # "figure", "table", or "equation"
    problem: str


@dataclass(frozen=True)
class ReferenceRules:
    figures: bool = True
    tables: bool = True
    equations: bool = False


def load_reference_rules(path: Path) -> ReferenceRules:
    """Load the main-text reference policy from YAML."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required when --config is used") from exc

    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict):
        raise ValueError("reference-gate config must be a mapping")
    values = config.get("require_main_text_references", {})
    if not isinstance(values, dict):
        raise ValueError("require_main_text_references must be a mapping")

    allowed = {"figures", "tables", "equations"}
    unknown = set(values) - allowed
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unknown reference-rule keys: {names}")
    if any(not isinstance(value, bool) for value in values.values()):
        raise ValueError("reference-rule values must be true or false")

    return ReferenceRules(**values)


def _strip_code_fences(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def _strip_comments(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    return "\n".join(line for line in text.splitlines() if not re.match(r"^\s*[!！](?:\s+|$)", line))


def _inventory_tables_and_equations(text: str, prefix: str) -> tuple[list[str], list[str], list[Issue]]:
    lines = text.splitlines()
    tables: list[str] = []
    equations: list[str] = []
    issues: list[Issue] = []
    pending_caption = False
    in_equation = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if _TABLE_CAPTION.match(stripped):
            pending_caption = True
            continue
        if stripped == "$$":
            if in_equation:
                equations.append(f"{prefix}{len(equations) + 1}")
            in_equation = not in_equation
            continue
        if index + 1 < len(lines) and stripped.startswith("|") and stripped.endswith("|"):
            separator = lines[index + 1].strip()
            if separator.startswith("|") and separator.endswith("|") and all(re.fullmatch(r"\s*:?-{3,}:?\s*", cell) for cell in separator.strip("|").split("|")):
                label = f"{prefix}{len(tables) + 1}"
                tables.append(label)
                if not pending_caption:
                    issues.append(Issue(label, "table", f"Table {label} has no explicit Table: caption"))
                pending_caption = False
    return tables, equations, issues


def _strip_images(text: str) -> str:
    """Remove image tag lines so they don't count as prose citations."""
    return re.sub(r"^!\[[^\]]*\]\([^)]*\)\s*$", "", text, flags=re.MULTILINE)


def _strip_caption_lines(text: str) -> str:
    """Remove standalone caption/declaration lines so they don't count as citations."""
    # Figure captions: "Figure 1. ..."
    text = re.sub(
        r"^(?:\*\*)?(?:Figure|Fig\.?)\s+S?\d+\w?[\.\:].*$", "", text, flags=re.MULTILINE
    )
    # Table headings: "**Table S1.** ..."
    text = re.sub(
        r"^(?:\*\*)\s*Table\s+S?\d+[\.\:].*$", "", text, flags=re.MULTILINE
    )
    return text


def _first_unique(labels: list[str]) -> list[str]:
    return list(dict.fromkeys(labels))


def _expand_numeric_reference(start: str, end: str | None) -> list[str]:
    """Expand an optional same-sequence numeric range into reference labels."""
    if end is None:
        return [start]
    start_prefix = "S" if start.startswith("S") else ""
    end_prefix = "S" if end.startswith("S") else ""
    if start_prefix != end_prefix:
        return [start, end]
    first = int(start.removeprefix("S"))
    last = int(end.removeprefix("S"))
    if last < first:
        return [start, end]
    return [f"{start_prefix}{number}" for number in range(first, last + 1)]


def _reference_labels(
    pattern: re.Pattern[str], text: str
) -> tuple[list[str], list[str]]:
    labels: list[str] = []
    order_labels: list[str] = []
    for match in pattern.finditer(text):
        expanded = _expand_numeric_reference(match.group(1), match.group(2))
        labels.extend(expanded)
        order_labels.extend(expanded)
    return labels, order_labels


def _order_issues(
    labels: list[str], kind: str, action: str, *, require_contiguous: bool = False
) -> list[Issue]:
    """Check main and SI label subsequences independently for ascending order."""
    issues: list[Issue] = []
    for is_si, scope in ((False, "main"), (True, "SI")):
        sequence = [label for label in labels if label.startswith("S") == is_si]
        if require_contiguous:
            prefix = "S" if is_si else ""
            expected = [f"{prefix}{number}" for number in range(1, len(sequence) + 1)]
        else:
            expected = sorted(sequence, key=lambda label: int(label.removeprefix("S")))
        if sequence != expected:
            actual_text = ", ".join(sequence)
            expected_text = ", ".join(expected)
            issues.append(
                Issue(
                    scope,
                    kind,
                    f"{scope} {kind}s {action} out of order "
                    f"({actual_text}); expected {expected_text}",
                )
            )
    return issues


def audit_markdown(
    main_text: str | None = None,
    si_text: str | None = None,
    metadata_text: str | None = None,
    rules: ReferenceRules = ReferenceRules(),
) -> list[Issue]:
    """Return a list of issues for undeclared or uncited figures/tables."""
    issues: list[Issue] = []

    all_texts = []
    if main_text is not None:
        all_texts.append(("main", main_text))
    if si_text is not None:
        all_texts.append(("si", si_text))

    # Collect declarations
    declared_figs: dict[str, str] = {}  # label -> source
    declared_tbls: dict[str, str] = {}
    declared_eqs: dict[str, str] = {}
    declared_fig_order: list[str] = []
    declared_tbl_order: list[str] = []
    for source, text in all_texts:
        text_clean = _strip_comments(_strip_code_fences(text))
        for m in _IMG_DECL.finditer(text_clean):
            label = m.group(1)
            declared_fig_order.append(label)
            declared_figs[label] = source
        tables, equations, inventory_issues = _inventory_tables_and_equations(text_clean, "" if source == "main" else "S")
        issues.extend(inventory_issues)
        for label in tables:
            declared_tbl_order.append(label)
            declared_tbls[label] = source
        for label in equations:
            declared_eqs[label] = source

    # Collect prose citations (exclude image tags and caption lines). Metadata
    # is appended after main prose because docforge renders its back matter
    # after the manuscript body; it is not a declaration source.
    main_fig_cites: set[str] = set()
    main_tbl_cites: set[str] = set()
    main_eq_cites: set[str] = set()
    main_fig_cite_order: list[str] = []
    main_tbl_cite_order: list[str] = []

    citation_texts = list(all_texts)
    if metadata_text is not None:
        citation_texts.append(("main", metadata_text))
    main_prose_parts: list[str] = []
    for source, text in citation_texts:
        prose = _strip_comments(_strip_code_fences(text))
        prose = _strip_images(prose)
        prose = _strip_caption_lines(prose)
        if source == "main":
            main_prose_parts.append(prose)
            continue
        fig_labels, fig_order_labels = _reference_labels(_FIG_CITE, prose)
        tbl_labels, tbl_order_labels = _reference_labels(_TBL_CITE, prose)
        fig_cite_order = _first_unique(fig_order_labels)
        tbl_cite_order = _first_unique(tbl_order_labels)
        eq_cites = {m.group(1) for m in _EQ_CITE.finditer(prose)}
    main_prose = "\n\n".join(main_prose_parts)
    fig_labels, fig_order_labels = _reference_labels(_FIG_CITE, main_prose)
    tbl_labels, tbl_order_labels = _reference_labels(_TBL_CITE, main_prose)
    main_fig_cite_order = _first_unique(fig_order_labels)
    main_tbl_cite_order = _first_unique(tbl_order_labels)
    main_fig_cites = set(fig_labels)
    main_tbl_cites = set(tbl_labels)
    main_eq_cites = {m.group(1) for m in _EQ_CITE.finditer(main_prose)}

    # Check declarations and first citations in independent main/SI sequences.
    if rules.figures:
        issues.extend(
            _order_issues(
                declared_fig_order, "figure", "declared", require_contiguous=True
            )
        )
        issues.extend(_order_issues(main_fig_cite_order, "figure", "first cited"))
        for label in declared_figs:
            if label not in main_fig_cites:
                issues.append(Issue(label, "figure", f"Figure {label} not cited in main text"))

    if rules.tables:
        issues.extend(
            _order_issues(
                declared_tbl_order, "table", "declared", require_contiguous=True
            )
        )
        issues.extend(_order_issues(main_tbl_cite_order, "table", "first cited"))
        for label in declared_tbls:
            if label not in main_tbl_cites:
                issues.append(Issue(label, "table", f"Table {label} not cited in main text"))

    if rules.equations:
        for label in declared_eqs:
            if label not in main_eq_cites:
                issues.append(Issue(label, "equation", f"Equation {label} not cited in main prose"))

    # Check that sub-panel citations appear in alphabetical order
    for source, text in all_texts:
        prose = _strip_comments(_strip_code_fences(text))
        prose = _strip_images(prose)
        prose = _strip_caption_lines(prose)
        first_pos: dict[str, dict[str, int]] = defaultdict(dict)
        for m in _FIG_PANEL_CITE.finditer(prose):
            fig_num, panel = m.group(1), m.group(2)
            if panel not in first_pos[fig_num]:
                first_pos[fig_num][panel] = m.start()
        for fig_num, panels in first_pos.items():
            if len(panels) < 2:
                continue
            ordered = sorted(panels.keys(), key=lambda p: panels[p])
            expected = sorted(ordered)
            if ordered != expected:
                order_str = ", ".join(ordered)
                issues.append(
                    Issue(
                        fig_num,
                        "figure",
                        f"Figure {fig_num} sub-panels first cited"
                        f" out of order ({order_str})",
                    )
                )

    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", nargs="+", type=Path, help="main-text Markdown files")
    parser.add_argument("--metadata", type=Path, help="metadata/back matter appended after main prose")
    parser.add_argument("--si", nargs="+", type=Path, help="SI Markdown files")
    parser.add_argument("--config", type=Path, help="YAML reference-policy file")
    args = parser.parse_args(argv)

    main_text = None
    metadata_text = None
    si_text = None
    if args.main:
        main_text = "\n\n".join(p.read_text(encoding="utf-8") for p in args.main if p.exists())
    if args.si:
        si_text = "\n\n".join(p.read_text(encoding="utf-8") for p in args.si if p.exists())
    if args.metadata and args.metadata.exists():
        metadata_text = args.metadata.read_text(encoding="utf-8")

    if main_text is None and si_text is None:
        print("No files provided.", file=sys.stderr)
        return 1

    try:
        rules = load_reference_rules(args.config) if args.config else ReferenceRules()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Invalid reference-gate config: {exc}", file=sys.stderr)
        return 1

    issues = audit_markdown(
        main_text=main_text,
        si_text=si_text,
        metadata_text=metadata_text,
        rules=rules,
    )
    if not issues:
        print("PASS: required figures and tables are cited and ordered")
        return 0

    print("FAIL: figure/table reference or ordering issues", file=sys.stderr)
    for issue in issues:
        print(f"  {issue.kind} {issue.label}: {issue.problem}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
