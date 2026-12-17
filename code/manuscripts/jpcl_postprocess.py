#!/usr/bin/env python3
"""Apply the JPCL cover layout and document metadata after docforge assembly.

The TOC graphic is sourced from Markdown and assembled by docforge after the
abstract. This helper adjusts the existing cover-letter paragraph
layout and refreshes the docforge sidecars after metadata updates.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from promote_heading import refresh_records, sha256  # noqa: E402

NEUTRAL_AUTHOR = "Ming-Yu Guo"


def set_core(doc: Document, kind: str, title: str | None = None) -> None:
    core = doc.core_properties
    core.author = NEUTRAL_AUTHOR
    core.last_modified_by = NEUTRAL_AUTHOR
    core.comments = ""
    if kind == "si":
        core.subject = "Supporting Information"
    else:
        core.subject = ""
    if title:
        core.title = title


def apply_cover_layout(doc: Document) -> None:
    """Apply the paragraph and run formatting of the AML cover letter."""
    for p in doc.element.body.iter(qn("w:p")):
        ppr = p.find(qn("w:pPr"))
        if ppr is not None:
            p.remove(ppr)
        ppr = OxmlElement("w:pPr")
        spacing = OxmlElement("w:spacing")
        for key, value in (("before", "40"), ("after", "200"), ("line", "300"), ("lineRule", "auto")):
            spacing.set(qn(f"w:{key}"), value)
        jc = OxmlElement("w:jc")
        jc.set(qn("w:val"), "both")
        ppr.append(spacing)
        ppr.append(jc)
        p.insert(0, ppr)
        for rpr in p.iter(qn("w:rPr")):
            for child in list(rpr):
                tag, val = child.tag, child.get(qn("w:val"))
                keep = (tag == qn("w:i") and val not in ("0", "false")) or tag == qn("w:color") or (
                    tag == qn("w:vertAlign") and val != "baseline")
                if not keep:
                    rpr.remove(child)


def apply_response_title(doc: Document, draft: Path, size_pt: float = 13.0) -> None:
    """Rebuild the title from the draft heading so the paper title stays italic.

    docforge receives the letter title as plain text through ``--title`` (template
    assembly requires it), which loses the Markdown emphasis around the quoted
    paper title. The Markdown heading remains the single source of truth, so the
    title paragraph is rebuilt from it: an upright prefix and an italic title.
    """

    lines = draft.read_text(encoding="utf-8").splitlines()
    heading = next((line for line in lines if line.startswith("# ")), None)
    if heading is None:
        raise SystemExit(f"no level-one heading in {draft}")
    text = heading[2:].strip()
    match = re.fullmatch(r"(Response Letter for)\s+\*(.+)\*", text)
    if match is None:
        raise SystemExit(f"unexpected response-letter heading: {text!r}")
    prefix, quoted = match.group(1), match.group(2)

    paragraph = next((p for p in doc.paragraphs if p.style.name == "Title"), None)
    if paragraph is None:
        raise SystemExit("no Title-styled paragraph in the response letter")
    for run in list(paragraph.runs):
        run._r.getparent().remove(run._r)
    for value, italic in ((prefix + " ", False), (quoted, True)):
        run = paragraph.add_run(value)
        run.font.name = "Times New Roman"
        run.font.size = Pt(size_pt)
        run.bold = True
        run.italic = italic
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("docx", type=Path)
    ap.add_argument("--kind", choices=("main", "si", "cover", "response"), required=True)
    ap.add_argument("--draft", type=Path, help="Markdown source, required for --kind response")
    args = ap.parse_args(argv)
    old = sha256(args.docx)
    doc = Document(str(args.docx))
    if args.kind == "cover":
        apply_cover_layout(doc)
        set_core(doc, "cover", "Cover letter: Chemistry before Collapse in Perovskite-Type Energetic Materials")
    elif args.kind == "response":
        if args.draft is None:
            raise SystemExit("--draft is required with --kind response")
        apply_response_title(doc, args.draft)
        set_core(doc, "response", "Response to Reviewers: Chemistry before Collapse in Perovskite-Type Energetic Materials")
    else:
        set_core(doc, args.kind)
    doc.save(str(args.docx))
    refresh_records(args.docx, old)
    print(f"JPCL post-processing ({args.kind}) applied to {args.docx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
