#!/usr/bin/env python3
"""Write the blank response-letter template used for journal revisions.

The layout follows the group's previous response letters: Letter page, Times New
Roman, a coloured per-reviewer legend, one section per reviewer with quoted
comments and a ``Response:`` block, verbatim manuscript quotations in italics,
and response figures numbered ``Figure R1``, ``Figure R2``, ...

The file written here contains no manuscript content: every sentence is a
placeholder, so the template can be tracked in Git and copied for each round.

    python manuscripts/make_response_letter_template.py \
        --output manuscripts/docx_template/response-letter-template.docx
"""

from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

REVIEWER_COLORS = {
    1: RGBColor(0xC0, 0x50, 0x4D),
    2: RGBColor(0x00, 0x70, 0xC0),
    3: RGBColor(0x9B, 0xBB, 0x59),
}
REVIEWER_COLOR_NAMES = {1: "Red", 2: "Blue", 3: "Green"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("manuscripts/docx_template/response-letter-template.docx"),
    )
    parser.add_argument("--reviewers", type=int, default=3)
    return parser.parse_args()


def add_paragraph(
    document: Document,
    text: str,
    *,
    size: int = 11,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor | None = None,
    alignment: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
):
    paragraph = document.add_paragraph()
    paragraph.alignment = alignment
    paragraph.paragraph_format.space_after = Pt(6)
    run = paragraph.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    return paragraph


def main() -> int:
    args = parse_args()
    document = Document()
    section = document.sections[0]
    section.page_width = Cm(21.6)
    section.page_height = Cm(27.9)
    section.top_margin = Cm(1.27)
    section.bottom_margin = Cm(1.27)
    section.left_margin = Cm(1.93)
    section.right_margin = Cm(1.93)

    style = document.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    # python-docx's built-in template ships a bold Caption style, which would
    # bolden whole figure captions. docforge bolds only the leading label run,
    # so the style itself must stay roman.
    caption_style = document.styles["Caption"]
    caption_style.font.name = "Times New Roman"
    caption_style.font.size = Pt(10)
    caption_style.font.bold = False
    caption_style.font.italic = False

    # The Markdown heading is rendered with the Title style, so set the size there
    # rather than on a single run: 13 pt is half the 26 pt default. python-docx's
    # built-in Title style carries a theme-blue bottom rule and theme-blue text,
    # which are stripped here so the letter title is plain black.
    title_style = document.styles["Title"]
    title_style.font.name = "Times New Roman"
    title_style.font.size = Pt(13)
    title_style.font.bold = True
    properties = title_style.element.get_or_add_pPr()
    for border in properties.findall(qn("w:pBdr")):
        properties.remove(border)
    title_style.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    colour = title_style.element.get_or_add_rPr().find(qn("w:color"))
    for attribute in ("themeColor", "themeShade", "themeTint"):
        if colour is not None and colour.get(qn("w:" + attribute)) is not None:
            del colour.attrib[qn("w:" + attribute)]
    title = add_paragraph(document, "Response Letter for ", size=13, bold=True,
                          alignment=WD_ALIGN_PARAGRAPH.CENTER)
    title.style = title_style
    title.add_run("\u201c<manuscript title>\u201d").italic = True
    add_paragraph(document, "Dear <editor> and all reviewers,", size=11)
    add_paragraph(
        document,
        "<one paragraph: what was done in this revision, and where the main changes are>",
        size=11,
    )
    add_paragraph(
        document,
        "To facilitate the review process, all modifications in the revised manuscript have "
        "been color-coded as follows:",
        size=11,
    )
    for index in range(1, args.reviewers + 1):
        add_paragraph(
            document,
            f"{REVIEWER_COLOR_NAMES[index]}: Changes made in response to Reviewer #{index}.",
            size=11,
            color=REVIEWER_COLORS[index],
        )

    for index in range(1, args.reviewers + 1):
        color = REVIEWER_COLORS[index]
        add_paragraph(document, f"Reviewer #{index}", size=12, bold=True)
        add_paragraph(
            document, "<reviewer's general comment, quoted verbatim>", size=11, italic=True
        )
        add_paragraph(document, "<reviewer comment, quoted verbatim>", size=11)
        add_paragraph(document, "Response:", size=11, color=color)
        add_paragraph(
            document,
            "We thank the reviewer for <acknowledgement>. <what was done, with the numbers and "
            "the artifact that supports them>.",
            size=11,
            color=color,
        )
        add_paragraph(
            document,
            "\u201c<revised manuscript text, quoted verbatim>\u201d",
            size=11,
            italic=True,
            color=color,
        )
        add_paragraph(
            document,
            "Figure R1. <caption of a response-letter figure; only the label should be bold in the final letter>",
            size=11,
            color=color,
        )
        add_paragraph(document, "", size=6)

    closing = add_paragraph(document, "Sincerely,", size=11, alignment=WD_ALIGN_PARAGRAPH.LEFT)
    add_paragraph(document, "<author names>", size=11)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(args.output))
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
