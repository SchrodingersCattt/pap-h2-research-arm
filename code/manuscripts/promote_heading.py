#!/usr/bin/env python3
"""Promote a bold main-text section label to a terminal Heading 1 in a built DOCX.

The main manuscript is built with docforge ``--no-title``, which removes every
level-one Markdown heading so that the Letter body has no visible Introduction,
Results and Discussion, or Conclusions headings. A main-text section that must
keep a visible heading, such as Computational Methods, is therefore written in
Markdown as a standalone bold paragraph. This step gives that paragraph the
same paragraph and run formatting as the generated SUPPORTING INFORMATION
heading (Heading 1, outline level 1, upper case) and refreshes the sibling
docforge manifest and checksum so incremental builds and release checks stay
consistent.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def q(tag: str) -> str:
    return f"{{{W}}}{tag}"


def paragraph_text(paragraph) -> str:
    return "".join(node.text or "" for node in paragraph.iter(q("t"))).strip()


def has_style(paragraph) -> bool:
    ppr = paragraph.find(q("pPr"))
    return ppr is not None and ppr.find(q("pStyle")) is not None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def promote(docx: Path, label: str, reference: str) -> bool:
    with zipfile.ZipFile(docx) as archive:
        infos = archive.infolist()
        payload = {info.filename: archive.read(info.filename) for info in infos}
    root = etree.fromstring(payload["word/document.xml"])
    paragraphs = list(root.iter(q("p")))
    if any(paragraph_text(p) == label.upper() and has_style(p) for p in paragraphs):
        targets = [p for p in paragraphs if paragraph_text(p) == label]
        if not targets:
            return False  # already promoted
    targets = [p for p in paragraphs if paragraph_text(p) == label]
    refs = [p for p in paragraphs if paragraph_text(p) == reference and has_style(p)]
    if len(targets) != 1:
        raise SystemExit(f"Expected one '{label}' paragraph, found {len(targets)}")
    if len(refs) != 1:
        raise SystemExit(f"Expected one '{reference}' heading, found {len(refs)}")
    target, ref = targets[0], refs[0]
    ref_runs = ref.findall(q("r"))
    if not ref_runs:
        raise SystemExit(f"Reference heading '{reference}' has no text run")
    for child in list(target):
        target.remove(child)
    target.append(copy.deepcopy(ref.find(q("pPr"))))
    run = copy.deepcopy(ref_runs[0])
    for node in list(run):
        if node.tag != q("rPr"):
            run.remove(node)
    text = etree.SubElement(run, q("t"))
    text.text = label.upper()
    target.append(run)
    payload["word/document.xml"] = etree.tostring(
        root, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    handle, temp = tempfile.mkstemp(suffix=".docx", dir=docx.parent)
    os.close(handle)
    with zipfile.ZipFile(temp, "w") as archive:
        for info in infos:
            archive.writestr(info, payload[info.filename], compress_type=info.compress_type)
    os.replace(temp, docx)
    return True


def refresh_records(docx: Path, old_hash: str) -> None:
    new_hash = sha256(docx)
    size = docx.stat().st_size
    manifest = docx.with_suffix(".manifest.json")
    if manifest.is_file():
        text = manifest.read_text(encoding="utf-8")
        if old_hash not in text:
            raise SystemExit(f"{manifest.name} does not record the pre-promotion DOCX hash")
        text = text.replace(old_hash, new_hash)
        text = re.sub(r'("size_bytes":\s*)\d+', lambda m: f"{m.group(1)}{size}", text, count=1)
        manifest.write_text(text, encoding="utf-8")
    checksum = docx.with_suffix(".sha256")
    if checksum.is_file():
        checksum.write_text(f"{new_hash}  {docx.name}\n", encoding="ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("docx", type=Path)
    parser.add_argument("--label", default="Computational Methods")
    parser.add_argument("--reference", default="SUPPORTING INFORMATION")
    args = parser.parse_args(argv)
    old_hash = sha256(args.docx)
    if promote(args.docx, args.label, args.reference):
        refresh_records(args.docx, old_hash)
        print(f"Promoted '{args.label}' to the '{args.reference}' heading level in {args.docx}")
    else:
        print(f"'{args.label}' heading already promoted in {args.docx}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
