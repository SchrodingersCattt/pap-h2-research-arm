#!/usr/bin/env python3
"""Render every page of a DOCX to an image, for visual inspection.

A DOCX can pass ``md2docx check`` and the figure-hash gates and still be wrong to
look at: a figure can be cropped by a column boundary, a table can overflow, a
caption can be orphaned from its figure, a page can be blank. Those are only visible
by rendering the pages and looking at them, so this exists to make that a repeatable
step rather than something done once by hand.

    python scripts/qa/docx_page_render.py _tmp/docx/main-paph2.docx \
        --output-dir _tmp/docx/pages/main

Conversion goes through Word when it is available, because Word is what the journal
and the co-authors will use; LibreOffice is the fallback on a machine without it. The
renderer then writes one PNG per page plus a contact sheet, and prints a per-page
manifest with the byte size of each page image, which is a cheap way to notice a page
that came out nearly blank.

    --pages 1 3-5      render a subset
    --dpi 150          image resolution
    --contact-sheet    also write a single overview image
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("docx", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=130)
    parser.add_argument(
        "--pages",
        nargs="+",
        default=None,
        help="subset such as 1 3-5; default is every page",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "word", "libreoffice"),
        default="auto",
        help="DOCX to PDF converter; auto prefers Word",
    )
    parser.add_argument("--contact-sheet", action="store_true")
    parser.add_argument("--keep-pdf", action="store_true")
    return parser.parse_args(argv)


def word_to_pdf(docx: Path, pdf: Path) -> bool:
    """DOCX to PDF through Word COM. Returns False when Word is unavailable.

    The conversion runs from a temporary ``.ps1`` rather than ``-Command``: a Windows
    path inside an inline command is re-parsed by PowerShell, and the failure surfaces
    as an opaque COMException with no message. Both paths are made absolute before the
    script is written, because Word resolves a relative path against its own working
    directory, not the caller's, and fails with "the directory name is invalid".
    """

    docx = Path(docx).resolve()
    pdf = Path(pdf).resolve()
    script = (
        "$ErrorActionPreference='Stop'\n"
        "$w = New-Object -ComObject Word.Application\n"
        "$w.Visible = $false\n"
        "$w.DisplayAlerts = 0\n"
        "try {\n"
        f'  $doc = $w.Documents.Open("{docx}", $false, $true)\n'
        f'  $doc.ExportAsFixedFormat("{pdf}", 17)\n'
        "  $doc.Close($false)\n"
        "  Write-Output 'WORD_OK'\n"
        "} finally {\n"
        "  $w.Quit()\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        script_path = Path(tmp) / "docx-to-pdf.ps1"
        script_path.write_text(script, encoding="utf-8")
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script_path),
            ],
            capture_output=True,
            timeout=1800,
        )
    output = (result.stdout or b"").decode("utf-8", "replace")
    if result.returncode != 0 or not pdf.is_file() or "WORD_OK" not in output:
        detail = (result.stderr or result.stdout or b"").decode("utf-8", "replace").strip()
        print(f"  word conversion failed: {detail[-400:]}", file=sys.stderr)
        return False
    return True


def libreoffice_to_pdf(docx: Path, pdf: Path) -> bool:
    candidates = [
        shutil.which("soffice"),
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/usr/bin/soffice",
    ]
    binary = next((c for c in candidates if c and Path(c).is_file()), None)
    if binary is None:
        return False
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [binary, "--headless", "--convert-to", "pdf", "--outdir", tmp, str(docx)],
            capture_output=True,
            timeout=1800,
        )
        produced = Path(tmp) / (docx.stem + ".pdf")
        if result.returncode != 0 or not produced.is_file():
            detail = (result.stderr or result.stdout or b"").decode("utf-8", "replace").strip()
            print(f"  libreoffice conversion failed: {detail[-400:]}", file=sys.stderr)
            return False
        shutil.copy2(produced, pdf)
    return True


def convert(docx: Path, pdf: Path, backend: str) -> str:
    if backend in ("auto", "word") and word_to_pdf(docx, pdf):
        return "word"
    if backend == "word":
        raise SystemExit("Word conversion requested but unavailable")
    if libreoffice_to_pdf(docx, pdf):
        return "libreoffice"
    raise SystemExit("no DOCX to PDF converter available (Word and LibreOffice both failed)")


def select_pages(count: int, specification: list[str] | None) -> list[int]:
    if not specification:
        return list(range(count))
    chosen: set[int] = set()
    for token in specification:
        if "-" in token:
            low, high = token.split("-", 1)
            chosen.update(range(int(low) - 1, int(high)))
        else:
            chosen.add(int(token) - 1)
    return sorted(p for p in chosen if 0 <= p < count)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import pypdfium2 as pdfium
    from PIL import Image

    docx = args.docx.resolve()
    if not docx.is_file():
        raise SystemExit(f"no such DOCX: {docx}")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / (docx.stem + ".pdf")

    print(f"converting {docx.name} -> PDF")
    backend = convert(docx, pdf, args.backend)
    print(f"  backend: {backend}")

    document = pdfium.PdfDocument(str(pdf))
    total = len(document)
    pages = select_pages(total, args.pages)
    print(f"  {total} page(s); rendering {len(pages)} at {args.dpi} dpi")

    scale = args.dpi / 72.0
    records = []
    images = []
    for index in pages:
        page = document[index]
        bitmap = page.render(scale=scale)
        image = bitmap.to_pil().convert("RGB")
        name = f"page-{index + 1:03d}.png"
        path = out / name
        image.save(path)
        # A page that is nearly all white is either a deliberate blank or a layout
        # accident; either way it is worth flagging rather than assuming.
        grey = image.convert("L")
        histogram = grey.histogram()
        ink = sum(count for value, count in enumerate(histogram) if value < 245)
        records.append(
            {
                "page": index + 1,
                "path": name,
                "bytes": path.stat().st_size,
                "pixels": list(image.size),
                "ink_fraction": round(ink / (image.size[0] * image.size[1]), 5),
            }
        )
        images.append((index + 1, image))

    if args.contact_sheet and images:
        columns = 4
        rows = (len(images) + columns - 1) // columns
        thumb_w = 420
        thumb_h = int(thumb_w * images[0][1].size[1] / images[0][1].size[0])
        sheet = Image.new("RGB", (columns * thumb_w, rows * thumb_h), "white")
        for position, (_page, image) in enumerate(images):
            thumb = image.resize((thumb_w, thumb_h))
            sheet.paste(thumb, ((position % columns) * thumb_w, (position // columns) * thumb_h))
        sheet_path = out / "contact-sheet.png"
        sheet.save(sheet_path)
        print(f"  contact sheet: {sheet_path}")

    sparse = [r for r in records if r["ink_fraction"] < 0.01]
    manifest = {
        "schema": "pap-h2.docx-page-render/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "docx": str(docx.relative_to(ROOT)) if docx.is_relative_to(ROOT) else str(docx),
        "pdf_backend": backend,
        "dpi": args.dpi,
        "n_pages_total": total,
        "n_pages_rendered": len(records),
        "pages_under_1pct_ink": [r["page"] for r in sparse],
        "pages": records,
    }
    # The PDF handle has to be released before the file can be removed: on Windows an
    # open PdfDocument keeps a lock, and deleting underneath it raises PermissionError.
    document.close()
    del document

    (out / "page_render_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    for record in records:
        flag = "  <-- nearly blank" if record["ink_fraction"] < 0.01 else ""
        print(
            f"  page {record['page']:>3}: {record['bytes'] / 1024:>7.1f} KB  "
            f"ink {record['ink_fraction'] * 100:>5.2f}%{flag}"
        )
    if not args.keep_pdf:
        pdf.unlink(missing_ok=True)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
