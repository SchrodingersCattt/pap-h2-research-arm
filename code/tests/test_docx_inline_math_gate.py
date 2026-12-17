from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "qa"))
from docx_inline_math_gate import check_document


class InlineMathGateTests(unittest.TestCase):
    def test_detects_missing_log_in_caption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "si.docx"
            doc = Document()
            doc.add_paragraph("Entries are slopes in the same ln k values.")
            doc.add_paragraph(
                "Identified A-site reaction channels and apparent Arrhenius fits: ln k and ln k."
            )
            doc.add_paragraph("Residuals of five-temperature linear fits: observed ln k.")
            p = doc.add_paragraph()
            p.add_run("𝒩").font.name = "Cambria Math"
            p.add_run(" is its directed neighbor set.")
            p = doc.add_paragraph("Weighted aggregation over ")
            p.add_run("𝒩").font.name = "Cambria Math"
            p.add_run(" gives a result.")
            p = doc.add_paragraph("The fixed Gaunt tensor ")
            p.add_run("𝒞").font.name = "Cambria Math"
            p.add_run(" is used.")
            doc.save(path)
            self.assertEqual(check_document(path), [])
            doc.paragraphs[2].text = "Residuals of five-temperature linear fits: observed k."
            doc.save(path)
            self.assertTrue(any("found 0" in error for error in check_document(path)))


if __name__ == "__main__":
    unittest.main()

