from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "qa"))
from figure_contract_gate import WIDTH_PT, check_figure


class FigureContractGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.png = Path(self.tmp.name) / "figure.png"
        Image.new("RGB", (4961, 40), "white").save(self.png, dpi=(600, 600))
        writer = PdfWriter()
        page = writer.add_blank_page(width=WIDTH_PT, height=300)
        font_data = DecodedStreamObject()
        font_data.set_data(b"test font data")
        descriptor = DictionaryObject({
            NameObject("/Type"): NameObject("/FontDescriptor"),
            NameObject("/FontFile2"): writer._add_object(font_data),
        })
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/TrueType"),
            NameObject("/BaseFont"): NameObject("/ArialMT"),
            NameObject("/FontDescriptor"): writer._add_object(descriptor),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
        })
        with self.png.with_suffix(".pdf").open("wb") as out:
            writer.write(out)
        self.svg = self.png.with_suffix(".svg")
        self.svg.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH_PT}pt" '
            f'viewBox="0 0 {WIDTH_PT} 300">'
            '<text style="font-size: 10px; font-family: Arial">label</text>'
            '<text><tspan style="font-size: 10px; font-family: Arial">H</tspan>'
            '<tspan style="font-size: 7px; font-family: Arial">2</tspan></text></svg>',
            encoding="utf-8",
        )
        hashes = {ext: hashlib.sha256(self.png.with_suffix(ext).read_bytes()).hexdigest()
                  for ext in (".png", ".pdf", ".svg")}
        (self.png.parent / "figure_manifest.json").write_text(json.dumps(hashes), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_exports_allow_math_scripts(self):
        self.assertEqual(check_figure(self.png), [])

    def test_incorrect_png_resolution_is_rejected(self):
        Image.new("RGB", (4961, 40), "white").save(self.png, dpi=(300, 300))
        self.assertTrue(any("600 dpi" in error for error in check_figure(self.png)))

    def test_small_label_is_not_treated_as_a_script(self):
        self.svg.write_text(self.svg.read_text().replace("10px; font-family: Arial\">label", "9px; font-family: Arial\">label"))
        self.assertTrue(any("text size 9px" in error for error in check_figure(self.png)))

    def test_changed_output_without_manifest_update_is_rejected(self):
        self.svg.write_text(self.svg.read_text() + "\n")
        self.assertTrue(any("SHA-256" in error for error in check_figure(self.png)))

    def test_missing_pdf_is_rejected(self):
        self.png.with_suffix(".pdf").unlink()
        self.assertTrue(any("missing" in error for error in check_figure(self.png)))


if __name__ == "__main__":
    unittest.main()

