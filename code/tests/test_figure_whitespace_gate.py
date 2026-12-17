import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from qa.figure_whitespace_gate import inspect_figure


class FigureWhitespaceGateTests(unittest.TestCase):
    def inspect_box(self, box: tuple[int, int, int, int], *, mode: str = "RGB"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "figure.png"
            background = (255, 255, 255, 0) if mode == "RGBA" else "white"
            image = Image.new(mode, (100, 100), background)
            fill = (0, 0, 0, 255) if mode == "RGBA" else "black"
            ImageDraw.Draw(image).rectangle(box, fill=fill)
            image.save(path)
            return inspect_figure(path)

    def test_two_percent_margin_passes(self) -> None:
        result = self.inspect_box((2, 2, 97, 97))
        self.assertTrue(result.passed)
        self.assertEqual(result.margins_px, {"left": 2, "right": 2, "top": 2, "bottom": 2})

    def test_content_touching_each_edge_fails(self) -> None:
        cases = {
            "left": (0, 1, 98, 98),
            "right": (1, 1, 99, 98),
            "top": (1, 0, 98, 98),
            "bottom": (1, 1, 98, 99),
        }
        for edge, box in cases.items():
            with self.subTest(edge=edge):
                result = self.inspect_box(box)
                self.assertFalse(result.passed)
                self.assertEqual(result.insufficient_clearance_edges, [edge])

    def test_each_margin_above_two_percent_fails(self) -> None:
        cases = {
            "left": (3, 1, 98, 98),
            "right": (1, 1, 96, 98),
            "top": (1, 3, 98, 98),
            "bottom": (1, 1, 98, 96),
        }
        for edge, box in cases.items():
            with self.subTest(edge=edge):
                result = self.inspect_box(box)
                self.assertEqual(result.failed_edges, [edge])

    def test_transparent_background_is_composited_on_white(self) -> None:
        result = self.inspect_box((1, 1, 98, 98), mode="RGBA")
        self.assertTrue(result.passed)

    def test_near_white_pixels_are_background(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "figure.png"
            image = Image.new("RGB", (100, 100), (250, 250, 250))
            ImageDraw.Draw(image).rectangle((2, 2, 97, 97), fill=(0, 0, 0))
            image.save(path)
            result = inspect_figure(path)
            self.assertTrue(result.passed)
            self.assertEqual(result.content_bbox, (2, 2, 98, 98))

    def test_blank_image_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blank.png"
            Image.new("RGB", (100, 100), "white").save(path)
            result = inspect_figure(path)
            self.assertFalse(result.passed)
            self.assertEqual(result.error, "no non-background pixels detected")