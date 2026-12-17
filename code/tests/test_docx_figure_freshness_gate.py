import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from qa.docx_figure_freshness import main, sha256


class DocxFigureFreshnessGateTests(unittest.TestCase):
    def test_matching_figure_hash_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            figure = Path(directory) / "figure.png"
            figure.write_bytes(b"original figure")
            manifest = Path(directory) / "document.manifest.json"
            manifest.write_text(
                json.dumps({"figures": [{"label": "Figure 1", "path": str(figure), "sha256": sha256(figure)}]}),
                encoding="utf-8",
            )
            with patch.object(sys, "argv", ["docx_figure_freshness.py", str(manifest)]):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main(), 0)
            self.assertIn("PASS", output.getvalue())

    def test_changed_figure_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            figure = Path(directory) / "figure.png"
            figure.write_bytes(b"original figure")
            old_hash = sha256(figure)
            figure.write_bytes(b"new figure")
            manifest = Path(directory) / "document.manifest.json"
            manifest.write_text(
                json.dumps({"figures": [{"label": "Figure S1", "path": str(figure), "sha256": old_hash}]}),
                encoding="utf-8",
            )
            with patch.object(sys, "argv", ["docx_figure_freshness.py", str(manifest)]):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main(), 1)
            self.assertIn("stale Figure S1 source hash", output.getvalue())

    def test_missing_figure_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.png"
            manifest = Path(directory) / "document.manifest.json"
            manifest.write_text(
                json.dumps({"figures": [{"label": "Figure 2", "path": str(missing), "sha256": "0" * 64}]}),
                encoding="utf-8",
            )
            with patch.object(sys, "argv", ["docx_figure_freshness.py", str(manifest)]):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main(), 1)
            self.assertIn("missing Figure 2 source", output.getvalue())


if __name__ == "__main__":
    unittest.main()
