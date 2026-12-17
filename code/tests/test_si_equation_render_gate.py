"""Guard the SI equations against LibreOffice's OMML alignment-marker bug."""

import re
import unittest
from pathlib import Path


SI = Path(__file__).resolve().parents[1] / "manuscripts/drafts/06.supporting-information.md"


class SIEquationRenderGateTests(unittest.TestCase):
    def test_multiline_si_equations_have_no_alignment_markers(self) -> None:
        source = SI.read_text(encoding="utf-8")
        blocks = re.findall(r"(?ms)^\$\$\s*\n(.*?)\n\$\$$", source)
        multiline = [block for block in blocks if "\\begin{gathered}" in block]
        self.assertEqual(len(multiline), 6)
        for block in multiline:
            with self.subTest(equation=block.splitlines()[1][:32]):
                self.assertIn("\\end{gathered}", block)
                self.assertNotIn("&", block)
                self.assertIn("=", block)
        self.assertNotIn("\\begin{aligned}", source)

    def test_named_activation_functions_are_upright_operators(self) -> None:
        source = SI.read_text(encoding="utf-8")
        for name in ("SiLU", "SwiGLU", "GLU"):
            with self.subTest(operator=name):
                self.assertIn(r"\operatorname{" + name + "}", source)
                self.assertNotIn(r"\mathrm{" + name + "}", source)


if __name__ == "__main__":
    unittest.main()
