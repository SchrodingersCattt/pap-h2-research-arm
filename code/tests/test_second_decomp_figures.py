"""Style regressions independent of the local second-step evidence catalog."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import networkx as nx
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.heating_colors import ATOM_COLORS, SPECIES_COLORS
from _lib.second_decomp import CLASSES, apply_edits, graph_smiles
from products import render_second_decomp as renderer
from qa import second_decomp_figure_check as qa


def fixture(material):
    classes = CLASSES[material]
    candidates = []
    for first in classes:
        for second in classes:
            if first == second == "C2-CC":
                continue
            number = len(candidates) + 1
            detected = number % 5 != 0
            candidates.append({"id": f"{material}-S2-{number:03d}", "first_class": first,
                               "second_class": second, "status": "detected" if detected else "not detected",
                               "first_step_accepted_exit_occurrences": int(detected),
                               "raw_ordered_occurrences": int(detected), "formula": "C5H12N2", "component_count": 1})
    return {"operation_classes": classes, "stem": {"DAP-2": "H2DABCO", "PAP-2": "H2pz", "PAP-H2": "H2hpz"}[material],
            "candidates": candidates}


class SecondDecompFigureTests(unittest.TestCase):
    def test_operation_annotations_reuse_repository_palette(self):
        self.assertEqual(renderer.OPERATION_COLORS, {k: SPECIES_COLORS[v] for k, v in qa.OPERATION_SPECIES.items()})
        self.assertEqual(renderer.OPERATION_COLORS["N-H"], SPECIES_COLORS["N-H−"])
        self.assertEqual(renderer.OPERATION_COLORS["C-N"], SPECIES_COLORS["C-N-open"])

    def test_candidate_scene_explicitly_supplies_repository_atom_colors(self):
        parent = nx.Graph()
        for index, (element, xyz) in enumerate((('N', (0, 0, 0)), ('C', (1, 0, 0)),
                                               ('H', (-1, 0, 0)), ('H', (2, 0, 0)), ('H', (1, 1, 0)))):
            parent.add_node(index, element=element, xyz=xyz, label=f"{element}{index}")
        parent.add_edges_from([(0, 1), (0, 2), (1, 3), (1, 4)])
        edits = [(0, 2), (1, 3)]
        candidate = {"edits": edits, "product_graph_smiles": graph_smiles(apply_edits(parent, edits))}
        def inspect(scene, **kwargs):
            self.assertEqual({a["element"] for a in scene["atoms"]}, {"C", "H", "N"})
            for atom in scene["atoms"]:
                self.assertEqual(atom["color"], ATOM_COLORS[atom["element"]])
            self.assertEqual(len(scene["bonds"]), 2)
            raise RuntimeError("scene_checked")
        with patch.object(renderer, "prepare_render", side_effect=inspect):
            with self.assertRaisesRegex(RuntimeError, "scene_checked"):
                renderer.render_candidate(parent, candidate, "DAP-2", Path("unused.png"))

    def test_layouts_are_a4_width_regular_10pt_without_global_prose(self):
        def paste(canvas, source, box, images, output_dir):
            images.append({"source": str(source), "box": list(box)})
        def capture(canvas, stem, output_dir, boxes, members, images, bands):
            self.assertEqual(canvas.width, round(297 / 25.4 * 600))
            return {"stem": stem, "width_mm": 297, "minimum_font_pt": min(b["font_px"] for b in boxes) * 72 / 600,
                    "typography": {"global_title": False, "global_footer": False},
                    "candidate_ids": members, "images": images, "boundary_bands": bands,
                    "text_boxes": [{**b, "font_pt": b["font_px"] * 72 / 600} for b in boxes]}
        for material in CLASSES:
            data = fixture(material)
            panels = {c["id"]: Path(c["id"] + ".png") for c in data["candidates"]}
            with patch.object(renderer, "paste_panel", side_effect=paste), patch.object(renderer, "publish", side_effect=capture):
                products = [renderer.overview(material, data, panels, Path("."))]
                products += renderer.detail_pages(material, data, panels, Path("."))
            for product in products:
                self.assertEqual(qa.style_failures(product), [], product["stem"])
                self.assertEqual(Counter(b["text"] for b in product["text_boxes"]), qa.expected_texts(data, product))
            page_ids = [n for p in products[1:] for n in p["candidate_ids"]]
            self.assertEqual(page_ids, [c["id"] for c in data["candidates"]])

    def test_independent_style_gate_rejects_old_width_bold_and_caption_bands(self):
        good = {"width_mm": 297, "minimum_font_pt": 10,
                "typography": {"global_title": False, "global_footer": False},
                "boundary_bands": [[50, 0, 60, 100]], "images": [],
                "text_boxes": [{"text": "detected", "box": [10, 10, 40, 20], "owner_box": [0, 0, 50, 40],
                                "font_pt": 10, "font_weight": "normal", "font_style": "Regular",
                                "role": "status", "color": "#000000"}]}
        self.assertEqual(qa.style_failures(good), [])
        bad = deepcopy(good); bad["width_mm"] = 180
        self.assertIn("not A4 landscape width", qa.style_failures(bad))
        bad = deepcopy(good); bad["text_boxes"][0]["font_weight"] = "bold"
        self.assertIn("non-regular text weight", qa.style_failures(bad))
        bad = deepcopy(good); bad["typography"]["global_footer"] = True
        self.assertIn("global title/footer band", qa.style_failures(bad))
        bad = deepcopy(good); bad["text_boxes"][0]["font_pt"] = 9
        self.assertIn("text below 10 pt", qa.style_failures(bad))
        bad = deepcopy(good); bad["images"] = [{"box": [0, 0, 100, 100]}]
        self.assertIn("text overlaps structure image", qa.style_failures(bad))

    def test_publish_checks_font_before_writing_outputs(self):
        canvas = Image.new("RGB", (renderer.WIDTH_PX, 300), "white")
        ImageDraw.Draw(canvas).rectangle((100, 50, canvas.width - 100, 250), fill="black")
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            with self.assertRaisesRegex(ValueError, "10 pt"):
                renderer.publish(canvas, "reject", folder, [{"font_px": 30}], [], [], [])
            self.assertEqual(list(folder.iterdir()), [])


if __name__ == "__main__":
    unittest.main()