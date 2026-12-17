"""Camera-only H-loss readability and geometry-preservation regressions."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "algorithm/MatterVis"))
from _lib.second_decomp_camera import PANEL_SIZE, ORTHO_SCALE, camera_metrics, screen_basis, select_camera, visibility_rank
from _lib.second_decomp import apply_edits
from mat_viewer.render.camera import CameraTransform
from mat_viewer.render.contracts import CameraSpec
from plot_init_decomp import CAMERA_CONTRACT


def graph(atoms, bonds):
    result = nx.Graph()
    for i, (element, xyz) in enumerate(atoms):
        result.add_node(i, element=element, xyz=list(xyz), label=f"{element}{i}")
    result.add_edges_from(bonds)
    return result


class CameraMetricTests(unittest.TestCase):
    def test_projection_basis_matches_native_renderer(self):
        direction, up = (.8, -.3, .5), (0, 1, 0)
        points = np.asarray([[0, 0, 0], [1, 2, .4], [-1, .3, 2]])
        center = points.mean(axis=0)
        camera = CameraSpec.looking_along(direction, up=up, target=center, ortho_scale=ORTHO_SCALE)
        actual = CameraTransform(camera, *PANEL_SIZE).project_world(points).xy
        right, vertical, _ = screen_basis(direction, up)
        scale = PANEL_SIZE[1] / (2 * ORTHO_SCALE)
        expected = np.column_stack((PANEL_SIZE[0] / 2 + (points - center) @ right * scale,
                                    PANEL_SIZE[1] / 2 - (points - center) @ vertical * scale))
        np.testing.assert_allclose(actual, expected)

    def test_end_on_hidden_h_is_not_mistaken_for_visible_view_volume(self):
        parent = graph([("N", (0, 0, 0)), ("H", (0, 0, -1))], [(0, 1)])
        end_on = camera_metrics(parent, {"view_direction": [0, 0, 1], "camera_up": [0, 1, 0]})
        side = camera_metrics(parent, {"view_direction": [0, 1, 0], "camera_up": [0, 0, 1]})
        self.assertEqual(end_on["hidden_h_count"], 1)
        self.assertEqual(end_on["short_h_bond_count"], 1)
        self.assertEqual(side["hidden_h_count"], 0)
        self.assertAlmostEqual(side["minimum_h_projected_fraction"], 1)

    def test_foreground_bond_is_an_occluder_not_just_atoms(self):
        parent = graph([("H", (0, 0, 0)), ("N", (0, -1, 0)),
                        ("C", (-.5, 0, 1)), ("C", (.5, 0, 1))], [(0, 1), (2, 3)])
        profile = {"view_direction": [0, 0, 1], "camera_up": [0, 1, 0]}
        before = camera_metrics(parent, profile)["minimum_h_visible_fraction"]
        parent.remove_edge(2, 3)
        after = camera_metrics(parent, profile)["minimum_h_visible_fraction"]
        self.assertLess(before, after)
        self.assertEqual(after, 1)

    def test_selection_is_deterministic_and_does_not_rotate_coordinates(self):
        parent = graph([("N", (0, 0, 0)), ("H", (0, 0, -1)),
                        ("C", (1.3, 0, 0)), ("H", (1.3, 1, 0))], [(0, 1), (0, 2), (2, 3)])
        before = deepcopy(parent)
        reference = {"view_direction": [0, 0, 1], "camera_up": [0, 1, 0]}
        first, second = select_camera(parent, reference), select_camera(parent, reference)
        self.assertEqual(first, second)
        self.assertEqual(dict(parent.nodes(data=True)), dict(before.nodes(data=True)))
        self.assertEqual(set(parent.edges), set(before.edges))
        self.assertLess(visibility_rank(first["selected"]["metrics"]), visibility_rank(first["baseline"]["metrics"]))
        self.assertGreaterEqual(first["selected"]["metrics"]["canvas_clearance_px"], 20)
        self.assertEqual(first["ortho_scale"], 3.4)


CATALOG = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/second_decomp/second_decomp_catalog.json"


@unittest.skipUnless(CATALOG.is_file(), "local catalog required for complete candidate-camera regression")
class CandidateCameraTests(unittest.TestCase):
    def test_one_parent_selected_camera_preserves_h_visibility_for_all_candidates(self):
        catalog = json.loads(CATALOG.read_text())
        keys = {"DAP-2": "DAP", "PAP-2": "PAP2", "PAP-H2": "PAPH2"}
        for material, data in catalog["materials"].items():
            parent = nx.Graph()
            parent.add_nodes_from((a["index"], {k: v for k, v in a.items() if k != "index"}) for a in data["atoms"])
            parent.add_edges_from(data["bonds"])
            selection = select_camera(parent, CAMERA_CONTRACT[keys[material]])
            self.assertLess(visibility_rank(selection["selected"]["metrics"]), visibility_rank(selection["baseline"]["metrics"]))
            for candidate in data["candidates"]:
                final = apply_edits(parent, candidate["edits"])
                metrics = camera_metrics(final, selection["selected"]["profile"], target=selection["target"])
                self.assertEqual(metrics["hidden_h_count"], 0, candidate["id"])
                self.assertEqual(metrics["short_h_bond_count"], 0, candidate["id"])
                self.assertGreaterEqual(metrics["canvas_clearance_px"], 20, candidate["id"])


if __name__ == "__main__":
    unittest.main()