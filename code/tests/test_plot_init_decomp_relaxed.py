import runpy
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(
    str(ROOT / "scripts" / "plot_init_decomp_relaxed.py"),
    run_name="plot_init_decomp_relaxed_test",
)


class InitDecompAnnotationTests(unittest.TestCase):
    def annotation(self, short_name, operation):
        product = MODULE["PRODUCTS"][short_name]
        panel = next(item for item in product["panels"] if item.operation == operation)
        return MODULE["annotation_metadata"](product["material"], panel)

    def test_h_loss_donors_use_explicit_site_identity(self):
        expected = {
            ("H2DABCO", "N-H−"): ("H1@0", "N1@0", 0),
            ("H2DABCO", "C-H−"): ("H1A@0", "C1@0", 7),
            ("H2pz", "N-H−"): ("H00A", "N00L", 0),
            ("H2pz", "C-H−"): ("H00E", "C00N", 6),
            ("H2hpz", "N-H−"): ("H1A", "N1", 0),
            ("H2hpz", "C2-α-H−"): ("H1C", "C1", 12),
            ("H2hpz", "C3-α-H−"): ("H5A", "C5", 9),
            ("H2hpz", "C3-β-H−"): ("H4A", "C4", 6),
        }
        for key, identity in expected.items():
            with self.subTest(panel=key):
                annotation = self.annotation(*key)
                self.assertEqual(annotation["kind"], "h_loss_donor_circle")
                self.assertEqual(
                    (
                        annotation["removed_h_label"],
                        annotation["donor_label"],
                        annotation["atom_index_zero_based"],
                    ),
                    identity,
                )

    def test_opening_endpoints_come_from_calculation_constraints(self):
        expected = {
            ("H2DABCO", "C-N-open"): ("C-N", [0, 7]),
            ("H2DABCO", "C-C-open"): ("C-C", [7, 5]),
            ("H2pz", "C-N-open"): ("C-N", [0, 6]),
            ("H2pz", "C-C-open"): ("C-C", [6, 12]),
            ("H2hpz", "C2-CN-open"): ("C-N", [0, 12]),
            ("H2hpz", "C3-CN-open"): ("C-N", [0, 9]),
            ("H2hpz", "C2-CC-open"): ("C-C", [12, 15]),
            ("H2hpz", "C3-CC-open"): ("C-C", [6, 9]),
        }
        for key, identity in expected.items():
            with self.subTest(panel=key):
                annotation = self.annotation(*key)
                self.assertEqual(annotation["kind"], "opening_coordinate_dash")
                self.assertEqual(
                    (annotation["bond_type"], annotation["atom_indices_zero_based"]),
                    identity,
                )

    def test_projection_uses_mattervis_non_square_viewport(self):
        receipt = {
            "camera": {
                "position": [0.0, 0.0, 10.0],
                "target": [0.0, 0.0, 0.0],
                "up": [0.0, 1.0, 0.0],
                "projection": "orthographic",
                "fov_y_deg": 45.0,
                "near": 0.1,
                "far": 20.0,
                "ortho_scale": 2.0,
            }
        }
        camera = MODULE["camera_from_receipt"](receipt)
        projected = MODULE["CameraTransform"](camera, 1400, 1100).project_world(
            np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        ).xy
        np.testing.assert_allclose(projected[0], [700.0, 550.0])
        np.testing.assert_allclose(projected[1], [975.0, 550.0])

    def test_unknown_annotation_site_fails_closed(self):
        panel = MODULE["Panel"]("N-H−", ("H2DABCO2p_nh_rad",), "test", "not-a-site")
        with self.assertRaisesRegex(RuntimeError, "Expected one site"):
            MODULE["annotation_metadata"]("DAP-2", panel)

    def test_native_opening_line_uses_exact_atom_centers(self):
        receipt = {
            "camera": {
                "position": [0.0, 0.0, 10.0],
                "target": [0.0, 0.0, 0.0],
                "up": [0.0, 1.0, 0.0],
                "projection": "orthographic",
                "fov_y_deg": 45.0,
                "near": 0.1,
                "far": 20.0,
                "ortho_scale": 5.0,
            }
        }
        xyz = ROOT / "runtime/init_decomp/species/opt/DAP-2/H2DABCO2p_cn_bs_singlet/H2DABCO2p_cn_bs_singlet.xyz"
        annotation = self.annotation("H2DABCO", "C-N-open")
        plan, line = MODULE["native_opening_plan"](xyz, receipt, annotation)
        centers = {
            int(primitive.metadata["source_index"]): np.asarray(primitive.metadata["_raster_center"])
            for primitive in plan.viewports[0].primitives
            if primitive.metadata.get("kind") == "atom"
            and tuple(primitive.metadata.get("image_shift", ())) == (0, 0, 0)
        }
        first, second = annotation["atom_indices_zero_based"]
        np.testing.assert_allclose(line.segments[0, 0], centers[first])
        np.testing.assert_allclose(line.segments[0, 1], centers[second])
        self.assertTrue(line.depth_test)
        self.assertEqual(line.dash, MODULE["OPENING_DASH_PX"])


if __name__ == "__main__":
    unittest.main()