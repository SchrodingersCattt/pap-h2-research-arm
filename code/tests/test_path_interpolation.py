"""Tests for the two-endpoint interpolation schemes in scripts/_lib/path_interpolation.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _lib import path_interpolation as pi  # noqa: E402
import build_path_from_endpoints as builder  # noqa: E402


def regular_tetrahedron(radius: float = 1.44, centre=(0.0, 0.0, 0.0)) -> np.ndarray:
    corners = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
    ) / np.sqrt(3.0)
    return radius * corners + np.asarray(centre)


def rotation(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    angle = np.radians(angle_deg)
    cross = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * (cross @ cross)


class CellFixture(unittest.TestCase):
    """A rotating tetrahedron with a hydrogen far away, in a periodic cell."""

    cell = np.diag([24.0, 24.0, 24.0])

    def endpoints(self, angle_deg: float = 60.0):
        # 0-3 the tetrahedron, 4 its centre (chlorine), 5-6 two other atoms
        start = np.vstack(
            [
                regular_tetrahedron(1.44, (12.0, 12.0, 12.0)),
                [[12.0, 12.0, 12.0]],
                [[8.0, 6.0, 12.0]],
                [[12.0, 8.0, 6.0]],
            ]
        )
        end = start.copy()
        centre = np.array([12.0, 12.0, 12.0])
        rot = rotation([1.0, 0.0, 0.0], angle_deg)
        end[:4] = (rot @ (start[:4] - centre).T).T + centre
        # move atom 5 as well, so the band is not purely a rotation
        end[5] = np.array([8.0, 6.0, 13.0])
        return start, end
    def minimum_pair_distance(self, band: pi.Band) -> float:
        worst = np.inf
        for frame in band.images:
            distances = pi.mic_distance_matrix(frame, self.cell)
            np.fill_diagonal(distances, np.inf)
            worst = min(worst, float(distances.min()))
        return worst

    def internal_distances(self, frame: np.ndarray, group=(0, 1, 2, 3)) -> np.ndarray:
        return np.array(
            [
                np.linalg.norm(frame[i] - frame[j])
                for i in group
                for j in group
                if i < j
            ]
        )


class TestExplicitWarmStart(CellFixture):
    def test_no_selected_fragments_cannot_silently_use_atomwise_linear(self):
        for method in ("idpp", "slerp", "slerp-idpp"):
            with self.subTest(method=method), self.assertRaisesRegex(
                SystemExit, "no rigid fragments were selected"
            ):
                builder.validate_warm_start_fragments([method], [], allow_linear_baseline=False)

    def test_diagnostic_fallback_is_explicit_and_recordable(self):
        mode = builder.validate_warm_start_fragments(
            ["slerp-idpp"], [], allow_linear_baseline=True
        )
        self.assertIn("atomwise-linear", mode)
        self.assertIn("explicit", mode)
        self.assertEqual(
            builder.validate_warm_start_fragments(
                ["slerp-idpp"], [[0, 1, 2, 3]], allow_linear_baseline=False
            ),
            "fragment-slerp",
        )

    def test_empty_slerp_reproduces_the_previously_hidden_linear_path(self):
        start, end = self.endpoints(angle_deg=60.0)
        linear = pi.linear_band(start, end, self.cell, n_interior=3)
        empty = pi.slerp_band(start, end, self.cell, n_interior=3, fragments=[])
        for actual, reference in zip(empty.images, linear.images):
            np.testing.assert_allclose(actual, reference, atol=1e-12)


class TestMinimumImage(CellFixture):
    def test_mic_delta_wraps_across_the_face(self):
        positions = np.array([[0.5, 0.0, 0.0], [23.5, 0.0, 0.0]])
        delta = pi.mic_delta(positions, self.cell, 1, 0)
        self.assertAlmostEqual(float(np.linalg.norm(delta)), 1.0, places=8)

    def test_unwrap_fragment_joins_a_split_molecule(self):
        positions = np.array(
            [[23.8, 1.0, 1.0], [0.4, 1.0, 1.0], [1.4, 1.0, 1.0]]
        )
        unwrapped = pi.unwrap_fragment(positions, self.cell, [0, 1, 2])
        spread = float(np.abs(unwrapped - unwrapped.mean(axis=0)).max())
        self.assertLess(spread, 2.0)


class TestIDPPObjective(CellFixture):
    def test_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(7)
        positions = np.vstack(
            [regular_tetrahedron(1.44, (12.0, 12.0, 12.0)), [[12.0, 12.0, 12.0]]]
        ) + rng.normal(scale=0.15, size=(5, 3))
        target = pi.mic_distance_matrix(positions, self.cell) * 0.95

        value, gradient = pi.idpp_objective(positions, target, self.cell)
        self.assertGreater(value, 0.0)

        numeric = np.zeros_like(positions)
        step = 1e-6
        for atom in range(positions.shape[0]):
            for axis in range(3):
                bumped = positions.copy()
                bumped[atom, axis] += step
                plus, _ = pi.idpp_objective(bumped, target, self.cell)
                bumped[atom, axis] -= 2 * step
                minus, _ = pi.idpp_objective(bumped, target, self.cell)
                numeric[atom, axis] = (plus - minus) / (2 * step)

        np.testing.assert_allclose(gradient, numeric, rtol=1e-4, atol=1e-6)

    def test_objective_is_zero_at_the_target(self):
        positions = np.vstack(
            [regular_tetrahedron(1.44, (12.0, 12.0, 12.0)), [[12.0, 12.0, 12.0]]]
        )
        target = pi.mic_distance_matrix(positions, self.cell)
        value, gradient = pi.idpp_objective(positions, target, self.cell)
        self.assertAlmostEqual(value, 0.0, places=12)
        self.assertAlmostEqual(float(np.abs(gradient).max()), 0.0, places=8)

    def test_frozen_atoms_keep_their_warm_start_positions(self):
        start, end = self.endpoints()
        free = np.ones(start.shape[0])
        free[:5] = 0.0
        band = pi.idpp_band(
            start, end, self.cell, n_interior=5, free=free, steps=200, ftol=1e-4
        )
        guess = pi.linear_band(start, end, self.cell, n_interior=5)
        for frame, warm in zip(band.images[1:-1], guess.images[1:-1]):
            np.testing.assert_allclose(frame[:5], warm[:5], atol=1e-12)

        targets = pi.endpoint_distance_targets(
            start, end, self.cell, np.linspace(0.0, 1.0, 7)[1:-1]
        )
        for k, (frame, target) in enumerate(zip(guess.images[1:-1], targets)):
            before, _ = pi.idpp_objective(frame, target, self.cell, free)
            after = band.diagnostics["per_image"][k]["final_value"]
            self.assertLessEqual(after, before + 1e-12)


class TestSchemesAgainstTheDocumentedFailure(CellFixture):
    def test_endpoints_are_returned_exactly(self):
        start, end = self.endpoints()
        for method in ("linear", "idpp", "slerp", "slerp-idpp"):
            with self.subTest(method=method):
                band = self.build(method, start, end)
                np.testing.assert_allclose(band.images[0], start, atol=1e-12)
                np.testing.assert_allclose(
                    band.images[-1], pi.unwrap_against(start, end, self.cell), atol=1e-10
                )
                report = pi.band_report(band)
                self.assertLess(report["end_endpoint_error_A"], 1e-10)

    def test_slerp_endpoints_stay_exact_when_the_fragment_is_not_quite_rigid(self):
        start, end = self.endpoints(angle_deg=40.0)
        # a small internal change inside the rigid group, as a real anion has
        end = end.copy()
        end[3] += np.array([0.0, 0.0, 0.04])
        band = pi.slerp_band(
            start, end, self.cell, n_interior=9, fragments=[list(range(4))]
        )
        np.testing.assert_allclose(
            band.images[-1][:4],
            pi.unwrap_against(start, end, self.cell)[:4],
            atol=1e-10,
        )
        report = pi.band_report(band)
        self.assertLess(report["end_endpoint_error_A"], 1e-10)

    def build(self, method: str, start: np.ndarray, end: np.ndarray) -> pi.Band:
        fragments = [list(range(4))]
        if method == "linear":
            return pi.linear_band(start, end, self.cell, n_interior=11)
        if method == "idpp":
            return pi.idpp_band(start, end, self.cell, n_interior=11, steps=300, ftol=1e-3)
        if method == "slerp":
            return pi.slerp_band(start, end, self.cell, n_interior=11, fragments=fragments)
        return pi.slerp_idpp_band(
            start, end, self.cell, n_interior=11, fragments=fragments, steps=300, ftol=1e-3
        )

    def test_linear_shortens_the_tetrahedron_and_the_rigid_schemes_do_not(self):
        """The failure the molecular-crystal paper names: linear passes atoms through each other."""

        start, end = self.endpoints(angle_deg=60.0)
        reference = self.internal_distances(start)

        linear = self.build("linear", start, end)
        slerp = self.build("slerp", start, end)

        linear_internal = np.array(
            [self.internal_distances(frame) for frame in linear.images]
        )
        slerp_internal = np.array(
            [self.internal_distances(frame) for frame in slerp.images]
        )

        linear_shortfall = float(np.abs(linear_internal - reference).max())
        slerp_shortfall = float(np.abs(slerp_internal - reference).max())

        self.assertGreater(linear_shortfall, 0.10)
        self.assertLess(slerp_shortfall, 1e-10)

    def test_idpp_raises_the_closest_contact_above_the_linear_band(self):
        start, end = self.endpoints(angle_deg=60.0)
        linear = self.build("linear", start, end)
        idpp = self.build("idpp", start, end)
        self.assertLess(
            self.minimum_pair_distance(linear), self.minimum_pair_distance(idpp)
        )

    def test_slerp_keeps_the_tetrahedron_rigid_at_every_image(self):
        start, end = self.endpoints(angle_deg=75.0)
        band = self.build("slerp", start, end)
        reference = self.internal_distances(start)
        for k, frame in enumerate(band.images):
            with self.subTest(image=k):
                np.testing.assert_allclose(
                    self.internal_distances(frame), reference, atol=1e-10
                )

    def test_slerp_follows_the_geodesic_not_the_chord(self):
        start, end = self.endpoints(angle_deg=90.0)
        total = pi.fragment_deformation(start, end, self.cell, [0, 1, 2, 3])["rotation_deg"]
        self.assertAlmostEqual(total, 90.0, delta=0.5)

        band = self.build("slerp", start, end)
        middle = band.images[len(band.images) // 2]
        half = pi.fragment_deformation(start, middle, self.cell, [0, 1, 2, 3])["rotation_deg"]
        self.assertAlmostEqual(half, total / 2.0, delta=0.2)

        # and the linear band does not: its midpoint is a shrunken, not rotated, body
        linear = self.build("linear", start, end)
        linear_middle = linear.images[len(linear.images) // 2]
        shrink = pi.fragment_deformation(
            start, linear_middle, self.cell, [0, 1, 2, 3]
        )
        self.assertGreater(shrink["deformation_A"], 0.05)


class TestBandReport(CellFixture):
    def test_report_flags_a_forced_clash(self):
        start, end = self.endpoints()
        band = pi.linear_band(start, end, self.cell, n_interior=3)
        band.images[2] = band.images[2].copy()
        band.images[2][0] = band.images[2][1] + np.array([0.4, 0.0, 0.0])
        report = pi.band_report(band, clash_limit=1.2)
        self.assertIn(2, report["clash_images"])
        self.assertLess(report["closest_contact_A_overall"], 1.2)

    def test_a_normal_bond_is_not_reported_as_a_clash(self):
        """The error this check exists to avoid: X-H is 1.0 A and is not a collision."""

        start, end = self.endpoints()
        band = pi.linear_band(start, end, self.cell, n_interior=3)
        pairs = {(4, 0), (4, 1), (4, 2), (4, 3), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}
        report = pi.band_report(band, covalent_pairs=pairs, clash_limit=1.2)
        self.assertEqual(report["clash_images"], [])
        self.assertGreater(report["closest_contact_A_overall"], 2.0)

    def test_squeeze_sees_a_rigid_group_pushed_along_a_chord(self):
        start, end = self.endpoints(angle_deg=90.0)
        fragments = [list(range(4))]
        linear = pi.linear_band(start, end, self.cell, n_interior=9)
        slerp = pi.slerp_band(
            start, end, self.cell, n_interior=9, fragments=fragments
        )
        linear_report = pi.band_report(linear)
        slerp_report = pi.band_report(slerp)
        self.assertGreater(linear_report["worst_squeeze_A"], 0.2)
        self.assertGreater(linear_report["squeezed_pair_count"], 0)
        self.assertLess(
            slerp_report["worst_squeeze_A"], linear_report["worst_squeeze_A"]
        )
        # the rigid body itself is never squeezed, whatever the rest of the cell does
        for i, j, _ in slerp_report["squeezed_pairs"]:
            self.assertFalse(i < 4 and j < 4)

    def test_report_measures_the_transfer_with_site_indices(self):
        start, end = self.endpoints()
        end[5] = start[5] + np.array([0.0, 0.0, 1.2])
        band = pi.linear_band(start, end, self.cell, n_interior=4)
        site = {
            "donor_nitrogen": 5,
            "transferred_hydrogen": 6,
            "acceptor_oxygen": 0,
            "chlorine": 4,
        }
        report = pi.band_report(band, site=site)
        self.assertEqual(len(report["cl_o_A"]), band.n_images)
        self.assertTrue(report["cl_o_max_deviation_from_reactant_A"] >= 0.0)
        self.assertIn("cl_o_spread_A", report)


if __name__ == "__main__":
    unittest.main()
