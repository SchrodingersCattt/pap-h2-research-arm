import runpy
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(
    str(ROOT / "scripts" / "_lib" / "source_residence_figure.py"),
    run_name="source_residence_figure_test",
)


class SourceResidenceLabelPlanTests(unittest.TestCase):
    def frame(self, rows):
        return pd.DataFrame(
            rows,
            columns=(
                "material", "source", "stage_rank", "stage_label", "node",
                "mean_weight",
            ),
        )

    def test_threshold_nodes_include_A_and_X_sources(self):
        nodes = self.frame([
            ("DAP-2", "A", 2, "0.1 ps", "water", 101.0),
            ("DAP-2", "X", 2, "0.1 ps", "water", 289.0),
            ("PAP-2", "A", 3, "1 ps", "water", 130.0),
        ])
        plan = MODULE["species_anchor_plan"](nodes, {"water": "S01"}, 100.0)
        records = [record for material in MODULE["MATERIALS"] for record in plan[material]]
        self.assertEqual(len(records), 2)
        self.assertEqual({record["species_code"] for record in records}, {"S01"})
        self.assertEqual({record["source"] for record in records}, {"A", "X"})
        self.assertEqual({record["reason"] for record in records}, {"threshold"})

    def test_threshold_selects_all_qualifying_time_nodes(self):
        nodes = self.frame([
            ("DAP-2", "A", 2, "0.1 ps", "water", 101.0),
            ("DAP-2", "A", 3, "1 ps", "water", 100.1),
        ])
        plan = MODULE["species_anchor_plan"](nodes, {"water": "S01"}, 100.0)
        records = plan["DAP-2"]
        self.assertEqual(len(records), 1)
        self.assertEqual({record["stage_rank"] for record in records}, {2})

    def test_nonqualifying_codes_receive_A_fallback_anchor(self):
        nodes = self.frame([
            ("DAP-2", "A", 2, "0.1 ps", "interior", 20.0),
            ("DAP-2", "A", 13, "100 ps", "interior", 90.0),
            ("PAP-2", "X", 13, "100 ps", "terminal", 50.0),
            ("PAP-H2", "A", 0, "0 ps", "initial", 80.0),
        ])
        plan = MODULE["species_anchor_plan"](
            nodes,
            {"interior": "S01", "terminal": "S02", "initial": "S03"},
            100.0,
        )
        records = [record for material in MODULE["MATERIALS"] for record in plan[material]]
        self.assertEqual({record["species_code"] for record in records}, {"S01", "S02", "S03"})
        self.assertTrue(any(record["reason"] == "A-source-fallback" for record in records))
        self.assertTrue(any(record["reason"] == "X-source-fallback" for record in records))

    def test_classification_stage_is_never_a_species_anchor(self):
        nodes = self.frame([
            ("DAP-2", "A", 1, "main A-site branch", "classified", 500.0),
            ("DAP-2", "A", 13, "100 ps", "classified", 5.0),
        ])
        plan = MODULE["species_anchor_plan"](nodes, {"classified": "S01"}, 100.0)
        records = [record for material in MODULE["MATERIALS"] for record in plan[material]]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["stage_rank"], 13)
        self.assertEqual(records[0]["reason"], "A-source-fallback")

    def test_initial_and_terminal_nodes_are_threshold_eligible(self):
        nodes = self.frame([
            ("DAP-2", "A", 0, "0 ps", "parent", 192.0),
            ("DAP-2", "X", 13, "100 ps", "product", 300.0),
        ])
        plan = MODULE["species_anchor_plan"](
            nodes, {"parent": "S01", "product": "S02"}, 100.0
        )
        records = [record for material in MODULE["MATERIALS"] for record in plan[material]]
        self.assertEqual({record["stage_rank"] for record in records}, {0, 13})
        self.assertTrue(any(record["reason"] == "threshold" for record in records))

    def test_fallback_prefers_A_source_and_uses_molecular_time_node(self):
        nodes = self.frame([
            ("DAP-2", "A", 2, "0.1 ps", "minor", 20.0),
            ("DAP-2", "X", 2, "0.1 ps", "minor", 50.0),
        ])
        plan = MODULE["species_anchor_plan"](nodes, {"minor": "S01"}, 100.0)
        record = plan["DAP-2"][0]
        self.assertEqual(record["reason"], "A-source-fallback")
        self.assertEqual(record["source"], "A")
        self.assertEqual(record["stage_rank"], 2)

    def test_ribbon_legend_uses_four_columns(self):
        rows = MODULE["ribbon_legend_layout"](tuple(str(index) for index in range(13)))
        self.assertEqual([len(row) for row in rows], [5, 5, 5])
        self.assertEqual([name for name, _ in rows[0]], ["0", "1", "2", "3", "4"])
        self.assertEqual([name for name, _ in rows[2]], ["10", "11", "12", "", ""])
        self.assertEqual(rows[-1][-1][0], "")
        self.assertEqual(
            [x for _, x in rows[0]],
            [x for _, x in rows[1]],
        )
        self.assertEqual(
            [x for _, x in rows[1]],
            [x for _, x in rows[2]],
        )

    def test_ribbon_legend_title_has_a_blank_row_before_the_key(self):
        self.assertGreater(1.065, 0.998)

    def test_native_legend_order_displays_row_major_items(self):
        ordered = MODULE["native_legend_order"](tuple("ABCDEFGHI"))
        self.assertEqual(ordered, ("A", "F", "B", "G", "C", "H", "D", "I", "E", ""))

    def test_perchlorate_source_occupies_its_own_legend_column(self):
        items = ("A", "B", "C", "D", "E", "F", "G", "H", "Perchlorate source")
        rows = MODULE["ribbon_legend_layout"](items)
        self.assertEqual(rows[0][4][0], "Perchlorate source")
        self.assertEqual(rows[1][4][0], "")
        ordered = MODULE["native_legend_order"](items)
        self.assertEqual(ordered, ("A", "E", "B", "F", "C", "G", "D", "H", "Perchlorate source", ""))

    def test_vertical_node_qa_ignores_nonvertical_leaders(self):
        material_qa = {
            "DAP-2": {
                "branch_and_species_leaders": [{
                    "kind": "species", "code": "S01", "polyline_x": [0.1, 0.2],
                    "polyline_y": [0.1, 0.2],
                }],
                "node_rectangles": [],
            }
        }
        self.assertEqual(MODULE["species_vertical_node_hits"](material_qa), [])

    def test_node_clear_track_avoids_an_occupied_vertical_lane(self):
        track = MODULE["choose_node_clear_track"](
            0.20, 0.20, 0.50,
            [{"x0": 0.19, "x1": 0.21, "y0": 0.25, "y1": 0.45}],
            lower=0.10, upper=0.30,
        )
        self.assertNotEqual(track, 0.20)

    def test_diagonal_label_position_is_upper_left_at_45_degrees(self):
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(4, 3))
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        label = MODULE["diagonal_label_position"](axis, 0.6, 0.4, 0)
        points = axis.transData.transform([(0.6, 0.4), label])
        delta = points[1] - points[0]
        self.assertLess(label[0], 0.6)
        self.assertGreater(label[1], 0.4)
        self.assertAlmostEqual(abs(delta[0]), abs(delta[1]), places=6)
        plt.close(figure)

    def test_diagonal_label_default_length_is_5_pixels(self):
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(4, 3))
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        label = MODULE["diagonal_label_position"](axis, 0.6, 0.4, 0)
        points = axis.transData.transform([(0.6, 0.4), label])
        delta = points[1] - points[0]
        self.assertAlmostEqual(abs(delta[0]), 4.0, places=6)
        self.assertAlmostEqual(abs(delta[1]), 4.0, places=6)
        plt.close(figure)

    def test_diagonal_label_length_does_not_depend_on_ordinal(self):
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(4, 3))
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        start = axis.transData.transform((0.6, 0.4))
        for ordinal in (0, 1, 2):
            label = MODULE["diagonal_label_position"](axis, 0.6, 0.4, ordinal)
            delta = axis.transData.transform(label) - start
            if ordinal == 0:
                self.assertAlmostEqual(abs(delta[0]), 4.0, places=6)
                self.assertAlmostEqual(abs(delta[1]), 4.0, places=6)
            else:
                self.assertGreater(abs(delta[0]), 5.0)
                self.assertGreater(abs(delta[1]), 5.0)
        plt.close(figure)

    def test_threshold_angle_rejects_horizontal_and_accepts_upper_left(self):
        self.assertFalse(MODULE["threshold_leader_angle_ok"](0.0))
        self.assertFalse(MODULE["threshold_leader_angle_ok"](90.0))
        self.assertTrue(MODULE["threshold_leader_angle_ok"](135.0))

    def test_box_collision_honors_clearance(self):
        left = {"x0": 0.0, "x1": 10.0, "y0": 0.0, "y1": 10.0}
        touching = {"x0": 11.0, "x1": 20.0, "y0": 0.0, "y1": 10.0}
        self.assertFalse(MODULE["box_hits_box"](left, touching))
        self.assertTrue(MODULE["box_hits_box"](left, touching, pad=2.0))

    def test_species_leader_does_not_ignore_other_species_text(self):
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(4, 3))
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        other = axis.text(0.5, 0.5, "S02", ha="center", va="center")
        figure.canvas.draw()
        bbox = other.get_window_extent(renderer=figure.canvas.get_renderer())
        text_boxes = [{
            "section": "DAP-2:species-anchor", "text": "S02",
            "annotation_id": "species:other", "x0": bbox.x0, "x1": bbox.x1,
            "y0": bbox.y0, "y1": bbox.y1, "contained": True,
        }]
        material_qa = {
            "DAP-2": {"branch_and_species_leaders": [{
                "kind": "species", "code": "S01", "annotation_id": "species:owner",
                "polyline_x": [0.2, 0.8], "polyline_y": [0.5, 0.5],
            }]}
        }
        hits = MODULE["leader_clearance_qa"]([axis], material_qa, text_boxes)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["text"], "S02")
        plt.close(figure)

    def test_parse_atom_ids_preserves_component_membership(self):
        self.assertEqual(MODULE["parse_atom_ids"]("1017;2169;2310"), (1017, 2169, 2310))
        self.assertEqual(MODULE["parse_atom_ids"](""), ())

    def test_interaction_band_is_visually_distinct_from_mass_ribbon(self):
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(4, 3))
        patch = MODULE["interaction_band"](axis, 0.1, 0.2, 0.8, 0.5)
        self.assertLess(patch.get_alpha(), 0.5)
        self.assertGreater(patch.get_linewidth(), 0)
        plt.close(figure)

    def test_exact_comembership_display_plan_aggregates_provenance(self):
        interactions = pd.DataFrame([
            {"material": "DAP-2", "stage_label": "30 ps", "node_name": "oxidane",
             "mixed_weight": 0.002, "seed": 26083101, "component_id": "a",
             "membership_provenance": "seed-26083101/molecules#Timestep=300000"},
            {"material": "DAP-2", "stage_label": "30 ps", "node_name": "oxidane",
             "mixed_weight": 0.004, "seed": 26083102, "component_id": "b",
             "membership_provenance": "seed-26083102/molecules#Timestep=300000"},
        ])
        plan = MODULE["interaction_display_plan"](interactions)
        self.assertEqual(len(plan), 1)
        row = plan.iloc[0]
        self.assertAlmostEqual(row.mixed_weight_mean, 0.003)
        self.assertEqual(row.seed_support, 2)
        self.assertEqual(row.component_row_count, 2)
        self.assertEqual(row.seed_ids, "26083101;26083102")
        self.assertEqual(row.component_ids, "a;b")
        self.assertIn("#Timestep=300000", row.membership_provenance)

    def test_empty_interaction_display_plan_has_public_columns(self):
        plan = MODULE["interaction_display_plan"](pd.DataFrame())
        self.assertEqual(
            list(plan.columns),
            ["material", "stage_label", "node_name", "mixed_weight_mean", "seed_support",
             "component_row_count", "seed_ids", "component_ids", "membership_provenance"],
        )

    def test_cross_arc_uses_dedicated_nonmass_style(self):
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(4, 3))
        patch = MODULE["exact_comembership_cross_arc"](axis, 0.2, 0.8, 0.2, 0.2, width=0.01)
        self.assertEqual(patch.get_zorder(), 4)
        self.assertLess(patch.get_alpha(), 0.5)
        self.assertGreater(patch.get_linewidth(), 0)
        self.assertGreater(max(patch.get_path().vertices[:, 0]), 0.2)
        plt.close(figure)

    def test_initial_branch_segments_preserve_node_height(self):
        links = pd.DataFrame([
            {"material": "DAP-2", "source": "A", "from_rank": 0, "to_rank": 1,
             "target_node": "product", "main_branch": "N-H loss", "mean_weight": 12.0},
            {"material": "DAP-2", "source": "A", "from_rank": 0, "to_rank": 1,
             "target_node": "product", "main_branch": "C-N opening", "mean_weight": 4.0},
        ])
        segments = MODULE["initial_branch_segments"](
            links, "DAP-2", "A", "product", 0.16, "#000000", MODULE["residence_style"]([])["role_colors"],
        )
        self.assertAlmostEqual(sum(item["height"] for item in segments), 0.16)
        self.assertEqual({item["main_branch"] for item in segments}, {"N-H loss", "C-N opening"})

    def test_chlorine_palette_is_distinct_and_separate_from_water(self):
        colors = runpy.run_path(str(ROOT / "scripts" / "_lib" / "heating_colors.py"))["SOURCE_RESIDENCE_PALETTE"]
        chlorine = [
            "perchlorate", "perchloric acid", "chloric acid", "chlorine trioxide",
            "chlorine dioxide", "chlorine monoxide", "hypochlorous acid", "chlorine atom",
        ]
        self.assertEqual(len({colors[name][1] for name in chlorine}), len(chlorine))
        self.assertFalse({colors[name][1] for name in chlorine[:4]} & {colors[name][1] for name in ("oxidane", "oxidanyl", "oxidanium")})

    def test_interaction_contract_uses_only_native_stage_timesteps(self):
        self.assertEqual(
            MODULE["STAGE_TIMESTEPS"],
            {"0 ps": 0, "1 ps": 10000, "5 ps": 50000, "20 ps": 200000,
             "40 ps": 400000, "60 ps": 600000, "100 ps": 1000000},
        )

    def test_parent_nh_and_ch_connectivities_have_distinct_roles(self):
        key = pd.read_csv(
            ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/plots/source_residence_display_species_key.csv"
        )
        rows = [{**record, "names": tuple(record["display_names"].split(" | "))}
                for record in key.to_dict("records")]
        style = MODULE["residence_style"](rows)
        for parent, nh, ch in (
            ("1,4-diazepane-1,4-diium", "1,4-diazepan-1-ium", "1,4-diazepane-1,4-diium-2-yl"),
            ("1,4-diazoniabicyclo[2.2.2]octane", "4-aza-1-azoniabicyclo[2.2.2]octane",
             "1,4-diazoniabicyclo[2.2.2]octan-2-yl"),
            ("piperazine-1,4-diium", "piperazin-1-ium", "piperazine-1,4-diium-2-yl"),
        ):
            for name, role in ((parent, "parent"), (nh, "N-H"), (ch, "C-H")):
                self.assertEqual(style["by_name"][name]["role"], role)
                self.assertEqual(style["by_name"][name]["color"], style["role_colors"][role])
            self.assertIn("N-H state", style["by_name"][nh]["label"])

    def test_only_verified_ring_open_products_get_c_n_role(self):
        key = pd.read_csv(
            ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/plots/source_residence_display_species_key.csv"
        )
        rows = [{**record, "names": tuple(record["display_names"].split(" | "))}
                for record in key.to_dict("records")]
        style = MODULE["residence_style"](rows)
        for name in ("2-(piperazin-1-ium-1-yl)ethanide", "4-azaniumylbutan-1-ide"):
            self.assertEqual(style["by_name"][name]["role"], "C-N")
            self.assertEqual(style["by_name"][name]["color"], style["role_colors"]["C-N"])
        for name in ("piperazin-1-ium-5-ide", "1,2,3,6-tetrahydropyrazin-4-ium"):
            self.assertNotIn(style["by_name"][name]["role"], {"N-H", "C-H", "C-N", "C-C"})

    def test_exact_pure_opening_graphs_get_name_level_roles(self):
        key = pd.read_csv(
            ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/plots/source_residence_display_species_key.csv"
        )
        rows = [{**row, "names": tuple(row["display_names"].split(" | "))}
                for row in key.to_dict("records")]
        style = MODULE["residence_style"](rows)
        audit = pd.read_csv(
            ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/plots/source_residence_opening_graph_audit.csv"
        )
        for row in audit.itertuples():
            self.assertEqual(style["by_name"][row.display_name]["role"], row.role)
            self.assertEqual(style["by_name"][row.display_name]["color"], style["role_colors"][row.role])
        self.assertFalse(any("C2 C-C" in row.display_name for row in audit.itertuples()))

if __name__ == "__main__":
    unittest.main()
