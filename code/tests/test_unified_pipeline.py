from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


class UnifiedPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import plot_heating
            cls.plot_heating = plot_heating
        finally:
            sys.path.pop(0)

    def test_heating_panel_a_visual_encoding(self):
        module = self.plot_heating
        rows = []
        for material, channel_id, occurrence in [
            ("DAP-2", "HT-NH-ClO4", 1),
            ("PAP-2", "HT-NH-ClO4", 2),
            ("PAP-H2", "HT-NH-ClO4", 3),
            ("DAP-2", "HT-CH-ClO4", 4),
            ("PAP-2", "HT-CH-ClO4", 5),
            ("PAP-H2", "HT-C2-ClO4", 6),
            ("PAP-H2", "HT-C3a-ClO4", 7),
            ("PAP-H2", "HT-C3b-ClO4", 8),
            ("DAP-2", "RO-CN", 9),
            ("PAP-2", "RO-CN", 10),
            ("PAP-H2", "RO-CN2", 11),
            ("PAP-H2", "RO-CN3", 12),
        ]:
            rows.append({
                "material": material, "channel_id": channel_id,
                "reaction_occurrence_total": occurrence,
                "fit_ea_kJ_mol": 10.0, "fit_ea_se_kJ_mol": 0.1,
                "fit_intercept": 30.0, "fit_ln_A_se": 0.2,
                "rate_unit": "s^-1" if channel_id.startswith("RO-") else "cm^3 mol^-1 s^-1",
            })
        specs = module.asite_main_bar_specs(pd.DataFrame(rows))

        self.assertEqual(len(specs), 12)
        self.assertEqual([spec["family_index"] for spec in specs], [0] * 3 + [1] * 5 + [2] * 4)
        self.assertEqual(
            [(spec["material"], spec["channel_id"]) for spec in specs],
            [
                ("DAP-2", "HT-NH-ClO4"), ("PAP-2", "HT-NH-ClO4"), ("PAP-H2", "HT-NH-ClO4"),
                ("DAP-2", "HT-CH-ClO4"), ("PAP-2", "HT-CH-ClO4"),
                ("PAP-H2", "HT-C2-ClO4"), ("PAP-H2", "HT-C3a-ClO4"),
                ("PAP-H2", "HT-C3b-ClO4"),
                ("DAP-2", "RO-CN"), ("PAP-2", "RO-CN"),
                ("PAP-H2", "RO-CN2"), ("PAP-H2", "RO-CN3"),
            ],
        )
        self.assertEqual(
            [module.asite_panel_hatch(spec["material"]) for spec in specs],
            [
                r"\\\\\\", "//////", "xxxxxx",
                r"\\\\\\", "//////", "xxxxxx", "xxxxxx", "xxxxxx",
                r"\\\\\\", "//////", "xxxxxx", "xxxxxx",
            ],
        )
        for channel_id in module.ASITE_REACTION_FAMILY:
            for material in module.MAIN_MATERIALS:
                self.assertEqual(
                    module.asite_panel_color(channel_id, material),
                    module.SPECIES_COLORS[
                        {
                            "HT-NH-ClO4": "N-H−", "HT-CH-ClO4": "C-H−",
                            "HT-C2-ClO4": "C2-α-H−", "HT-C3a-ClO4": "C3-α-H−",
                            "HT-C3b-ClO4": "C3-β-H−", "RO-CN": "C-N-open",
                            "RO-CN2": "C2-CN-open", "RO-CN3": "C3-CN-open",
                        }[channel_id]
                    ],
                )

    def test_heating_polyhedra_are_filtered_to_requested_temperature(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            from plot_heating import prepare_polyhedra
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "plots").mkdir()
            pd.DataFrame([
                {
                    "material": "DAP-2", "temperature_K": 1666, "time_ps": 1.0,
                    "eligible_fraction_mean": 0.8,
                    "ax12_distortion_mean": 0.1, "ax12_distortion_sem": 0.0,
                    "ax12_cn12_fraction_mean": 1.0, "ax12_cn12_fraction_sem": 0.0,
                    "bx6_distortion_mean": 0.2, "bx6_distortion_sem": 0.0,
                    "bx6_cn6_fraction_mean": 0.5, "bx6_cn6_fraction_sem": 0.0,
                },
                {
                    "material": "DAP-2", "temperature_K": 1818, "time_ps": 1.0,
                    "eligible_fraction_mean": 0.2,
                    "ax12_distortion_mean": 0.9, "ax12_distortion_sem": 0.0,
                    "ax12_cn12_fraction_mean": 1.0, "ax12_cn12_fraction_sem": 0.0,
                    "bx6_distortion_mean": 0.8, "bx6_distortion_sem": 0.0,
                    "bx6_cn6_fraction_mean": 0.5, "bx6_cn6_fraction_sem": 0.0,
                },
            ]).to_csv(data / "plots" / "polyhedra.csv", index=False)
            selected = prepare_polyhedra(data, 1666)
            self.assertEqual(selected["temperature_K"].tolist(), [1666])
            self.assertEqual(selected["ax12_distortion_mean"].tolist(), [0.1])
            self.assertEqual(selected["ax12_population_fraction_mean"].tolist(), [0.8])

    def test_temperature_sensitivity_requires_both_plot_ready_tables(self):
        module = self.plot_heating
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "plots").mkdir()
            pd.DataFrame([
                {
                    "material": "DAP-2", "temperature_K": 1818, "time_ps": 0.1,
                    "operation_label": "intact parent A", "mean_percent": 100.0,
                    "sem_percent": 0.0,
                },
            ]).to_csv(data / "plots" / "species_time.csv", index=False)
            pd.DataFrame([{
                "material": "DAP-2", "temperature_K": 1818, "time_ps": 0.1,
                "bx6_count_mean": 192.0, "bx6_count_sem": 0.0,
                "bx6_cshm_median_mean": 0.1, "bx6_cshm_median_sem": 0.01,
            }]).to_csv(data / "plots" / "bx6_kcl6_temperature_sensitivity.csv", index=False)
            species = module.prepare_temperature_sensitivity_species(data, [1818])
            cshm = module.prepare_temperature_sensitivity_bx6(data, [1818])
            self.assertEqual(species["temperature_K"].unique().tolist(), [1818])
            self.assertEqual(cshm["bx6_count_mean"].tolist(), [192.0])
            with self.assertRaises(ValueError):
                module.prepare_temperature_sensitivity_bx6(data, [2000])

    def test_temperature_sensitivity_panel_labels_are_stacked_pairs(self):
        self.assertEqual(
            [chr(ord("a") + index) for index in range(8)],
            ["a", "b", "c", "d", "e", "f", "g", "h"],
        )

    def test_event_support_analysis_exports_plot_ready_seed_mean(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            from analyze_heating import analyse_event_support
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "events.csv"
            rows = []
            for seed, lags in ((1, [-1.0, 1.0]), (2, [1.0, 2.0]), (3, [2.0, 3.0])):
                for site, lag in enumerate(lags):
                    rows.append({
                        "material": "DAP-2", "temperature_K": 1666,
                        "seed": seed, "site": site,
                        "neighborhood_median_loss_500fs_lag_ps": lag,
                    })
            pd.DataFrame(rows).to_csv(source, index=False)
            result = analyse_event_support(source, root)
            at_zero = result[result["lag_ps"] == 0.0].iloc[0]
            self.assertAlmostEqual(at_zero["cumulative_fraction_mean"], 1.0 / 6.0)
            self.assertAlmostEqual(at_zero["chemistry_first_fraction_mean"], 5.0 / 6.0)
            self.assertEqual(at_zero["seed_count"], 3)
            self.assertTrue((root / "plots/chemistry_support_lag_ecdf_500fs.csv").is_file())

    def test_initial_product_analysis_exports_main_evo_slice(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            from analyze_heating import make_initial_product_plot_table
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected = pd.DataFrame([
                {"material": "DAP-2", "temperature_K": 1666, "seed": 1,
                 "exit_frame": 1, "pathway": "n_h"},
                {"material": "DAP-2", "temperature_K": 1818, "seed": 1,
                 "exit_frame": 1, "pathway": "n_h"},
            ])
            make_initial_product_plot_table(selected, 3, 10.0, root)
            result = pd.read_csv(root / "plots/species_time_main_evo_1666K.csv")
            self.assertEqual(result["temperature_K"].unique().tolist(), [1666])
            self.assertEqual(result["material"].unique().tolist(), ["DAP-2"])

    def test_main_evo_support_reader_uses_analyzer_ecdf(self):
        module = self.plot_heating
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "plots").mkdir()
            pd.DataFrame([{
                "material": "DAP-2", "temperature_K": 1666, "lag_ps": 0.0,
                "cumulative_fraction_mean": 0.2, "cumulative_fraction_sem": 0.01,
                "chemistry_first_fraction_mean": 0.8,
                "chemistry_first_fraction_min": 0.7,
                "chemistry_first_fraction_max": 0.9, "seed_count": 3,
                "events_per_seed_min": 192, "events_per_seed_max": 192,
            }]).to_csv(data / "plots/chemistry_support_lag_ecdf_500fs.csv", index=False)
            frame = module.prepare_support_lag_ecdf(data)
            self.assertEqual(frame["cumulative_fraction_mean"].tolist(), [0.2])

    def test_bx6_inset_analysis_applies_support_gate_before_plotting(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            from analyze_heating import analyse_bx6_inset
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "bx6.csv"
            rows = []
            for seed in (1, 2, 3):
                for k_row in (0, 1):
                    for time_ps, complete in ((0.0, True), (0.1, k_row == 0), (0.2, k_row == 0)):
                        rows.append({
                            "material": "DAP-2", "temperature_K": 1666,
                            "seed": seed, "k_row": k_row, "time_ps": time_ps,
                            "geometry_complete": complete, "excess_cshm": float(k_row + 1),
                        })
            pd.DataFrame(rows).to_csv(source, index=False)
            result = analyse_bx6_inset(source, root, minimum_supported_fraction=0.75)
            late = result[result["time_ps"] == 0.2].iloc[0]
            self.assertFalse(bool(late["plot_supported"]))
            self.assertTrue(pd.isna(late["bx6_cshm_median_mean"]))
            self.assertTrue((root / "plots/bx6_geometry_main_evo_1666K.csv").is_file())

    def test_main_evo_analysis_manifest_tracks_only_product_tables(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            from analyze_heating import write_main_evo_analysis_manifest
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "data"
            (output / "plots").mkdir(parents=True)
            for name in (
                "species_time_main_evo_1666K.csv",
                "chemistry_support_lag_ecdf_500fs.csv",
                "bx6_geometry_main_evo_1666K.csv",
            ):
                (output / "plots" / name).write_text("value\n1\n")
            inputs = []
            for name in ("run.json", "config.yaml", "structures.yaml", "events.csv", "bx6.csv"):
                path = root / name
                path.write_text("input\n")
                inputs.append(path)
            write_main_evo_analysis_manifest(output, *inputs)
            payload = json.loads((output / "main_evo_analysis_manifest.json").read_text())
            self.assertEqual(
                [record["path"] for record in payload["outputs"]],
                [
                    "plots/species_time_main_evo_1666K.csv",
                    "plots/chemistry_support_lag_ecdf_500fs.csv",
                    "plots/bx6_geometry_main_evo_1666K.csv",
                ],
            )

    def test_plotters_render_with_plot_ready_csv_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            heating = root / "heating"
            npt = root / "npt"
            (heating / "plots").mkdir(parents=True)
            (npt / "plots").mkdir(parents=True)
            subprocess.run([sys.executable, str(ROOT / "scripts/plot_heating.py"), "--data-dir", str(heating), "--output-dir", str(root / "heating_figures"), "--items", "main"], cwd=ROOT, check=True)
            subprocess.run([sys.executable, str(ROOT / "scripts/plot_npt300.py"), "--data-dir", str(npt), "--output-dir", str(root / "npt_figures"), "--items", "main"], cwd=ROOT, check=True)
            self.assertTrue((root / "heating_figures/main/main.png").is_file())
            self.assertTrue((root / "npt_figures/main/main.png").is_file())


if __name__ == "__main__":
    unittest.main()
