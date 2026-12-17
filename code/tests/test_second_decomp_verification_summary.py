"""Cross-check the local validated summary; no figure or manuscript modification."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.second_decomp import classify_parent_edges, sha256

BASE = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/second_decomp_verification"
SUMMARY = BASE / "review/summary_manifest.json"


@unittest.skipUnless(SUMMARY.is_file(), "computed verification summary required")
class VerificationSummaryTests(unittest.TestCase):
    def test_every_summary_input_and_output_receipt_is_current(self):
        report = json.loads(SUMMARY.read_text())
        records = [report["input_analysis"], report["independent_validation"],
                   *report["additional_inputs"], *report["code"], *report["outputs"]]
        for record in records:
            path = Path(record["path"])
            self.assertEqual(path.stat().st_size, record["bytes"])
            self.assertEqual(sha256(path), record["sha256"])

    def test_fine_donor_classes_reaggregate_to_primary_event_counts(self):
        events = pd.read_csv(BASE / "site_next_events.csv")
        nh = events[events.first_class.eq("N-H_loss")]
        fine = pd.read_csv(BASE / "review/NH_successor_classes_by_seed.csv")
        expected = Counter(nh.groupby(["material", "seed", "second_class"]).size().to_dict())
        actual = Counter()
        for row in fine.itertuples(index=False):
            coarse = "C-H_loss" if row.fine_outcome in {"C-H", "C2-H", "C3a-H", "C3b-H"} else row.fine_outcome
            actual[row.material, row.seed, coarse] += row.count
        self.assertEqual({k: v for k, v in actual.items() if v}, dict(expected))
        for key, group in fine.groupby(["material", "seed"]):
            self.assertEqual(group["count"].sum(), len(nh[nh.material.eq(key[0]) & nh.seed.eq(key[1])]))
            self.assertAlmostEqual(group.given_first_NH_percent.sum(), 100)

    def test_state_rankings_use_mean_peaks_not_summed_candidate_counts(self):
        pooled = pd.read_csv(BASE / "state_source_occupancy_pooled.csv")
        rankings = pd.read_csv(BASE / "review/state_rankings.csv")
        config = json.loads((BASE / "analysis_manifest.json").read_text())["config"]
        dictionary = json.loads((BASE / "state_dictionary.json").read_text())
        self.assertEqual(len(rankings), sum(len(v) for v in dictionary.values()))
        self.assertFalse(rankings.duplicated(["material", "state_id"]).any())
        for row in rankings.itertuples(index=False):
            data = pooled[pooled.material.eq(row.material) & pooled.state_id.eq(row.state_id) & pooled['mode'].eq("accepted_gated")]
            self.assertAlmostEqual(row.survey_peak_percent_of_768, data['mean'].max())
            self.assertAlmostEqual(row.display_peak_percent_of_768, data[data.time_fs.isin(config["display_checkpoints_fs"])]['mean'].max())
        report = json.loads(SUMMARY.read_text())
        self.assertEqual(report["no_individual_state_reaches_1_5_percent"], bool(rankings.survey_peak_percent_of_768.lt(1.5).all()))

    def test_opportunity_counts_come_from_parent_topology(self):
        manifest = json.loads((BASE / "analysis_manifest.json").read_text())
        catalog = json.loads((ROOT / manifest["config"]["catalog"]).read_text())
        opportunities = pd.read_csv(BASE / "review/parent_H_opportunities.csv")
        for material, data in catalog["materials"].items():
            parent = nx.Graph()
            parent.add_nodes_from((a["index"], {"element": a["element"]}) for a in data["atoms"])
            parent.add_edges_from(data["bonds"])
            expected = Counter(label for (a, b), label in classify_parent_edges(parent, material).items()
                               if "H" in (parent.nodes[a]["element"], parent.nodes[b]["element"]))
            for row in opportunities[opportunities.material.eq(material)].itertuples(index=False):
                self.assertEqual(json.loads(row.counts_by_parent_class), dict(expected))
                self.assertEqual(row.NH_bonds_after_single_NH_loss, expected["N-H"] - 1)


if __name__ == "__main__":
    unittest.main()