import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import traj2report_resolution as resolution


class Traj2ReportResolutionTests(unittest.TestCase):
    def test_generation_key_is_projection_only(self):
        case = {
            "material": "PAP-H2",
            "formula": "H2O",
            "key": {
                "states": [["O", []]],
                "before_states": [["O", []]],
                "operators": [{"changes": [["break", "H-O"]]}],
                "nn_milestone": None,
            },
            "witness": [{"event": 99, "disposition": "post_generation_exchange_or_reformation"}],
        }
        key = resolution.generation_key(case)
        self.assertEqual(key["product"], "H2O")
        self.assertNotIn("witness", key)

    def test_post_profile_is_explicitly_count_only(self):
        case = {
            "post_generation_events": 4,
            "post_generation_nonproduct_states": 2,
            "witness": [
                {"disposition": "post_generation_exchange_or_reformation"},
                {"disposition": "generation_step"},
            ],
        }
        profile = resolution.post_generation_profile(case)
        self.assertEqual(profile["post_generation_witness_rows"], 1)
        self.assertEqual(profile["resolution"], "count_profile_only_v1")

    def test_nestedness_detects_orthogonal_partitions(self):
        rows = [
            {
                "member_id": "a", "generation_family_id": "G1",
                "full_preparation_route_id": "R1", "display_path_id": "P1",
                "branch_dag_id": "G1",
                "branch_dag_status": "single_anchor_inherits_generation_key",
                "post_generation_variant_id": "PG1",
                "post_generation_events": 0,
                "post_generation_nonproduct_states": 0,
            },
            {
                "member_id": "b", "generation_family_id": "G2",
                "full_preparation_route_id": "R1", "display_path_id": "P1",
                "branch_dag_id": "G2",
                "branch_dag_status": "single_anchor_inherits_generation_key",
                "post_generation_variant_id": "PG2",
                "post_generation_events": 0,
                "post_generation_nonproduct_states": 0,
            },
        ]
        summary = resolution.summarize(rows)
        self.assertFalse(summary["nestedness"]["prep_route_to_generation"])
        self.assertFalse(summary["nestedness"]["display_path_to_generation"])
        self.assertEqual(summary["final_members"], 2)


if __name__ == "__main__":
    unittest.main()