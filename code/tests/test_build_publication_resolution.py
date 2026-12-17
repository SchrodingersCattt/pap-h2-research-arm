import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_publication_resolution as publication


class PublicationResolutionTests(unittest.TestCase):
    def test_operation_signature_drops_empty_steps_and_exact_context(self):
        case = {
            "formula": "H2O",
            "key": {
                "material": "PAP-H2",
                "operators": [
                    {"changes": [], "hflows": []},
                    {
                        "changes": [["break", "H-N", 1, True, False]],
                        "hflows": [
                            ["break", "H-N", ["donor-context-a"], ["recipient-context-a"]]
                        ],
                    },
                ],
            },
        }
        signature = publication.operation_signature(case)
        self.assertEqual(len(signature[2]), 1)
        self.assertEqual(signature[2][0][1], (("break", "H-N"),))

    def test_initiation_signature_is_first_nonempty_operation(self):
        case = {
            "formula": "CO2",
            "key": {
                "material": "DAP-2",
                "operators": [
                    {"changes": [], "hflows": []},
                    {"changes": [["break", "C-N", 1, False, True]], "hflows": []},
                    {"changes": [["break", "C-O", 1, True, False]], "hflows": []},
                ],
            },
        }
        signature = publication.initiation_signature(case)
        self.assertEqual(signature[0:2], ("DAP-2", "CO2"))
        self.assertEqual(signature[2][0][0], ("break", "C-N", False, True))


if __name__ == "__main__":
    unittest.main()