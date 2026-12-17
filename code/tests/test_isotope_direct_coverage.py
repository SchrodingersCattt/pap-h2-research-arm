from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _lib import isotope_direct_coverage as coverage
from _lib.isotope_direct_coverage import is_exact_direct, reconcile_counts


def test_exact_direct_scope_rejects_extra_reactants_and_wrong_operation():
    policy = {"perchlorate_smiles": "P", "protonated_perchlorate_smiles": "HP",
              "operation": "H-:N", "pathway": "n_h_to_perchlorate"}
    material = {"parent_formula": {"C": 6}, "topology": "dabco", "b_site": "K"}
    good = lambda *a, **k: {"operation": "H-:N", "pathway": "n_h_to_perchlorate"}
    wrong = lambda *a, **k: {"operation": "H-:N;break:C-N", "pathway": "n_h_to_perchlorate"}
    assert is_exact_direct("A+P->B+HP", "A", material, policy, good)
    assert not is_exact_direct("A+P+X->B+HP", "A", material, policy, good)
    assert not is_exact_direct("A+P->B+HP", "A", material, policy, wrong)


def test_occurrence_coverage_keeps_missing_reactions_visible():
    rows = reconcile_counts({"a": 3, "b": 2}, {"a": 3, "c": 1})
    assert [(r["reaction"], r["status"]) for r in rows] == [("a", "matched"), ("b", "mismatch"), ("c", "mismatch")]
    assert rows[1]["raw_occurrences"] == 2 and rows[1]["rate_occurrences"] == 0


def test_record_audit_marks_missing_rate_occurrences(tmp_path, monkeypatch):
    reactions = tmp_path / "reactions"
    reactions.write_text("3 A+P->B+HP\n2 A+P->C+HP\n", encoding="utf-8")
    monkeypatch.setattr(coverage, "initial_parent_from_species", lambda *_: "A")
    monkeypatch.setattr(coverage, "is_exact_direct", lambda reaction, *_: reaction.endswith("+HP"))
    record = {"material": "DAP-2", "temperature_K": 1666, "seed": 1}
    rates = pd.DataFrame([{**record, "operation": "H-:N", "pathway": "n_h_to_perchlorate",
                           "reaction": "A+P->B+HP", "occurrence": 3}])
    material = {"parent_formula": {"C": 6}, "topology": "dabco", "b_site": "K"}
    policy = {"operation": "H-:N", "pathway": "n_h_to_perchlorate"}
    summary, detail = coverage.audit_record(record, tmp_path / "species", reactions, rates, material, policy)
    assert summary["status"] == "incomplete" and summary["raw_occurrences"] == 5
    assert summary["rate_occurrences"] == 3 and len(detail) == 2
