import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from qa.manuscript_reference_gate import ReferenceRules, audit_markdown, load_reference_rules


class ManuscriptReferenceGateTests(unittest.TestCase):
    def test_reference_rules_load_from_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "rules.yaml"
            path.write_text(
                "require_main_text_references:\n"
                "  figures: true\n"
                "  tables: true\n"
                "  equations: true\n",
                encoding="utf-8",
            )
            self.assertEqual(load_reference_rules(path), ReferenceRules(equations=True))

    def test_cited_figure_passes(self) -> None:
        main = "![Figure 1](path/fig.png)\n\nFigure 1. Caption.\n\nAs shown in Fig. 1, the result holds."
        self.assertEqual(audit_markdown(main_text=main), [])

    def test_figure_range_citation_passes(self) -> None:
        main = " ".join(f"Figure S{number}" for number in range(1, 10))
        main += " and Figures S10–S12 summarize the relaxed structures."
        si = "\n\n".join(
            f"![Figure S{number}](path/s{number}.png)\n\nFigure S{number}. Caption."
            for number in range(1, 13)
        )
        self.assertEqual(audit_markdown(main_text=main, si_text=si), [])

    def test_explicit_figure_range_citation_passes(self) -> None:
        main = " ".join(f"Figure S{number}" for number in range(1, 10))
        main += " and Figure S10--Figure S12 summarize the relaxed structures."
        si = "\n\n".join(
            f"![Figure S{number}](path/s{number}.png)\n\nFigure S{number}. Caption."
            for number in range(1, 13)
        )
        self.assertEqual(audit_markdown(main_text=main, si_text=si), [])

    def test_table_range_citation_passes(self) -> None:
        main = " ".join(f"Table S{number}" for number in range(1, 9))
        main += " and Tables S9–S10 report model validation."
        si = "\n\n".join(
            f"Table: Table {number}.\n\n| A |\n|---|"
            for number in range(1, 11)
        )
        self.assertEqual(audit_markdown(main_text=main, si_text=si), [])

    def test_uncited_figure_fails(self) -> None:
        main = "![Figure 1](path/fig.png)\n\nFigure 1. Caption.\n\nNo mention of any figure."
        issues = audit_markdown(main_text=main)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].label, "1")

    def test_si_figure_cited_only_from_si_fails(self) -> None:
        si = "![Figure S1](path/si.png)\n\nFigure S1. Caption.\n\nFig. S1 shows the trend."
        issues = audit_markdown(main_text="Main prose.", si_text=si)
        self.assertEqual(len(issues), 1)
        self.assertIn("main text", issues[0].problem)

    def test_si_table_cited_only_from_si_fails(self) -> None:
        si = "Table: Values.\n\n| A | B |\n|---|---|\n\nTable S1 reports the data."
        issues = audit_markdown(main_text="Main prose.", si_text=si)
        self.assertEqual(len(issues), 1)
        self.assertIn("main text", issues[0].problem)

    def test_uncited_table_fails(self) -> None:
        si = "Table: Values.\n\n| A | B |\n|---|---|\n\nNo mention."
        issues = audit_markdown(si_text=si)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].label, "S1")

    def test_main_figure_must_be_cited_from_main(self) -> None:
        main = "![Figure 1](path/fig.png)\n\nFigure 1. Caption."
        si = "As seen in Fig. 1, the trend is clear."
        issues = audit_markdown(main_text=main, si_text=si)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].label, "1")

    def test_si_figure_cited_via_main_passes(self) -> None:
        main = "See Fig. S1 for supplementary data."
        si = "![Figure S1](path/si.png)\n\nFigure S1. Caption."
        self.assertEqual(audit_markdown(main_text=main, si_text=si), [])

    def test_si_table_cited_via_main_passes(self) -> None:
        main = "Table S1 reports the supplementary data."
        si = "Table: Values.\n\n| A | B |\n|---|---|"
        self.assertEqual(audit_markdown(main_text=main, si_text=si), [])

    def test_si_table_cited_via_metadata_passes(self) -> None:
        si = "Table: Software provenance.\n\n| Tool | Version |\n|---|---|"
        metadata = "Software provenance is listed in Table S1."
        self.assertEqual(audit_markdown(si_text=si, metadata_text=metadata), [])

    def test_metadata_first_citation_follows_main_prose(self) -> None:
        main = "Tables S1–S2 report the primary analyses."
        metadata = "Software provenance is listed in Table S3."
        si = "\n\n".join(
            f"Table: Item {number}.\n\n| A |\n|---|" for number in range(1, 4)
        )
        self.assertEqual(
            audit_markdown(main_text=main, si_text=si, metadata_text=metadata), []
        )

    def test_metadata_first_citation_can_make_order_fail(self) -> None:
        main = "Table S2 reports the primary analysis."
        metadata = "Table S1 lists software provenance."
        si = (
            "Table: First.\n\n| A |\n|---|\n\n"
            "Table: Second.\n\n| B |\n|---|"
        )
        issues = audit_markdown(main_text=main, si_text=si, metadata_text=metadata)
        self.assertTrue(any("SI tables first cited out of order" in issue.problem for issue in issues))

    def test_metadata_repeat_does_not_change_first_citation_order(self) -> None:
        main = "Table S1 reports the analysis."
        metadata = "Table S1 also records its provenance."
        si = "Table: Analysis.\n\n| A |\n|---|"
        self.assertEqual(
            audit_markdown(main_text=main, si_text=si, metadata_text=metadata), []
        )

    def test_si_figure_cited_from_main_and_si_passes(self) -> None:
        main = "See Fig. S1 for supplementary data."
        si = "![Figure S1](path/si.png)\n\nFigure S1. Caption.\n\nFig. S1 shows the trend."
        self.assertEqual(audit_markdown(main_text=main, si_text=si), [])

    def test_main_and_si_figure_citations_may_interleave(self) -> None:
        main = "Fig. S1 precedes Fig. 1, Fig. 2, and Fig. 3; Fig. S2 follows."
        si = (
            "![Figure S1](path/s1.png)\n\nFigure S1. Caption.\n\n"
            "![Figure S2](path/s2.png)\n\nFigure S2. Caption."
        )
        for number in (1, 2, 3):
            main += f"\n\n![Figure {number}](path/{number}.png)\n\nFigure {number}. Caption."
        self.assertEqual(audit_markdown(main_text=main, si_text=si), [])

    def test_main_figure_first_citations_out_of_order_fail(self) -> None:
        main = (
            "Fig. 2 precedes Fig. 1.\n\n"
            "![Figure 1](path/1.png)\n\nFigure 1. Caption.\n\n"
            "![Figure 2](path/2.png)\n\nFigure 2. Caption."
        )
        issues = audit_markdown(main_text=main)
        self.assertTrue(any("main figures first cited out of order" in issue.problem for issue in issues))

    def test_si_figure_first_citations_out_of_order_fail(self) -> None:
        main = "Fig. S2 precedes Fig. S1."
        si = (
            "![Figure S1](path/s1.png)\n\nFigure S1. Caption.\n\n"
            "![Figure S2](path/s2.png)\n\nFigure S2. Caption."
        )
        issues = audit_markdown(main_text=main, si_text=si)
        self.assertTrue(any("SI figures first cited out of order" in issue.problem for issue in issues))

    def test_repeated_figure_citation_does_not_change_first_citation_order(self) -> None:
        main = (
            "Fig. 1 precedes Fig. 2, and Fig. 1 is cited again.\n\n"
            "![Figure 1](path/1.png)\n\nFigure 1. Caption.\n\n"
            "![Figure 2](path/2.png)\n\nFigure 2. Caption."
        )
        self.assertEqual(audit_markdown(main_text=main), [])

    def test_main_figure_declarations_out_of_order_fail(self) -> None:
        main = (
            "Fig. 1 precedes Fig. 2.\n\n"
            "![Figure 2](path/2.png)\n\nFigure 2. Caption.\n\n"
            "![Figure 1](path/1.png)\n\nFigure 1. Caption."
        )
        issues = audit_markdown(main_text=main)
        self.assertTrue(any("main figures declared out of order" in issue.problem for issue in issues))

    def test_si_figure_declarations_out_of_order_fail(self) -> None:
        main = "Fig. S1 precedes Fig. S2."
        si = (
            "![Figure S2](path/s2.png)\n\nFigure S2. Caption.\n\n"
            "![Figure S1](path/s1.png)\n\nFigure S1. Caption."
        )
        issues = audit_markdown(main_text=main, si_text=si)
        self.assertTrue(any("SI figures declared out of order" in issue.problem for issue in issues))

    def test_skipped_figure_declaration_number_fails(self) -> None:
        main = (
            "Fig. 1 precedes Fig. 3.\n\n"
            "![Figure 1](path/1.png)\n\nFigure 1. Caption.\n\n"
            "![Figure 3](path/3.png)\n\nFigure 3. Caption."
        )
        issues = audit_markdown(main_text=main)
        self.assertTrue(any("main figures declared out of order" in issue.problem for issue in issues))

    def test_si_table_first_citations_out_of_order_fail(self) -> None:
        main = "Table S2 precedes Table S1."
        si = (
            "Table: First.\n\n| A |\n|---|\n\n"
            "Table: Second.\n\n| B |\n|---|"
        )
        issues = audit_markdown(main_text=main, si_text=si)
        self.assertTrue(any("SI tables first cited out of order" in issue.problem for issue in issues))

    def test_figure_and_table_citation_orders_are_independent(self) -> None:
        main = "Table S1, Figure S1, Table S2, and Figure S2 provide the data."
        si = (
            "Table: First.\n\n| A |\n|---|\n\n"
            "Table: Second.\n\n| B |\n|---|\n\n"
            "![Figure S1](path/s1.png)\n\nFigure S1. Caption.\n\n"
            "![Figure S2](path/s2.png)\n\nFigure S2. Caption."
        )
        self.assertEqual(audit_markdown(main_text=main, si_text=si), [])

    def test_comment_only_citation_does_not_pass(self) -> None:
        si = "![Figure S1](path/si.png)\n\nFigure S1. Caption.\n\n<!-- See Fig. S1. -->"
        self.assertEqual(len(audit_markdown(si_text=si)), 1)

    def test_uncaptioned_table_fails(self) -> None:
        si = "| A | B |\n|---|---|\n| 1 | 2 |\n\nTable S1 reports the data."
        issues = audit_markdown(si_text=si)
        self.assertTrue(any("no explicit" in issue.problem for issue in issues))

    def test_numbered_equation_is_ignored_by_default(self) -> None:
        si = "$$\nE = mc^2\n$$\n"
        self.assertEqual(audit_markdown(si_text=si), [])

    def test_numbered_equation_citation_passes(self) -> None:
        si = "Equation S1 defines the relation.\n\n$$\nE = mc^2\n$$\n"
        self.assertEqual(audit_markdown(si_text=si), [])

    def test_si_equation_can_require_main_text_citation(self) -> None:
        main = "Equation S1 defines the supplementary relation."
        si = "$$\nE = mc^2\n$$\n"
        rules = ReferenceRules(equations=True)
        self.assertEqual(audit_markdown(main_text=main, si_text=si, rules=rules), [])

    def test_si_equation_self_citation_fails_when_main_text_is_required(self) -> None:
        si = "Equation S1 defines the relation.\n\n$$\nE = mc^2\n$$\n"
        rules = ReferenceRules(equations=True)
        issues = audit_markdown(main_text="Main prose.", si_text=si, rules=rules)
        self.assertEqual(len(issues), 1)
        self.assertIn("main prose", issues[0].problem)

    def test_caption_line_not_counted_as_citation(self) -> None:
        main = "![Figure 1](path/fig.png)\n\nFigure 1. This is the caption only."
        issues = audit_markdown(main_text=main)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].label, "1")

    def test_parenthetical_citation(self) -> None:
        main = "![Figure 1](path/fig.png)\n\nFigure 1. Caption.\n\nThe trend is clear (Fig. 1)."
        self.assertEqual(audit_markdown(main_text=main), [])

    def test_subpanel_citation(self) -> None:
        main = (
            "Fig. 1 provides context. At 1666 K (Fig. 2b), results show.\n\n"
            "![Figure 1](path/fig1.png)\n\nFigure 1. Caption.\n\n"
            "![Figure 2](path/fig2.png)\n\nFigure 2. Caption."
        )
        self.assertEqual(audit_markdown(main_text=main), [])

    def test_panel_order_correct(self) -> None:
        main = (
            "Fig. 1 provides context. Panel (Fig. 2a) shows X. Then (Fig. 2b) "
            "shows Y. Finally (Fig. 2c).\n\n"
            "![Figure 1](path/fig1.png)\n\nFigure 1. Caption.\n\n"
            "![Figure 2](path/fig2.png)\n\nFigure 2. (a) X. (b) Y. (c) Z."
        )
        self.assertEqual(audit_markdown(main_text=main), [])

    def test_panel_order_wrong(self) -> None:
        main = (
            "Fig. 1 provides context. We first discuss (Fig. 2b), then "
            "(Fig. 2a), and finally (Fig. 2c).\n\n"
            "![Figure 1](path/fig1.png)\n\nFigure 1. Caption.\n\n"
            "![Figure 2](path/fig2.png)\n\nFigure 2. (a) X. (b) Y. (c) Z."
        )
        issues = audit_markdown(main_text=main)
        panel_issues = [i for i in issues if "sub-panels first cited out of order" in i.problem]
        self.assertEqual(len(panel_issues), 1)
        self.assertIn("b, a, c", panel_issues[0].problem)

    def test_panel_order_single_panel_ok(self) -> None:
        main = (
            "![Figure 1](path/fig1.png)\n\nFigure 1. Caption.\n\n"
            "As shown in Fig. 1a, the trend holds."
        )
        self.assertEqual(audit_markdown(main_text=main), [])


if __name__ == "__main__":
    unittest.main()
