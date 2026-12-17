import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from qa.manuscript_style_gate import _canonical_acronym, _document_findings, check_output_acronyms, check_text, main as style_gate_main


def rules(text: str) -> set[str]:
    return {finding.rule for finding in check_text(text)}


class ManuscriptStyleGateTests(unittest.TestCase):
    def test_range_and_sentence_dash(self) -> None:
        self.assertIn("NUMBER_HYPHEN_RANGE", rules("The period was 2023-2025."))
        self.assertNotIn("NUMBER_HYPHEN_RANGE", rules("The period was 2023\u20132025."))
        self.assertIn("PUNCT_EM_DASH", rules("This claim\u2014which is unsupported\u2014was removed."))

    def test_colon_allowed_but_semicolon_reported(self) -> None:
        found = rules("The result is clear: the phases differ; the cause remains unknown.")
        self.assertNotIn("PUNCT_COLON", found)
        self.assertIn("PUNCT_SEMICOLON", found)

        self.assertNotIn(
            "PUNCT_SEMICOLON",
            rules("The evidence supports one conclusion: the phases differ."),
        )

    def test_html_sub_and_sup_tags_read_as_formula_text(self) -> None:
        self.assertNotIn("ABBR_FIRST_USE", rules("The BX<sub>6</sub> unit stays intact. Each BX<sub>6</sub> unit is tracked."))
        self.assertIn("ABBR_FIRST_USE", rules("The BX unit stays intact. Each BX unit is tracked."))

    def test_prose_slash_but_not_unit(self) -> None:
        self.assertIn("PROSE_SLASH", rules("We compare accuracy/efficiency trade-offs."))
        self.assertNotIn("PROSE_SLASH", rules("The heating rate was 10 K/min."))

    def test_repeated_abbreviation_requires_definition(self) -> None:
        self.assertIn("ABBR_FIRST_USE", rules("DFT gives energies. DFT also gives forces."))
        self.assertNotIn(
            "ABBR_FIRST_USE",
            rules("Density functional theory (DFT) gives energies. DFT also gives forces."),
        )

    def test_pxrd_requires_and_accepts_an_explicit_first_use_definition(self) -> None:
        self.assertIn("ABBR_FIRST_USE", rules("Its PXRD pattern was consistent with the structure."))
        self.assertNotIn(
            "ABBR_FIRST_USE",
            rules("Its powder X-ray diffraction (PXRD) pattern was consistent. PXRD was repeated."),
        )

    def test_dta_and_dsc_require_first_use_definitions(self) -> None:
        self.assertIn("ABBR_FIRST_USE", rules("DTA showed a thermal peak, and DSC showed a heat-flow shift."))
        text = "Differential thermal analysis (DTA) showed a peak. Differential scanning calorimetry (DSC) showed a shift."
        self.assertNotIn("ABBR_FIRST_USE", rules(text))

    def test_project_acronyms_reuse_definitions_across_ordered_sources(self) -> None:
        main = "Perovskite energetic materials (PEMs) showed distinct chemistry."
        si = "The PEMs were analyzed further."
        findings = check_output_acronyms("\n\n".join((main, si)))
        self.assertNotIn("ABBR_FIRST_USE", {item.rule for item in findings})

    def test_project_acronyms_still_require_definition_before_use(self) -> None:
        main = "PEMs showed distinct chemistry."
        si = "Perovskite energetic materials (PEMs) were analyzed further."
        findings = check_output_acronyms("\n\n".join((main, si)))
        self.assertIn("ABBR_FIRST_USE", {item.rule for item in findings})

    def test_file_local_checks_can_defer_acronyms_to_project_scope(self) -> None:
        findings = check_text("PEMs showed distinct chemistry.", check_acronyms=False)
        self.assertNotIn("ABBR_FIRST_USE", {item.rule for item in findings})

    def test_material_definition_does_not_define_a_different_compound(self) -> None:
        text = "Doubly protonated piperazine potassium perchlorate (PAP-2) was simulated. PAP-H2 was compared."
        findings = check_text(text)
        self.assertNotIn("ABBR_FIRST_USE", {item.rule for item in findings})
        material = [item for item in findings if item.rule == "MATERIAL_FIRST_USE"]
        self.assertEqual(len(material), 1)
        self.assertIn("PAP-H2", material[0].message)

    def test_material_comparison_before_later_definition_fails(self) -> None:
        text = (
            "Relative to PAP-2, PAP-H2 contains one additional methylene group.\n\n"
            "The materials are denoted as DAP-2, PAP-2, and PAP-H2, with their formulas below."
        )
        material = [item for item in check_output_acronyms(text) if item.rule == "MATERIAL_FIRST_USE"]
        self.assertEqual(len(material), 2)
        self.assertTrue(all(item.line == 1 for item in material))
        self.assertIn("PAP-2", material[0].message)
        self.assertIn("PAP-H2", material[1].message)

    def test_material_naming_list_before_comparison_passes(self) -> None:
        text = (
            "The materials are denoted as DAP-2, PAP-2, and PAP-H2.\n\n"
            "Relative to PAP-2, PAP-H2 contains one additional methylene group."
        )
        self.assertNotIn("MATERIAL_FIRST_USE", rules(text))

    def test_denoted_as_defines_dap_and_pap_stems(self) -> None:
        text = (
            "The materials are denoted as DAP-2, PAP-2, and PAP-H2.\n\n"
            "PAP-2 and PAP-H2 were compared with DAP-2."
        )
        findings = check_output_acronyms(text)
        self.assertNotIn("ABBR_FIRST_USE", {item.rule for item in findings})
        self.assertNotIn("MATERIAL_FIRST_USE", {item.rule for item in findings})

    def test_equivalent_naming_phrases_define_material_stems(self) -> None:
        text = "The salts are known as DAP-2 and PAP-2. PAP-2 was then heated."
        findings = check_output_acronyms(text)
        self.assertNotIn("ABBR_FIRST_USE", {item.rule for item in findings})
        self.assertNotIn("MATERIAL_FIRST_USE", {item.rule for item in findings})

    def test_defined_or_identified_as_naming_lists_pass(self) -> None:
        for phrase in ("defined as", "identified as"):
            text = f"The controlled salts are {phrase} DAP-2 and PAP-2. PAP-2 was then heated."
            findings = check_output_acronyms(text)
            self.assertNotIn("ABBR_FIRST_USE", {item.rule for item in findings})
            self.assertNotIn("MATERIAL_FIRST_USE", {item.rule for item in findings})

    def test_dap_and_pap_are_not_acronym_exemptions(self) -> None:
        from qa.manuscript_style_gate import ACRONYM_EXEMPTIONS

        self.assertNotIn("DAP", ACRONYM_EXEMPTIONS)
        self.assertNotIn("PAP", ACRONYM_EXEMPTIONS)
        self.assertIn("ABBR_FIRST_USE", rules("The DAP series was simulated."))

    def test_material_parenthetical_definitions_pass(self) -> None:
        text = (
            "Piperazine potassium perchlorate (PAP-2) and homopiperazine potassium perchlorate (PAP-H2) "
            "were compared. PAP-H2 contains one additional methylene group."
        )
        self.assertNotIn("MATERIAL_FIRST_USE", rules(text))

    def test_wrapped_material_naming_list_passes(self) -> None:
        text = "The materials are denoted as DAP-2,\nPAP-2, and PAP-H2."
        self.assertNotIn("MATERIAL_FIRST_USE", rules(text))

    def test_single_material_mention_still_requires_definition(self) -> None:
        self.assertIn("MATERIAL_FIRST_USE", rules("We compare PAP-H2 with the reference."))

    def test_material_names_in_comments_and_image_paths_do_not_count(self) -> None:
        text = (
            "<!-- Relative to PAP-2, PAP-H2 differs. -->\n"
            "![PAP-2](PAP-H2.png)\n"
            "The salts are denoted as DAP-2, PAP-2, and PAP-H2."
        )
        self.assertNotIn("MATERIAL_FIRST_USE", rules(text))

    def test_material_first_use_cannot_be_grandfathered_by_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "draft.md"
            source.write_text("Relative to PAP-2, PAP-H2 differs.", encoding="utf-8")
            baseline = root / "baseline.json"
            baseline.write_text(
                json.dumps({"manuscript project": {"ABBR_FIRST_USE": 999, "MATERIAL_FIRST_USE": 999}}),
                encoding="utf-8",
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                status = style_gate_main([str(source), "--output-baseline", str(baseline)])
            self.assertEqual(status, 1)
            self.assertIn("MATERIAL_FIRST_USE: 2 (baseline 0)", output.getvalue())

    def test_software_and_instrument_names_are_exempt(self) -> None:
        text = "NETZSCH, ORCA, and LAMMPS were recorded by name."
        self.assertNotIn("ABBR_FIRST_USE", rules(text))

    def test_single_use_definition_is_reported(self) -> None:
        self.assertIn("ABBR_SINGLE_USE", rules("We used density functional theory (DFT)."))

    def test_unicode_script_and_circled_number(self) -> None:
        found = rules("① Fe₂O₃ was tested.")
        self.assertIn("CIRCLED_NUMBER", found)
        self.assertIn("UNICODE_SCRIPT", found)
        # Superscript plus/minus must also be caught
        self.assertIn("UNICODE_SCRIPT", rules("f⁺ is concentrated at N–H."))
        self.assertIn("UNICODE_SCRIPT", rules("The anion ClO₄⁻ is the oxidizer."))

    def test_defensive_contrast_variants(self) -> None:
        self.assertIn(
            "DEFENSIVE_CONTRAST",
            rules("The workflow requires not only ranking but also search-space revision."),
        )
        self.assertIn(
            "DEFENSIVE_CONTRAST",
            rules("The model ranks candidates rather than replacing measurement."),
        )
        self.assertIn(
            "DEFENSIVE_CONTRAST",
            rules("The observation did not establish the proposed mechanism."),
        )
        self.assertIn(
            "DO_NOT_CONSTRUCTION",
            rules("The final snapshots are visual guides and do not define a kinetic observable."),
        )
        self.assertIn(
            "DO_NOT_CONSTRUCTION",
            rules("Subsequent changes do not alter the first-exit assignment."),
        )
        self.assertNotIn(
            "DEFENSIVE_CONTRAST",
            rules("The alloy did not reach the density target."),
        )

    def test_every_do_not_occurrence_is_reported(self) -> None:
        findings = [
            finding
            for finding in check_text(
                "Snapshots do not define kinetics. Later products do not alter the assignment."
            )
            if finding.rule == "DO_NOT_CONSTRUCTION"
        ]
        self.assertEqual(len(findings), 2)
        self.assertTrue(all("explicitly document why" in finding.message for finding in findings))

    def test_hype_detected(self) -> None:
        self.assertIn("UNSUPPORTED_HYPE", rules("This groundbreaking discovery changed everything."))

    def test_orphan_cross_reference_is_reported_with_placement_guidance(self) -> None:
        findings = [
            finding
            for finding in check_text("The trial-level BAM friction record is provided in Table S3.")
            if finding.rule == "ORPHAN_CROSS_REFERENCE"
        ]
        self.assertEqual(len(findings), 1)
        self.assertIn("scientifically correct sentence", findings[0].message)
        self.assertIn("Do not append an orphan", findings[0].message)

    def test_integrated_cross_reference_is_allowed(self) -> None:
        text = (
            "Six non-reactions at 6 N and a reaction at 7 N support the reported "
            "BAM friction-sensitivity value in Table S3."
        )
        self.assertNotIn("ORPHAN_CROSS_REFERENCE", rules(text))

    def test_code_fences_skipped(self) -> None:
        text = "Normal prose.\n```\naccuracy/efficiency is fine here.\n```\nMore prose."
        self.assertNotIn("PROSE_SLASH", rules(text))

    def test_html_comments_skipped(self) -> None:
        text = "Normal prose.\n<!--\nfigures/path/to/source.png\n-->\nMore prose."
        self.assertNotIn("PROSE_SLASH", rules(text))

    def test_si_rejects_source_filenames_and_stock_cross_references(self) -> None:
        text = "The values are stored in `audit.csv`.\nThe result is shown in Fig. S1."
        found = {item.rule for item in _document_findings(Path("06.supporting-information.md"), text)}
        self.assertIn("MANUSCRIPT_SOURCE_FILENAME", found)
        self.assertIn("STOCK_CROSS_REFERENCE", found)

    def test_si_rejects_empty_headings_and_tables(self) -> None:
        text = "## Empty section\n\n## Table section\n\n| Field | Value |\n|---|---|\n| Instrument | |\n"
        found = {item.rule for item in _document_findings(Path("06.supporting-information.md"), text)}
        self.assertIn("EMPTY_SI_HEADING", found)
        self.assertIn("EMPTY_SI_TABLE", found)

    def test_polyhedron_notation_rejects_hyphenated_forms(self) -> None:
        path = Path("06.supporting-information.md")
        for text in (r"$\mathrm{K–X_6}$", r"$\mathrm{K\text{--}X_6}$", "B-X6"):
            found = {item.rule for item in _document_findings(path, text)}
            self.assertIn("POLYHEDRON_NOTATION", found)
        canonical = r"$\mathrm{AX_{12}}$ and $\mathrm{BX_6}$"
        self.assertNotIn(
            "POLYHEDRON_NOTATION",
            {item.rule for item in _document_findings(path, canonical)},
        )

    def test_inline_math_stripped(self) -> None:
        self.assertEqual(set(), rules("The energy $E = mc^2$ is well known."))

    def test_image_tag_stripped(self) -> None:
        text = "![Figure 1](../../figures/test.png)\nThe result is shown."
        self.assertNotIn("PROSE_SLASH", rules(text))

    def test_abstract_requires_century_framing(self) -> None:
        path = Path("01.abstract.md")
        complete = "For more than a century, design was empirical."
        self.assertEqual(_document_findings(path, complete), [])

        no_century = "Design was empirical."
        findings = _document_findings(path, no_century)
        self.assertEqual([item.rule for item in findings], ["ABSTRACT_CENTURY_FRAMING"])

    def test_century_framing_not_required_outside_abstract(self) -> None:
        self.assertEqual(_document_findings(Path("02.introduction.md"), "Ordinary prose."), [])

    # --- Abbreviation family normalisation ---------------------------------

    def test_canonical_acronym_strips_plural_s(self) -> None:
        self.assertEqual(_canonical_acronym("PEMs"), "PEM")
        self.assertEqual(_canonical_acronym("DFTs"), "DFT")

    def test_canonical_acronym_keeps_uppercase_S(self) -> None:
        self.assertEqual(_canonical_acronym("XPS"), "XPS")
        self.assertEqual(_canonical_acronym("ACS"), "ACS")
        self.assertEqual(_canonical_acronym("RMS"), "RMS")

    def test_canonical_acronym_strips_possessive(self) -> None:
        self.assertEqual(_canonical_acronym("DFT\u2019s"), "DFT")
        self.assertEqual(_canonical_acronym("DFT's"), "DFT")

    def test_canonical_acronym_strips_plural_possessive(self) -> None:
        self.assertEqual(_canonical_acronym("PEMs\u2019"), "PEM")
        self.assertEqual(_canonical_acronym("PEMs'"), "PEM")

    def test_plural_definition_singular_reuse(self) -> None:
        """Define as (PEMs), reuse as PEM → no ABBR_FIRST_USE."""
        text = "Perovskite energetic materials (PEMs) were studied. A PEM series was selected."
        self.assertNotIn("ABBR_FIRST_USE", rules(text))
        self.assertNotIn("ABBR_SINGLE_USE", rules(text))

    def test_singular_definition_plural_reuse(self) -> None:
        """Define as (SEM), reuse as SEMs → no ABBR_FIRST_USE."""
        text = "A scanning electron microscope (SEM) was used. Two SEMs were calibrated."
        self.assertNotIn("ABBR_FIRST_USE", rules(text))
        self.assertNotIn("ABBR_SINGLE_USE", rules(text))

    def test_undeclared_family_one_finding(self) -> None:
        """Both PEMs and PEM used without definition → one ABBR_FIRST_USE."""
        text = "PEMs were synthesized. A PEM series was simulated."
        findings = [f for f in check_text(text) if f.rule == "ABBR_FIRST_USE"]
        canonicals = {f.message.split()[-4] for f in findings}  # "Define abbreviation XXX at"
        self.assertEqual(canonicals, {"PEM"})

    def test_single_use_plural_definition(self) -> None:
        """Defined as (PEMs) but never reused → ABBR_SINGLE_USE."""
        text = "We studied perovskite energetic materials (PEMs)."
        self.assertIn("ABBR_SINGLE_USE", rules(text))

    def test_possessive_counts_as_reuse(self) -> None:
        """DFT\u2019s limitations counts as a second use."""
        text = "Density functional theory (DFT) was applied. DFT\u2019s limitations were noted."
        self.assertNotIn("ABBR_FIRST_USE", rules(text))
        self.assertNotIn("ABBR_SINGLE_USE", rules(text))

    def test_uppercase_S_not_confused(self) -> None:
        """ACS must not be normalized to AC."""
        text = "The American Chemical Society (ACS) sets standards. ACS guidelines apply."
        self.assertNotIn("ABBR_FIRST_USE", rules(text))
        self.assertNotIn("ABBR_SINGLE_USE", rules(text))

    # --- Capitalized Heating gate ------------------------------------------

    def test_capitalized_heating_mid_sentence(self) -> None:
        self.assertIn(
            "CAPITALIZED_HEATING",
            rules("The same Heating trajectories were analyzed."),
        )

    def test_capitalized_heating_in_table_cell(self) -> None:
        self.assertIn(
            "CAPITALIZED_HEATING",
            rules("Independent 4000 K Heating holdout"),
        )

    def test_capitalized_heating_sentence_initial_allowed(self) -> None:
        self.assertNotIn(
            "CAPITALIZED_HEATING",
            rules("Heating trajectories were analyzed."),
        )

    def test_capitalized_heating_after_period_allowed(self) -> None:
        self.assertNotIn(
            "CAPITALIZED_HEATING",
            rules("The cells were equilibrated. Heating trajectories were analyzed."),
        )

    def test_lowercase_heating_not_flagged(self) -> None:
        self.assertNotIn(
            "CAPITALIZED_HEATING",
            rules("The heating trajectories were analyzed."),
        )


if __name__ == "__main__":
    unittest.main()
