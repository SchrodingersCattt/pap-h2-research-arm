#!/usr/bin/env python3
"""Cross-platform manuscript QA entry for PAP-H2 (no GNU make required).

Usage:
  python scripts/qa/run_qa.py              # style + reference + gate unit tests
  python scripts/qa/run_qa.py --fast       # style + reference only
  python scripts/qa/run_qa.py --with-figures
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MAIN_DRAFTS = [
    "manuscripts/drafts/01.abstract.md",
    "manuscripts/drafts/08.toc.md",
    "manuscripts/drafts/02.introduction.md",
    "manuscripts/drafts/03.results-and-discussion.md",
    "manuscripts/drafts/04.conclusions.md",
    "manuscripts/drafts/05.captions.md",
]
SI_DRAFTS = ["manuscripts/drafts/06.supporting-information.md"]
COVER = ["manuscripts/drafts/cover-letter.md"]
TOC = []
METADATA = ["manuscripts/drafts/00.metadata.md"]
ALL_DRAFTS = MAIN_DRAFTS + SI_DRAFTS + COVER

BASELINE = "docs/style-gate-baseline.json"
OUTPUT_BASELINE = "docs/style-gate-output-baseline.json"
REFERENCE_CONFIG = "configs/manuscript_reference_gate.yaml"

MAIN_FIGURES = [
    "figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_reaction_snapshots/snapshot.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/main-channels/main-channels.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/main-evo/main-evo.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/main-arrhenius/main-arrhenius.png",
]
SI_FIGURES = [
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_reactions/si_reactions_dap2.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_reactions/si_reactions_pap2.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_reactions/si_reactions_paph2.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_arrhenius/si_arrhenius.png",
    "figures/experimental_zwj/pxrd/pxrd.png",
    "figures/experimental_zwj/dta/dta.png",
    "figures/experimental/pap-h2/si_thermal/si_thermal.png",
    "figures/fukui/isolated-cations/fukui_sites.png",
    "figures/model_validation/dp_test/active_learning/parity_iter7_holdout.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_temperature_sensitivity/si_temperature_sensitivity.png",
    "figures/init_decomp/relaxed_H2DABCO.png",
    "figures/init_decomp/relaxed_H2pz.png",
    "figures/init_decomp/relaxed_H2hpz.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/source_residence/source_residence.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_dft_vs_dp/si_dft_vs_dp.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_dft_vs_dp/structure_panels/structure_panel_grid.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_anion_orientation/si_anion_orientation.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_cshm_threshold_sweep/si_cshm_threshold_sweep.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_channel_projection/si_channel_projection.png",
    "figures/experimental/pap-h2/evolved_gas/evolved_gas.png",
    "figures/experimental/pap-h2/product_evolution/product_evolution.png",
    "figures/heating/ft_iter7/reacnet-si01-10fs/si_low_temperature_check/si_low_temperature_check.png",
]



def declared_figure_paths(drafts: list[str]) -> set[str]:
    pattern = re.compile(r"!\[Figure\s+S?\d+(?:\|[^\]]*)?\]\(([^)]+)\)")
    paths = set()
    for draft in drafts:
        source = ROOT / draft
        for relative in pattern.findall(source.read_text(encoding="utf-8")):
            paths.add((source.parent / relative).resolve().relative_to(ROOT).as_posix())
    return paths


def run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="style + reference only")
    parser.add_argument("--with-figures", action="store_true", help="also run figure whitespace gates")
    args = parser.parse_args()
    py = sys.executable

    style_cmd = [
        py,
        "scripts/qa/manuscript_style_gate.py",
        "--baseline",
        BASELINE,
        "--output-baseline",
        OUTPUT_BASELINE,
        *METADATA,
        *ALL_DRAFTS,
        *TOC,
        "--main-output",
        *MAIN_DRAFTS,
        "--si-output",
        *SI_DRAFTS,
    ]
    ref_cmd = [
        py,
        "scripts/qa/manuscript_reference_gate.py",
        "--config",
        REFERENCE_CONFIG,
        "--main",
        *MAIN_DRAFTS,
        "--metadata",
        *METADATA,
        "--si",
        *SI_DRAFTS,
    ]
    steps = [style_cmd, ref_cmd, [py, "manuscripts/sync_response_quotes.py", "--check"]]
    if not args.fast:
        steps.append([py, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*gate.py", "-v"])
    if args.with_figures:
        active = MAIN_FIGURES + SI_FIGURES
        declared = declared_figure_paths(MAIN_DRAFTS + SI_DRAFTS)
        missing = declared - set(active)
        extra = set(active) - declared
        if missing or extra:
            print(f"FAIL figure QA registry: missing={sorted(missing)}, extra={sorted(extra)}", flush=True)
            return 1
        steps.append([py, "scripts/qa/figure_contract_gate.py", *active])
        steps.append(
            [
                py,
                "scripts/qa/figure_whitespace_gate.py",
                "--min-clearance-px",
                "1",
                "--max-margin-fraction",
                "0.02",
                *active,
            ]
        )
        steps.append(
            [
                py,
                "scripts/qa/figure_whitespace_gate.py",
                "--min-clearance-px",
                "4",
                "--max-margin-fraction",
                "0.02",
                "figures/experimental_zwj/pxrd/pxrd.png",
                "figures/experimental_zwj/dta/dta.png",
            ]
        )

    for cmd in steps:
        code = run(cmd)
        if code != 0:
            return code
    print("PASS: run_qa completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

