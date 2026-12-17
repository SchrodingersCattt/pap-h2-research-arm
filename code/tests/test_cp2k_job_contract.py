"""Claim boundaries for the two different CP2K job types."""

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from run_cp2k_neb_jobs import claim_boundary_for_run_type, summarize_profile  # noqa: E402


def test_geometry_optimization_requires_final_structure_inspection():
    text = claim_boundary_for_run_type("GEO_OPT")
    assert "final atom-mapped geometry" in text
    assert "barrier" in text
    assert "single-point" not in text


def test_single_point_profile_is_not_reported_as_a_dft_barrier_or_bound():
    text = claim_boundary_for_run_type("ENERGY_FORCE")
    assert "single-point" in text
    assert "not a DFT-relaxed" in text
    assert "upper" not in text


def test_profile_summary_keeps_sampled_values_without_promoting_them_to_barriers():
    manifest = {
        "band": {"n_frames": 3},
        "neb_manifest": {"barrier_eV": 1.27556, "reaction_energy_eV": 1.15293},
    }
    rows = [
        {"image": 0, "status": "converged", "dft_relative_energy_eV": 0.0},
        {"image": 1, "status": "converged", "dft_relative_energy_eV": 2.40624},
        {"image": 2, "status": "converged", "dft_relative_energy_eV": 2.39229},
    ]
    summary = summarize_profile(rows, manifest, reference_image=0)
    assert summary["dft_max_relative_energy_eV"] == 2.40624
    assert summary["dft_max_image"] == 1
    assert summary["dft_last_image_relative_energy_eV"] == 2.39229
    assert summary["dp_last_image_relative_energy_eV"] == 1.15293
    assert not any("barrier" in key or "reaction" in key for key in summary)
    partial = summarize_profile(rows[:-1], manifest, reference_image=0)
    assert partial["dft_last_image_relative_energy_eV"] is None
