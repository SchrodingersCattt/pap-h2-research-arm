"""Regression checks for preserving both working copies during reconciliation."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pathscale_precursor_names as names
from products import render_reaction_animations as movies


def test_movie_naming_and_existing_metadata_are_preserved(tmp_path):
    assert movies.movie_stem("DAP_2_NH") == "S1-DAP_2_NH"
    assert movies.movie_stem("DAP_2_NH", "track-id") == "DAP_2_NH"
    with pytest.raises(ValueError):
        movies.movie_stem("unknown", "track-id")

    metadata = tmp_path / "metadata" / "DAP_2_NH"
    metadata.mkdir(parents=True)
    original = metadata / "manifest.json"
    original.write_text("original", encoding="utf-8")
    with pytest.raises(FileExistsError):
        movies.video_output_paths(tmp_path, "DAP_2_NH", False, "track-id", False)
    assert original.read_text(encoding="utf-8") == "original"

    task = (str(tmp_path), str(tmp_path), {"track_id": "DAP_2_NH"},
            10, 12.0, True, 1, "track-id", False)
    with patch.object(movies, "render_track", return_value={"ok": True}) as render:
        assert movies.render_track_task(task) == {"ok": True}
    assert render.call_args.args[-2:] == ("track-id", False)


def test_pathscale_preserves_diagnostic_and_formula_views():
    def namer(smiles, strict=False):
        label = {"a": "substituted-molecule-a", "b": "substituted-molecule-b",
                 "c": "known-name"}[smiles]
        return SimpleNamespace(name=label, kind=SimpleNamespace(value="kind"))

    report = {"cases": 10, "distinct": 3, "graphs": [
        {"material": "DAP-2", "formula": "C2H4", "smiles": "a", "count": 2},
        {"material": "DAP-2", "formula": "C2H4", "smiles": "b", "count": 3},
        {"material": "PAP-2", "formula": "CH4", "smiles": "c", "count": 5},
    ]}
    result = names.name_with_namer(report, namer, ValueError)
    assert result["schema"].endswith("-v2")
    assert {row["name"]: row["count"] for row in result["by_name"]} == {
        "substituted molecule outside the naming rules": 5, "known-name": 5,
    }
    assert {row["name"]: row["count"] for row in result["by_formula_fallback_name"]} == {
        "C2H4": 5, "known-name": 5,
    }
    assert {row["formula"]: row["count"] for row in result["by_formula"]} == {
        "C2H4": 5, "CH4": 5,
    }
    assert len(result["rows"]) == 3  # same-formula graphs remain separate
    assert result["rows"][0]["name"] != result["rows"][0]["formula_fallback_name"]


def test_video_destination_refuses_existing_media(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    movie = videos / "DAP_2_NH.candidate.gif"
    movie.write_bytes(b"previous data")
    with pytest.raises(FileExistsError):
        movies.video_output_paths(tmp_path, "DAP_2_NH", True, "track-id", False)
    assert movie.read_bytes() == b"previous data"
