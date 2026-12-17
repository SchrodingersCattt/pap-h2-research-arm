from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_MODULE = Path(__file__).resolve().parents[1] / "scripts" / "products" / "render_smiles_scheme.py"
_spec = importlib.util.spec_from_file_location("render_smiles_scheme", _MODULE)
render_smiles_scheme = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render_smiles_scheme)
render_scheme = render_smiles_scheme.render_scheme


def test_scheme_draws_smiles_and_rejects_a_bad_string(tmp_path: Path) -> None:
    spec = {
        "title": "Two molecules",
        "claim": "A test drawing.",
        "footer": "The arrow is a caller-supplied weight.",
        "columns": [{"label": "left"}, {"label": "right"}],
        "nodes": [
            {"id": "a", "column": 0, "smiles": "O=C=O", "caption": "CO2"},
            {"id": "b", "column": 1, "smiles": "O", "caption": "water", "outlet": True},
        ],
        "edges": [{"source": "a", "target": "b", "weight": 3}],
    }
    stem = tmp_path / "scheme"
    written = render_scheme(spec, stem)
    png = stem.with_suffix(".png")
    assert png in written
    assert png.stat().st_size > 5000
    assert stem.with_suffix(".pdf").exists()
    assert stem.with_suffix(".svg").exists()

    broken = json.loads(json.dumps(spec))
    broken["nodes"][0]["smiles"] = "not-a-molecule"
    with pytest.raises(ValueError, match="invalid SMILES"):
        render_scheme(broken, tmp_path / "broken")
