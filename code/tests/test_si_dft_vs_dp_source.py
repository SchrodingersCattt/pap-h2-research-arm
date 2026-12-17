"""Guard the shipped Figure S20 against its own source tables.

``scripts/products/plot_si_dft_vs_dp.py`` builds the figure from three comparison
tables in ``data/heating/ft_iter7/reacnet-si01-10fs/dft_neb_o112/``. This test
recomputes the numbers the Letter and the Supporting Information quote from those
tables, and checks that the delivered figure still records the same inputs and
outputs by hash.

The fixed-band (O112) single points are deliberately outside this comparison: the
band maximum is not a converged saddle point, and the unrelaxed single points
differ from DFT by more than the channel separation the Letter argues from.
``test_the_retired_band_numbers_stay_out_of_the_drafts`` keeps them out.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/dft_neb_o112"
FIGURE = ROOT / "figures/heating/ft_iter7/reacnet-si01-10fs/si_dft_vs_dp"


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def num(value: str | None) -> float | None:
    return None if value in (None, "", "None") else float(value)


def test_xi_matched_relaxation_is_within_the_quoted_gap():
    rows = read(BASE / "transfer_xi_compare.csv")
    matched = [
        (num(row["xi_A"]), num(row["gap_matched_eV"]))
        for row in rows
        if num(row["dft_matched_rel_eV"]) is not None
    ]
    through_maximum = [gap for xi, gap in matched if xi <= 1.0001]
    assert len(through_maximum) == 10
    assert max(abs(gap) for gap in through_maximum) == pytest.approx(0.104, abs=0.0005)
    assert max(abs(gap) for _, gap in matched) == pytest.approx(0.2558, abs=0.0005)

    maximum = max(
        (row for row in rows if num(row["dp_rel_eV"]) is not None),
        key=lambda row: num(row["dp_rel_eV"]),
    )
    assert num(maximum["xi_A"]) == pytest.approx(1.0)
    assert num(maximum["dp_rel_eV"]) == pytest.approx(1.32925, abs=1e-5)
    assert num(maximum["dft_sp_rel_eV"]) == pytest.approx(1.71699, abs=1e-5)
    assert num(maximum["dft_matched_rel_eV"]) == pytest.approx(1.41572, abs=1e-5)


@pytest.mark.parametrize(
    "arc,matched_cost,single_cost",
    (("short", 2.56644, 2.92178), ("long", 2.45337, 2.66898)),
)
def test_each_cn_arc_has_one_matched_sample_per_dp_separation(arc, matched_cost, single_cost):
    rows = read(BASE / f"cn_{arc}_compare_all.csv")
    assert len(rows) == 7
    assert all(num(row["dft_matched_rel_eV"]) is not None for row in rows)
    last = rows[-1]
    assert num(last["target_A"]) == pytest.approx(2.70)
    assert num(last["dft_matched_rel_eV"]) == pytest.approx(matched_cost, abs=1e-5)
    assert num(last["dft_sp_rel_eV"]) == pytest.approx(single_cost, abs=1e-5)


def test_transfer_band_reaches_last_dp_point_from_same_model_committee():
    import importlib.util

    module_path = ROOT / "scripts/products/plot_si_dft_vs_dp.py"
    spec = importlib.util.spec_from_file_location("plot_si_dft_vs_dp", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = BASE / "transfer_xi_compare.csv"
    series = module.read_table(path, "xi_A")
    original = series["spread"][:]
    sources = module.complete_transfer_spread(series, path)
    assert len(sources) == 8
    assert all(value is not None for value in series["spread"])
    assert all(before == after for before, after in zip(original, series["spread"]) if before is not None)
    assert series["x"][-1] == pytest.approx(2.3)
    assert series["spread"][-1] == pytest.approx(0.246721, abs=1e-6)
    assert all(high - low == pytest.approx(spread, abs=1e-5)
               for low, high, spread in zip(series["lower"], series["upper"], series["spread"]))
    assert all(low - 1e-4 <= dp <= high + 1e-4 for low, dp, high
               in zip(series["lower"], series["dp"], series["upper"]))

    for arc in ("short", "long"):
        cn = module.read_table(BASE / f"cn_{arc}_compare_all.csv", "target_A")
        module.complete_cn_band(cn, BASE / f"cn-{arc}-md_ensemble_profile.csv")
        assert all(high - low == pytest.approx(spread, abs=1e-5)
                   for low, high, spread in zip(cn["lower"], cn["upper"], cn["spread"]))


def test_delivered_figure_record_names_the_same_inputs():
    record = json.loads((FIGURE / "si_dft_vs_dp_manifest.json").read_text(encoding="utf-8"))
    assert set(record["inputs"]) == {"xi", "cn_short", "cn_long"}
    for entry in (list(record["inputs"].values()) + record["transfer_ensemble_inputs"]
                  + list(record["outputs"].values())):
        path = ROOT / entry["path"].replace("\\", "/")
        assert sha256(path) == entry["sha256"], entry["path"]


def test_the_contract_manifest_matches_the_delivered_bytes():
    contract = FIGURE / "figure_manifest.json"
    if not contract.exists():
        pytest.skip(f"no contract manifest next to {FIGURE.name}")
    payload = json.loads(contract.read_text(encoding="utf-8"))
    for entry in payload["outputs"]:
        path = ROOT / entry["path"]
        assert sha256(path) == entry["sha256"], f"{entry['path']} changed since the manifest"
        if "bytes" in entry:
            assert path.stat().st_size == entry["bytes"], entry["path"]


def test_the_retired_band_numbers_stay_out_of_the_drafts():
    drafts = ROOT / "manuscripts/drafts"
    retired = ("1.209", "1.945", "2.363")
    for path in sorted(drafts.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for value in retired:
            assert value not in text, f"{path.name} quotes the retired band value {value}"
