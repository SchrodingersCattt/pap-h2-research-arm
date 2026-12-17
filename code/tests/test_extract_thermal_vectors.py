"""Check the MS vector-record mapping against the original labelled stack."""
import statistics
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extract_manuscript_thermal_vectors import (  # noqa: E402
    DATA, MS_RECORD_MZ, MS_STACK_BOTTOM_TO_TOP, traces,
)


def test_ms_record_ids_follow_source_legend_stack():
    curves = traces("ms_ion_current")
    assert len(curves) == len(MS_RECORD_MZ) == 8
    stack = tuple(ion for ion, _ in sorted(zip(MS_RECORD_MZ, curves),
                                          key=lambda pair: statistics.median(y for _, y in pair[1][:100]),
                                          reverse=True))
    # Independently transcribed from the source EMF labels, bottom to top.
    assert stack == MS_STACK_BOTTOM_TO_TOP == (17, 18, 27, 30, 28, 36, 43, 44)


def test_exported_ms_csv_retains_the_original_label_order():
    groups = {}
    with (DATA / "ms_ion_current_vector_digitized.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["vertex_index"]) < 100:
                groups.setdefault(int(row["mz"]), []).append(float(row["stacked_plot_y_fraction"]))
    stack = tuple(sorted(groups, key=lambda mz: statistics.median(groups[mz])))
    assert stack == (17, 18, 27, 30, 28, 36, 43, 44)
