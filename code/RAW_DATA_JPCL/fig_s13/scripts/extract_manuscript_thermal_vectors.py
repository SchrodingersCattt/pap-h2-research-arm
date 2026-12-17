"""Export plotted vertices from the three Origin EMF previews in the manuscript.

Values are calibrated from printed axis ticks, not original instrument samples.
"""

import csv
import hashlib
import json
import statistics
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/experimental/thermal_analysis/dsc_tg_ms_ftir"
# Record order is not the vertical legend order in the original vector graphic.
# The original labels, read bottom-to-top, are 17, 18, 27, 30, 28, 36, 43, 44.
MS_RECORD_MZ = (17, 18, 27, 28, 36, 43, 44, 30)
MS_STACK_BOTTOM_TO_TOP = (17, 18, 27, 30, 28, 36, 43, 44)


def traces(stem):
    path = DATA / f"{stem}.emf"
    expected = next(
        item["sha256"]
        for item in json.loads((DATA / "extraction_manifest.json").read_text(encoding="utf-8-sig"))["files"]
        if item["output"] == path.name
    )
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"EMF does not match extraction manifest: {path}")
    offset = 0
    curves = []
    while offset < len(blob):
        kind, size = struct.unpack_from("<II", blob, offset)
        if size < 8 or offset + size > len(blob):
            raise ValueError(f"Malformed EMF record at {offset}: {path}")
        if kind == 87:  # EMR_POLYLINE16: bounds, count, signed 16-bit x/y pairs
            count = struct.unpack_from("<I", blob, offset + 24)[0]
            if count > 1000:
                if 28 + count * 4 > size:
                    raise ValueError(f"Malformed polyline at {offset}: {path}")
                coords = struct.unpack_from(f"<{count * 2}h", blob, offset + 28)
                curves.append(list(zip(coords[::2], coords[1::2])))
        offset += size
    if offset != len(blob):
        raise ValueError(f"Incomplete EMF: {path}")
    return curves


def write_csv(filename, header, rows):
    with (DATA / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def export_dsc_tg():
    tg, dsc = traces("dsc_tg")
    if len(tg) != len(dsc) or len(tg) != 2199 or [x for x, _ in tg] != [x for x, _ in dsc]:
        raise ValueError("DSC/TG trace count or x coordinates changed")
    write_csv(
        "dsc_tg_vector_digitized.csv",
        ("temperature_C", "tg_mass_percent", "dsc_heat_flow_W_g-1", "vertex_index"),
        (
            (
                f"{100 + (x - 1690) * 400 / (6040 - 1690):.5f}",
                f"{100 + (900 - mass_y) * 50 / (4137 - 900):.5f}",
                f"{(3852 - heat_y) * 10 / (3852 - 1003):.5f}",
                i,
            )
            for i, ((x, mass_y), (_, heat_y)) in enumerate(zip(tg, dsc))
        ),
    )


def export_ms():
    curves = traces("ms_ion_current")
    # Match each long vector record to the original graph's labelled baseline.
    mz = MS_RECORD_MZ
    if len(curves) != len(mz) or any(len(curve) != 2349 for curve in curves):
        raise ValueError("MS trace count or vertex count changed")
    stack = tuple(ion for ion, _ in sorted(zip(mz, curves),
                                           key=lambda pair: statistics.median(y for _, y in pair[1][:100]),
                                           reverse=True))
    if stack != MS_STACK_BOTTOM_TO_TOP:
        raise ValueError("MS vector baseline order no longer matches the original printed labels")
    rows = []
    for ion, curve in zip(mz, curves):
        baseline = statistics.median(y for _, y in curve[:100])
        for i, (x, y) in enumerate(curve):
            rows.append((ion, f"{100 + (x - 1864) * 400 / (5721 - 1864):.5f}",
                         f"{(4020 - y) / (4020 - 559):.6f}",
                         f"{(baseline - y) / (4020 - 559):.6f}", i))
    write_csv("ms_ion_current_vector_digitized.csv",
              ("mz", "temperature_C", "stacked_plot_y_fraction", "baseline_relative_plot_height", "vertex_index"), rows)


def export_ftir():
    chunks = traces("ftir_evolved_gas")
    labels = (191.7, 301.7, 321.7, 351.7, 371.7, 381.7, 391.7, 401.7, 421.7)
    if len(chunks) != 2 * len(labels):
        raise ValueError("FTIR trace count changed")
    rows = []
    for index, temperature in enumerate(labels):
        first, second = chunks[2 * index:2 * index + 2]
        if first[-1] != second[0] or first[0][0] != 5721 or second[-1][0] != 1742:
            raise ValueError(f"FTIR trace segments do not meet: {temperature}")
        curve = first + second[1:]
        baseline = statistics.median(y for _, y in curve[-100:])
        for i, (x, y) in enumerate(curve):
            rows.append((temperature, f"{4000 + (1742 - x) * 3500 / (5610 - 1742):.5f}",
                         f"{(4020 - y) / (4020 - 559):.6f}",
                         f"{(baseline - y) / (4020 - 559):.6f}", i))
    write_csv("ftir_evolved_gas_vector_digitized.csv",
              ("spectrum_temperature_label_C", "wavenumber_cm-1", "stacked_plot_y_fraction",
               "baseline_relative_plot_height", "vertex_index"), rows)


if __name__ == "__main__":
    export_dsc_tg()
    export_ms()
    export_ftir()
