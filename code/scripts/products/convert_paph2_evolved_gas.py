#!/usr/bin/env python3
"""Convert the 3682-SY thermal-analysis archive to plotting tables."""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import openpyxl
import xlrd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from products.common import atomic_write_json, input_records, sha256_file

BASE_FIELDS = ("temperature_C", "time_min", "dsc_mW_per_mg", "mass_percent")
BASE_HEADERS = ("##Temp./oC", "Time/min", "DSC/(mW/mg)", "Mass/%")
IR_SHEETS = {1: "series00010001", 2: "series00020001"}


def read_thermal_workbook(workbook_bytes):
    book = openpyxl.load_workbook(io.BytesIO(workbook_bytes), read_only=True, data_only=True)
    try:
        rows = book["1-2#"].values
        headings = next(row for row in rows if str(row[0]).strip() == BASE_HEADERS[0])
        headers = tuple(str(v).strip() for v in headings)
        if headers[:4] != BASE_HEADERS or headers[-1] != "Sensit./(uV/mW)":
            raise ValueError("Unrecognized NETZSCH thermal-export schema")
        channels = [h.removeprefix("IonCurrent(m:").removesuffix(")/A") for h in headers[4:-1]]
        if not all(mz.isdecimal() for mz in channels):
            raise ValueError("Unrecognized ion-current header")
        values = [row for row in rows if row[0] is not None]
        validate_axis([row[0] for row in values], "run 1 temperature")
        if not np.isfinite(np.asarray(values, dtype=float)).all():
            raise ValueError("Run 1 table contains missing or nonfinite values")
        return (*BASE_FIELDS, *(f"ion_current_mz{mz}_A" for mz in channels), "sensitivity_uV_per_mW"), values
    finally:
        book.close()


def validate_axis(values, label):
    arr = np.asarray(values, dtype=float)
    if arr.size < 2 or not np.isfinite(arr).all() or np.any(np.diff(arr) <= 0):
        raise ValueError(f"{label} must be finite and strictly increasing")


def read_ftir(workbook_bytes, run):
    workbook = xlrd.open_workbook(file_contents=workbook_bytes, on_demand=True)
    try:
        sheet = workbook.sheet_by_name(IR_SHEETS[run])
        temperatures = sheet.row_values(0, 1)
        validate_axis(temperatures, f"run {run} FTIR temperature")
        if any(sheet.row_values(1, 1)):
            raise ValueError("Expected a zero-filled boundary row before the measured spectra")
        validate_axis(sheet.col_values(0, 2), f"run {run} wavenumber")
        return ("wavenumber_cm-1", *(f"{t:.3f}" for t in temperatures)), [
            sheet.row_values(i) for i in range(2, sheet.nrows)
        ]
    finally:
        workbook.release_resources()


def write_table(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)
    return {"file": path.name, "rows": len(rows), "sha256": sha256_file(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive_prefix = "3682-SY/"
    outputs = {}
    with ZipFile(args.archive) as archive:
        if corrupt := archive.testzip():
            raise ValueError(f"Corrupt archive member {corrupt}")
        headers, rows = read_thermal_workbook(archive.read(archive_prefix + "1-2#-归一化.xlsx"))
        outputs["run1_thermal_ms"] = write_table(args.output_dir / "run1_thermal_ms.csv", headers, rows)
        run2 = list(csv.reader(io.StringIO(archive.read(archive_prefix + "2-1#.csv").decode("utf-8-sig"))))
        if not all(len(row) == 7 for row in run2):
            raise ValueError("Unexpected run 2 CSV column count")
        validate_axis([row[0] for row in run2], "run 2 temperature")
        outputs["run2_thermal"] = write_table(
            args.output_dir / "run2_thermal.csv",
            (*BASE_FIELDS, "source_column_5", "source_column_6", "source_column_7"), run2,
        )
        for run in IR_SHEETS:
            fields, rows = read_ftir(archive.read(archive_prefix + f"{run}-红外-3d.xls"), run)
            outputs[f"run{run}_ftir"] = write_table(args.output_dir / f"run{run}_ftir.csv", fields, rows)
    atomic_write_json(args.output_dir / "analysis_manifest.json", {
        "schema": "pap-h2.evolved-gas-instrument-data/v1",
        "source": input_records([args.archive, Path(__file__)]),
        "archive_members": {
            "run1_thermal_ms": "1-2#-归一化.xlsx, sheet 1-2#",
            "run2_thermal": "2-1#.csv",
            "run1_ftir": "1-红外-3d.xls, series00010001",
            "run2_ftir": "2-红外-3d.xls, series00020001",
        },
        "outputs": outputs,
        "ftir_axes": "First column is wavenumber in cm^-1. Other headers are workbook temperatures in °C.",
        "ftir_signal": "Original percent-transmittance scale; zero-filled boundary row omitted.",
        "limitations": "Run 2 CSV columns 5–7 have no supplied headers and retain positional labels.",
        "run1_acquisition": {"thermal_analyzer": "NETZSCH STA 449 F3", "gas": "Ar", "ramp_K_per_min": 10},
    })


if __name__ == "__main__":
    main()
