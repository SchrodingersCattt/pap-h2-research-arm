#!/usr/bin/env python3
"""Curate the ZWJ DTA/PXRD transfer and split its literature CIF.

The script reads archives previously extracted below ``_tmp/zwj_stage``. It
does not alter the immutable files below ``_raw/zwj``.
"""

from __future__ import annotations

import csv
import hashlib
import re
import shutil
from pathlib import Path

import xlrd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "_raw" / "zwj"
STAGE = ROOT / "_tmp" / "zwj_stage"
OUTPUT = ROOT / "data" / "experimental_zwj"
CRYSTAL = ROOT / "knowledge" / "crystallography" / "c7dt03798h2"

DTA_ARCHIVES = {
    "DAP-2_DTA": RAW / "dta" / "DAP-2 DTA.zip",
    "PAP-2_DTA": RAW / "dta" / "PAP-2 DTA.zip",
    "PAP-H2_DTA": RAW / "dta" / "PAP-H2 DTA.zip",
}
PXRD_ARCHIVES = {
    "DAP-2": RAW / "pxrd" / "20260907-DAP-2.rar",
    "PAP-2": RAW / "pxrd" / "20260913-PAP-2.zip",
    "PAP-H2_20260915": RAW / "pxrd" / "20260915-PAP-H2(1).rar",
    "PAP-H2_20260921": RAW / "pxrd" / "20260921-PAP-H2.rar",
}
CIF_BLOCKS = {
    "1-203K": ("ccdc-1564728_203K.cif", "CCDC 1564728", "203", "Pbca", "61"),
    "1-293K": ("ccdc-1564729_293K.cif", "CCDC 1564729", "293", "Pbca", "61"),
    "1-328K": ("ccdc-1564730_328K.cif", "CCDC 1564730", "328", "Pbcm", "57"),
    "1-378K": ("ccdc-1564731_378K.cif", "CCDC 1564731", "378", "Pbcm", "57"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_number(value: float) -> str:
    return format(value, ".15g")


def material_from_name(name: str) -> str:
    for material in ("PAP-H2", "DAP-2", "PAP-2"):
        if material in name:
            return material
    raise ValueError(f"Cannot identify material from {name!r}")


def date_from_name(name: str) -> str:
    match = re.search(r"(20\d{6})", name)
    if not match:
        raise ValueError(f"Cannot identify date from {name!r}")
    value = match.group(1)
    return f"{value[:4]}-{value[4:6]}-{value[6:]}"


def write_dta() -> list[dict[str, str]]:
    output = OUTPUT / "thermal_analysis" / "dta_curves.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "sample_id",
        "material",
        "acquisition_date",
        "date_basis",
        "nominal_sample_mass_mg",
        "heating_rate_K_min-1",
        "point_index",
        "temperature_degC",
        "dta_difference_C",
        "source_member",
        "source_row",
    ]
    manifest_rows: list[dict[str, str]] = []
    total_rows = 0
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for stage_name, archive in DTA_ARCHIVES.items():
            for source in sorted((STAGE / "dta" / stage_name).glob("*.xls")):
                material = material_from_name(source.name)
                date = date_from_name(source.name)
                match = re.search(r"6mg\s+(5|10|15|20)(?:\(2\))?\.xls$", source.name)
                if not match:
                    raise ValueError(f"Cannot identify heating rate from {source.name!r}")
                rate = match.group(1)
                sheet = xlrd.open_workbook(source).sheet_by_index(0)
                if sheet.row_values(0) != ["X", "Y", "X", "Y", "X", "Y", "X", "Y"]:
                    raise ValueError(f"Unexpected DTA header in {source}")
                source_rows = 0
                for row_index in range(1, sheet.nrows):
                    temperature, difference = sheet.cell_value(row_index, 0), sheet.cell_value(row_index, 1)
                    if not isinstance(temperature, (int, float)) or not isinstance(difference, (int, float)):
                        continue
                    source_rows += 1
                    total_rows += 1
                    writer.writerow(
                        {
                            "sample_id": f"{material}_{date}_{rate}K-min-1",
                            "material": material,
                            "acquisition_date": date,
                            "date_basis": "filename",
                            "nominal_sample_mass_mg": "6",
                            "heating_rate_K_min-1": rate,
                            "point_index": source_rows,
                            "temperature_degC": text_number(float(temperature)),
                            "dta_difference_C": text_number(float(difference)),
                            "source_member": source.name,
                            "source_row": row_index + 1,
                        }
                    )
                manifest_rows.append(
                    {
                        "dataset_id": f"dta_{material.lower()}_{date.replace('-', '')}_{rate}",
                        "modality": "DTA",
                        "material": material,
                        "acquisition_date": date,
                        "date_basis": "filename",
                        "raw_archive_path": archive.relative_to(ROOT).as_posix(),
                        "raw_archive_sha256": sha256(archive),
                        "archive_member": source.name,
                        "archive_member_sha256": sha256(source),
                        "source_sheet_or_range": f"Sheet 1!A2:B{sheet.nrows}",
                        "output_path": output.relative_to(ROOT).as_posix(),
                        "row_count": str(source_rows),
                        "units": "temperature_degC=degC; dta_difference_C=degC",
                        "status": "parsed",
                        "notes": "First X/Y pair exported without correction; date, 6 mg mass, and heating rate are filename metadata.",
                    }
                )
    output_hash = sha256(output)
    for row in manifest_rows:
        row["output_sha256"] = output_hash
        row["output_total_rows"] = str(total_rows)
    return manifest_rows


def parse_pxrd(source: Path) -> tuple[dict[str, str], list[tuple[str, str, int]]]:
    metadata: dict[str, str] = {}
    points: list[tuple[str, str, int]] = []
    with source.open(encoding="ascii") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.startswith("*") and ' "' in line:
                key, value = line.rstrip("\r\n").split(" ", 1)
                metadata[key[1:]] = value.strip().strip('"')
                continue
            match = re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s*", line)
            if match:
                points.append((match.group(1), match.group(2), line_number))
    if int(metadata["MEAS_DATA_COUNT"]) != len(points):
        raise ValueError(f"PXRD point count mismatch in {source}")
    return metadata, points


def write_pxrd() -> list[dict[str, str]]:
    curves_output = OUTPUT / "pxrd" / "experimental_patterns.csv"
    metadata_output = OUTPUT / "pxrd" / "scan_metadata.csv"
    curves_output.parent.mkdir(parents=True, exist_ok=True)
    curve_fields = [
        "scan_id",
        "material",
        "acquisition_date",
        "point_index",
        "two_theta_deg",
        "intensity_cps",
        "source_member",
        "source_row",
    ]
    metadata_fields = [
        "scan_id",
        "material",
        "acquisition_date",
        "instrument",
        "xray_target",
        "wavelength_Kalpha1_A",
        "voltage_kV",
        "current_mA",
        "scan_start_deg",
        "scan_stop_deg",
        "scan_step_deg",
        "scan_speed_deg_min-1",
        "intensity_unit",
        "point_count",
        "source_member",
    ]
    manifest_rows: list[dict[str, str]] = []
    with (
        curves_output.open("w", newline="", encoding="utf-8") as curve_handle,
        metadata_output.open("w", newline="", encoding="utf-8") as metadata_handle,
    ):
        curve_writer = csv.DictWriter(curve_handle, fieldnames=curve_fields)
        metadata_writer = csv.DictWriter(metadata_handle, fieldnames=metadata_fields)
        curve_writer.writeheader()
        metadata_writer.writeheader()
        for stage_name, archive in PXRD_ARCHIVES.items():
            txt_files = list((STAGE / "pxrd" / stage_name).glob("*.txt"))
            if len(txt_files) != 1:
                raise ValueError(f"Expected one PXRD text export in {stage_name}")
            source = txt_files[0]
            material = material_from_name(source.name)
            date = date_from_name(source.name)
            suffix = "repeat-2" if "(2)" in source.stem else "scan-1"
            scan_id = f"{material}_{date}_{suffix}"
            metadata, points = parse_pxrd(source)
            start_time = metadata["MEAS_SCAN_START_TIME"]
            date_basis = "MEAS_SCAN_START_TIME"
            for point_index, (angle, intensity, source_row) in enumerate(points, start=1):
                curve_writer.writerow(
                    {
                        "scan_id": scan_id,
                        "material": material,
                        "acquisition_date": date,
                        "point_index": point_index,
                        "two_theta_deg": angle,
                        "intensity_cps": intensity,
                        "source_member": source.name,
                        "source_row": source_row,
                    }
                )
            metadata_writer.writerow(
                {
                    "scan_id": scan_id,
                    "material": material,
                    "acquisition_date": date,
                    "instrument": metadata["FILE_SYSTEM_NAME"],
                    "xray_target": metadata["HW_XG_TARGET_NAME"],
                    "wavelength_Kalpha1_A": metadata["HW_XG_WAVE_LENGTH_ALPHA1"],
                    "voltage_kV": metadata["MEAS_COND_XG_VOLTAGE"],
                    "current_mA": metadata["MEAS_COND_XG_CURRENT"],
                    "scan_start_deg": metadata["MEAS_SCAN_START"],
                    "scan_stop_deg": metadata["MEAS_SCAN_STOP"],
                    "scan_step_deg": metadata["MEAS_SCAN_STEP"],
                    "scan_speed_deg_min-1": metadata["MEAS_SCAN_SPEED"],
                    "intensity_unit": "cps",
                    "point_count": len(points),
                    "source_member": source.name,
                }
            )
            manifest_rows.append(
                {
                    "dataset_id": f"pxrd_{scan_id.lower()}",
                    "modality": "PXRD",
                    "material": material,
                    "acquisition_date": date,
                    "date_basis": date_basis,
                    "raw_archive_path": archive.relative_to(ROOT).as_posix(),
                    "raw_archive_sha256": sha256(archive),
                    "archive_member": source.name,
                    "archive_member_sha256": sha256(source),
                    "source_sheet_or_range": f"text data rows {points[0][2]}-{points[-1][2]}",
                    "output_path": f"{curves_output.relative_to(ROOT).as_posix()} | {metadata_output.relative_to(ROOT).as_posix()}",
                    "row_count": str(len(points)),
                    "units": "two_theta_deg=deg; intensity_cps=cps",
                    "status": "parsed",
                    "notes": f"Uncorrected Rigaku text export; scan began {start_time}; native .raw retained only in immutable archive.",
                }
            )
    curve_hash, metadata_hash = sha256(curves_output), sha256(metadata_output)
    for row in manifest_rows:
        row["output_sha256"] = f"{curve_hash} | {metadata_hash}"
        row["output_total_rows"] = str(sum(int(item["row_count"]) for item in manifest_rows))
    return manifest_rows


def write_manifest(rows: list[dict[str, str]]) -> None:
    path = OUTPUT / "manifest.csv"
    fields = [
        "dataset_id",
        "modality",
        "material",
        "acquisition_date",
        "date_basis",
        "raw_archive_path",
        "raw_archive_sha256",
        "archive_member",
        "archive_member_sha256",
        "source_sheet_or_range",
        "output_path",
        "output_sha256",
        "row_count",
        "output_total_rows",
        "units",
        "status",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def split_cif() -> None:
    source = RAW / "pxrd" / "c7dt03798h2_suppl.cif"
    CRYSTAL.mkdir(parents=True, exist_ok=True)
    original = CRYSTAL / source.name
    shutil.copyfile(source, original)
    content = source.read_bytes()
    matches = list(re.finditer(rb"(?m)^data_([^\r\n]+)", content))
    if [match.group(1).decode("ascii") for match in matches] != ["1-203K", "1-378K", "1-293K", "1-328K"]:
        raise ValueError("Unexpected CIF data-block order")
    preamble = content[: matches[0].start()]
    rows: list[dict[str, str]] = []
    for index, match in enumerate(matches):
        block_name = match.group(1).decode("ascii")
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        filename, ccdc, label_temperature, space_group, number = CIF_BLOCKS[block_name]
        output = CRYSTAL / "structures" / filename
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(preamble + content[match.start() : end])
        rows.append(
            {
                "block_name": block_name,
                "ccdc_deposition": ccdc,
                "label_temperature_K": label_temperature,
                "cif_temperature_tags_K": "293(2)",
                "formula_sum": "C5 H14 Cl3 K N2 O12",
                "space_group": space_group,
                "space_group_number": number,
                "output_path": output.relative_to(ROOT).as_posix(),
                "output_sha256": sha256(output),
            }
        )
    manifest = CRYSTAL / "manifest.csv"
    fields = list(rows[0])
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    missing = [path for path in [*DTA_ARCHIVES.values(), *PXRD_ARCHIVES.values()] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing raw archives: {missing}")
    if not STAGE.is_dir():
        raise FileNotFoundError(f"Extract archives first: {STAGE}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_manifest(write_dta() + write_pxrd())
    split_cif()


if __name__ == "__main__":
    main()