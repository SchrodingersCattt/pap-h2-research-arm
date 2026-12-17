#!/usr/bin/env python3
"""Prepare and parse the PAP-H2 vertical Fukui campaign."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA_ROOT = ROOT / "data" / "fukui" / "isolated-cations" / "pbe0-d3bj-vertical"
REGISTRY_PATH = ROOT / "runtime" / "init_decomp" / "inputs" / "site_registry.json"
SOURCE_ROOT = ROOT / "runtime" / "init_decomp" / "eap8-aligned" / "species" / "opt"
MATERIALS = {"DAP-2": "H2DABCO2p", "PAP-2": "H2pz2p", "PAP-H2": "H2hpz2p"}
STATES = {
    "parent": {"charge": 2, "multiplicity": 1},
    "electron_added": {"charge": 1, "multiplicity": 2},
    "electron_removed": {"charge": 3, "multiplicity": 2},
}
METHOD = "PBE0-D3BJ/def2-TZVP"
ROUTE = "! UKS PBE0 def2-TZVP D3BJ TightSCF SP KEEPDENS"
MAXCORE = 2000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_xyz(path: Path) -> list[dict]:
    lines = path.read_text(errors="replace").splitlines()
    n = int(lines[0])
    rows = []
    for line in lines[2 : 2 + n]:
        f = line.split()
        if len(f) < 4:
            raise ValueError(f"invalid XYZ row in {path}: {line}")
        rows.append({"element": f[0], "xyz": [float(x) for x in f[1:4]]})
    if len(rows) != n:
        raise ValueError(f"XYZ atom count mismatch in {path}")
    return rows


def write_xyz(path: Path, atoms: list[dict], labels: list[str], comment: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(len(atoms)), comment]
    for atom, label in zip(atoms, labels):
        x, y, z = atom["xyz"]
        lines.append(f"{atom['element']:<2s} {x:16.8f} {y:16.8f} {z:16.8f}  # {label}")
    path.write_text("\n".join(lines) + "\n")


def write_input(path: Path, charge: int, mult: int, atoms: list[dict], state: str) -> None:
    lines = [
        f"# {path.stem}: vertical Fukui state={state} charge={charge} mult={mult}",
        f"# Fixed parent geometry; method={METHOD}",
        ROUTE,
        "",
        f"%maxcore {MAXCORE}",
        "",
        "%scf",
        "  MaxIter 500",
        "end",
        "",
        f"* xyz {charge} {mult}",
    ]
    for atom in atoms:
        x, y, z = atom["xyz"]
        lines.append(f"  {atom['element']:<2s} {x:16.8f} {y:16.8f} {z:16.8f}")
    lines += ["*", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def load_manifest() -> dict:
    registry = json.loads(REGISTRY_PATH.read_text())
    manifest = {
        "campaign": "pap_h2_vertical_fukui_isolated_cations",
        "method": METHOD,
        "route": ROUTE,
        "geometry_protocol": "vertical; all charge states use final parent optimization geometry",
        "states": STATES,
        "fukui_convention": {
            "f_plus": "p(N+1)-p(N); nucleophilic-attack susceptibility",
            "f_minus": "p(N)-p(N-1); electrophilic-attack susceptibility",
            "f_zero": "0.5*(f_plus+f_minus)",
            "dual_descriptor": "f_plus-f_minus",
            "charge_form": "f_plus=q(N)-q(N+1); f_minus=q(N-1)-q(N)",
        },
        "charge_partitioning": ["Hirshfeld", "ADCH"],
        "materials": [],
    }
    for material, parent in MATERIALS.items():
        source_dir = SOURCE_ROOT / material / parent
        xyz = source_dir / f"{parent}.xyz"
        gbw = source_dir / f"{parent}.gbw"
        out = source_dir / f"{parent}.out"
        if not xyz.exists() or not gbw.exists():
            raise FileNotFoundError(f"missing parent files for {material}: {source_dir}")
        record = registry["materials"][material]
        atoms = read_xyz(xyz)
        labels = [a["label"] for a in record["atoms"]]
        if len(atoms) != len(labels):
            raise ValueError(f"atom count mismatch for {material}")
        if [a["element"] for a in atoms] != [a["element"] for a in record["atoms"]]:
            raise ValueError(f"element order mismatch for {material}")
        manifest["materials"].append({
            "material": material,
            "parent": parent,
            "formula": record["formula"],
            "labels": labels,
            "elements": [a["element"] for a in atoms],
            "sites": record["sites"],
            "source_xyz": str(xyz),
            "source_xyz_sha256": sha256(xyz),
            "source_gbw": str(gbw),
            "source_gbw_sha256": sha256(gbw),
            "source_out": str(out),
            "source_out_sha256": sha256(out) if out.exists() else None,
        })
    return manifest


def prepare() -> None:
    manifest = load_manifest()
    states_root = HERE / "states"
    for rec in manifest["materials"]:
        atoms = read_xyz(Path(rec["source_xyz"]))
        labels = rec["labels"]
        material_root = states_root / rec["material"]
        parent_dir = material_root / "parent"
        parent_dir.mkdir(parents=True, exist_ok=True)
        parent_gbw = parent_dir / f"{rec['parent']}.gbw"
        parent_xyz = parent_dir / f"{rec['parent']}.xyz"
        shutil.copy2(rec["source_gbw"], parent_gbw)
        write_xyz(parent_xyz, atoms, labels, f"{rec['material']} parent; final optimized geometry")
        rec["coordinate_sha256"] = hashlib.sha256(
            "".join(f"{a['element']} {x:.10f} {y:.10f} {z:.10f}\n"
                    for a in atoms for x, y, z in [a["xyz"]]).encode()
        ).hexdigest()
        rec["campaign_parent_gbw"] = str(parent_gbw)
        rec["campaign_parent_xyz"] = str(parent_xyz)
        rec["states"] = {}
        for state, cfg in STATES.items():
            if state == "parent":
                rec["states"][state] = {
                    "charge": cfg["charge"], "multiplicity": cfg["multiplicity"],
                    "xyz": str(parent_xyz), "gbw": str(parent_gbw),
                }
                continue
            state_dir = material_root / state
            stem = f"{rec['parent']}_{state}"
            xyz = state_dir / f"{stem}.xyz"
            inp = state_dir / f"{stem}.inp"
            write_xyz(xyz, atoms, labels, f"{rec['material']} {state}; fixed parent geometry")
            write_input(inp, cfg["charge"], cfg["multiplicity"], atoms, state)
            rec["states"][state] = {
                "charge": cfg["charge"], "multiplicity": cfg["multiplicity"],
                "xyz": str(xyz), "input": str(inp), "output": str(inp.with_suffix(".out")),
                "gbw": str(inp.with_suffix(".gbw")),
            }
    manifest_path = HERE / "inputs" / "input_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print("Prepared 3 materials and 6 vertical ORCA SP inputs")


def parse_chg(path: Path, expected: int) -> list[float]:
    number = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?")
    values = []
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        for token in reversed(fields):
            if number.fullmatch(token):
                value = float(token)
                if abs(value) < 100:
                    values.append(value)
                    break
    if len(values) != expected:
        raise ValueError(f"expected {expected} charges in {path}, found {len(values)}")
    return values


def run_multiwfn(executable: str, molden: Path, scheme: str, work: Path, n_atoms: int) -> list[float]:
    work.mkdir(parents=True, exist_ok=True)
    local = work / molden.name
    shutil.copy2(molden, local)
    option = "1" if scheme == "Hirshfeld" else "11"
    commands = f"7\n{option}\n1\ny\n0\nq\n"
    result = subprocess.run([executable, str(local)], input=commands, text=True,
                            cwd=work, capture_output=True, timeout=600, check=False)
    (work / "stdout.txt").write_text(result.stdout + "\n--- STDERR ---\n" + result.stderr)
    chg = sorted(work.glob("*.chg"))
    if not chg:
        raise RuntimeError(f"Multiwfn produced no .chg for {molden} ({scheme})")
    return parse_chg(chg[-1], n_atoms)


def parse_orca(path: Path) -> dict:
    text = path.read_text(errors="replace") if path.exists() else ""
    energies = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", text)
    return {"exists": path.exists(), "normal": "ORCA TERMINATED NORMALLY" in text,
            "energy_hartree": float(energies[-1]) if energies else None}


def site_endpoints(rec: dict, site: dict) -> list[str]:
    if "atoms" in site:
        return list(site["atoms"])
    h_label = site["atom"]
    labels = rec["labels"]
    coords = read_xyz(Path(rec["campaign_parent_xyz"]))
    h_index = labels.index(h_label)
    hx, hy, hz = coords[h_index]["xyz"]
    candidates = []
    for i, (label, element) in enumerate(zip(labels, rec["elements"])):
        if element == "H":
            continue
        x, y, z = coords[i]["xyz"]
        d = math.sqrt((x - hx) ** 2 + (y - hy) ** 2 + (z - hz) ** 2)
        candidates.append((d, label))
    distance, heavy = min(candidates)
    if distance > 1.4:
        raise ValueError(f"no bonded heavy endpoint for {rec['material']}/{site['id']}: {distance:.3f} A")
    return [heavy, h_label]


def parse(multiwfn: str | None) -> None:
    manifest = json.loads((HERE / "inputs" / "input_manifest.json").read_text())
    atomic, site, sensitivity = [], [], []
    audit = {"campaign": manifest["campaign"], "method": manifest["method"],
             "status": "incomplete", "materials": [],
             "input_manifest_sha256": sha256(HERE / "inputs" / "input_manifest.json"),
             "software": {
                 "orca": "ORCA 6.1.1 image dp-ve-registry-cn-beijing.cr.volces.com/dptech/dp/native/prod-19853/orca:v6.1.1",
                 "multiwfn_path": multiwfn,
                 "multiwfn_version": "3.8 update 2026-Jan-7" if multiwfn else None,
             },
             "task_id": os.environ.get("FUKUI_TASK_ID")}
    for rec in manifest["materials"]:
        material = rec["material"]
        labels, elements = rec["labels"], rec["elements"]
        n_atoms = len(labels)
        charges = {"Hirshfeld": {}, "ADCH": {}}
        material_audit = {"material": material, "states": {}}
        for state, info in rec["states"].items():
            output = Path(rec["source_out"]) if state == "parent" else Path(info["output"])
            material_audit["states"][state] = parse_orca(output)
            molden = Path(info["gbw"]).with_suffix(".molden.input")
            for scheme in charges:
                work = HERE / "analysis" / "multiwfn" / material / state / scheme
                existing = sorted(work.glob("*.chg"))
                if existing:
                    try:
                        charges[scheme][state] = parse_chg(existing[-1], n_atoms)
                        continue
                    except ValueError:
                        pass
                if not multiwfn or not molden.exists():
                    continue
                try:
                    charges[scheme][state] = run_multiwfn(multiwfn, molden, scheme, work, n_atoms)
                except Exception as exc:
                    material_audit["states"][state][scheme + "_error"] = str(exc)
        audit["materials"].append(material_audit)
        for scheme, by_state in charges.items():
            if not all(state in by_state for state in STATES):
                continue
            qp, qa, qr = by_state["parent"], by_state["electron_added"], by_state["electron_removed"]
            fplus = [a - b for a, b in zip(qp, qa)]
            fminus = [a - b for a, b in zip(qr, qp)]
            fzero = [(a + b) / 2 for a, b in zip(fplus, fminus)]
            dual = [a - b for a, b in zip(fplus, fminus)]
            for i, (label, element) in enumerate(zip(labels, elements)):
                atomic.append({"material": material, "scheme": scheme, "atom_index_0based": i,
                               "atom_label": label, "element": element, "q_parent": qp[i],
                               "q_added": qa[i], "q_removed": qr[i], "f_plus": fplus[i],
                               "f_minus": fminus[i], "f_zero": fzero[i],
                               "dual_descriptor": dual[i]})
            sensitivity.append({"material": material, "scheme": scheme, "sum_f_plus": sum(fplus),
                                "sum_f_minus": sum(fminus), "sum_f_zero": sum(fzero),
                                "sum_dual_descriptor": sum(dual)})
            by_label = {r["atom_label"]: r for r in atomic
                        if r["material"] == material and r["scheme"] == scheme}
            for s in rec["sites"]:
                endpoint = site_endpoints(rec, s)
                vals = [by_label[x] for x in endpoint]
                site.append({"material": material, "scheme": scheme, "site_id": s["id"],
                             "site_class": s["class"], "bond_type": s["bond_type"],
                             "endpoint_labels": ";".join(endpoint),
                             "endpoint_1_label": endpoint[0],
                             "endpoint_2_label": endpoint[1],
                             "endpoint_1_f_plus": vals[0]["f_plus"],
                             "endpoint_2_f_plus": vals[1]["f_plus"],
                             "endpoint_1_f_minus": vals[0]["f_minus"],
                             "endpoint_2_f_minus": vals[1]["f_minus"],
                             "endpoint_mean_f_plus": sum(v["f_plus"] for v in vals) / len(vals),
                             "endpoint_mean_f_minus": sum(v["f_minus"] for v in vals) / len(vals),
                             "endpoint_mean_f_zero": sum(v["f_zero"] for v in vals) / len(vals),
                             "endpoint_mean_dual_descriptor": sum(v["dual_descriptor"] for v in vals) / len(vals)})
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    def write_csv(name: str, rows: list[dict]) -> None:
        path = DATA_ROOT / name
        if not rows:
            path.write_text("")
            return
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_csv("atomic_fukui.csv", atomic)
    write_csv("site_fukui.csv", site)
    write_csv("charge_partition_sensitivity.csv", sensitivity)
    audit["status"] = "complete" if atomic else "incomplete"
    audit["outputs"] = {}
    (DATA_ROOT / "analysis_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    if not atomic:
        raise SystemExit("No complete Hirshfeld/ADCH charge triplets")
    for name in ("atomic_fukui.csv", "site_fukui.csv", "charge_partition_sensitivity.csv"):
        output = DATA_ROOT / name
        audit["outputs"][name] = {"path": str(output), "sha256": sha256(output)}
    audit["outputs"]["analysis_manifest.json"] = {"path": str(DATA_ROOT / "analysis_manifest.json")}
    (DATA_ROOT / "analysis_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Wrote {len(atomic)} atomic rows and {len(site)} site rows")


def validate() -> None:
    p = DATA_ROOT / "analysis_manifest.json"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    audit = json.loads(p.read_text())
    if audit.get("status") != "complete":
        raise SystemExit(f"analysis status is {audit.get('status')!r}")
    failures = []
    for row in csv.DictReader((DATA_ROOT / "charge_partition_sensitivity.csv").open()):
        if abs(float(row["sum_f_plus"]) - 1) > 0.05:
            failures.append((row, "f_plus"))
        if abs(float(row["sum_f_minus"]) - 1) > 0.05:
            failures.append((row, "f_minus"))
        if abs(float(row["sum_dual_descriptor"])) > 0.05:
            failures.append((row, "dual"))
    if failures:
        raise SystemExit(f"normalization failures: {failures}")
    print("PASS Fukui normalization")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    p = sub.add_parser("parse")
    p.add_argument("--multiwfn", default=os.environ.get("MULTIWFN"))
    sub.add_parser("validate")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "parse":
        parse(args.multiwfn)
    else:
        validate()


if __name__ == "__main__":
    main()
