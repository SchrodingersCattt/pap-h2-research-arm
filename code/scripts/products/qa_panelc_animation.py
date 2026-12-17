#!/usr/bin/env python3
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20), b""):
            h.update(block)
    return h.hexdigest()

def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: qa_panelc_animation.py MANIFEST")
    manifest_path=Path(sys.argv[1]).resolve()
    root=manifest_path.parents[5]
    data=json.loads(manifest_path.read_text())
    out=manifest_path.parent
    errors=[]
    edge_checks={}
    if data.get("schema") != "pap-h2.heating-polyhedron-animations/v3":
        errors.append("manifest schema")
    if data.get("temperature_K") != 1666:
        errors.append("manifest temperature")
    expected={"DAP_2","PAP_2","PAP_H2"}
    if set(data.get("videos",{})) != expected:
        errors.append("manifest material set")
    mean=root/"data/heating/ft_iter7/reacnet-si01-10fs/plots/bx6_geometry.csv"
    byseed=root/"data/heating/ft_iter7/reacnet-si01-10fs/plots/bx6_geometry_by_seed.csv"
    if not mean.is_file() or not byseed.is_file():
        errors.append("panel-c table missing")
    for stem, item in data.get("videos",{}).items():
        video=out/item["path"]
        receipt=out/"_runtime"/"panelc1666"/f"log_{stem}.json"
        if not video.is_file() or video.stat().st_size == 0:
            errors.append(f"{stem}: video missing")
            continue
        if not receipt.is_file():
            errors.append(f"{stem}: receipt missing")
            continue
        rec=json.loads(receipt.read_text())
        frames=np.asarray(rec["selected_frames"],dtype=int)
        if len(frames) != rec["output_frames"] or len(np.unique(frames)) != len(frames):
            errors.append(f"{stem}: duplicate/mismatched source frames")
        if np.any(np.diff(frames) <= 0):
            errors.append(f"{stem}: non-monotonic source frames")
        if rec["temperature_K"] != 1666:
            errors.append(f"{stem}: wrong receipt temperature")
        bonding=rec.get("bonding", {})
        if bonding.get("mode") != "fixed_canonical_topology":
            errors.append(f"{stem}: non-canonical bonding mode")
        if bonding.get("distance_inference") is not False:
            errors.append(f"{stem}: distance-inferred bonds remain enabled")
        if int(bonding.get("bond_count", 0)) <= 0:
            errors.append(f"{stem}: missing canonical bonds")
        if rec["panel_c"]["mean_table_sha256"] != sha256(mean):
            errors.append(f"{stem}: mean table hash")
        if rec["panel_c"]["by_seed_table_sha256"] != sha256(byseed):
            errors.append(f"{stem}: by-seed table hash")
        if rec["output_sha256"] != sha256(video):
            errors.append(f"{stem}: output hash")
        if item["width"] != 1428 or item["height"] != 720:
            errors.append(f"{stem}: output geometry")
        for preview in rec.get("previews",[]):
            p=Path(preview)
            if not p.is_file():
                errors.append(f"{stem}: preview missing")
            else:
                im=Image.open(p).convert("RGB")
                if im.size != (1428,720):
                    errors.append(f"{stem}: preview geometry")
                arr=np.asarray(im)
                bands=[arr[:4],arr[-4:],arr[:,:4],arr[:,-4:]]
                fractions=[float(np.mean(np.min(b,axis=2)<245)) for b in bands]
                edge_checks[p.name]=fractions
                if max(fractions)>0.01:
                    errors.append(f"{stem}: preview edge contact {p.name}")
    if (out/"log_PAP_H4.mp4").exists():
        errors.append("PAP-H4 remains canonical")
    result={"passed":not errors,"errors":errors,"manifest":str(manifest_path),"edge_dark_fractions":edge_checks,"videos":data.get("videos",{})}
    report=out/"_runtime"/"panelc1666"/"qa_report.json"
    report.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    return 0 if not errors else 1

if __name__=="__main__":
    raise SystemExit(main())
