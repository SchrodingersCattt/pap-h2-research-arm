#!/usr/bin/env bash
set -uo pipefail
cd /aisi-nas/researcher/personal/pap-h2
W=_tmp/neb-reconstruct-20261122
/root/miniconda3/bin/python - <<'PY'
import json, pathlib
W = pathlib.Path("/aisi-nas/researcher/personal/pap-h2/_tmp/neb-reconstruct-20261122")
out = {"schema": "pap-h2.bohrium-receipts/v1", "root": str(W), "batches": []}
for batch in sorted({p.parent.parent for p in W.glob("dft/**/submissions/image_*.json")}):
    manifest = batch / "cp2k_jobs_manifest.json"
    meta = {}
    if manifest.is_file():
        try:
            m = json.loads(manifest.read_text())
            meta = {"n_frames": m.get("band", {}).get("n_frames"),
                    "band_path": m.get("band", {}).get("path"),
                    "case_id": m.get("case_id"),
                    "fixed_atoms": m.get("settings", {}).get("fixed_atoms"),
                    "constraint": (m.get("settings", {}).get("constraint") or {}).get("atoms_1_based")}
        except Exception:
            meta = {}
    rows = []
    for p in sorted(batch.glob("submissions/image_*.json")):
        d = json.loads(p.read_text())
        rows.append({"image": d.get("image"), "job_id": d.get("job_id"),
                     "job_name": d.get("job_name"), "receipt": str(p.relative_to(W))})
    failed = []
    for p in sorted(batch.glob("submissions_failed_*/image_*.json")):
        d = json.loads(p.read_text())
        failed.append({"archive": p.parent.name, "image": d.get("image"), "job_id": d.get("job_id")})
    out["batches"].append({"batch": str(batch.relative_to(W)), "meta": meta,
                           "receipts": rows, "failed_receipts": failed})
print(json.dumps(out, indent=2))
PY