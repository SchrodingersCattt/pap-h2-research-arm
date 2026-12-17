#!/usr/bin/env python3
import glob
import json
import os
from pathlib import Path

import numpy as np

from cp2k2025 import EV_PER_ANGSTROM3_TO_GPA, _read_force_stress

root = Path("iter.000001/02.fp")
report = {"parser": "workflow.cp2k2025._read_force_stress", "systems": {}}
for system_id in ("000", "001"):
    outputs = [Path(p) for p in sorted(glob.glob(str(root / f"task.{system_id}.*" / "output")))]
    data_roots = list((root / f"data.{system_id}").glob("*"))
    if len(data_roots) != 1:
        raise SystemExit(f"data.{system_id}: expected one chemical-system directory")
    data_root = data_roots[0]
    box_path = data_root / "set.000" / "box.npy"
    coord_path = data_root / "set.000" / "coord.npy"
    boxes = np.load(box_path).reshape((-1, 3, 3))
    coords = np.load(coord_path)
    natoms = coords.shape[1] // 3
    if len(outputs) != len(boxes):
        raise SystemExit(f"data.{system_id}: outputs={len(outputs)} boxes={len(boxes)}")
    stresses = []
    for output in outputs:
        _, parsed_stresses = _read_force_stress(output, natoms)
        if parsed_stresses.shape != (1, 3, 3):
            raise SystemExit(f"{output}: stress shape {parsed_stresses.shape}")
        stresses.append(parsed_stresses[0])
    stresses = np.asarray(stresses)
    volumes = np.linalg.det(boxes)
    virials = stresses * volumes[:, None, None] / EV_PER_ANGSTROM3_TO_GPA
    virials_flat = virials.reshape((len(virials), 9))
    if not np.all(np.isfinite(virials_flat)):
        raise SystemExit(f"data.{system_id}: non-finite virials")
    npy_path = data_root / "set.000" / "virial.npy"
    npy_tmp = npy_path.with_name("virial.npy.tmp")
    with npy_tmp.open("wb") as stream:
        np.save(stream, virials_flat)
    os.replace(npy_tmp, npy_path)
    raw_path = data_root / "virial.raw"
    raw_tmp = raw_path.with_name("virial.raw.tmp")
    np.savetxt(raw_tmp, virials_flat)
    os.replace(raw_tmp, raw_path)
    report["systems"][system_id] = {
        "frames": len(virials_flat),
        "natoms": natoms,
        "virial_shape": list(virials_flat.shape),
        "virial_min_eV": float(virials_flat.min()),
        "virial_max_eV": float(virials_flat.max()),
        "npy": str(npy_path),
        "raw": str(raw_path),
    }
with (root / "virial_repair.json").open("w", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")
print(json.dumps(report, indent=2))
