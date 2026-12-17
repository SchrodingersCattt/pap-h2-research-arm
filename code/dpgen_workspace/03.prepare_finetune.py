#!/usr/bin/env python3
"""Prepare four reproducible PAP-H2/PAP-2 DPA4C fine-tuning jobs."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path("/aisi-nas/researcher/personal/pap-h2/dpgen_workspace")
TASK_ROOT = ROOT / "03.finetune"
BASE_RUN = Path(
    "/aisi-nas/researcher/personal/deepems-lam/05e_exp.dpa4c_neo/"
    "1M__float32__dpa4c_neo__use_compile__bsz_auto-512"
)
BASE_INPUT = BASE_RUN / "input.json"
BASE_MODEL = BASE_RUN / "models/model.ckpt-1000000.pt"
EXPECTED_BASE_SHA256 = "6aa3d3dba3afaf06364cb4802318576f82a76a6317cfa188b91ba6faba6cb89a"
SEEDS = (20260831, 20260832, 20260833, 20260834)
TASK_DATA_ROOT = "/aisi-vepfs/researcher/personal/pap-h2/dpgen_workspace"
TASK_RUN_ROOT = f"{TASK_DATA_ROOT}/03.finetune"
TASK_BASE_MODEL = (
    "/aisi-vepfs/researcher/personal/deepems-lam/05e_exp.dpa4c_neo/"
    "1M__float32__dpa4c_neo__use_compile__bsz_auto-512/"
    "models/model.ckpt-1000000.pt"
)
QUEUE = "QUEUE_ID"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_same_or_new(path: Path, content: str) -> None:
    if path.exists() and path.read_text() != content:
        raise RuntimeError(f"refusing to overwrite changed file: {path}")
    path.write_text(content)


source = json.loads(BASE_INPUT.read_text())
type_map = source["model"]["type_map"]
if len(type_map) != 118 or type_map[0] != "H" or type_map[-1] != "Og":
    raise RuntimeError("05e base input does not contain the expected H..Og type map")
if [type_map.index(x) for x in ("H", "C", "N", "O", "Cl", "K")] != [0, 5, 6, 7, 16, 18]:
    raise RuntimeError("05e base input type indices changed")
if sha256(BASE_MODEL) != EXPECTED_BASE_SHA256:
    raise RuntimeError("05e base checkpoint SHA256 mismatch")

TASK_ROOT.mkdir(parents=True, exist_ok=True)
records = []
for run_index, seed in enumerate(SEEDS):
    run_name = f"seed_{seed}"
    run_dir = TASK_ROOT / run_name
    run_dir.mkdir(exist_ok=True)
    (run_dir / "models").mkdir(exist_ok=True)

    config = {
        "_comment": (
            "PAP-H2/PAP-2 DPA4C fine-tune from the exact 05e 1M-step checkpoint; "
            f"ensemble member {run_index}, seed {seed}."
        ),
        "model": copy.deepcopy(source["model"]),
        "learning_rate": {
            "type": "cosine",
            "start_lr": 1.0e-4,
            "stop_lr": 1.0e-6,
            "warmup_ratio": 0.003,
            "warmup_start_factor": 0.2,
        },
        "loss": copy.deepcopy(source["loss"]),
        "optimizer": copy.deepcopy(source["optimizer"]),
        "training": {
            "training_data": {
                "systems": [
                    f"{TASK_DATA_ROOT}/init_datasets/PAP-H2",
                    f"{TASK_DATA_ROOT}/init_datasets/PAP-2",
                ],
                "batch_size": "auto:512",
            },
            "validation_data": {
                "systems": [
                    f"{TASK_DATA_ROOT}/test_set/PAP-H2",
                    f"{TASK_DATA_ROOT}/test_set/PAP-2",
                ],
                "batch_size": 1,
            },
            "numb_steps": 200000,
            "enable_compile": True,
            "gradient_max_norm": 5,
            "save_freq": 2000,
            "save_ckpt": "./models/model.ckpt",
            "max_ckpt_keep": 3,
            "disp_file": "lcurve.out",
            "disp_freq": 1000,
            "disp_training": True,
            "time_training": True,
            "seed": seed,
        },
    }
    config["model"]["descriptor"]["seed"] = seed
    config["model"]["fitting_net"]["seed"] = seed
    if config["model"]["descriptor"]["type"] != "dpa4c":
        raise RuntimeError("base descriptor is not dpa4c")
    input_text = json.dumps(config, indent=2) + "\n"
    write_same_or_new(run_dir / "input.json", input_text)

    task_name = f"pap-h2-dpa4c-ft-{run_index}"
    yaml_text = f"""TaskName: "{task_name}"
ResourceQueueId: "{QUEUE}"

Entrypoint: |
  source /root/.bashrc
  source /aisi-vepfs/researcher/conda_env/deepmd-dpa4-t211/bin/activate
  export TORCH_NCCL_ENABLE_MONITORING=0
  export NUM_WORKERS=0
  export DP_INTERFACE_PREC=high
  export OMP_NUM_THREADS=1
  export DP_INTRA_OP_PARALLELISM_THREADS=1
  export DP_INTER_OP_PARALLELISM_THREADS=1
  set -euo pipefail
  cd {TASK_RUN_ROOT}/{run_name}
  python - <<'PY'
  import hashlib
  import json
  from pathlib import Path
  import deepmd
  import torch
  expected = json.loads(Path("input.json").read_text())["model"]["type_map"]
  assert len(expected) == 118 and expected[0] == "H" and expected[-1] == "Og"
  for path in (
      Path("{TASK_DATA_ROOT}/init_datasets/PAP-H2/type_map.raw"),
      Path("{TASK_DATA_ROOT}/init_datasets/PAP-2/type_map.raw"),
      Path("{TASK_DATA_ROOT}/test_set/PAP-H2/type_map.raw"),
      Path("{TASK_DATA_ROOT}/test_set/PAP-2/type_map.raw"),
  ):
      assert path.read_text().split() == expected, path
  digest = hashlib.sha256(Path("{TASK_BASE_MODEL}").read_bytes()).hexdigest()
  assert digest == "{EXPECTED_BASE_SHA256}", digest
  from deepmd.utils.argcheck import descrpt_dpa4c_args
  print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available())
  print("deepmd", getattr(deepmd, "__version__", "unknown"), deepmd.__file__)
  print("dpa4c args", len(descrpt_dpa4c_args()), "type_map", len(expected))
  PY
  : > train.log
  dp --pt-expt train input.json --finetune {TASK_BASE_MODEL} --skip-neighbor-stat >> train.log 2>&1

Framework: "PyTorchDDP"
TaskRoleSpecs:
  - RoleName: "worker"
    RoleReplicas: 1
    Flavor: ml.pni2l.3xlarge
ActiveDeadlineSeconds: 0
Storages:
  - Type: "Nas"
    MountPath: "/aisi-nas"
    NasId: "NAS_ID"
  - Type: "Nas"
    MountPath: "/aisi-vepfs"
    NasId: "NAS_ID"
ImageUrl: "vemlp-cn-beijing.cr.volces.com/preset-images/python:3.12-ubuntu22.04"
CacheType: "Cloudfs"
Priority: 4
RetryOptions:
  EnableRetry: false
DiagOptions:
  - Name: EnvironmentalDiagnosis
    Enable: false
  - Name: PythonDetection
    Enable: false
  - Name: LogDetection
    Enable: false
  - Name: PySpyDump
    Enable: false
"""
    write_same_or_new(run_dir / "submit.yaml", yaml_text)
    records.append(
        {
            "run_index": run_index,
            "seed": seed,
            "task_name": task_name,
            "run_dir": str(run_dir),
            "input_sha256": sha256(run_dir / "input.json"),
            "submit_sha256": sha256(run_dir / "submit.yaml"),
            "base_model": str(BASE_MODEL),
            "base_model_sha256": EXPECTED_BASE_SHA256,
            "task_id": None,
        }
    )

manifest = {
    "version": 1,
    "queue": QUEUE,
    "base_input": str(BASE_INPUT),
    "base_model": str(BASE_MODEL),
    "base_model_sha256": EXPECTED_BASE_SHA256,
    "runs": records,
}
write_same_or_new(TASK_ROOT / "manifest.json", json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
