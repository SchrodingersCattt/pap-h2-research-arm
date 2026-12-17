#!/usr/bin/env python3

"""Recover the DP-GEN PT2 export phase after an endpoint migration."""

import json
from pathlib import Path

from dpgen.dispatcher.Dispatcher import make_submission
from dpgen.generator.lib.utils import check_api_version
from dpgen.generator.run import (
    _get_model_suffix,
    _get_train_backend_config,
    _get_train_backend_flag,
)
from dpgen.remote.decide_machine import convert_mdata


WORK_PATH = Path("iter.000002/00.train")
RUN_TASKS = ["000", "001", "002", "003"]


def main() -> None:
    jdata = json.loads(Path("params_2.json").read_text())
    mdata = convert_mdata(json.loads(Path("machine_voc_aisi.json").read_text()))

    backend, _ = _get_train_backend_config(jdata)
    suffix = _get_model_suffix(jdata)
    if backend != "pytorch-exportable" or suffix != ".pt2":
        raise RuntimeError(f"Expected pytorch-exportable PT2, got {backend} {suffix}")
    if not jdata.get("dp_compress", False):
        raise RuntimeError("Expected dp_compress=true for the active workflow")

    for task in RUN_TASKS:
        checkpoint = WORK_PATH / task / "model.ckpt.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    train_command = mdata.get("train_command", "dp").strip()
    backend_flag = _get_train_backend_flag(jdata)
    if backend_flag:
        train_command += f" {backend_flag}"
    commands = [
        f"{train_command} freeze -c model.ckpt.pt -o frozen_model --lower-kind graph",
        f"{train_command} compress -i frozen_model{suffix} "
        f"-o frozen_model_compressed{suffix}",
    ]

    check_api_version(mdata)
    submission = make_submission(
        mdata["model_devi_machine"],
        mdata["model_devi_resources"],
        commands=commands,
        work_path=str(WORK_PATH),
        run_tasks=RUN_TASKS,
        group_size=1,
        forward_common_files=[],
        forward_files=["model.ckpt.pt"],
        backward_files=[
            f"frozen_model{suffix}",
            f"frozen_model_compressed{suffix}",
        ],
        outlog="model_export.log",
        errlog="model_export.log",
    )
    submission.run_submission()

    for task in RUN_TASKS:
        for name in (f"frozen_model{suffix}", f"frozen_model_compressed{suffix}"):
            output = WORK_PATH / task / name
            if not output.is_file() or output.stat().st_size == 0:
                raise RuntimeError(f"Missing export output: {output}")
            print(f"{output} {output.stat().st_size}")


if __name__ == "__main__":
    main()
