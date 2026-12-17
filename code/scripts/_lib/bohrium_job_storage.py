#!/usr/bin/env python3
"""Read Bohrium job result files through the platform's delegated storage access.

This is the readback path used by ``run_cp2k_neb_jobs.py collect``. It is
deliberately independent of the CLI's own log and result download for one
reason: ``bohr job download`` fails on this account with

    json: cannot unmarshal object into Go struct field RespErr.error of type string

which is the CLI failing to decode the platform's error envelope (the platform
returns ``error`` as an object with ``type``/``detail``/``hint``/``retryable``,
the CLI expects a string). The failure hides whatever the server actually said,
so whether the cause is a missing ``--result`` at submit time or a permissions
issue cannot be diagnosed from the CLI output. The delegated-storage path works
for every job, so the collectors use it.

Credentials never live here. The access key is read from the environment
(``BOHRIUM_ACCESS_KEY``); the caller is responsible for exporting it. This module
also needs ``requests`` and the platform's ``lbgcore`` client, which is why it is
invoked as a subprocess by an interpreter that has them rather than imported.

    BOHRIUM_ACCESS_KEY=... python scripts/_lib/bohrium_job_storage.py \
        --job 23768031 --file result.txt

Prints a JSON object mapping each requested job to the files it asked for, so a
caller can batch a whole campaign in one subprocess.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

OPENAPI = "https://open.bohrium.com/openapi/v1/job/view/conf/{job}"


def connect(job: int, key: str):
    import requests
    from lbgcore.tiefblue.client import Client

    session = requests.Session()
    session.trust_env = False
    response = session.get(OPENAPI.format(job=job), headers={"Authorization": f"Bearer {key}"}, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != 0:
        raise RuntimeError(f"delegated storage unavailable for job {job}: {str(payload)[:200]}")
    data = payload["data"]
    host = data["host"]
    if not host.startswith(("http://", "https://")):
        host = "https://" + host
    return Client(host, data["token"]), data["baseDir"]


def fetch(job: int, names: list[str], key: str) -> dict[str, str]:
    client, base_dir = connect(job, key)
    listing = client.list(prefix=base_dir, recursive=True, max_objects=2000)
    objects = [str(item["path"]) for item in listing.get("objects", []) if not item.get("isDir")]
    files: dict[str, str] = {}
    for name in names:
        match = [path for path in objects if path.endswith("/" + name)]
        if not match:
            continue
        buffer = io.BytesIO()
        client.read(match[0], "", buffer)
        files[name] = buffer.getvalue().decode("utf-8", errors="replace")
    return {"files": files, "available": sorted(path.rsplit("/", 1)[-1] for path in objects)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=int, action="append", required=True)
    parser.add_argument("--file", action="append", default=None, help="file name inside the job directory")
    parser.add_argument("--include-files", action="store_true", help="also list every file name present")
    parser.add_argument(
        "--access-key-file",
        type=Path,
        default=None,
        help=(
            "shell startup file holding a literal `export BOHRIUM_ACCESS_KEY=...`; used only when "
            "the environment does not already provide the key. The value is never written or printed."
        ),
    )
    return parser.parse_args()


def access_key(explicit_file: Path | None) -> str:
    key = os.environ.get("BOHRIUM_ACCESS_KEY")
    if key:
        return key
    if explicit_file is None:
        raise SystemExit(
            "BOHRIUM_ACCESS_KEY is not set and no --access-key-file was given; "
            "export the key or point at the startup file that already defines it"
        )
    import re
    import shlex

    for line in Path(explicit_file).expanduser().read_text(encoding="utf-8").splitlines():
        if not re.match(r"^\s*export\s+BOHRIUM_ACCESS_KEY\s*=", line):
            continue
        tokens = shlex.split(line, comments=True, posix=True)
        value = tokens[1].split("=", 1)[1]
        if not value or "$" in value or "`" in value:
            raise SystemExit("the startup-file assignment needs shell expansion; not supported")
        return value
    raise SystemExit(f"no literal BOHRIUM_ACCESS_KEY export found in {explicit_file}")


def main() -> int:
    args = parse_args()
    key = access_key(args.access_key_file)
    names = args.file or ["result.txt"]

    payload: dict[str, object] = {}
    for job in args.job:
        try:
            record = fetch(job, names, key)
        except Exception as error:  # reported per job, so one failure cannot sink a batch
            payload[str(job)] = {"error": f"{type(error).__name__}: {error}"}
            continue
        for name, text in record["files"].items():
            payload.setdefault(str(job), {})[name] = text
        if args.include_files:
            payload[str(job)]["available"] = record["available"]
    json.dump(payload, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
