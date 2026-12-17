#!/usr/bin/env python3
"""Stream a validated Bohrium heating job into its isolated runtime directory."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib.bohrium_job_storage import access_key, connect  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class HashingWriter:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.size = 0

    def write(self, block: bytes) -> int:
        self.digest.update(block)
        self.size += len(block)
        return self.stream.write(block)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--job-manifest", type=Path, required=True)
    parser.add_argument("--heating-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    heating = json.loads(args.heating_manifest.read_text(encoding="utf-8"))
    job = json.loads(args.job_manifest.read_text(encoding="utf-8"))
    seed = int(job["seed"])
    expected = Path(heating["runtime_root"]) / heating["material"] / f"T{heating['temperature_K']}" / f"seed-{seed}"
    output = args.output_dir.resolve()
    if output != expected.resolve() or seed not in heating["seeds"]:
        raise ValueError("output path or seed differs from the heating manifest")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    client, base = connect(args.job_id, access_key(None))
    listing = client.list(prefix=base, recursive=True, max_objects=2000)
    objects = [str(item["path"]) for item in listing.get("objects", []) if not item.get("isDir")]

    def find(name: str) -> str:
        matches = [path for path in objects if path.endswith("/" + name)]
        if len(matches) != 1:
            raise ValueError(f"expected one job object named {name}, found {len(matches)}")
        return matches[0]

    buffer = io.BytesIO()
    client.read(find("SUCCESS.json"), "", buffer)
    success = json.loads(buffer.getvalue())
    if (success.get("state") != "complete" or int(success.get("seed", -1)) != seed
            or success.get("manifest_sha256") != sha256(args.job_manifest)):
        raise ValueError("job success receipt does not match the prepared inputs")
    allowed = {"in.lmp", "input_manifest.json", "log.lammps", "lammps.stdout.log", "validation.json",
               "model_devi.out", "dump_npt_freq-1000.lammpstrj", "dump_nvt_freq-100.lammpstrj"}
    if set(success["outputs"]) != allowed:
        raise ValueError("job output list differs from the expected trajectory contract")
    for name in allowed:
        find(name)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / f".{output.name}.collection.lock"
    lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    os.close(lock_fd)
    partial = output.parent / f".{output.name}.bohrium-{args.job_id}.partial"
    partial.mkdir(exist_ok=False)
    downloaded = {}
    try:
        for name in sorted(allowed):
            destination = partial / name
            with destination.open("xb") as stream:
                writer = HashingWriter(stream)
                client.read(find(name), "", writer)
            expected_info = success["outputs"][name]
            if writer.size != int(expected_info["bytes"]) or writer.digest.hexdigest() != expected_info["sha256"]:
                raise ValueError(f"downloaded output hash or size mismatch: {name}")
            downloaded[name] = {"bytes": writer.size, "sha256": writer.digest.hexdigest()}
            print(f"verified {name}: {writer.size} bytes", flush=True)
        (partial / "run_status.json").write_text(json.dumps(success, indent=2) + "\n", encoding="utf-8")
        (partial / "SUCCESS.json").write_bytes(buffer.getvalue())
        (partial / "collection_manifest.json").write_text(json.dumps({
            "schema": "pap-h2.bohrium-isothermal-collection/v1", "job_id": args.job_id,
            "seed": seed, "collected_utc": datetime.now(timezone.utc).isoformat(),
            "job_manifest_sha256": sha256(args.job_manifest), "outputs": downloaded,
        }, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"destination appeared during collection: {output}")
        partial.rename(output)
        lock.unlink()
        print(json.dumps({"status": "complete", "job_id": args.job_id, "output": str(output)}, indent=2))
    except BaseException:
        # Preserve partial files and the lock for an explicit, non-destructive audit.
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
