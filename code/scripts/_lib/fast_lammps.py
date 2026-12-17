"""Fast, auditable frame sampling for large ASCII LAMMPS dumps."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


_AWK_PROGRAM = r'''
BEGIN {
    state = "seek"
    frame = -1
    keep = 0
    remaining = 0
    box_remaining = 0
}
$0 == "ITEM: TIMESTEP" {
    frame += 1
    keep = (frame % stride == 0)
    if (keep) print
    state = "timestep"
    next
}
state == "timestep" {
    if (keep) print
    state = "number_header"
    next
}
state == "number_header" {
    if (keep) print
    state = "number"
    next
}
state == "number" {
    if (keep) print
    remaining = $0 + 0
    state = "box_header"
    next
}
state == "box_header" {
    if (keep) print
    box_remaining = 3
    state = "box"
    next
}
state == "box" {
    if (keep) print
    box_remaining -= 1
    if (box_remaining == 0) state = "atoms_header"
    next
}
state == "atoms_header" {
    if (keep) print
    state = "atoms"
    next
}
state == "atoms" {
    if (keep) print
    remaining -= 1
    if (remaining == 0) state = "seek"
    next
}
'''

def sample_lammps_dump(
    source: str | Path,
    destination: str | Path,
    stride: int,
) -> dict[str, object]:
    """Materialize every stride-th frame, preserving original headers/data."""
    source = Path(source).resolve()
    destination = Path(destination)
    if stride < 1:
        raise ValueError(f"stride must be positive, got {stride}")
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(source)
    if stride == 1:
        raise ValueError("stride=1 should use the original dump directly")
    awk = shutil.which("awk")
    if awk is None:
        raise RuntimeError("fast LAMMPS sampling requires awk on this platform")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    command = [awk, "-v", f"stride={int(stride)}", _AWK_PROGRAM, str(source)]
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    with temporary.open("wb") as handle:
        completed = subprocess.run(
            command,
            stdout=handle,
            stderr=subprocess.PIPE,
            env=env,
            check=False,
        )
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        error = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"awk frame sampling failed: {error}")
    if not temporary.is_file() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"awk frame sampling produced no data for {source}")
    os.replace(temporary, destination)
    return {
        "command": command,
        "source": str(source),
        "destination": str(destination),
        "stride": int(stride),
        "bytes": destination.stat().st_size,
    }
