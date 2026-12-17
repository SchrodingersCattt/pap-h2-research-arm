from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def resolve_manifest_path(manifest_dir: Path, value: str | Path, field: str) -> Path:
    """Resolve a manifest path and reject relative paths escaping its directory."""
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    root = manifest_dir.resolve()
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{field} escapes manifest directory: {value!r}") from error
    return resolved


def load_records(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if source.suffix.lower() == ".csv":
        with source.open(newline="", encoding="utf-8") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    payload = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [dict(row) for row in payload]
    if isinstance(payload, dict):
        rows = payload.get("records") or payload.get("jobs") or payload.get("runs")
        if isinstance(rows, list):
            return [dict(row) for row in rows]
    raise ValueError(f"Manifest must contain a list of records: {source}")


def require_columns(rows: Iterable[dict[str, Any]], columns: Iterable[str], label: str) -> None:
    rows = list(rows)
    missing = sorted(set(columns) - set(rows[0]) if rows else set(columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def as_int(value: Any, field: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be an integer, got {value!r}") from error


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: str | Path, *, root: Path | None = None) -> dict[str, Any]:
    target = Path(path).resolve()
    if not target.is_file() or target.stat().st_size == 0:
        raise ValueError(f"Expected a non-empty file: {target}")
    stored_path = str(target)
    if root is not None:
        try:
            stored_path = target.relative_to(root.resolve()).as_posix()
        except ValueError:
            pass
    return {
        "path": stored_path,
        "bytes": target.stat().st_size,
        "sha256": sha256_file(target),
    }


def atomic_write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, target)


def parse_items(value: str, allowed: set[str]) -> tuple[str, ...]:
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    invalid = sorted(set(items) - allowed)
    if not items or invalid:
        raise ValueError(f"Invalid items {invalid}; choose from {sorted(allowed)}")
    return items
