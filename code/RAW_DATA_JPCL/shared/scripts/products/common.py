#!/usr/bin/env python3
"""Shared target resolution and provenance helpers for figure products."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]


MATERIAL_SLUGS = {
    "DAP-2": "dap2",
    "PAP-2": "pap2",
    "PAP-H2": "paph2",
    "PAP-H4": "paph4",
}

JACS_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": False,
    "ytick.right": False,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.width": 0.50,
    "ytick.minor.width": 0.50,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "patch.linewidth": 0.5,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.3,
    "legend.labelspacing": 0.3,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}


@dataclass(frozen=True)
class Target:
    root: Path
    campaign: str
    model: str
    variant: str
    runtime_root: Path
    results_root: Path
    figures_root: Path
    model_manifest: Path
    model_config: dict[str, Any]
    campaign_config: dict[str, Any]
    variant_config: dict[str, Any]
    products: dict[str, Any]

    @property
    def materials(self) -> tuple[str, ...]:
        return tuple(self.campaign_config["materials"])

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.campaign_config["seeds"])

    @property
    def temperatures(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.campaign_config["temperatures_K"])


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") not in (1, 2):
        raise ValueError(f"Unsupported figure-products config: {path}")
    return payload


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def resolve_target(
    root: Path,
    config_path: Path,
    campaign: str,
    model: str | None = None,
    variant: str | None = None,
) -> Target:
    root = root.resolve()
    config = load_config(config_path.resolve())
    if not model:
        raise ValueError("model is required; there is no implicit model default")
    if not variant:
        raise ValueError("variant is required; there is no implicit variant default")
    model_id = str(model)
    variant_id = str(variant)
    if "campaigns" not in config or campaign not in config["campaigns"]:
        raise ValueError(f"Unknown campaign: {campaign}")
    if "models" not in config or model_id not in config["models"]:
        raise ValueError(f"Unknown model: {model_id}")
    campaign_config = dict(config["campaigns"][campaign])
    campaign_config["materials"] = list(config["materials"])
    variants = campaign_config.get("variants", {})
    if variant_id not in variants:
        raise ValueError(
            f"Variant {variant_id!r} is not registered for {campaign!r}"
        )
    model_config = dict(config["models"][model_id])
    runtime_by_campaign = model_config.get("runtime", {})
    if campaign not in runtime_by_campaign:
        raise ValueError(f"Model {model_id!r} has no {campaign!r} runtime")
    path_context = {
        "campaign": campaign,
        "model": model_id,
        "variant": variant_id,
    }
    paths = config.get("paths", {
        "data": "data/{campaign}/{model}/{variant}",
        "figures": "figures/{campaign}/{model}/{variant}",
    })
    data_template = paths.get("data", "data/{campaign}/{model}/{variant}")
    return Target(
        root=root,
        campaign=campaign,
        model=model_id,
        variant=variant_id,
        runtime_root=resolve_path(root, runtime_by_campaign[campaign]),
        results_root=resolve_path(root, str(data_template).format(**path_context)),
        figures_root=resolve_path(root, str(paths["figures"]).format(**path_context)),
        model_manifest=resolve_path(root, model_config["manifest"]),
        model_config=model_config,
        campaign_config=campaign_config,
        variant_config=dict(variants[variant_id]),
        products=dict(config["products"][campaign]),
    )


def material_slug(material: str) -> str:
    try:
        return MATERIAL_SLUGS[material]
    except KeyError as error:
        raise ValueError(f"Unknown material: {material}") from error


def run_directory(target: Target, material: str, seed: int, temperature: int | None = None) -> Path:
    if material not in target.materials:
        raise ValueError(f"Material {material!r} is not registered")
    if seed not in target.seeds:
        raise ValueError(f"Seed {seed} is not registered for {target.campaign}")
    if target.campaign == "heating":
        if temperature is None or temperature not in target.temperatures:
            raise ValueError(f"Temperature {temperature!r} is not registered")
        return target.runtime_root / material / f"T{temperature}" / f"seed-{seed}"
    if temperature not in (None, 300):
        raise ValueError("NPT300 temperature must be 300 K")
    return target.runtime_root / material / f"seed-{seed}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def repo_path(path: Path) -> str:
    """A manifest path that still resolves on another machine.

    ``str(Path)`` on Windows writes ``data\\heating\\...``, which no reader running on
    Linux can resolve, so a figure manifest written here would fail its own
    output-hash check anywhere else. Every path that goes into a manifest is written
    relative to the repository root with forward slashes, and falls back to an
    absolute POSIX path only when the file genuinely lives outside the repository.
    """

    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def input_records(paths: list[Path]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        records.append(
            {
                "path": repo_path(resolved),
                "bytes": resolved.stat().st_size,
                "sha256": sha256_file(resolved),
            }
        )
    return records


def apply_jacs_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(JACS_RC)


# The A4-width variant of the project profile: the same geometry rules with 10 pt
# text, for figures delivered at page width (reviewer figures and wide SI
# composites) instead of at a journal column width. Scaling an A4-width figure
# down to a double column puts this text at about 8 pt, still inside the gate.
A4_WIDTH_IN = 210.0 / 25.4
A4_RC = {
    **JACS_RC,
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
}


def apply_a4_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(A4_RC)
