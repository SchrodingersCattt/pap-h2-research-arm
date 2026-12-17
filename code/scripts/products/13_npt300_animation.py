#!/usr/bin/env python3
"""Render one full-cell NPT300 animation through the public MatterVis CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PRODUCTS_DIR = Path(__file__).resolve().parent
if str(PRODUCTS_DIR) not in sys.path:
    sys.path.insert(0, str(PRODUCTS_DIR))

from animation_common import execute_animation  # noqa: E402
from common import resolve_target  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default="configs/figure_products.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument(
        "--material", required=True, choices=("DAP-2", "PAP-2", "PAP-H2", "PAP-H4")
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mat-vis")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    config = Path(args.config)
    if not config.is_absolute():
        config = root / config
    target = resolve_target(root, config, "npt300", args.model, args.variant)
    animation = target.campaign_config["animation"]
    seed = args.seed or int(animation["seed"])
    payload = execute_animation(
        target=target,
        material=args.material,
        temperature=300,
        seed=seed,
        executable=args.mat_vis,
        check_only=args.check,
        dry_run=args.dry_run,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
