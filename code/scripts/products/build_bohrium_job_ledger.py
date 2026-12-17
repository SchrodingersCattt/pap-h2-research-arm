#!/usr/bin/env python3
"""Build the tracked Bohrium job ledger from the NAS submission receipts.

A receipt only proves a job was queued. This script therefore records the receipt with the
job id, image index, target metadata, and any archived failed receipt, and leaves the
usable-evidence gate to docs/workflows/cp2k-bohrium-job-sop.md.

Usage:
    bash scripts/products/dump_bohrium_receipts.sh > receipts.json
    python scripts/products/build_bohrium_job_ledger.py receipts.json journal/<ledger>.md
"""

from __future__ import annotations

import json
import pathlib
import sys


def main() -> int:
    src = pathlib.Path(sys.argv[1])
    dst = pathlib.Path(sys.argv[2])
    raw = src.read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "utf-8"):
        try:
            data = json.loads(raw.decode(encoding))
            break
        except Exception:                                               # noqa: BLE001
            continue
    else:
        raise SystemExit(f"cannot decode {src}")

    n_receipts = sum(len(b["receipts"]) for b in data["batches"])
    n_failed = sum(len(b["failed_receipts"]) for b in data["batches"])

    lines = [
        "# R1.2 CP2K/Bohrium job ledger (complete)",
        "",
        "Auto-generated from the A800 NAS submission receipts. Regenerate with",
        "`bash scripts/products/dump_bohrium_receipts.sh > receipts.json` then",
        "`python scripts/products/build_bohrium_job_ledger.py receipts.json "
        "journal/2026-11-24-r1.2-cp2k-job-ledger.md`.",
        "",
        f"Remote root: `{data['root']}`",
        "Image `registry.dp.tech/dptech/cp2k:2024.1`, machine `c32_m64_cpu`, 16 ranks.",
        "",
        f"**{len(data['batches'])} batches, {n_receipts} submission receipts, "
        f"{n_failed} archived failed receipts.**",
        "",
        "A receipt only proves a job was queued. Usable evidence additionally requires the",
        "delegated-storage readback, a collector run, and a numeric `dft_energy_hartree` in",
        "`dft/compare/*.csv`. Failed jobs stay in this table.",
        "",
    ]

    for batch in data["batches"]:
        meta = batch["meta"]
        lines.append(f"## `{batch['batch']}`")
        lines.append("")
        bits = []
        if meta.get("case_id"):
            bits.append(f"case `{meta['case_id']}`")
        if meta.get("n_frames"):
            bits.append(f"{meta['n_frames']} frames")
        if meta.get("fixed_atoms"):
            bits.append(f"fixed atoms {meta['fixed_atoms']['atoms_1_based']}")
        if meta.get("constraint"):
            bits.append(f"distance constraint {meta['constraint']}")
        if bits:
            lines.append("* " + " | ".join(bits))
            lines.append("")
        lines.append("| image | job_id | job_name |")
        lines.append("|---:|---:|---|")
        for r in sorted(batch["receipts"],
                        key=lambda x: x["image"] if x["image"] is not None else -1):
            lines.append(f"| {r['image']} | {r['job_id']} | `{r['job_name']}` |")
        if batch["failed_receipts"]:
            lines.append("")
            lines.append("Archived failed receipts:")
            lines.append("")
            lines.append("| archive | image | job_id |")
            lines.append("|---|---:|---:|")
            for r in sorted(batch["failed_receipts"],
                            key=lambda x: x["image"] if x["image"] is not None else -1):
                lines.append(f"| `{r['archive']}` | {r['image']} | {r['job_id']} |")
        lines.append("")

    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {dst} ({len(data['batches'])} batches, {n_receipts} receipts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
