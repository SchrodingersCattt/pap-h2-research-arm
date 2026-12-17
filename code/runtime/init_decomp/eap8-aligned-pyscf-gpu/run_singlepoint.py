#!/usr/bin/env python3
"""Run a GPU4PySCF PBE0 density-fitting SCF and analytic gradient."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cupy
import pyscf
from pyscf import gto
from gpu4pyscf.dft import rks


def read_xyz(path: Path) -> str:
    lines = path.read_text().splitlines()
    n = int(lines[0])
    return "\n".join(" ".join(line.split()[:4]) for line in lines[2:2+n])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xyz", type=Path, required=True)
    parser.add_argument("--charge", type=int, required=True)
    parser.add_argument("--spin", type=int, required=True, help="Nalpha-Nbeta")
    parser.add_argument("--basis", default="def2-tzvp")
    args = parser.parse_args()
    mol = gto.M(atom=read_xyz(args.xyz), basis=args.basis, charge=args.charge, spin=args.spin, verbose=0)
    mf = rks.RKS(mol, xc="pbe0").density_fit().to_gpu()
    mf.conv_tol = 1e-8
    mf.max_cycle = 100
    t0 = time.perf_counter()
    energy = mf.kernel()
    scf_seconds = time.perf_counter() - t0
    t1 = time.perf_counter()
    gradient = mf.nuc_grad_method().kernel()
    gradient_seconds = time.perf_counter() - t1
    payload = {
        "pyscf": pyscf.__version__,
        "gpu_device": int(cupy.cuda.runtime.getDevice()),
        "xyz": str(args.xyz),
        "charge": args.charge,
        "spin": args.spin,
        "basis": args.basis,
        "energy_hartree": float(energy),
        "scf_seconds": scf_seconds,
        "gradient_seconds": gradient_seconds,
        "gradient_norm": float((gradient**2).sum() ** 0.5),
        "converged": bool(mf.converged),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
