"""Scan the antisymmetric proton-transfer coordinate xi = d(N-H) - d(H-O96).

A single constrained distance cannot describe a proton transfer: holding d(H...O)
alone pulls the proton toward the acceptor while the donor stays bonded, so the profile
rises monotonically into a shared-proton state.  The transfer coordinate is the
difference of the two bond lengths, which is zero-sum in the proton displacement and
therefore has both a barrier and a product side.
"""
import argparse, csv, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.constraints import FixConstraint
from ase.io import read as ase_read, write as ase_write
from ase.optimize import FIRE

SHA = hashlib.sha256
CELL = np.diag([9.7513254, 14.9251924, 21.2135428])


def mic(vec):
    return vec - np.round(vec / np.diag(CELL)) * np.diag(CELL)


class FixDifference(FixConstraint):
    """Hold |r_i - r_j| - |r_j - r_k| at a target by projecting positions and forces.

    Subclasses FixConstraint because ASE only calls ``adjust_positions`` /
    ``adjust_forces`` on real Constraint instances; a duck-typed object is accepted by
    ``set_constraint`` and then silently never applied.
    """

    def __init__(self, i, j, k, target):
        self.i, self.j, self.k = i, j, k
        self.target = target

    def todict(self):
        return {"i": self.i, "j": self.j, "k": self.k, "target": self.target}

    def _grad(self, pos):
        rij = mic(pos[self.i] - pos[self.j])
        rjk = mic(pos[self.j] - pos[self.k])
        dij = float(np.linalg.norm(rij))
        djk = float(np.linalg.norm(rjk))
        uij, ujk = rij / dij, rjk / djk
        grad = np.zeros_like(pos)
        grad[self.i] = uij
        grad[self.j] = -uij - ujk
        grad[self.k] = ujk
        return dij - djk, grad

    def adjust_positions(self, atoms, new):
        value, grad = self._grad(new)
        norm = float(np.sum(grad * grad))
        if norm < 1e-12:
            return
        new -= ((value - self.target) / norm) * grad

    def adjust_forces(self, atoms, forces):
        _, grad = self._grad(atoms.positions)
        norm = float(np.sum(grad * grad))
        if norm < 1e-12:
            return
        forces -= (np.sum(forces * grad) / norm) * grad


def dist(pos, i, j):
    return float(np.linalg.norm(mic(pos[i] - pos[j])))


def preset(atoms, donor: int, proton: int, acceptor: int, target: float):
    """Place the proton on the N...O line at the position with the requested xi.

    With R = d(N...O) and H = N + t (O - N), d(N-H) = t R and d(H-O) = (1 - t) R, so
    xi = R (2t - 1) and t = (xi / R + 1) / 2. Presetting matters for a difference
    coordinate: it has two branches separated by a barrier, and a relaxation started in
    the wrong branch cannot cross it.
    """
    out = atoms.copy()
    pos = out.get_positions()
    rik = mic(pos[acceptor] - pos[donor])
    R = float(np.linalg.norm(rik))
    t = 0.5 * (target / R + 1.0)
    t = min(max(t, 0.02), 0.98)
    pos[proton] = pos[donor] + t * rik
    out.set_positions(pos)
    return out, R, t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--structure", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--donor", type=int, default=156)
    p.add_argument("--proton", type=int, default=172)
    p.add_argument("--acceptor", type=int, default=96)
    p.add_argument("--targets", nargs="+", type=float, required=True)
    p.add_argument("--relax-fmax", type=float, default=0.02)
    p.add_argument("--relax-steps", type=int, default=2500)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--case-id", type=str, default="xi-scan")
    args = p.parse_args()

    from deepmd.calculator import DP
    calc = DP(model=str(args.model))

    start = ase_read(str(args.structure))
    start.set_pbc(True)
    pos = start.get_positions()
    xi_start = dist(pos, args.donor, args.proton) - dist(pos, args.proton, args.acceptor)
    print(f"[{args.case_id}] starting xi = {xi_start:+.4f} A "
          f"(d(N-H) = {dist(pos, args.donor, args.proton):.3f}, "
          f"d(H-O{args.acceptor}) = {dist(pos, args.proton, args.acceptor):.3f})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, frames = [], []
    for target in args.targets:
        geom, R, t = preset(start, args.donor, args.proton, args.acceptor, target)
        geom.calc = calc
        constraint = FixDifference(args.donor, args.proton, args.acceptor, target)
        geom.set_constraint(constraint)
        e0 = float(geom.get_potential_energy())
        t0 = time.time()
        converged = False
        try:
            converged = bool(FIRE(geom, logfile=None, maxstep=0.15).run(
                fmax=args.relax_fmax, steps=args.relax_steps))
        except Exception as exc:                                    # noqa: BLE001
            print(f"  !! xi={target:+.3f}: {exc}", flush=True)
        e1 = float(geom.get_potential_energy())
        pos = geom.get_positions()
        row = {
            "target_xi_A": target,
            "achieved_xi_A": round(dist(pos, args.donor, args.proton)
                                   - dist(pos, args.proton, args.acceptor), 5),
            "d_NH_A": round(dist(pos, args.donor, args.proton), 4),
            "d_HO_A": round(dist(pos, args.proton, args.acceptor), 4),
            "d_NO_A": round(dist(pos, args.donor, args.acceptor), 4),
            "e_start_eV": round(e0, 6),
            "e_relaxed_eV": round(e1, 6),
            "converged": converged,
            "seconds": round(time.time() - t0, 1),
        }
        rows.append(row)
        clean = geom.copy()
        clean.set_constraint()
        frames.append(clean)
        print(f"  xi={target:+.3f} -> {row['achieved_xi_A']:+.3f} (t={t:.3f})"
              f" | d(N-H) {row['d_NH_A']:.3f}  d(H-O{args.acceptor}) {row['d_HO_A']:.3f}"
              f"  d(N-O) {row['d_NO_A']:.3f}"
              f" | E {e1:.4f} eV | {row['seconds']}s | conv={converged}", flush=True)

    base = rows[0]["e_relaxed_eV"]
    for r in rows:
        r["relative_eV"] = round(r["e_relaxed_eV"] - base, 6)

    out_xyz = args.output_dir / f"{args.case_id}.scan.extxyz"
    ase_write(str(out_xyz), frames, format="extxyz")
    with (args.output_dir / f"{args.case_id}_dp_profile.csv").open("w", encoding="utf-8") as fh:
        fh.write("target_xi_A,achieved_xi_A,d_NH_A,d_HO_A,d_NO_A,e_relaxed_eV,relative_eV,converged\n")
        for r in rows:
            fh.write(f"{r['target_xi_A']},{r['achieved_xi_A']},{r['d_NH_A']},{r['d_HO_A']},"
                     f"{r['d_NO_A']},{r['e_relaxed_eV']},{r['relative_eV']},{r['converged']}\n")

    peak = max(rows, key=lambda r: r["relative_eV"])
    manifest = {
        "schema": "pap-h2.difference-coordinate-scan/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "case_id": args.case_id,
        "coordinate": {
            "definition": "xi = d(donor-proton) - d(proton-acceptor)",
            "atoms_zero_based": [args.donor, args.proton, args.acceptor],
            "atoms_1_based_for_cp2k": [args.donor + 1, args.proton + 1, args.acceptor + 1],
            "atom_roles": ["donor N", "transferring H", "acceptor O"],
            "xi_start_A": round(xi_start, 5),
            "targets_A": args.targets,
        },
        "inputs": {str(args.structure): SHA(args.structure.read_bytes()).hexdigest(),
                   str(args.model): SHA(args.model.read_bytes()).hexdigest()},
        "settings": {"optimiser": "ASE FIRE, maxstep 0.15 A",
                     "constraint": "projection holding d(N-H) - d(H-O) fixed",
                     "preset": "proton placed on the N...O line at t = (xi/R + 1)/2 before relaxation",
                     "relax_fmax_eV_per_A": args.relax_fmax,
                     "cell": "fixed; all other degrees of freedom relaxed"},
        "results": rows,
        "peak": {"target_xi_A": peak["target_xi_A"], "relative_eV": peak["relative_eV"]},
        "outputs": {"geometries": str(out_xyz),
                    "dp_profile": str(args.output_dir / f"{args.case_id}_dp_profile.csv")},
        "claim_boundary": (
            "A constrained scan of one difference coordinate on the deep-potential surface. "
            "The highest point is an upper estimate of the cost along that coordinate; it is "
            "not a minimum-energy path, not a verified transition state, and not a barrier. "
            "Deep-potential energies are not electronic-structure energies, free energies, or "
            "zero-point corrected."
        ),
    }
    (args.output_dir / f"{args.case_id}_scan_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.case_id}] peak +{peak['relative_eV']:.4f} eV at xi = {peak['target_xi_A']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())