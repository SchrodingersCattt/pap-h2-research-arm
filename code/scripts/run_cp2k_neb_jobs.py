#!/usr/bin/env python3
"""Prepare and submit periodic CP2K jobs for a reaction-path band.

Two subcommands, so the expensive part is separable from the file generation:

``prepare``
    Reads a converged band (extended XYZ) plus its NEB manifest and writes one
    self-contained job folder per image: ``cp2k.inp``, ``structure.xyz``,
    ``run.sh``, the three CP2K data files, and a manifest with every input hash.
    Nothing here talks to a scheduler.

``submit``
    Submits those folders through the Bohrium CLI wrapper, caps the number of
    concurrently active jobs, and writes one receipt per job so a rerun cannot
    double-submit. The wrapper is deliberately an external path: credentials
    live in the remote account's shell startup files and never enter this repo.
    This repository only ships it as a CLI argument.

    python scripts/run_cp2k_neb_jobs.py prepare \
        --band data/heating/.../neb_tight/N-H-transfer-to-perchlorate.neb.extxyz \
        --neb-manifest data/heating/.../neb_tight/neb_manifest.json \
        --output-root data/heating/.../cp2k-neb-tight \
        --cp2k-data-dir /aisi-nas/researcher/personal/cp2k-data \
        --run-type ENERGY_FORCE --cutoff 600 --rel-cutoff 60 --ranks 16

    python scripts/run_cp2k_neb_jobs.py submit \
        --jobs-root data/heating/.../cp2k-neb-tight \
        --wrapper /root/.codex/tools/bohrium_cli_remote.py \
        --job-name-prefix paph2-neb-tight- \
        --machine-type c32_m64_cpu --image registry.dp.tech/dptech/cp2k:2024.1 \
        --max-parallel 8 --max-run-time 240
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from products.common import atomic_write_json  # noqa: E402

DATA_FILES = ("BASIS_MOLOPT", "GTH_POTENTIALS", "dftd3.dat")
ACTIVE_STATUS = {
    "Wait",
    "Running",
    "Scheduling",
    "Pending",
    "Queue",
    "Staging",
    "queued",
    "running",
    "wait",
    "pending",
    "scheduling",
    "queue",
    "staging",
}

RUN_SH = """#!/usr/bin/env bash
set -euo pipefail
exec > >(tee entrypoint.log) 2>&1
sha256sum cp2k.inp structure.xyz {data_files} > input-sha256.txt
grep -Eq '^[[:space:]]*RUN_TYPE[[:space:]]+(ENERGY(_FORCE)?|GEO_OPT)[[:space:]]*$' cp2k.inp \\
    || {{ echo 'ERROR: unexpected RUN_TYPE'; exit 1; }}
for setup in /opt/cp2k/tools/toolchain/install/setup \\
             /opt/cp2k-toolchain/install/setup \\
             /cp2k-2024.1/tools/toolchain/install/setup; do
    if [[ -r "$setup" ]]; then set +u; source "$setup"; set -u; break; fi
done
CP2K_BIN=
for candidate in "$(command -v cp2k.popt || true)" "$(command -v cp2k.psmp || true)" \\
                 "$(command -v cp2k || true)" /opt/cp2k/exe/local/cp2k.popt \\
                 /opt/cp2k/exe/local/cp2k.psmp /usr/local/bin/cp2k.popt \\
                 /usr/local/bin/cp2k.psmp /root/miniconda3/bin/cp2k.popt; do
    if [[ -n "$candidate" && -x "$candidate" ]] && "$candidate" --version >cp2k-version.txt 2>&1 \\
       && grep -qi CP2K cp2k-version.txt; then
        CP2K_BIN="$candidate"; break
    fi
done
[[ -n "$CP2K_BIN" ]] || {{ echo 'ERROR: CP2K executable not found'; exit 1; }}
export CP2K_DATA_DIR="$PWD/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
echo "Starting single point at $(date -Is)"
start=$(date +%s); rc=0
mpiexec -n {ranks} "$CP2K_BIN" -i cp2k.inp -o cp2k.out </dev/null 2>cp2k.stderr || rc=$?
elapsed=$(( $(date +%s) - start ))
converged=no
grep -q 'SCF run converged' cp2k.out && converged=yes
finished=no
grep -q 'PROGRAM ENDED AT' cp2k.out && finished=yes
energy=$(grep 'ENERGY| Total FORCE_EVAL ( QS ) energy' cp2k.out | tail -1 | awk '{{print $(NF)}}' || true)

# A geometry optimisation is not "converged" just because its SCF converged: it can
# also stop by exhausting MAX_ITER. cp2k.out itself is not reachable through the
# platform's log or storage APIs, so the settlement has to be read here and carried
# home in result.txt. Rather than assert CP2K's exact wording -- which was never
# verifiable from outside a running job -- the convergence table tail is archived
# verbatim, and only the two program-level markers that terminate the run are
# interpreted.
run_type=$(awk '/^[[:space:]]*RUN_TYPE/{{print $2; exit}}' cp2k.inp)
geo_status=not_applicable
if [ "$run_type" = "GEO_OPT" ]; then
  geo_status=unsettled
  if grep -q 'GEOMETRY OPTIMIZATION COMPLETED' cp2k.out; then
    geo_status=completed
  elif grep -qi 'maximum number of optimization steps' cp2k.out; then
    geo_status=max_iter_reached
  fi
fi

{{ printf 'status %s\\nscf_converged %s\\nprogram_ended %s\\nenergy_hartree %s\\nelapsed_seconds %s\\nexit_code %s\\nrun_type %s\\ngeo_status %s\\n' \\
    "$([[ $rc -eq 0 && $converged == yes && $finished == yes ]] && echo converged || echo failed)" \\
    "$converged" "$finished" "${{energy:-unknown}}" "$elapsed" "$rc" "${{run_type:-unknown}}" "$geo_status" > result.txt; }}
{{
  echo '--- cp2k.out convergence tail (verbatim) ---'
  grep -n -i -E 'optimization step|informations at step|convergence|conv\\. limit|max\\. (gradient|step)|energy|force' cp2k.out | tail -n 60
}} >> result.txt 2>/dev/null || true
{{
  echo '--- cp2k.out last lines ---'
  tail -n 25 cp2k.out
}} >> result.txt 2>/dev/null || true
# An input that CP2K refuses to parse can leave cp2k.out empty and put the whole
# message on stderr, which is why the stderr tail is carried home too: without it a
# 2-second failure is indistinguishable from a crash.
{{
  echo '--- cp2k.stderr (if any) ---'
  [ -s cp2k.stderr ] && tail -n 40 cp2k.stderr || echo '(empty)'
}} >> result.txt 2>/dev/null || true
echo "Finished single point in $elapsed seconds; status:"
echo '--- result.txt (verbatim) ---'
cat result.txt
[[ $rc -eq 0 && $converged == yes && $finished == yes ]]
"""

KIND_BLOCK = """    &KIND {element}
      BASIS_SET DZVP-MOLOPT-SR-GTH-q{charge}
      POTENTIAL GTH-PBE-q{charge}
    &END KIND
"""

# DZVP-MOLOPT-SR-GTH with the matching GTH-PBE pseudopotential valence charge.
ELEMENT_CHARGE = {"H": 1, "C": 4, "N": 5, "O": 6, "Cl": 7, "K": 9}

CP2K_TEMPLATE = """&GLOBAL
  PROJECT {project}
  RUN_TYPE {run_type}
  PRINT_LEVEL MEDIUM
&END GLOBAL

&FORCE_EVAL
  METHOD Quickstep
  STRESS_TENSOR {stress}
  &DFT
    UKS {uks}
    RELAX_MULTIP 1.0E-5
    MULTIPLICITY {multiplicity}
    CHARGE {charge}
    BASIS_SET_FILE_NAME BASIS_MOLOPT
    POTENTIAL_FILE_NAME GTH_POTENTIALS
    &QS
      EPS_DEFAULT 1.0E-10
    &END QS
    &MGRID
      CUTOFF {cutoff}
      REL_CUTOFF {rel_cutoff}
      NGRIDS 4
    &END MGRID
    &SCF
      SCF_GUESS {scf_guess}
      EPS_SCF {eps_scf}
      MAX_SCF 25
      &OT
        MINIMIZER DIIS
        PRECONDITIONER FULL_ALL
        LINESEARCH 3PNT
        ALGORITHM STRICT
      &END OT
      &OUTER_SCF
        EPS_SCF {eps_scf}
        MAX_SCF 10
      &END OUTER_SCF
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
      &VDW_POTENTIAL
        DISPERSION_FUNCTIONAL PAIR_POTENTIAL
        &PAIR_POTENTIAL
          TYPE DFTD3
          PARAMETER_FILE_NAME dftd3.dat
          REFERENCE_FUNCTIONAL PBE
        &END PAIR_POTENTIAL
      &END VDW_POTENTIAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
      A {ax:.10f} {ay:.10f} {az:.10f}
      B {bx:.10f} {by:.10f} {bz:.10f}
      C {cx:.10f} {cy:.10f} {cz:.10f}
      PERIODIC XYZ
    &END CELL
    &TOPOLOGY
      COORD_FILE_NAME structure.xyz
      COORD_FILE_FORMAT XYZ
      CONNECTIVITY OFF
    &END TOPOLOGY
{kinds}{colvar}  &END SUBSYS
  &PRINT
    &FORCES ON
    &END FORCES
  &END PRINT
&END FORCE_EVAL
{geometry}
"""

# A geometric constraint needs two halves: the collective variable is *defined* inside
# &SUBSYS and *held* inside &MOTION/&CONSTRAINT. The target below is in the internal
# length unit of the variable, which for a DISTANCE colvar is bohr, not angstrom.
COLVAR_BLOCK = """    &COLVAR
      &DISTANCE
        ATOMS {atom_i} {atom_j}
      &END DISTANCE
    &END COLVAR
"""

# &MOTION is a top-level section, a sibling of &FORCE_EVAL: nesting it inside
# FORCE_EVAL makes CP2K abort with "unknown subsection MOTION of section
# FORCE_EVAL", which is how the first attempt at the endpoint relaxations died.
GEOMETRY_BLOCK = """&MOTION
{constraint}&GEO_OPT
  OPTIMIZER BFGS
  MAX_ITER {max_iter}
  MAX_FORCE {max_force}
  MAX_DR {max_dr}
&END GEO_OPT
&END MOTION
"""

CONSTRAINT_BLOCK = """&CONSTRAINT
  &COLLECTIVE
    COLVAR 1
    TARGET {target:.10f}
{molecule_line}&END COLLECTIVE
&END CONSTRAINT
"""

# The other half of a matched comparison: instead of holding one distance, freeze the
# atoms that define the local chemistry (for a proton transfer that is the donor, the
# proton and the acceptor) and relax every other degree of freedom. Both surfaces then
# minimise over the same complement of coordinates, which the pure distance constraint
# cannot do because it leaves the donor free to move toward the pinned proton and undo
# the transfer. CP2K constrains *fractional* coordinates here, which coincides with
# Cartesian ones because every cell in this project is fixed and orthogonal.
FIXED_ATOMS_BLOCK = """&CONSTRAINT
  &FIXED_ATOMS
    LIST {atoms}
    COMPONENTS_TO_FIX XYZ
  &END FIXED_ATOMS
&END CONSTRAINT
"""

# CP2K 2024.1 rejects MOLECULE as a keyword of &CONSTRAINT itself; the topology-side
# check that asks for "MOLECULE, MOLNAME or INTERMOLECULAR" belongs to &COLLECTIVE.
# Which of the two is correct depends on whether the constrained pair sits inside one
# molecule or spans two, and for a proton transfer between the A-site cation and a
# perchlorate it spans two.
MOLECULE_LINE_INTRA = "    MOLECULE {atom_i} {atom_j}\n"
MOLECULE_LINE_INTER = "    INTERMOLECULAR\n"

BOHR_IN_ANGSTROM = 0.529177210903


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="write the job folders")
    prepare.add_argument("--band", type=Path, required=True, help="one or more frames, extended XYZ")
    prepare.add_argument(
        "--neb-manifest",
        type=Path,
        default=None,
        help="NEB manifest for the band; omit for thermally sampled frames",
    )
    prepare.add_argument("--output-root", type=Path, required=True)
    prepare.add_argument(
        "--cp2k-data-dir",
        type=Path,
        required=True,
        help=f"directory holding {' '.join(DATA_FILES)}",
    )
    prepare.add_argument("--case-id", type=str, default=None)
    prepare.add_argument("--run-type", type=str, default="ENERGY_FORCE")
    prepare.add_argument(
        "--cutoff",
        type=int,
        default=800,
        help="plane-wave cutoff in Ry; 800 with REL_CUTOFF 60 is the level the potential was labelled at",
    )
    prepare.add_argument("--rel-cutoff", type=int, default=60, help="relative cutoff in Ry")
    prepare.add_argument("--ranks", type=int, default=16)
    prepare.add_argument("--max-iter", type=int, default=200, help="geometry steps for GEO_OPT")
    prepare.add_argument(
        "--max-force",
        type=float,
        default=4.5e-4,
        help=(
            "GEO_OPT force convergence in hartree/bohr; 4.5e-4 is CP2K's own default "
            "(0.023 eV/Angstrom). The 0.05 used for the first endpoint attempt is "
            "2.57 eV/Angstrom, which is not a minimum by any useful standard."
        ),
    )
    prepare.add_argument(
        "--max-dr",
        type=float,
        default=0.01,
        help="GEO_OPT step-size convergence, bohr (CP2K default 0.01)",
    )
    prepare.add_argument(
        "--eps-scf",
        type=float,
        default=1e-5,
        help="SCF convergence; 1e-5 matches the FP level the potential was labelled at",
    )
    prepare.add_argument(
        "--stress",
        action="store_true",
        help="analytic stress tensor; off by default because nothing here needs the virial yet",
    )
    prepare.add_argument("--charge", type=int, default=0)
    prepare.add_argument("--multiplicity", type=int, default=1)
    prepare.add_argument("--restricted", action="store_true", help="closed-shell RKS instead of UKS")
    prepare.add_argument("--images", nargs="+", type=int, default=None, help="subset of image indices")
    prepare.add_argument(
        "--constrain-atoms",
        nargs=2,
        type=int,
        default=None,
        metavar=("I", "J"),
        help=(
            "1-based CP2K atom indices of a distance to hold fixed; requires GEO_OPT and one "
            "target per selected image, so each job is one point of a constrained scan"
        ),
    )
    prepare.add_argument(
        "--constrain-targets",
        nargs="+",
        type=float,
        default=None,
        help="target distances in angstrom, one per selected image, or a single value for all",
    )
    prepare.add_argument(
        "--fixed-atoms",
        nargs="+",
        type=int,
        default=None,
        metavar="I",
        help=(
            "1-based CP2K atom indices whose fractional coordinates are frozen during "
            "GEO_OPT while every other degree of freedom relaxes; use with --run-type "
            "GEO_OPT for a matched comparison of two surfaces on the same coordinate "
            "complement, and not together with --constrain-atoms"
        ),
    )
    prepare.add_argument(
        "--constraint-scope",
        choices=("inter", "intra"),
        default="inter",
        help=(
            "inter writes INTERMOLECULAR inside &COLLECTIVE, for a pair that spans two "
            "molecules such as a proton transferred from a cation to a perchlorate; intra "
            "writes MOLECULE i j, for a pair inside one molecule"
        ),
    )

    submit = sub.add_parser("submit", help="submit prepared folders")
    submit.add_argument("--jobs-root", type=Path, required=True)
    submit.add_argument("--wrapper", type=Path, required=True, help="CLI wrapper holding the credentials")
    submit.add_argument("--job-name-prefix", type=str, required=True)
    submit.add_argument("--machine-type", type=str, default="c32_m64_cpu")
    submit.add_argument("--image-address", type=str, default="registry.dp.tech/dptech/cp2k:2024.1")
    submit.add_argument("--max-parallel", type=int, default=8)
    submit.add_argument("--max-run-time", type=int, default=240, help="minutes")
    submit.add_argument("--images", nargs="+", type=int, default=None)
    submit.add_argument("--dry-run", action="store_true")

    collect = sub.add_parser("collect", help="read finished jobs back into a DFT profile")
    collect.add_argument("--jobs-root", type=Path, required=True)
    collect.add_argument("--wrapper", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True, help="CSV to write")
    collect.add_argument("--log-root", type=Path, default=Path("/root"), help="where `job log` downloads")
    collect.add_argument(
        "--reference-image",
        type=int,
        default=0,
        help="image whose DFT energy is the profile origin",
    )
    collect.add_argument(
        "--storage-python",
        type=Path,
        default=None,
        help="interpreter that has the platform client; enables the storage readback",
    )
    collect.add_argument(
        "--access-key-file",
        type=Path,
        default=None,
        help="shell startup file that already exports the platform access key",
    )
    collect.add_argument(
        "--storage-helper",
        type=Path,
        default=None,
        help="scripts/_lib/bohrium_job_storage.py; needs BOHRIUM_ACCESS_KEY in the environment",
    )
    return parser.parse_args()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_xyz(path: Path) -> list[tuple[str, float, float, float]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    count = int(lines[0].split()[0])
    atoms = []
    for line in lines[2 : 2 + count]:
        fields = line.split()
        atoms.append((fields[0], float(fields[1]), float(fields[2]), float(fields[3])))
    if len(atoms) != count:
        raise SystemExit(f"{path} declares {count} atoms but has {len(atoms)} coordinate lines")
    return atoms


def cell_of(path: Path) -> list[list[float]]:
    """Read the Lattice line ASE writes into extended XYZ."""
    for line in path.read_text(encoding="utf-8").splitlines()[:2]:
        if line.lower().startswith("lattice="):
            body = line.split("=", 1)[1].split('"')[1]
            values = [float(value) for value in body.split()]
            return [values[0:3], values[3:6], values[6:9]]
    raise SystemExit(f"no Lattice line in {path}")


def claim_boundary_for_run_type(run_type: str, constrained: bool = False) -> str:
    """Describe only what the requested CP2K calculation can establish."""

    if constrained:
        return (
            "Fixed-cell DFT geometry optimization with one interatomic distance held at the "
            "recorded target; every other degree of freedom is relaxed. The resulting points "
            "are a constrained scan of one chosen coordinate. The highest point is an upper "
            "estimate of the cost along that coordinate and is not a minimum-energy path, not "
            "a verified transition state, and not an activation or free-energy barrier."
        )
    if run_type.upper() == "GEO_OPT":
        return (
            "Fixed-cell DFT geometry optimization from the supplied starting structure. "
            "Convergence and the final atom-mapped geometry must both be checked; "
            "neither an electronic-structure reaction path nor a barrier is established."
        )
    return (
        "Electronic-structure single-point values on supplied geometries. When the "
        "geometries form a band, they are not a DFT-relaxed minimum-energy path, "
        "a verified transition state, or an activation/free-energy barrier."
    )


def prepare(args: argparse.Namespace) -> int:
    band_path = args.band.resolve()
    case = None
    settings_note = "thermally sampled frames, no path labels"
    manifest_path = args.neb_manifest
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        case = next(
            record
            for record in manifest["cases"]
            if args.case_id is None or record["case_id"] == args.case_id
        )
        settings_note = manifest["settings"]["optimiser"]
    optimiser_note = settings_note

    # ASE writes one frame per lattice block; read each frame separately so a
    # multi-frame band cannot silently hand every job the same geometry.
    text = band_path.read_text(encoding="utf-8")
    frames = [block for block in text.split("\n") if block.startswith("Lattice=") or block.startswith("lattice=")]
    n_atoms = int(text.splitlines()[0].split()[0])
    per_frame_lines = n_atoms + 2
    lines = text.splitlines()
    if len(lines) % per_frame_lines:
        raise SystemExit("band file does not split into whole frames")
    n_frames = len(lines) // per_frame_lines
    if len(frames) != n_frames:
        raise SystemExit("lattice count does not match frame count")

    indices = args.images if args.images is not None else list(range(n_frames))
    frozen = list(args.fixed_atoms or [])
    constrained = args.constrain_atoms is not None
    if frozen:
        if constrained:
            raise SystemExit("--fixed-atoms and --constrain-atoms are two protocols, pick one")
        if not args.run_type.upper().startswith("GEO_OPT"):
            raise SystemExit("--fixed-atoms requires --run-type GEO_OPT")
        if max(frozen) > n_atoms or min(frozen) < 1:
            raise SystemExit(f"--fixed-atoms out of range for {n_atoms} atoms")
    if constrained:
        if not args.run_type.upper().startswith("GEO_OPT"):
            raise SystemExit("--constrain-atoms requires --run-type GEO_OPT")
        targets = list(args.constrain_targets or [])
        if not targets:
            raise SystemExit("--constrain-atoms needs --constrain-targets")
        if len(targets) == 1:
            targets = targets * len(indices)
        if len(targets) != len(indices):
            raise SystemExit(f"{len(targets)} constraint targets for {len(indices)} images")
    elif args.constrain_targets:
        raise SystemExit("--constrain-targets needs --constrain-atoms")
    (args.output_root / "images").mkdir(parents=True, exist_ok=True)

    cp2k_data = args.cp2k_data_dir.resolve()
    for name in DATA_FILES:
        if not (cp2k_data / name).is_file():
            raise SystemExit(f"missing CP2K data file: {cp2k_data / name}")

    records = []
    for position, index in enumerate(indices):
        block = lines[index * per_frame_lines : (index + 1) * per_frame_lines]
        folder = args.output_root / "images" / f"image_{index:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "data").mkdir(exist_ok=True)
        for name in DATA_FILES:
            shutil.copy2(cp2k_data / name, folder / "data" / name)

        xyz = "\n".join(block) + "\n"
        drifted = Path(folder / "band_frame.extxyz")
        drifted.write_text(xyz, encoding="utf-8")
        # CP2K's XYZ reader wants element and three coordinates and nothing else;
        # the extended properties stay in band_frame.extxyz for provenance.
        atoms = read_xyz(drifted)
        (folder / "structure.xyz").write_text(
            f"{len(atoms)}\n"
            + f"image {index} of {args.case_id or band_path.stem}, {optimiser_note}\n"
            + "".join(
                f"{element:<3s} {x:>16.10f} {y:>16.10f} {z:>16.10f}\n"
                for element, x, y, z in atoms
            ),
            encoding="utf-8",
        )

        cell = cell_of(drifted)
        elements = sorted({element for element, *_ in atoms})
        unknown = [element for element in elements if element not in ELEMENT_CHARGE]
        if unknown:
            raise SystemExit(f"no DZVP-MOLOPT-SR-GTH mapping for {unknown}")
        kinds = "".join(
            KIND_BLOCK.format(element=element, charge=ELEMENT_CHARGE[element]) for element in elements
        )
        target_ang = targets[position] if constrained else None
        colvar = (
            COLVAR_BLOCK.format(atom_i=args.constrain_atoms[0], atom_j=args.constrain_atoms[1])
            if constrained
            else ""
        )
        constraint = ""
        if constrained:
            molecule_line = (
                MOLECULE_LINE_INTRA.format(atom_i=args.constrain_atoms[0],
                                           atom_j=args.constrain_atoms[1])
                if args.constraint_scope == "intra"
                else MOLECULE_LINE_INTER
            )
            constraint = CONSTRAINT_BLOCK.format(
                target=target_ang / BOHR_IN_ANGSTROM, molecule_line=molecule_line)
        elif frozen:
            constraint = FIXED_ATOMS_BLOCK.format(
                atoms=" ".join(str(index) for index in frozen))
        (folder / "cp2k.inp").write_text(
            CP2K_TEMPLATE.format(
                project=f"image_{index:03d}",
                run_type=args.run_type,
                uks="FALSE" if args.restricted else "TRUE",
                multiplicity=1 if args.restricted else args.multiplicity,
                charge=args.charge,
                # A geometry relaxation restarts its wavefunction at every step;
                # with SCF_GUESS ATOMIC each step costs a full ~90-cycle SCF, which
                # is what made the first endpoint-relaxation attempt unrunnable.
                scf_guess=(
                    "RESTART" if args.run_type.upper().startswith("GEO_OPT") else "ATOMIC"
                ),
                eps_scf=args.eps_scf,
                cutoff=args.cutoff,
                rel_cutoff=args.rel_cutoff,
                stress="ANALYTICAL" if args.stress else "NONE",
                kinds=kinds,
                colvar=colvar,
                geometry=(
                    GEOMETRY_BLOCK.format(
                        constraint=constraint,
                        max_iter=args.max_iter,
                        max_force=f"{args.max_force:.3e}",
                        max_dr=f"{args.max_dr:.3e}",
                    )
                    if args.run_type.upper().startswith("GEO_OPT")
                    else ""
                ),
                **{
                    f"{axis}{component}": cell[axis_index][component_index]
                    for axis_index, axis in enumerate("abc")
                    for component_index, component in enumerate("xyz")
                },
            ),
            encoding="utf-8",
        )
        run_sh = RUN_SH.format(
            ranks=args.ranks, data_files=" ".join(f"data/{name}" for name in DATA_FILES)
        )
        (folder / "run.sh").write_text(run_sh, encoding="utf-8")
        (folder / "run.sh").chmod(0o755)

        record: dict[str, object] = {
            "image": index,
            "folder": str(folder.relative_to(args.output_root)),
            "n_atoms": len(atoms),
            "geometry_sha256": sha256_bytes(xyz.encode("utf-8")),
            "structure_xyz_sha256": sha256_bytes((folder / "structure.xyz").read_bytes()),
            "cp2k_inp_sha256": sha256_bytes((folder / "cp2k.inp").read_bytes()),
            "run_sh_sha256": sha256_bytes(run_sh.encode("utf-8")),
        }
        if case is not None:
            profile = case["profile"][index]
            record.update(
                {
                    "relative_energy_eV": profile["relative_energy_eV"],
                    "fmax_eV_per_A": profile["fmax_eV_per_A"],
                    "bond_distances_A": profile["distances_A"],
                }
            )
        if constrained:
            record["constraint"] = {
                "atoms_1_based": list(args.constrain_atoms),
                "target_A": target_ang,
                "target_bohr": round(target_ang / BOHR_IN_ANGSTROM, 10),
            }
        if frozen:
            record["fixed_atoms_1_based"] = frozen
        records.append(record)

    atomic_write_json(
        args.output_root / "cp2k_jobs_manifest.json",
        {
            "schema": "pap-h2.cp2k-path-jobs/v1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "case_id": args.case_id or (case["case_id"] if case else None),
            "band": {
                "path": str(band_path),
                "sha256": hashlib.sha256(band_path.read_bytes()).hexdigest(),
                "n_frames": n_frames,
            },
            "neb_manifest": (
                {
                    "path": str(manifest_path.resolve()),
                    "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    "converged": case["converged"],
                    "barrier_eV": case["barrier_eV"],
                    "reaction_energy_eV": case["reaction_energy_eV"],
                }
                if case is not None and manifest_path is not None
                else None
            ),
            "settings": {
                "run_type": args.run_type,
                "functional": "PBE + DFT-D3(BJ)",
                "basis_and_potential": "DZVP-MOLOPT-SR-GTH / GTH-PBE",
                "cutoff_Ry": args.cutoff,
                "rel_cutoff_Ry": args.rel_cutoff,
                "eps_scf": args.eps_scf,
                "scf": f"OT/DIIS with outer SCF, SCF_GUESS {'RESTART' if args.run_type.upper().startswith('GEO_OPT') else 'ATOMIC'}",
                "restricted": bool(args.restricted),
                "charge": args.charge,
                "multiplicity": 1 if args.restricted else args.multiplicity,
                "mpi_ranks_per_job": args.ranks,
                "cell": "fixed per image, taken from the input frame's Lattice line",
                "constraint": (
                    {
                        "atoms_1_based": list(args.constrain_atoms),
                        "targets_A": list(targets),
                        "variable": (
                            "DISTANCE; the CP2K TARGET keyword takes bohr, "
                            f"1 bohr = {BOHR_IN_ANGSTROM} A"
                        ),
                        "keywords": (
                            "&CONSTRAINT/&COLLECTIVE holding COLVAR 1 at TARGET, with "
                            f"&COLLECTIVE scope '{args.constraint_scope}' "
                            + ("(INTERMOLECULAR)" if args.constraint_scope == "inter"
                               else f"(MOLECULE {args.constrain_atoms[0]} {args.constrain_atoms[1]})")
                            + "; CP2K 2024.1 rejects both MOLECULE and INTERMOLECULAR "
                              "as keywords of &CONSTRAINT itself"
                        ),
                    }
                    if constrained
                    else None
                ),
                "fixed_atoms": (
                    {
                        "atoms_1_based": frozen,
                        "variable": (
                            "FRACTIONAL CARTESIAN POSITIONS; the three frozen atoms pin the "
                            "local chemistry (donor, transferring proton, acceptor) while every "
                            "other degree of freedom relaxes"
                        ),
                        "keywords": "&CONSTRAINT/&FIXED_ATOMS with COMPONENTS_TO_FIX XYZ",
                    }
                    if frozen
                    else None
                ),
            },
            "images": records,
            "claim_boundary": claim_boundary_for_run_type(args.run_type, constrained or bool(frozen)),
        },
    )
    print(f"prepared {len(records)} job folders under {args.output_root}")
    print(f"images: {[record['image'] for record in records]}")
    return 0


def wrapper_call(wrapper: Path, args: list[str], timeout: int = 300) -> str:
    result = subprocess.run(
        [sys.executable, str(wrapper), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode:
        raise SystemExit(f"CLI call failed: {result.stderr[-800:]} {result.stdout[-800:]}")
    return result.stdout


def job_list(wrapper: Path) -> list[dict]:
    text = wrapper_call(wrapper, ["job", "list", "-n", "200", "--json"])
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise SystemExit("job list did not return JSON")
    return json.loads(text[start : end + 1])


def identify(output: str) -> int | None:
    for pattern in (r"(?i)\bjob[ _-]*id\b\s*[:=]\s*\"?(\d+)", r"(?m)^\s*(\d+)\s*$"):
        match = re.search(pattern, output)
        if match:
            return int(match.group(1))
    return None


def submit(args: argparse.Namespace) -> int:
    manifest = json.loads((args.jobs_root / "cp2k_jobs_manifest.json").read_text(encoding="utf-8"))
    receipts = args.jobs_root / "submissions"
    receipts.mkdir(parents=True, exist_ok=True)
    jobs = job_list(args.wrapper)
    relevant = [
        job for job in jobs if str(job.get("jobName", "")).startswith(args.job_name_prefix)
    ]
    active = sum(job.get("status") in ACTIVE_STATUS for job in relevant)

    selected = (
        set(args.images)
        if args.images is not None
        else {record["image"] for record in manifest["images"]}
    )
    for record in manifest["images"]:
        index = record["image"]
        if index not in selected:
            continue
        # The job name carries a short digest of the exact inputs, so a corrected
        # run.sh or geometry can never silently reuse an earlier submission.
        digest = record["cp2k_inp_sha256"][:8] + record["run_sh_sha256"][:4]
        name = f"{args.job_name_prefix}image-{index:03d}-{digest}"
        receipt = receipts / f"image_{index:03d}.json"
        found = [job for job in relevant if job.get("jobName") == name]
        if receipt.exists():
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            if saved.get("job_name") == name:
                status = found[0].get("status") if found else "unknown"
                print(f"image {index:03d} id={saved['job_id']} status={status}")
                continue
            print(f"image {index:03d} inputs changed since {saved['job_name']}; resubmitting")
        if found:
            print(f"image {index:03d} already submitted as id={found[0]['id']}")
            continue
        if active >= args.max_parallel:
            print(f"active={active} at the cap; stopping so the rest can wait")
            break
        folder = args.jobs_root / record["folder"]
        if args.dry_run:
            print(f"[dry run] would submit {name} from {folder}")
            continue
        output = wrapper_call(
            args.wrapper,
            [
                "job",
                "submit",
                "--job_name",
                name,
                "--command",
                "bash run.sh",
                "--log_file",
                "entrypoint.log",
                "--project_id",
                "{project_id}",
                "--machine_type",
                args.machine_type,
                "--image_address",
                args.image_address,
                "--max_reschedule_times",
                "0",
                "--max_run_time",
                str(args.max_run_time),
                "--input_directory",
                str(folder),
            ],
        )
        job_id = identify(output)
        if job_id is None:
            for _ in range(10):
                time.sleep(2)
                found_now = [job for job in job_list(args.wrapper) if job.get("jobName") == name]
                if found_now:
                    job_id = int(found_now[0]["id"])
                    break
        if job_id is None:
            raise SystemExit(f"submitted {name} but no job id came back; inspect before retrying")
        atomic_write_json(
            receipt,
            {
                "job_id": job_id,
                "job_name": name,
                "image": index,
                "machine_type": args.machine_type,
                "image_address": args.image_address,
                "max_run_time_minutes": args.max_run_time,
                "geometry_sha256": record["geometry_sha256"],
                "structure_xyz_sha256": record["structure_xyz_sha256"],
                "cp2k_inp_sha256": record["cp2k_inp_sha256"],
                "run_sh_sha256": record["run_sh_sha256"],
            },
        )
        active += 1
        print(f"image {index:03d} submitted as id={job_id}")
    return 0


def storage_results(args: argparse.Namespace, job_ids: dict[int, int]) -> dict[str, dict]:
    """Read every job's result.txt in one subprocess through delegated storage."""

    command = [
        str(args.storage_python or sys.executable),
        str(args.storage_helper),
        "--file",
        "result.txt",
    ]
    if args.access_key_file:
        command += ["--access-key-file", str(args.access_key_file)]
    for job_id in job_ids.values():
        command += ["--job", str(job_id)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    if result.returncode:
        raise SystemExit(f"storage readback failed: {result.stderr[-800:]}")
    return json.loads(result.stdout)


def summarize_profile(rows: list[dict], manifest: dict, reference_image: int) -> dict:
    """Summarize sampled energies without turning single points into a barrier."""

    collected = [row for row in rows if row.get("dft_relative_energy_eV") is not None]
    summary = {
        "n_images": len(rows),
        "n_collected": len(collected),
        "n_failed": sum(
            1 for row in rows if row.get("status") not in (None, "converged", "not_submitted")
        ),
        "reference_image": reference_image,
    }
    if not collected:
        return summary
    peak = max(collected, key=lambda row: row["dft_relative_energy_eV"])
    summary["dft_max_relative_energy_eV"] = peak["dft_relative_energy_eV"]
    summary["dft_max_image"] = peak["image"]
    if manifest.get("neb_manifest"):
        last_index = manifest["band"]["n_frames"] - 1
        last = next((row for row in collected if row["image"] == last_index), None)
        summary.update(
            {
                "dft_last_image_relative_energy_eV": last["dft_relative_energy_eV"] if last else None,
                "dp_max_image_relative_energy_eV": round(manifest["neb_manifest"]["barrier_eV"], 5),
                "dp_last_image_relative_energy_eV": round(manifest["neb_manifest"]["reaction_energy_eV"], 5),
            }
        )
    return summary


def collect(args: argparse.Namespace) -> int:
    """Turn finished jobs into the DFT energy profile along the band.

    Two readback channels exist because the platform's own downloads are flaky:
    ``--storage-helper`` reads the job directory over delegated storage and is the
    reliable one, while the CLI log download is the fallback.
    """

    import csv

    manifest_path = args.jobs_root / "cp2k_jobs_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    receipts = args.jobs_root / "submissions"
    hartree_to_ev = 27.211386245988

    jobs = {
        index: json.loads((receipts / f"image_{index:03d}.json").read_text(encoding="utf-8"))["job_id"]
        for index in (record["image"] for record in manifest["images"])
        if (receipts / f"image_{index:03d}.json").is_file()
    }
    storage = storage_results(args, jobs) if args.storage_helper and jobs else {}

    rows = []
    for record in manifest["images"]:
        index = record["image"]
        row: dict[str, object] = {
            "image": index,
            "relative_energy_eV": record.get("relative_energy_eV"),
            "fmax_eV_per_A": record.get("fmax_eV_per_A"),
            "n_h_A": (record.get("bond_distances_A") or [None, None])[0],
            "h_o_A": (record.get("bond_distances_A") or [None, None])[1],
        }
        job_id = jobs.get(index)
        if job_id is None:
            row.update({"job_id": None, "status": "not_submitted", "dft_energy_hartree": None})
            rows.append(row)
            continue
        row["job_id"] = job_id
        text = (storage.get(str(job_id)) or {}).get("result.txt")
        if text is None:
            # Fallback: `bohr job log` writes <cwd>/<job>_log/, so run it from the
            # log root rather than assuming the caller's working directory.
            args.log_root.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(
                [sys.executable, str(args.wrapper), "job", "log", "--job_id", str(job_id)],
                capture_output=True,
                text=True,
                timeout=600,
                cwd=args.log_root,
            )
            if result.returncode:
                raise SystemExit(f"CLI log download failed: {result.stderr[-400:]}")
            log_path = args.log_root / f"{job_id}_log" / "entrypoint.log"
            text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        status = re.search(r"^status\s+(\S+)", text, flags=re.MULTILINE)
        energy = re.search(r"^energy_hartree\s+(\S+)", text, flags=re.MULTILINE)
        elapsed = re.search(r"^elapsed_seconds\s+(\S+)", text, flags=re.MULTILINE)
        row["status"] = status.group(1) if status else "no_result"
        row["elapsed_seconds"] = int(float(elapsed.group(1))) if elapsed else None
        try:
            row["dft_energy_hartree"] = float(energy.group(1)) if energy else None
        except ValueError:
            row["dft_energy_hartree"] = None
        rows.append(row)

    finished = [row for row in rows if row.get("dft_energy_hartree") is not None]
    origin_row = next(
        (row for row in finished if row["image"] == args.reference_image), None
    )
    if origin_row is not None:
        origin_hartree = origin_row["dft_energy_hartree"]
        for row in rows:
            if row.get("dft_energy_hartree") is None:
                row["dft_relative_energy_eV"] = None
                continue
            row["dft_relative_energy_eV"] = round(
                (row["dft_energy_hartree"] - origin_hartree) * hartree_to_ev, 5
            )
    else:
        for row in rows:
            row["dft_relative_energy_eV"] = None
        if finished:
            print(f"reference image {args.reference_image} has no energy yet; relative energies withheld")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize_profile(rows, manifest, args.reference_image)
    atomic_write_json(
        args.output.with_suffix(".manifest.json"),
        {
            "schema": "pap-h2.cp2k-path-profile/v1",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "jobs_manifest": {
                "path": str(manifest_path),
                "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            },
            "settings": manifest["settings"],
            "summary": summary,
            "claim_boundary": (
                "Electronic-structure single points on supplied geometries, referenced to the selected "
                "image. A profile evaluated on a band optimized by another potential is not a DFT "
                "minimum-energy path, transition state, activation barrier, free energy, or rate."
            ),
        },
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.output}")
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "prepare":
        return prepare(args)
    if args.command == "submit":
        return submit(args)
    return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
