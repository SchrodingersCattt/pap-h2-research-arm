#!/usr/bin/env bash
set -euo pipefail
exec > >(tee entrypoint.log) 2>&1
sha256sum cp2k.inp structure.xyz data/BASIS_MOLOPT data/GTH_POTENTIALS data/dftd3.dat > input-sha256.txt
grep -Eq '^[[:space:]]*RUN_TYPE[[:space:]]+(ENERGY(_FORCE)?|GEO_OPT)[[:space:]]*$' cp2k.inp \
    || { echo 'ERROR: unexpected RUN_TYPE'; exit 1; }
for setup in /opt/cp2k/tools/toolchain/install/setup \
             /opt/cp2k-toolchain/install/setup \
             /cp2k-2024.1/tools/toolchain/install/setup; do
    if [[ -r "$setup" ]]; then set +u; source "$setup"; set -u; break; fi
done
CP2K_BIN=
for candidate in "$(command -v cp2k.popt || true)" "$(command -v cp2k.psmp || true)" \
                 "$(command -v cp2k || true)" /opt/cp2k/exe/local/cp2k.popt \
                 /opt/cp2k/exe/local/cp2k.psmp /usr/local/bin/cp2k.popt \
                 /usr/local/bin/cp2k.psmp /root/miniconda3/bin/cp2k.popt; do
    if [[ -n "$candidate" && -x "$candidate" ]] && "$candidate" --version >cp2k-version.txt 2>&1 \
       && grep -qi CP2K cp2k-version.txt; then
        CP2K_BIN="$candidate"; break
    fi
done
[[ -n "$CP2K_BIN" ]] || { echo 'ERROR: CP2K executable not found'; exit 1; }
export CP2K_DATA_DIR="$PWD/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
echo "Starting single point at $(date -Is)"
start=$(date +%s); rc=0
mpiexec -n 16 "$CP2K_BIN" -i cp2k.inp -o cp2k.out </dev/null 2>cp2k.stderr || rc=$?
elapsed=$(( $(date +%s) - start ))
converged=no
grep -q 'SCF run converged' cp2k.out && converged=yes
finished=no
grep -q 'PROGRAM ENDED AT' cp2k.out && finished=yes
energy=$(grep 'ENERGY| Total FORCE_EVAL ( QS ) energy' cp2k.out | tail -1 | awk '{print $(NF)}' || true)

# A geometry optimisation is not "converged" just because its SCF converged: it can
# also stop by exhausting MAX_ITER. cp2k.out itself is not reachable through the
# platform's log or storage APIs, so the settlement has to be read here and carried
# home in result.txt. Rather than assert CP2K's exact wording -- which was never
# verifiable from outside a running job -- the convergence table tail is archived
# verbatim, and only the two program-level markers that terminate the run are
# interpreted.
run_type=$(awk '/^[[:space:]]*RUN_TYPE/{print $2; exit}' cp2k.inp)
geo_status=not_applicable
if [ "$run_type" = "GEO_OPT" ]; then
  geo_status=unsettled
  if grep -q 'GEOMETRY OPTIMIZATION COMPLETED' cp2k.out; then
    geo_status=completed
  elif grep -qi 'maximum number of optimization steps' cp2k.out; then
    geo_status=max_iter_reached
  fi
fi

{ printf 'status %s\nscf_converged %s\nprogram_ended %s\nenergy_hartree %s\nelapsed_seconds %s\nexit_code %s\nrun_type %s\ngeo_status %s\n' \
    "$([[ $rc -eq 0 && $converged == yes && $finished == yes ]] && echo converged || echo failed)" \
    "$converged" "$finished" "${energy:-unknown}" "$elapsed" "$rc" "${run_type:-unknown}" "$geo_status" > result.txt; }
{
  echo '--- cp2k.out convergence tail (verbatim) ---'
  grep -n -i -E 'optimization step|informations at step|convergence|conv\. limit|max\. (gradient|step)|energy|force' cp2k.out | tail -n 60
} >> result.txt 2>/dev/null || true
{
  echo '--- cp2k.out last lines ---'
  tail -n 25 cp2k.out
} >> result.txt 2>/dev/null || true
echo "Finished single point in $elapsed seconds; status:"; head -n 9 result.txt
[[ $rc -eq 0 && $converged == yes && $finished == yes ]]
