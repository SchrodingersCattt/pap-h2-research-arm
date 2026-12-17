#!/bin/bash
set -euo pipefail

ROOT=/aisi-nas/researcher/personal/pap-h2
ENV=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211
REACNET_RUNTIME=/aisi-nas/researcher/algorithm/reacnetgenerator-runtime/e3cfe3d4

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: $0 MATERIAL TEMPERATURE [species|reactions|species,reactions] [NPROC]" >&2
  exit 2
fi
MATERIAL=$1
TEMPERATURE=$2
ITEMS=${3:-species}
NPROC=${4:-8}
case "$ITEMS" in
  species|reactions|species,reactions) ;;
  *) echo "Unexpected ReacNet items mode: $ITEMS" >&2; exit 2 ;;
esac
case "$MATERIAL" in
  DAP-2|PAP-H2|PAP-2|PAP-H4) ;;
  *) echo "Unknown material: $MATERIAL" >&2; exit 2 ;;
esac
case "$TEMPERATURE" in
  1666|1818|2000|2222|2500) ;;
  *) echo "Unexpected temperature: $TEMPERATURE" >&2; exit 2 ;;
esac
if ! [[ "$NPROC" =~ ^[1-9][0-9]*$ ]] || (( NPROC > 32 )); then
  echo "NPROC must be an integer from 1 to 32" >&2
  exit 2
fi

set +u
source "$ENV/bin/activate"
set -u
export PYTHONPATH="$REACNET_RUNTIME"
export OMP_NUM_THREADS=1

TASK_DIR="$ROOT/runtime/heating/zero-shot/$MATERIAL/T$TEMPERATURE"
SUMMARY="$TASK_DIR/reacnet_runs.json"
[[ "$ITEMS" == "reactions" ]] && SUMMARY="$TASK_DIR/reacnet_reactions_runs.json"
[[ "$ITEMS" == "species,reactions" ]] && SUMMARY="$TASK_DIR/reacnet_combined_runs.json"
"$ENV/bin/python" "$ROOT/scripts/run_reacnet.py" \
  --runs-root "$ROOT/runtime/heating/zero-shot" \
  --structures-manifest "$ROOT/manifests/structures_manifest.yaml" \
  --materials "$MATERIAL" \
  --temperatures "$TEMPERATURE" \
  --items "$ITEMS" \
  --use-ase \
  --ase-cutoff-mult 1.2 \
  --ase-pair-cutoffs 'K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0' \
  --stepinterval 2 \
  --maxspecies 50 \
  --nproc "$NPROC" \
  --workers 1 \
  --summary "$SUMMARY"

