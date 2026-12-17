#!/bin/bash
set -uo pipefail

ROOT=/aisi-nas/researcher/personal/pap-h2
CONFIG="$ROOT/configs/npt300.yaml"
ENV=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211
MODEL=/aisi-nas/researcher/personal/deepems-lam/30.stability/jobs/archive_tnt_msst/dpa4c_compress_kokkos_tnt_demo/a800/dpa4c_scratch_1m_compressed.pt2
MODEL_SHA=35403134e6a336e749058b284e1437a0c34fd234b64e4e57f73f9e076c60dd0a
SEEDS=(26090101 26090102 26090103)
TOTAL_STEPS=440000

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 MATERIAL" >&2
  exit 2
fi
MATERIAL=$1
case "$MATERIAL" in
  DAP-2|PAP-2|PAP-H2|PAP-H4) ;;
  *) echo "Unknown material: $MATERIAL" >&2; exit 2 ;;
esac

TASK_DIR="$ROOT/runtime/npt300/zero-shot/$MATERIAL"
mkdir -p "$TASK_DIR"
exec > >(tee "$TASK_DIR/entrypoint.log") 2>&1

for mount in /aisi-nas /aisi-vepfs; do
  [[ -d "$mount" ]] || { echo "Missing mount: $mount"; exit 2; }
done
[[ -f "$CONFIG" ]] || { echo "Missing NPT300 config"; exit 2; }
[[ -f "$MODEL" ]] || { echo "Missing compressed model"; exit 2; }
echo "$MODEL_SHA  $MODEL" | sha256sum -c - || exit 2

set +u
source "$ENV/bin/activate"
set -u
unset PYTHONPATH
export LD_LIBRARY_PATH="$ENV/kokkos/a800/lib:$ENV/lib:$ENV/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export DP_INTRA_OP_PARALLELISM_THREADS=1
export DP_INTER_OP_PARALLELISM_THREADS=1
export DP_CUDA_INFER=2
export DP_AMP_INFER=0
export DP_TF32_INFER=0
export CUDA_VISIBLE_DEVICES=0

PYTHON="$ENV/bin/python"
LAMMPS="$ENV/kokkos/a800/bin/lmp"
nvidia-smi

any_failed=0
for seed in "${SEEDS[@]}"; do
  SEED_DIR="$TASK_DIR/seed-$seed"
  STATUS_FILE="$SEED_DIR/run_status.json"
  existing=$("$PYTHON" "$ROOT/scripts/run_status.py" get --path "$STATUS_FILE")
  if [[ "$existing" == "complete" ]]; then
    echo "Seed $seed already complete; preserving it without retry."
    continue
  fi
  if [[ -n "$existing" ]]; then
    echo "Seed $seed has existing status '$existing'; automatic retry is disabled."
    any_failed=1
    continue
  fi

  mkdir -p "$SEED_DIR"
  "$PYTHON" "$ROOT/scripts/run_status.py" set --path "$STATUS_FILE" --material "$MATERIAL" --temperature 300 --seed "$seed" --status running --message "zero-shot NPT300 started"

  if ! "$PYTHON" "$ROOT/scripts/render_npt300_input.py" --config "$CONFIG" --material "$MATERIAL" --seed "$seed" --output "$SEED_DIR/in.lmp"; then
    "$PYTHON" "$ROOT/scripts/run_status.py" set --path "$STATUS_FILE" --material "$MATERIAL" --temperature 300 --seed "$seed" --status failed --message "NPT300 input rendering failed" --returncode 2
    any_failed=1
    continue
  fi

  pushd "$SEED_DIR" >/dev/null
  "$LAMMPS" -k on g 1 -sf kk -in in.lmp > lammps.stdout.log 2>&1
  lammps_rc=$?
  validation_rc=1
  if [[ $lammps_rc -eq 0 ]]; then
    "$PYTHON" "$ROOT/scripts/validate_lammps_log.py" --log log.lammps --expected-final-step "$TOTAL_STEPS" --summary validation.json
    validation_rc=$?
  fi
  if [[ $lammps_rc -eq 0 && $validation_rc -eq 0 ]]; then
    "$PYTHON" "$ROOT/scripts/extract_npt300_thermo.py" --log log.lammps --output thermo.csv --expected-final-step "$TOTAL_STEPS"
    validation_rc=$?
  fi
  popd >/dev/null

  if [[ $lammps_rc -eq 0 && $validation_rc -eq 0 ]]; then
    "$PYTHON" "$ROOT/scripts/run_status.py" set --path "$STATUS_FILE" --material "$MATERIAL" --temperature 300 --seed "$seed" --status complete --message "zero-shot NPT300 and validation complete" --returncode 0
  else
    failure_rc=$lammps_rc
    [[ $failure_rc -eq 0 ]] && failure_rc=$validation_rc
    "$PYTHON" "$ROOT/scripts/run_status.py" set --path "$STATUS_FILE" --material "$MATERIAL" --temperature 300 --seed "$seed" --status failed --message "LAMMPS rc=$lammps_rc; validation rc=$validation_rc" --returncode "$failure_rc"
    any_failed=1
  fi
done

"$PYTHON" "$ROOT/scripts/run_status.py" aggregate --job-dir "$TASK_DIR" --material "$MATERIAL" --temperature 300 --seeds "${SEEDS[@]}"
aggregate_rc=$?
if [[ $aggregate_rc -ne 0 ]]; then
  exit 1
fi
