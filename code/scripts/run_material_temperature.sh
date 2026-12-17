#!/bin/bash
set -uo pipefail

ROOT=/aisi-nas/researcher/personal/pap-h2
ENV=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211
MODEL=/aisi-nas/researcher/personal/deepems-lam/30.stability/jobs/archive_tnt_msst/dpa4c_compress_kokkos_tnt_demo/a800/dpa4c_scratch_1m_compressed.pt2
MODEL_SHA=35403134e6a336e749058b284e1437a0c34fd234b64e4e57f73f9e076c60dd0a
STRUCT_MANIFEST="$ROOT/runtime/structures/structures_manifest.json"
SEEDS=(26083101 26083102 26083103)

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 MATERIAL TEMPERATURE" >&2
  exit 2
fi
MATERIAL=$1
TEMPERATURE=$2

case "$MATERIAL" in
  DAP-2|PAP-H2|PAP-2|PAP-H4) ;;
  *) echo "Unknown material: $MATERIAL" >&2; exit 2 ;;
esac
case "$TEMPERATURE" in
  1666|1818|2000|2222|2500) ;;
  *) echo "Unexpected temperature: $TEMPERATURE" >&2; exit 2 ;;
esac

TASK_DIR="$ROOT/runtime/heating/zero-shot/$MATERIAL/T$TEMPERATURE"
mkdir -p "$TASK_DIR"
exec > >(tee "$TASK_DIR/entrypoint.log") 2>&1

for mount in /aisi-nas /aisi-vepfs; do
  [[ -d "$mount" ]] || { echo "Missing mount: $mount"; exit 2; }
done
[[ -f "$STRUCT_MANIFEST" ]] || { echo "Missing structure manifest"; exit 2; }
[[ -f "$MODEL" ]] || { echo "Missing compressed model"; exit 2; }
echo "$MODEL_SHA  $MODEL" | sha256sum -c - || exit 2

set +u
source "$ENV/bin/activate"
set -u
unset PYTHONPATH
export PATH="/root/.volc/bin:$PATH"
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
DATA="$ROOT/runtime/structures/$MATERIAL/conf.lmp"
[[ -f "$DATA" ]] || { echo "Missing LAMMPS data: $DATA"; exit 2; }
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
  "$PYTHON" "$ROOT/scripts/run_status.py" set     --path "$STATUS_FILE" --material "$MATERIAL" --temperature "$TEMPERATURE"     --seed "$seed" --status running --message "LAMMPS production started"

  if ! "$PYTHON" "$ROOT/scripts/render_lammps_input.py"       --manifest "$STRUCT_MANIFEST" --material "$MATERIAL"       --temperature "$TEMPERATURE" --seed "$seed"       --data "$DATA" --model "$MODEL" --output "$SEED_DIR/in.lmp"; then
    "$PYTHON" "$ROOT/scripts/run_status.py" set       --path "$STATUS_FILE" --material "$MATERIAL" --temperature "$TEMPERATURE"       --seed "$seed" --status failed --message "Input rendering failed" --returncode 2
    any_failed=1
    continue
  fi

  pushd "$SEED_DIR" >/dev/null
  "$LAMMPS" -k on g 1 -sf kk -in in.lmp > lammps.stdout.log 2>&1
  lammps_rc=$?
  validation_rc=1
  if [[ $lammps_rc -eq 0 ]]; then
    "$PYTHON" "$ROOT/scripts/validate_lammps_log.py"       --log log.lammps --expected-final-step 1000000 --summary validation.json
    validation_rc=$?
  fi
  popd >/dev/null

  if [[ $lammps_rc -eq 0 && $validation_rc -eq 0 ]]; then
    "$PYTHON" "$ROOT/scripts/run_status.py" set       --path "$STATUS_FILE" --material "$MATERIAL" --temperature "$TEMPERATURE"       --seed "$seed" --status complete --message "LAMMPS and validation complete"       --returncode 0
  else
    "$PYTHON" "$ROOT/scripts/run_status.py" set       --path "$STATUS_FILE" --material "$MATERIAL" --temperature "$TEMPERATURE"       --seed "$seed" --status failed       --message "LAMMPS rc=$lammps_rc; validation rc=$validation_rc"       --returncode "$lammps_rc"
    any_failed=1
  fi
done

"$PYTHON" "$ROOT/scripts/run_status.py" aggregate   --job-dir "$TASK_DIR" --material "$MATERIAL" --temperature "$TEMPERATURE"   --seeds "${SEEDS[@]}"
aggregate_rc=$?
if [[ $any_failed -ne 0 || $aggregate_rc -ne 0 ]]; then
  exit 1
fi
