#!/bin/bash
set -uo pipefail
# ────────────────────────────────────────────────────────────────────
# Heating model-deviation run with 4 finetune iter6 models.
# Parallel to runtime/heating/zero-shot; results go to
# runtime/heating/ft_iter6/$MATERIAL/T$TEMPERATURE
#
# Usage: run_heating_ft_iter6.sh MATERIAL TEMPERATURE
# ────────────────────────────────────────────────────────────────────

ROOT=/aisi-nas/researcher/personal/pap-h2
ENV=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211
STRUCT_MANIFEST="$ROOT/runtime/structures/structures_manifest.json"
SEEDS=(26083101 26083102 26083103)
OUT_FREQ=1000
RELATIVE_FORCE_LEVEL=1.0

# 4 finetune checkpoints (.pt) — will be frozen to .pt2 per run
MODEL_DIR="$ROOT/runtime/models/finetune"
MODEL_PTS=(
  "$MODEL_DIR/iter6_0.pt"
  "$MODEL_DIR/iter6_1.pt"
  "$MODEL_DIR/iter6_2.pt"
  "$MODEL_DIR/iter6_3.pt"
)
MODEL_SHAS=(
  "f9033fc15073ec0c31a740d13883332db459165e1908304fac38dc40314874ee"
  "1ba1d1456025d1c2d9bcb85e0c8530c50055a41914410b0f7f81037810e9e99b"
  "88421dce800e19d0d7fabf3e4db3e16c27de93b671f394d76bccfd8d50a68d26"
  "33a07e04cf081c9349c87b32df426995963eb6f739ae2ed6509823615cd2829d"
)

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

TASK_DIR="$ROOT/runtime/heating/ft_iter6/$MATERIAL/T$TEMPERATURE"
mkdir -p "$TASK_DIR"
exec > >(tee "$TASK_DIR/entrypoint.log") 2>&1

for mount in /aisi-nas /aisi-vepfs; do
  [[ -d "$mount" ]] || { echo "Missing mount: $mount"; exit 2; }
done
[[ -f "$STRUCT_MANIFEST" ]] || { echo "Missing structure manifest"; exit 2; }

# Verify all .pt checkpoints
for i in 0 1 2 3; do
  [[ -f "${MODEL_PTS[$i]}" ]] || { echo "Missing model: ${MODEL_PTS[$i]}"; exit 2; }
  echo "${MODEL_SHAS[$i]}  ${MODEL_PTS[$i]}" | sha256sum -c - || exit 2
done

set +u
source "$ENV/bin/activate"
set -u
unset PYTHONPATH
export PATH="/root/.volc/bin:$PATH"

# AOTInductor freeze requires g++ and CUDA headers.
# g++: Volc base image lacks it; conda ships x86_64-conda-linux-gnu-g++.
if ! command -v g++ &>/dev/null; then
  ln -sf "$ENV/bin/x86_64-conda-linux-gnu-g++" "$ENV/bin/g++"
  echo "Symlinked conda g++ → $(g++ --version | head -1)"
fi
# CPATH: AOTInductor compile needs cuda_fp8.h (from cuda_runtime) and
# nv/target + CUB/Thrust (from CCCL 12.6.77). See journal/2026-08-31.
CUDA_NVCC_ROOT="$ENV/lib/python3.12/site-packages/nvidia/cuda_nvcc"
CUDA_RT_INC="$ENV/lib/python3.12/site-packages/nvidia/cuda_runtime/include"
CCCL_INC=/aisi-nas/researcher/personal/_dpgen_workplace/pap-h2/tools/cccl-12.6.77/nvidia/cuda_cccl/include
export CUDA_HOME="$CUDA_NVCC_ROOT"
export CPATH="${CUDA_NVCC_ROOT}/include:${CUDA_RT_INC}:${CCCL_INC}${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$ENV/kokkos/a800/lib:$ENV/lib:$ENV/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export DP_INTRA_OP_PARALLELISM_THREADS=1
export DP_INTER_OP_PARALLELISM_THREADS=1
export DP_INTERFACE_PREC=high
export DP_CUDA_INFER=2
export DP_AMP_INFER=0
export DP_TF32_INFER=0
export CUDA_VISIBLE_DEVICES=0

for required in \
  "$ENV/bin/g++" \
  "$CUDA_NVCC_ROOT/include/crt/host_defines.h" \
  "$CUDA_RT_INC/cuda_fp8.h" \
  "$CCCL_INC/nv/target"; do
  [[ -e "$required" ]] || { echo "Missing freeze prerequisite: $required"; exit 2; }
done
echo "CUDA_HOME=$CUDA_HOME"
echo "CPATH=$CPATH"
echo "DP_INTERFACE_PREC=$DP_INTERFACE_PREC DP_CUDA_INFER=$DP_CUDA_INFER DP_TF32_INFER=$DP_TF32_INFER DP_AMP_INFER=$DP_AMP_INFER"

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
  "$PYTHON" "$ROOT/scripts/run_status.py" set \
    --path "$STATUS_FILE" --material "$MATERIAL" --temperature "$TEMPERATURE" \
    --seed "$seed" --status running --message "ft_iter6 model-devi heating started"

  # ── Freeze + compress 4 models into this seed directory (idempotent) ──
  DEPLOY_MODELS=()
  export_ok=1
  for i in 0 1 2 3; do
    FROZEN="$SEED_DIR/frozen_iter6_${i}.pt2"
    COMPRESSED="$SEED_DIR/compressed_iter6_${i}.pt2"
    if [[ ! -f "$FROZEN" ]]; then
      echo "Freezing model $i: ${MODEL_PTS[$i]} → $FROZEN"
      if ! "$PYTHON" -m deepmd --pt-expt freeze \
            -c "${MODEL_PTS[$i]}" -o "${FROZEN%.pt2}" --lower-kind graph; then
        echo "ERROR: freeze failed for model $i"
        export_ok=0
        break
      fi
      [[ -f "$FROZEN" ]] || { echo "ERROR: expected $FROZEN after freeze"; export_ok=0; break; }
    else
      echo "Frozen model $i already exists: $FROZEN"
    fi
    if [[ ! -f "$COMPRESSED" ]]; then
      echo "Compressing model $i: $FROZEN → $COMPRESSED"
      if ! "$PYTHON" -m deepmd --pt-expt compress \
            -i "$FROZEN" -o "$COMPRESSED"; then
        echo "ERROR: compression failed for model $i"
        export_ok=0
        break
      fi
      [[ -f "$COMPRESSED" ]] || { echo "ERROR: expected $COMPRESSED after compression"; export_ok=0; break; }
    else
      echo "Compressed model $i already exists: $COMPRESSED"
    fi
    DEPLOY_MODELS+=("$COMPRESSED")
  done
  if [[ $export_ok -ne 1 ]]; then
    "$PYTHON" "$ROOT/scripts/run_status.py" set \
      --path "$STATUS_FILE" --material "$MATERIAL" --temperature "$TEMPERATURE" \
      --seed "$seed" --status failed --message "Model freeze/compression failed" --returncode 2
    any_failed=1
    continue
  fi

  # ── Render multi-model LAMMPS input ──
  if ! "$PYTHON" "$ROOT/scripts/render_lammps_input_model_devi.py" \
      --manifest "$STRUCT_MANIFEST" --model-id ft_iter6 --material "$MATERIAL" \
      --temperature "$TEMPERATURE" --seed "$seed" \
      --data "$DATA" --models "${DEPLOY_MODELS[@]}" \
      --out-freq "$OUT_FREQ" --relative "$RELATIVE_FORCE_LEVEL" \
      --output "$SEED_DIR/in.lmp"; then
    "$PYTHON" "$ROOT/scripts/run_status.py" set \
      --path "$STATUS_FILE" --material "$MATERIAL" --temperature "$TEMPERATURE" \
      --seed "$seed" --status failed --message "Input rendering failed" --returncode 2
    any_failed=1
    continue
  fi

  # ── Run LAMMPS ──
  pushd "$SEED_DIR" >/dev/null
  "$LAMMPS" -in in.lmp > lammps.stdout.log 2>&1
  lammps_rc=$?
  validation_rc=1
  if [[ $lammps_rc -eq 0 ]]; then
    "$PYTHON" "$ROOT/scripts/validate_lammps_log.py" \
      --log log.lammps --expected-final-step 1000000 --summary validation.json
    validation_rc=$?
  fi
  popd >/dev/null

  if [[ $lammps_rc -eq 0 && $validation_rc -eq 0 ]]; then
    "$PYTHON" "$ROOT/scripts/run_status.py" set \
      --path "$STATUS_FILE" --material "$MATERIAL" --temperature "$TEMPERATURE" \
      --seed "$seed" --status complete \
      --message "ft_iter6 model-devi heating complete" --returncode 0
  else
    "$PYTHON" "$ROOT/scripts/run_status.py" set \
      --path "$STATUS_FILE" --material "$MATERIAL" --temperature "$TEMPERATURE" \
      --seed "$seed" --status failed \
      --message "LAMMPS rc=$lammps_rc; validation rc=$validation_rc" \
      --returncode "$lammps_rc"
    any_failed=1
  fi
done

"$PYTHON" "$ROOT/scripts/run_status.py" aggregate \
  --job-dir "$TASK_DIR" --material "$MATERIAL" --temperature "$TEMPERATURE" \
  --seeds "${SEEDS[@]}"
aggregate_rc=$?
if [[ $any_failed -ne 0 || $aggregate_rc -ne 0 ]]; then
  exit 1
fi
