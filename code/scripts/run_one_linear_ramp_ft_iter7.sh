#!/bin/bash
set -uo pipefail
ROOT=/aisi-nas/researcher/personal/pap-h2
ENV=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211
STRUCT="$ROOT/runtime/structures/structures_manifest.json"
SEED=26083101
TARGET=1666
if [[ $# -ne 2 ]]; then echo "Usage: $0 MATERIAL RAMP_PS" >&2; exit 2; fi
MATERIAL=$1; RAMP=$2
case "$MATERIAL" in DAP-2|PAP-2|PAP-H2) ;; *) echo "bad material" >&2; exit 2;; esac
case "$RAMP" in 0.2) TAG=0p2ps; EXPECTED=1002000; FRAMES=10021;; 2.0) TAG=2ps; EXPECTED=1020000; FRAMES=10201;; 10.0) TAG=10ps; EXPECTED=1100000; FRAMES=11001;; *) echo "bad ramp" >&2; exit 2;; esac
BASE="$ROOT/runtime/heating_ramping/ft_iter7"
OUT="$BASE/si-linear-ramp-$TAG/$MATERIAL/ramp-$TAG/seed-$SEED"
mkdir -p "$OUT"
exec > >(tee "$OUT/entrypoint.log") 2>&1
for mount in /aisi-nas /aisi-vepfs; do [[ -d "$mount" ]] || { echo "Missing mount $mount"; exit 2; }; done
if [[ -f "$OUT/run_status.json" ]]; then grep -q '"status": "complete"' "$OUT/run_status.json" && { echo "already complete"; exit 0; }; fi
set +u
source "$ENV/bin/activate"
set -u
unset PYTHONPATH
export PATH="/root/.volc/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/kokkos/a800/lib:$ENV/lib:$ENV/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export DP_INTRA_OP_PARALLELISM_THREADS=1
export DP_INTER_OP_PARALLELISM_THREADS=1
export DP_INTERFACE_PREC=high
export DP_CUDA_INFER=2
export DP_AMP_INFER=0
export DP_TF32_INFER=0
export CUDA_VISIBLE_DEVICES=0
PYTHON="$ENV/bin/python"
LAMMPS="$ENV/kokkos/a800/bin/lmp"
RESTART="$ROOT/runtime/npt300/ft_iter7/$MATERIAL/seed-26090101/restart.final-440000"
DATA="$ROOT/runtime/structures/$MATERIAL/conf.lmp"
MODELS=("$ROOT/runtime/npt300/ft_iter7/$MATERIAL/seed-26090101/compressed_iter7_0.pt2" "$ROOT/runtime/npt300/ft_iter7/$MATERIAL/seed-26090101/compressed_iter7_1.pt2" "$ROOT/runtime/npt300/ft_iter7/$MATERIAL/seed-26090101/compressed_iter7_2.pt2" "$ROOT/runtime/npt300/ft_iter7/$MATERIAL/seed-26090101/compressed_iter7_3.pt2")
for f in "$STRUCT" "$RESTART" "$DATA" "${MODELS[@]}"; do [[ -f "$f" ]] || { echo "missing $f"; exit 2; }; done
echo "{\"material\":\"$MATERIAL\",\"ramp_ps\":$RAMP,\"seed\":$SEED,\"status\":\"running\"}" > "$OUT/run_status.json"
if ! "$PYTHON" "$ROOT/scripts/render_linear_ramp_input.py" --structure-manifest "$STRUCT" --material "$MATERIAL" --experiment-seed "$SEED" --start-restart "$RESTART" --target-temperature "$TARGET" --ramp-ps "$RAMP" --models "${MODELS[@]}" --output "$OUT/in.lmp"; then echo '{"status":"failed","reason":"render"}' > "$OUT/run_status.json"; exit 1; fi
pushd "$OUT" >/dev/null
"$LAMMPS" -in in.lmp > lammps.stdout.log 2>&1; LMP_RC=$?
VAL_RC=1; EXT_RC=1; FRAME_RC=1
if [[ $LMP_RC -eq 0 ]]; then "$PYTHON" "$ROOT/scripts/validate_lammps_log.py" --log log.lammps --expected-final-step "$EXPECTED" --summary validation.json; VAL_RC=$?; fi
if [[ $LMP_RC -eq 0 && $VAL_RC -eq 0 ]]; then "$PYTHON" "$ROOT/scripts/extract_linear_ramp_thermo.py" --log log.lammps --output thermo.csv --expected-final-step "$EXPECTED" --ramp-steps "$(( $(python3 -c "print(round($RAMP/0.0001))") ))"; EXT_RC=$?; fi
if [[ $LMP_RC -eq 0 && $VAL_RC -eq 0 && $EXT_RC -eq 0 ]]; then "$PYTHON" "$ROOT/scripts/validate_linear_ramp.py" --trajectory trajectory.lammpstrj --expected-frames "$FRAMES" --thermo thermo.csv --expected-final-step "$EXPECTED" --summary trajectory_validation.json; FRAME_RC=$?; fi
popd >/dev/null
if [[ $LMP_RC -eq 0 && $VAL_RC -eq 0 && $EXT_RC -eq 0 && $FRAME_RC -eq 0 ]]; then
  echo "{\"material\":\"$MATERIAL\",\"ramp_ps\":$RAMP,\"seed\":$SEED,\"status\":\"complete\",\"expected_frames\":$FRAMES}" > "$OUT/run_status.json"
  "$PYTHON" - "$OUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); (p/'SUCCESS.json').write_text(json.dumps({'status':'complete','output_dir':str(p)},indent=2)+'\n')
PY
else
  echo "{\"material\":\"$MATERIAL\",\"ramp_ps\":$RAMP,\"seed\":$SEED,\"status\":\"failed\",\"lammps_rc\":$LMP_RC,\"validation_rc\":$VAL_RC,\"thermo_rc\":$EXT_RC,\"frame_rc\":$FRAME_RC}" > "$OUT/run_status.json"
  exit 1
fi
