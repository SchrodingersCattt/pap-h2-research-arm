#!/bin/bash
set -uo pipefail
ROOT=/aisi-nas/researcher/personal/pap-h2
ENV=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211
STRUCT="$ROOT/runtime/structures/structures_manifest.json"
SEED=26083101
TARGET=1666
RAMPS=(0.2 2.0 10.0)
MATERIALS=(DAP-2 PAP-2 PAP-H2)
PYTHON="$ENV/bin/python"
LAMMPS="$ENV/kokkos/a800/bin/lmp"
BASE="$ROOT/runtime/heating_ramping/ft_iter7"
VARIANT_FAMILY=si-linear-ramp
mkdir -p "$BASE"
exec > >(tee "$BASE/${VARIANT_FAMILY}.entrypoint.log") 2>&1
for mount in /aisi-nas /aisi-vepfs; do [[ -d "$mount" ]] || { echo "Missing mount $mount"; exit 2; }; done
[[ -f "$STRUCT" ]] || { echo "Missing structure manifest"; exit 2; }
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

failed=0
records=()
for ramp in "${RAMPS[@]}"; do
  if [[ "$ramp" == "0.2" ]]; then tag=0p2ps; expected=1002000; frames=10021; fi
  if [[ "$ramp" == "2.0" ]]; then tag=2ps; expected=1020000; frames=10201; fi
  if [[ "$ramp" == "10.0" ]]; then tag=10ps; expected=1100000; frames=11001; fi
  for material in "${MATERIALS[@]}"; do
    out="$BASE/si-linear-ramp-$tag/$material/ramp-$tag/seed-$SEED"
    status="$out/run_status.json"
    mkdir -p "$out"
    if [[ -f "$status" ]] && grep -q '"status": "complete"' "$status"; then
      echo "Preserving complete $material ramp $ramp"
      continue
    fi
    restart="$ROOT/runtime/npt300/ft_iter7/$material/seed-26090101/restart.final-440000"
    data="$ROOT/runtime/structures/$material/conf.lmp"
    models=("$ROOT/runtime/npt300/ft_iter7/$material/seed-26090101/compressed_iter7_0.pt2" "$ROOT/runtime/npt300/ft_iter7/$material/seed-26090101/compressed_iter7_1.pt2" "$ROOT/runtime/npt300/ft_iter7/$material/seed-26090101/compressed_iter7_2.pt2" "$ROOT/runtime/npt300/ft_iter7/$material/seed-26090101/compressed_iter7_3.pt2")
    for f in "$restart" "$data" "${models[@]}"; do [[ -f "$f" ]] || { echo "Missing input $f"; failed=1; continue 2; }; done
    echo "{\"material\":\"$material\",\"ramp_ps\":$ramp,\"seed\":$SEED,\"status\":\"running\"}" > "$status"
    if ! "$PYTHON" "$ROOT/scripts/render_linear_ramp_input.py" --structure-manifest "$STRUCT" --material "$material" --experiment-seed "$SEED" --start-restart "$restart" --target-temperature "$TARGET" --ramp-ps "$ramp" --models "${models[@]}" --output "$out/in.lmp"; then
      echo "Render failed $material $ramp"; failed=1; echo "{\"status\":\"failed\",\"reason\":\"render\"}" > "$status"; continue
    fi
    pushd "$out" >/dev/null
    "$LAMMPS" -in in.lmp > lammps.stdout.log 2>&1
    lmp_rc=$?
    if [[ $lmp_rc -eq 0 ]]; then
      "$PYTHON" "$ROOT/scripts/validate_lammps_log.py" --log log.lammps --expected-final-step "$expected" --summary validation.json
      val_rc=$?
    else
      val_rc=1
    fi
    if [[ $lmp_rc -eq 0 && $val_rc -eq 0 ]]; then
      "$PYTHON" "$ROOT/scripts/extract_linear_ramp_thermo.py" --log log.lammps --output thermo.csv --expected-final-step "$expected" --ramp-steps "$(( $(python3 -c "print(round($ramp/0.0001))") ))"
      ext_rc=$?
      "$PYTHON" "$ROOT/scripts/validate_linear_ramp.py" --trajectory trajectory.lammpstrj --expected-frames "$frames" --thermo thermo.csv --expected-final-step "$expected" --summary trajectory_validation.json
      frame_rc=$?
    else
      ext_rc=1; frame_rc=1
    fi
    popd >/dev/null
    if [[ $lmp_rc -eq 0 && $val_rc -eq 0 && $ext_rc -eq 0 && $frame_rc -eq 0 ]]; then
      echo "{\"material\":\"$material\",\"ramp_ps\":$ramp,\"seed\":$SEED,\"status\":\"complete\",\"expected_frames\":$frames}" > "$status"
    else
      echo "{\"material\":\"$material\",\"ramp_ps\":$ramp,\"seed\":$SEED,\"status\":\"failed\",\"lammps_rc\":$lmp_rc,\"validation_rc\":$val_rc,\"thermo_rc\":$ext_rc,\"frame_rc\":$frame_rc}" > "$status"
      failed=1
    fi
  done
done
if [[ $failed -ne 0 ]]; then exit 1; fi
SUCCESS="$BASE/${VARIANT_FAMILY}.SUCCESS.json"
tmp="$SUCCESS.tmp"
"$PYTHON" - "$BASE" "$SUCCESS" > "$tmp" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); out=Path(sys.argv[2])
rows=[]
for p in sorted(root.glob('si-linear-ramp-*/**/seed-26083101/run_status.json')):
    x=json.loads(p.read_text()); rows.append({**x,'path':str(p.parent)})
payload={'schema_version':1,'campaign':'heating','variant_family':'si-linear-ramp','records':rows,'record_count':len(rows),'expected_record_count':9,'status':'complete'}
out.write_text(json.dumps(payload,indent=2)+'\n')
PY
mv "$tmp" "$SUCCESS"
