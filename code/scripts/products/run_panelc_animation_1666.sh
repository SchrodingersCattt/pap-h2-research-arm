#!/usr/bin/env bash
set -u
ROOT=/aisi-nas/researcher/personal/pap-h2
PY=/aisi-nas/researcher/conda_env/deepmd-v2.2.9/bin/python
export PYTHONPATH="$ROOT/algorithm/MatterVis"
OUT="$ROOT/figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_animations/_runtime/panelc1666"
mkdir -p "$OUT"
run_one() {
  material="$1"; seed="$2"; stem="$3"
  base="$ROOT/runtime/heating/ft_iter7/$material/T1666/seed-$seed"
  "$PY" "$ROOT/scripts/products/build_heating_polyhedron_ledger.py" \
    --material "$material" --temperature 1666 --seed "$seed" \
    --npt-trajectory "$base/dump_npt_freq-1000.lammpstrj" \
    --nvt-trajectory "$base/dump_nvt_freq-100.lammpstrj" \
    --structures-manifest "$ROOT/manifests/structures_manifest.yaml" \
    --persistent-exits "$ROOT/data/heating/ft_iter7/reacnet-si01-10fs/audit/persistent_exits.csv" \
    --output "$OUT/$stem.npz" --receipt "$OUT/$stem.json" --site-table "$OUT/$stem.csv" \
    --nvt-grid-step 10 > "$OUT/$stem.ledger.log" 2>&1
  printf '%s\tledger_done\n' "$stem" >> "$OUT/status.tsv"
}
: > "$OUT/status.tsv"
run_one DAP-2 26083101 DAP_2 &
run_one PAP-2 26083102 PAP_2 &
run_one PAP-H2 26083101 PAP_H2 &
wait
printf 'all_ledgers_done\n' > "$OUT/COMPLETE"
