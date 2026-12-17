#!/bin/bash
set -euo pipefail
# Recover the si01 downstream stages after all 58 ReacNet sidecars exist.

ROOT=/aisi-nas/researcher/personal/pap-h2
ENV=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
cd "$ROOT"

RUNS_ROOT="$ROOT/runtime/heating/ft_iter7"
VRESULTS="$ROOT/results/heating/ft_iter7/reacnet-si01-10fs"
VFIGURES="$ROOT/figures/heating/ft_iter7/reacnet-si01-10fs"
PERSIST="$VRESULTS/persistent"
CONFIG="$ROOT/configs/postprocess.yaml"
STRUCTS="$ROOT/manifests/structures_manifest.yaml"
LOG="$ROOT/results/heating/ft_iter7/si01_recovery.log"
SUCCESS="$VRESULTS/SUCCESS.json"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"; }
rm -f "$SUCCESS"

for suffix in species route moname reactionabcd; do
  count=$(find "$RUNS_ROOT" -name "dump_nvt_freq-100.lammpstrj-si01.$suffix" | wc -l)
  [ "$count" -eq 58 ] || { log "ERROR: $suffix sidecars $count/58"; exit 1; }
done
log "All 58 isolated si01 sidecar sets are present"

$PYTHON "$ROOT/scripts/postprocess.py" \
  --stages species,rates,branching,arrhenius \
  --runs-root "$RUNS_ROOT" \
  --results-dir "$VRESULTS" \
  --figures-dir "$VFIGURES" \
  --config "$CONFIG" \
  --structures-manifest "$STRUCTS" \
  --sidecar-suffix=-si01 \
  2>&1 | tee -a "$LOG"

mkdir -p "$PERSIST" "$VFIGURES"
$PYTHON "$ROOT/scripts/fit_parent_kinetics.py" \
  --input "$VRESULTS/species_counts.csv" \
  --config "$CONFIG" \
  --dump-name "dump_nvt_freq-100.lammpstrj" \
  --sidecar-suffix=-si01 \
  --runs-root "$RUNS_ROOT" \
  --frame-count 10001 \
  --reacnet-frame-fs 10 \
  --persistence-frames 50 \
  --sensitivity-frames 1,2,4,6,10,20,50,100 \
  --raw-exits-output "$PERSIST/persistent_parent_exits_all_windows.csv" \
  --ledger-output "$PERSIST/persistent_parent_exits.csv" \
  --checks-output "$PERSIST/persistent_parent_checks.csv" \
  --rates-output "$PERSIST/persistent_parent_rates.csv" \
  --arrhenius-output "$PERSIST/persistent_parent_arrhenius.csv" \
  --survival-output "$PERSIST/persistent_parent_survival.csv" \
  --operation-output "$PERSIST/persistent_parent_operations.csv" \
  --entropy-output "$PERSIST/persistent_parent_operation_entropy.csv" \
  --branch-output "$PERSIST/persistent_parent_branching.csv" \
  --site-output "$PERSIST/persistent_parent_site_propensity.csv" \
  --sensitivity-output "$PERSIST/persistent_parent_sensitivity.csv" \
  --comparison-output "$PERSIST/persistent_parent_window_comparison.csv" \
  --reaction-output "$PERSIST/exact_parent_reactions.csv" \
  --h2hpz-rates-output "$PERSIST/h2hpz_primary_pathway_rates.csv" \
  --h2hpz-arrhenius-output "$PERSIST/h2hpz_primary_pathway_arrhenius.csv" \
  --h2hpz-branching-output "$PERSIST/h2hpz_primary_pathway_branching.csv" \
  --h2hpz-primary-output "$PERSIST/h2hpz_primary_species.csv" \
  --h2hpz-direct-output "$PERSIST/h2hpz_direct_perchlorate_transfers.csv" \
  --h2hpz-direct-summary-output "$PERSIST/h2hpz_direct_perchlorate_summary.csv" \
  --h2hpz-species-output "$PERSIST/h2hpz_observed_species.csv" \
  --figures-dir "$VFIGURES" \
  2>&1 | tee -a "$LOG"

required=(
  "$PERSIST/persistent_parent_rates.csv"
  "$PERSIST/persistent_parent_arrhenius.csv"
  "$PERSIST/persistent_parent_operation_entropy.csv"
  "$PERSIST/persistent_parent_site_propensity.csv"
  "$PERSIST/persistent_parent_checks.csv"
)
for path in "${required[@]}"; do
  [ -s "$path" ] || { log "ERROR: missing required output: $path"; exit 1; }
done

$PYTHON - "$PERSIST/persistent_parent_checks.csv" "$SUCCESS" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
checks = pd.read_csv(sys.argv[1])
if len(checks) != 58 or set(checks["status"]) != {"passed"}:
    raise SystemExit(f"Expected 58 passed checks, got {len(checks)}")
target = Path(sys.argv[2]); tmp = target.with_suffix('.tmp')
tmp.write_text(json.dumps({
    'status': 'success',
    'completed_at': datetime.now(timezone.utc).isoformat(),
    'producer': 'scripts/finalize_si01_analysis_only.sh',
    'persistent_checks': len(checks),
}, indent=2) + '\n', encoding='utf-8')
os.replace(tmp, target)
PY
log "si01 recovery complete; success marker written"
