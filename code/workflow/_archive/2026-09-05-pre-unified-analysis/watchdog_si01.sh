#!/bin/bash
set -euo pipefail
# ────────────────────────────────────────────────────────────────────
# Slow-path: si01 ReacNet + downstream. Runs independently.
# ────────────────────────────────────────────────────────────────────

ROOT=/aisi-nas/researcher/personal/pap-h2
ENV=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211
export PATH="$ENV/bin:$PATH"
PYTHON="$ENV/bin/python"
cd "$ROOT"

SCRIPTS="$ROOT/scripts"
RUNS_ROOT="$ROOT/runtime/heating/ft_iter7"
RESULTS_DIR="$ROOT/results/heating/ft_iter7"
FIGURES_DIR="$ROOT/figures/heating/ft_iter7"
CONFIG="$ROOT/configs/postprocess.yaml"
STRUCTS="$ROOT/manifests/structures_manifest.yaml"
VARIANT="reacnet-si01-10fs"
VRESULTS="$RESULTS_DIR/$VARIANT"
VFIGURES="$FIGURES_DIR/$VARIANT"

LOG="$RESULTS_DIR/watchdog_si01.log"
SUCCESS_MARKER="$VRESULTS/SUCCESS.json"
mkdir -p "$VRESULTS" "$VFIGURES"
rm -f "$SUCCESS_MARKER"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"; }

log "=== si01 slow-path: ReacNet → species → persistent ==="

# ReacNet names sidecars from the input basename. Use hard links (no extra
# trajectory storage) so si01 writes `...lammpstrj-si01.*` and cannot touch
# the si02 `...lammpstrj.*` sidecars.
SI01_DUMP="dump_nvt_freq-100.lammpstrj-si01"
log "Preparing isolated si01 hard-link aliases: $SI01_DUMP"
find "$RUNS_ROOT" -path '*/seed-*/dump_nvt_freq-100.lammpstrj' -print0 | while IFS= read -r -d '' dump; do
  alias="$(dirname "$dump")/$SI01_DUMP"
  [ -e "$alias" ] || ln "$dump" "$alias"
done

# ── ReacNet si01 ────────────────────────────────────────────────────
log "Phase 1/3: ReacNet si01 (8 workers, stepinterval=1)…"
$PYTHON "$SCRIPTS/run_reacnet.py" \
  --runs-root "$RUNS_ROOT" \
  --dump-name "$SI01_DUMP" \
  --structures-manifest "$STRUCTS" \
  --executable "$(which reacnetgenerator)" \
  --items reactions \
  --workers 8 \
  --stepinterval 1 \
  --log-name "reacnet-si01.log" \
  --ase-pair-cutoffs "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0" \
  --summary "$VRESULTS/reacnet_runs.json" \
  2>&1 | tee -a "$LOG" || { log "ERROR: ReacNet si01 failed"; exit 1; }

# ── Species → arrhenius ─────────────────────────────────────────────
log "Phase 2/3: species → arrhenius…"
$PYTHON "$SCRIPTS/postprocess.py" \
  --stages species,rates,branching,arrhenius \
  --runs-root "$RUNS_ROOT" \
  --results-dir "$VRESULTS" \
  --figures-dir "$VFIGURES" \
  --config "$CONFIG" \
  --structures-manifest "$STRUCTS" \
  --sidecar-suffix=-si01 \
  2>&1 | tee -a "$LOG"

# ── Persistent first-passage ────────────────────────────────────────
log "Phase 3/3: persistent first-passage…"
PERSIST_DIR="$VRESULTS/persistent"
mkdir -p "$PERSIST_DIR" "$VFIGURES"
$PYTHON "$SCRIPTS/fit_parent_kinetics.py" \
  --input "$VRESULTS/species_counts.csv" \
  --config "$CONFIG" \
  --dump-name "dump_nvt_freq-100.lammpstrj" \
  --sidecar-suffix=-si01 \
  --runs-root "$RUNS_ROOT" \
  --frame-count 10001 \
  --reacnet-frame-fs 10 \
  --persistence-frames 50 \
  --sensitivity-frames 1,2,4,6,10,20,50,100 \
  --raw-exits-output "$PERSIST_DIR/persistent_parent_exits_all_windows.csv" \
  --ledger-output "$PERSIST_DIR/persistent_parent_exits.csv" \
  --checks-output "$PERSIST_DIR/persistent_parent_checks.csv" \
  --rates-output "$PERSIST_DIR/persistent_parent_rates.csv" \
  --arrhenius-output "$PERSIST_DIR/persistent_parent_arrhenius.csv" \
  --survival-output "$PERSIST_DIR/persistent_parent_survival.csv" \
  --operation-output "$PERSIST_DIR/persistent_parent_operations.csv" \
  --entropy-output "$PERSIST_DIR/persistent_parent_operation_entropy.csv" \
  --branch-output "$PERSIST_DIR/persistent_parent_branching.csv" \
  --site-output "$PERSIST_DIR/persistent_parent_site_propensity.csv" \
  --sensitivity-output "$PERSIST_DIR/persistent_parent_sensitivity.csv" \
  --comparison-output "$PERSIST_DIR/persistent_parent_window_comparison.csv" \
  --figures-dir "$VFIGURES" \
  2>&1 | tee -a "$LOG"

required=(
  "$PERSIST_DIR/persistent_parent_rates.csv"
  "$PERSIST_DIR/persistent_parent_arrhenius.csv"
  "$PERSIST_DIR/persistent_parent_operation_entropy.csv"
  "$PERSIST_DIR/persistent_parent_site_propensity.csv"
  "$VFIGURES/persistent_initiation_kinetics/persistent_initiation_kinetics.png"
  "$VFIGURES/persistent_initiation_landscape/persistent_initiation_landscape.png"
)
for path in "${required[@]}"; do
  [ -s "$path" ] || { log "ERROR: required output missing or empty: $path"; exit 1; }
done

$PYTHON - "$SUCCESS_MARKER" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

target = Path(sys.argv[1])
tmp = target.with_suffix(".tmp")
payload = {
    "status": "success",
    "completed_at": datetime.now(timezone.utc).isoformat(),
    "producer": "scripts/watchdog_si01.sh",
}
tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, target)
PY

log "===== si01 slow-path COMPLETE ====="
find "$VRESULTS" -name '*.csv' 2>/dev/null | sort | while read -r f; do
  log "  $(wc -l < "$f") lines  $f"
done
