#!/bin/bash
set -euo pipefail
# ────────────────────────────────────────────────────────────────────
# Fast-path: finish si02 ReacNet + full downstream analysis.
# si01 runs separately (watchdog_si01.sh).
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
VARIANT="reacnet-si02-20fs"
VRESULTS="$RESULTS_DIR/$VARIANT"
VFIGURES="$FIGURES_DIR/$VARIANT"

LOG="$RESULTS_DIR/watchdog_si02_fast.log"
mkdir -p "$VRESULTS" "$VFIGURES"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"; }

log "=== si02 fast-path: ReacNet → species → persistent ==="
log "Workers: 8 (full node)"

# ── ReacNet si02 (skip already-done seeds) ──────────────────────────
log "Phase 1/4: ReacNet si02 (8 workers)…"
$PYTHON "$SCRIPTS/run_reacnet.py" \
  --runs-root "$RUNS_ROOT" \
  --structures-manifest "$STRUCTS" \
  --executable "$(which reacnetgenerator)" \
  --items species \
  --workers 8 \
  --stepinterval 2 \
  --ase-pair-cutoffs "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0" \
  --summary "$VRESULTS/reacnet_runs.json" \
  2>&1 | tee -a "$LOG" || { log "ERROR: ReacNet si02 failed"; exit 1; }

# ── Species counting ────────────────────────────────────────────────
log "Phase 2/4: species + parent + rates + branching + arrhenius…"
$PYTHON "$SCRIPTS/postprocess.py" \
  --stages species,parent,rates,branching,arrhenius \
  --runs-root "$RUNS_ROOT" \
  --results-dir "$VRESULTS" \
  --figures-dir "$VFIGURES" \
  --config "$CONFIG" \
  --structures-manifest "$STRUCTS" \
  2>&1 | tee -a "$LOG" || log "WARNING: species→arrhenius pipeline had errors"

# ── Persistent first-passage ────────────────────────────────────────
log "Phase 3/4: persistent first-passage kinetics…"
PERSIST_DIR="$VRESULTS/persistent"
mkdir -p "$PERSIST_DIR" "$VFIGURES/persistent"
$PYTHON "$SCRIPTS/fit_parent_kinetics.py" \
  --input "$VRESULTS/species_counts.csv" \
  --config "$CONFIG" \
  --runs-root "$RUNS_ROOT" \
  --rates-output "$PERSIST_DIR/persistent_parent_rates.csv" \
  --arrhenius-output "$PERSIST_DIR/persistent_parent_arrhenius.csv" \
  --figures-dir "$VFIGURES/persistent" \
  2>&1 | tee -a "$LOG" || log "WARNING: persistent kinetics failed"

# ── Audit ───────────────────────────────────────────────────────────
log "Phase 4/4: trajectory audit…"
$PYTHON "$SCRIPTS/postprocess.py" \
  --stages audit \
  --runs-root "$RUNS_ROOT" \
  --results-dir "$RESULTS_DIR" \
  2>&1 | tee -a "$LOG" || log "WARNING: audit failed"

# ── Summary ─────────────────────────────────────────────────────────
log "===== si02 fast-path COMPLETE ====="
find "$VRESULTS" -name '*.csv' 2>/dev/null | sort | while read -r f; do
  log "  $(wc -l < "$f") lines  $f"
done
