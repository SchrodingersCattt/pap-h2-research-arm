#!/bin/bash
set -euo pipefail
# ────────────────────────────────────────────────────────────────────
# Watchdog v2: post-process ft_iter7 heating (immediate, no sleep).
# Fixes from v1: PATH includes $ENV/bin, CWD = $ROOT, absolute config path.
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

MATERIALS=(DAP-2 PAP-H2 PAP-2 PAP-H4)
TEMPERATURES=(1666 1818 2000 2222 2500)

LOG="$RESULTS_DIR/watchdog_v2.log"
mkdir -p "$RESULTS_DIR" "$FIGURES_DIR"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"; }

# ── Verify environment ──────────────────────────────────────────────
log "Environment check:"
log "  Python: $($PYTHON --version 2>&1)"
log "  ReacNet: $(which reacnetgenerator 2>&1 || echo 'NOT FOUND')"
log "  CWD: $(pwd)"
log "  PATH includes ENV: $(echo $PATH | tr ':' '\n' | grep -c deepmd-dpa4)"

# ── Inventory completed seeds ──────────────────────────────────────
completed=0
for mat in "${MATERIALS[@]}"; do
  for T in "${TEMPERATURES[@]}"; do
    for seeddir in "$RUNS_ROOT/$mat/T$T"/seed-*; do
      [ -d "$seeddir" ] || continue
      logfile="$seeddir/log.lammps"
      if [ -f "$logfile" ] && tail -5 "$logfile" | grep -q "Total wall time"; then
        completed=$((completed + 1))
      fi
    done
  done
done
log "Completed seeds: $completed"

# ── Phase 1: ReacNet si02 (stepinterval=2) ──────────────────────────
log "Phase 1: ReacNet stepinterval=2 (si02-20fs)…"
SI02_RESULTS="$RESULTS_DIR/reacnet-si02-20fs"
SI02_FIGURES="$FIGURES_DIR/reacnet-si02-20fs"
mkdir -p "$SI02_RESULTS" "$SI02_FIGURES"
$PYTHON "$SCRIPTS/run_reacnet.py" \
  --runs-root "$RUNS_ROOT" \
  --structures-manifest "$STRUCTS" \
  --executable "$(which reacnetgenerator)" \
  --items species \
  --workers 4 \
  --stepinterval 2 \
  --ase-pair-cutoffs "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0" \
  --summary "$SI02_RESULTS/reacnet_runs.json" \
  2>&1 | tee -a "$LOG" || log "WARNING: si02 ReacNet had errors (continuing)"

# ── Phase 2: ReacNet si01 (stepinterval=1) ──────────────────────────
log "Phase 2: ReacNet stepinterval=1 (si01-10fs)…"
SI01_RESULTS="$RESULTS_DIR/reacnet-si01-10fs"
SI01_FIGURES="$FIGURES_DIR/reacnet-si01-10fs"
mkdir -p "$SI01_RESULTS" "$SI01_FIGURES"
$PYTHON "$SCRIPTS/run_reacnet.py" \
  --runs-root "$RUNS_ROOT" \
  --structures-manifest "$STRUCTS" \
  --executable "$(which reacnetgenerator)" \
  --items species \
  --workers 4 \
  --stepinterval 1 \
  --ase-pair-cutoffs "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0" \
  --summary "$SI01_RESULTS/reacnet_runs.json" \
  2>&1 | tee -a "$LOG" || log "WARNING: si01 ReacNet had errors (continuing)"

# ── Phase 3: species → arrhenius for both variants ──────────────────
for variant in reacnet-si02-20fs reacnet-si01-10fs; do
  log "Phase 3 ($variant): species → arrhenius pipeline…"
  VRESULTS="$RESULTS_DIR/$variant"
  VFIGURES="$FIGURES_DIR/$variant"
  mkdir -p "$VRESULTS" "$VFIGURES"

  $PYTHON "$SCRIPTS/postprocess.py" \
    --stages species,parent,rates,branching,arrhenius \
    --runs-root "$RUNS_ROOT" \
    --results-dir "$VRESULTS" \
    --figures-dir "$VFIGURES" \
    --config "$CONFIG" \
    --structures-manifest "$STRUCTS" \
    2>&1 | tee -a "$LOG" || log "WARNING: $variant species→arrhenius had errors"
done

# ── Phase 4: persistent first-passage ───────────────────────────────
log "Phase 4: persistent first-passage kinetics…"
for variant in reacnet-si01-10fs reacnet-si02-20fs; do
  VRESULTS="$RESULTS_DIR/$variant"
  PERSIST_DIR="$VRESULTS/persistent"
  mkdir -p "$PERSIST_DIR"

  log "  Running persistent first-passage for $variant…"
  $PYTHON "$SCRIPTS/fit_parent_kinetics.py" \
    --input "$VRESULTS/species_counts.csv" \
    --config "$CONFIG" \
    --runs-root "$RUNS_ROOT" \
    --rates-output "$PERSIST_DIR/persistent_parent_rates.csv" \
    --arrhenius-output "$PERSIST_DIR/persistent_parent_arrhenius.csv" \
    --figures-dir "$FIGURES_DIR/$variant/persistent" \
    2>&1 | tee -a "$LOG" || log "WARNING: persistent kinetics ($variant) failed"
done

# ── Phase 5: trajectory audit ───────────────────────────────────────
log "Phase 5: trajectory audit…"
$PYTHON "$SCRIPTS/postprocess.py" \
  --stages audit \
  --runs-root "$RUNS_ROOT" \
  --results-dir "$RESULTS_DIR" \
  2>&1 | tee -a "$LOG" || log "WARNING: audit had errors"

# ── Summary ─────────────────────────────────────────────────────────
log "===== Watchdog v2 complete ====="
log "Results: $RESULTS_DIR"
log "Figures: $FIGURES_DIR"
log ""
log "Output files:"
find "$RESULTS_DIR" -name '*.csv' -o -name '*.json' 2>/dev/null | sort | while read -r f; do
  lines=$(wc -l < "$f")
  log "  ${lines} lines  $f"
done
