#!/bin/bash
set -euo pipefail
# ────────────────────────────────────────────────────────────────────
# Watchdog: wait for ft_iter7 heating runs to land, then post-process.
# Submitted as a single Volc CPU task (ml.r3i.8xlarge, 32 vCPU).
#
# Strategy:
#   Phase 0  – sleep 5 h (runs are ~3.5 h in at submission time)
#   Phase 1  – poll every 5 min until ≥38/40 seed dirs have log.lammps
#              with "Total wall time" (=normal termination). Timeout 3 h.
#   Phase 2  – ReacNet si02 (stepinterval=2) on all completed seeds
#   Phase 3  – ReacNet si01 (stepinterval=1) on all completed seeds
#   Phase 4  – species / parent / rates / branching / arrhenius
#   Phase 5  – persistent first-passage (fit_parent_kinetics.py)
#
# Incomplete trajectories are skipped gracefully; the downstream
# scripts already tolerate missing seeds.
# ────────────────────────────────────────────────────────────────────

ROOT=/aisi-nas/researcher/personal/pap-h2
ENV=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211
PYTHON="$ENV/bin/python"
SCRIPTS="$ROOT/scripts"
RUNS_ROOT="$ROOT/runtime/heating/ft_iter7"
RESULTS_DIR="$ROOT/results/heating/ft_iter7"
FIGURES_DIR="$ROOT/figures/heating/ft_iter7"
CONFIG="$ROOT/configs/postprocess.yaml"
STRUCTS="$ROOT/manifests/structures_manifest.yaml"

MATERIALS=(DAP-2 PAP-H2 PAP-2 PAP-H4)
TEMPERATURES=(1666 1818 2000 2222 2500)
SEEDS=(26083101 26083102 26083103)

# Minimum completed seeds to proceed (38/40 = 95%: allowing 2 AOTInductor
# or transient failures)
MIN_COMPLETED=38
TOTAL_EXPECTED=$(( ${#MATERIALS[@]} * ${#TEMPERATURES[@]} * 2 ))
# Note: 2 seeds per task (3rd seed runs only on retry); actual = 40
POLL_INTERVAL=300   # 5 min
POLL_TIMEOUT=10800  # 3 h

LOG="$RESULTS_DIR/watchdog.log"
mkdir -p "$RESULTS_DIR" "$FIGURES_DIR"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"; }

# ── Phase 0: initial sleep ──────────────────────────────────────────
log "Phase 0: sleeping 5 h to let heating runs finish…"
log "  runs_root = $RUNS_ROOT"
log "  total expected seed-dirs = $TOTAL_EXPECTED"
sleep 18000  # 5 h

# ── Phase 1: poll for completion ────────────────────────────────────
log "Phase 1: polling for completed runs (min $MIN_COMPLETED / $TOTAL_EXPECTED)…"
elapsed=0
while true; do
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
  log "  completed: $completed / $TOTAL_EXPECTED"
  if [ "$completed" -ge "$MIN_COMPLETED" ]; then
    log "  threshold met ($completed ≥ $MIN_COMPLETED), proceeding to analysis"
    break
  fi
  elapsed=$((elapsed + POLL_INTERVAL))
  if [ "$elapsed" -ge "$POLL_TIMEOUT" ]; then
    log "  WARNING: poll timeout after ${elapsed}s with only $completed completed"
    log "  proceeding with available data"
    break
  fi
  sleep "$POLL_INTERVAL"
done

# ── Build inventory of completed seeds ──────────────────────────────
log "Building inventory of completed seed directories…"
COMPLETED_LIST=()
SKIPPED_LIST=()
for mat in "${MATERIALS[@]}"; do
  for T in "${TEMPERATURES[@]}"; do
    for seeddir in "$RUNS_ROOT/$mat/T$T"/seed-*; do
      [ -d "$seeddir" ] || continue
      logfile="$seeddir/log.lammps"
      if [ -f "$logfile" ] && tail -5 "$logfile" | grep -q "Total wall time"; then
        COMPLETED_LIST+=("$seeddir")
      else
        SKIPPED_LIST+=("$seeddir")
      fi
    done
  done
done
log "Completed: ${#COMPLETED_LIST[@]}   Skipped: ${#SKIPPED_LIST[@]}"
for s in "${SKIPPED_LIST[@]}"; do log "  SKIP: $s"; done

# ── Phase 2: ReacNet si02 (stepinterval=2, ~10-20 min/traj) ────────
log "Phase 2: ReacNet stepinterval=2 (si02-20fs)…"
SI02_RESULTS="$RESULTS_DIR/reacnet-si02-20fs"
mkdir -p "$SI02_RESULTS"
$PYTHON "$SCRIPTS/postprocess.py" \
  --stages reacnet \
  --runs-root "$RUNS_ROOT" \
  --results-dir "$SI02_RESULTS" \
  --figures-dir "$FIGURES_DIR/reacnet-si02-20fs" \
  --config "$CONFIG" \
  --structures-manifest "$STRUCTS" \
  --reacnet-workers 4 \
  --reacnet-ase-pair-cutoffs "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0" \
  2>&1 | tee -a "$LOG" || log "WARNING: si02 ReacNet had errors (continuing)"

# ── Phase 3: ReacNet si01 (stepinterval=1, ~15-30 min/traj) ────────
log "Phase 3: ReacNet stepinterval=1 (si01-10fs)…"
SI01_RESULTS="$RESULTS_DIR/reacnet-si01-10fs"
mkdir -p "$SI01_RESULTS"
# si01 needs the high-resolution dump; render_lammps_input already outputs
# dump_nvt_freq-100.lammpstrj (every 100 steps * 0.1fs = 10fs at si=1)
$PYTHON "$SCRIPTS/run_reacnet.py" \
  --runs-root "$RUNS_ROOT" \
  --structures-manifest "$STRUCTS" \
  --executable reacnetgenerator \
  --items species \
  --workers 4 \
  --stepinterval 1 \
  --ase-pair-cutoffs "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0" \
  --summary "$SI01_RESULTS/reacnet_runs.json" \
  2>&1 | tee -a "$LOG" || log "WARNING: si01 ReacNet had errors (continuing)"

# ── Phase 4: species + parent + rates + branching + arrhenius ───────
# Run for both variants
for variant in reacnet-si02-20fs reacnet-si01-10fs; do
  log "Phase 4 ($variant): species → arrhenius pipeline…"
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

# ── Phase 5: persistent first-passage (the main paper pipeline) ────
log "Phase 5: persistent first-passage kinetics…"
for variant in reacnet-si01-10fs reacnet-si02-20fs; do
  VRESULTS="$RESULTS_DIR/$variant"
  PERSIST_DIR="$VRESULTS/persistent"
  mkdir -p "$PERSIST_DIR"

  # Check if fit_parent_kinetics.py can accept --species-root
  if $PYTHON "$SCRIPTS/fit_parent_kinetics.py" --help 2>&1 | grep -q "species-root\|input"; then
    log "  Running persistent first-passage for $variant…"
    $PYTHON "$SCRIPTS/fit_parent_kinetics.py" \
      --input "$VRESULTS/species_counts.csv" \
      --rates-output "$PERSIST_DIR/persistent_parent_rates.csv" \
      --arrhenius-output "$PERSIST_DIR/persistent_parent_arrhenius.csv" \
      --figures-dir "$FIGURES_DIR/$variant/persistent" \
      2>&1 | tee -a "$LOG" || log "WARNING: persistent kinetics ($variant) failed"
  else
    log "  SKIP: fit_parent_kinetics.py interface not as expected"
  fi
done

# ── Phase 6: audit trail ────────────────────────────────────────────
log "Phase 6: trajectory audit…"
$PYTHON "$SCRIPTS/postprocess.py" \
  --stages audit \
  --runs-root "$RUNS_ROOT" \
  --results-dir "$RESULTS_DIR" \
  2>&1 | tee -a "$LOG" || log "WARNING: audit had errors"

# ── Summary ─────────────────────────────────────────────────────────
log "===== Watchdog complete ====="
log "Results directory:  $RESULTS_DIR"
log "Figures directory:  $FIGURES_DIR"
log ""
log "Output summary:"
find "$RESULTS_DIR" -name '*.csv' -o -name '*.json' | sort | while read -r f; do
  log "  $(wc -l < "$f") lines  $f"
done
log ""
log "Next steps:"
log "  1. Run 00_validate_target.py with --require-analysis"
log "  2. Run 02_heating_main.py for main-text figure"
log "  3. Compare ft_iter7 vs zero-shot persistent tables"
