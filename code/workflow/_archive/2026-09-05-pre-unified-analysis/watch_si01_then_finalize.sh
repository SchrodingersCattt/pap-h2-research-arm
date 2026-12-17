#!/bin/bash
set -euo pipefail
# Poll the si01 producer success marker, then validate and refresh all ft_iter7 figures.

ROOT=/aisi-nas/researcher/personal/pap-h2
ENV=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211
PYTHON="$ENV/bin/python"
PRODUCER="$ROOT/results/heating/ft_iter7/reacnet-si01-10fs/SUCCESS.json"
LOG="$ROOT/results/heating/ft_iter7/finalize_watchdog.log"
POLL_SECONDS=300
TIMEOUT_SECONDS=21600
elapsed=0

mkdir -p "$(dirname "$LOG")"
log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"; }

log "Watching for producer success marker: $PRODUCER"
while true; do
  if [ -s "$PRODUCER" ] && "$PYTHON" - "$PRODUCER" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if payload.get("status") == "success" else 1)
PY
  then
    log "Producer success marker is valid; finalizing figures"
    break
  fi
  elapsed=$((elapsed + POLL_SECONDS))
  if [ "$elapsed" -ge "$TIMEOUT_SECONDS" ]; then
    log "ERROR: timeout waiting for si01 success after ${elapsed}s"
    exit 1
  fi
  complete=$(find "$ROOT/runtime/heating/ft_iter7" -name 'dump_nvt_freq-100.lammpstrj-si01.species' 2>/dev/null | wc -l)
  log "Waiting: species sidecars $complete/58; elapsed ${elapsed}s"
  sleep "$POLL_SECONDS"
done

"$PYTHON" "$ROOT/scripts/finalize_ft_iter7_figures.py" \
  --root "$ROOT" \
  --producer-success "$PRODUCER" \
  2>&1 | tee -a "$LOG"

log "Figure finalization complete"
