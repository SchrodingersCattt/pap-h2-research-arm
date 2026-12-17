#!/bin/bash
# Run one resumable stage of the staged ORCA campaign.

set -eo pipefail
set -x

stage="${1:?usage: run_stage.sh opt|freq [material]}"
material="${2:-all}"
if [[ "$stage" != "opt" && "$stage" != "freq" ]]; then
    echo "invalid stage: $stage" >&2
    exit 2
fi
if [[ "$material" != "all" && "$material" != "shared" && "$material" != "DAP-2" && "$material" != "PAP-2" && "$material" != "PAP-H2" ]]; then
    echo "invalid material: $material" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ORCA_BIN="${ORCA_BIN:-/opt/orca611_avx2/orca}"
export PATH="$(dirname "$ORCA_BIN"):$PATH"
export LD_LIBRARY_PATH="$(dirname "$ORCA_BIN"):${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

if [[ "$stage" == "freq" ]]; then
    python3 "$SCRIPT_DIR/prepare_frequency_inputs.py" --material "$material"
fi

if [[ "$material" == "all" ]]; then
    input_root="$SCRIPT_DIR/species/$stage"
else
    input_root="$SCRIPT_DIR/species/$stage/$material"
fi

success=0
failed=0
total=0
while IFS= read -r -d '' input; do
    directory="$(dirname "$input")"
    name="$(basename "${input%.inp}")"
    output="$directory/$name.out"
    total=$((total + 1))
    if [[ "$name" == "K_plus" ]]; then
        echo "SKIP: K_plus is a spectator with no vibrational optimization"
        success=$((success + 1))
        continue
    fi
    if [[ -f "$output" ]] && grep -q "ORCA TERMINATED NORMALLY" "$output"; then
        echo "SKIP: $name already completed"
        success=$((success + 1))
        continue
    fi
    echo "===== [$stage:$total] Running $name ====="
    (
        cd "$directory"
        "$ORCA_BIN" "$name.inp" > "$name.out" 2>&1
    )
    if grep -q "ORCA TERMINATED NORMALLY" "$output"; then
        success=$((success + 1))
        echo "OK: $name"
    else
        failed=$((failed + 1))
        echo "FAIL: $name" >&2
    fi
done < <(find "$input_root" -type f -name '*.inp' ! -name '*.scfgrad.inp' -print0 | sort -z)

echo "Stage $stage: $success/$total completed normally; $failed failed"
if [[ "$failed" -ne 0 ]]; then
    exit 1
fi

if [[ "$stage" == "freq" && "$material" == "all" ]]; then
    python3 "$SCRIPT_DIR/parse_results.py"
fi