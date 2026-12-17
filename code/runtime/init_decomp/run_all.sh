#!/bin/bash
# Run staged ORCA initial-decomposition calculations.
# Stage 1: MPI-enabled Opt / constrained Opt / isolated-H SP.
# Stage 2: regenerate parent and H-loss radical geometries from Stage 1 and
#          run MPI-enabled Freq separately.

set -eo pipefail
set -x

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ORCA_BIN="${ORCA_BIN:-/opt/orca611_avx2/orca}"

export PATH="$(dirname "$ORCA_BIN"):$PATH"
export LD_LIBRARY_PATH="$(dirname "$ORCA_BIN"):${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export ORCA_NPROCS="${ORCA_NPROCS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

if [[ ! -x "$ORCA_BIN" ]]; then
    echo "ORCA binary is unavailable: $ORCA_BIN" >&2
    exit 1
fi

echo "=========================================="
echo "PAP-H2 staged initial-decomposition ORCA campaign"
echo "ORCA binary: $ORCA_BIN"
"$ORCA_BIN" --version 2>/dev/null || true
echo "OMP_NUM_THREADS: $OMP_NUM_THREADS"
echo "ORCA_NPROCS: $ORCA_NPROCS"
echo "=========================================="

run_stage() {
    local stage="$1"
    local success=0
    local failed=0
    local total=0

    while IFS= read -r -d '' input; do
        local directory name output
        directory="$(dirname "$input")"
        name="$(basename "${input%.inp}")"
        output="$directory/$name.out"
        total=$((total + 1))
        echo "===== [$stage:$total] Running $name ====="
        if [[ -f "$output" ]] && grep -q "ORCA TERMINATED NORMALLY" "$output"; then
            echo "SKIP: $name already completed"
            success=$((success + 1))
            continue
        fi
        if [[ "$stage" == "freq" ]]; then
            (
                cd "$directory"
                "$ORCA_BIN" "$name.inp" > "$name.out" 2>&1
            )
        else
            (
                cd "$directory"
                "$ORCA_BIN" "$name.inp" > "$name.out" 2>&1
            )
        fi
        if grep -q "ORCA TERMINATED NORMALLY" "$output"; then
            success=$((success + 1))
            echo "OK: $name"
        else
            failed=$((failed + 1))
            echo "FAIL: $name" >&2
        fi
    done < <(find "$SCRIPT_DIR/species/$stage" -type f -name "*.inp" -print0 | sort -z)

    echo "Stage $stage: $success/$total completed normally; $failed failed"
    [[ "$failed" -eq 0 ]]
}

run_stage opt

python3 "$SCRIPT_DIR/prepare_frequency_inputs.py"

run_stage freq

python3 "$SCRIPT_DIR/parse_results.py"