#!/usr/bin/env bash
set -uo pipefail
if [[ $# -ne 2 ]]; then echo "Usage: $0 ITERATION MODEL_INDEX" >&2; exit 2; fi
ENV=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211
ROOT=/aisi-nas/researcher/personal/pap-h2
set +u
source "$ENV/bin/activate"
set -u
unset PYTHONPATH
export PATH="/root/.volc/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/kokkos/a800/lib:$ENV/lib"
export DP_INFER_BATCH_SIZE=4096
export DP_CUDA_INFER=2
export DP_AMP_INFER=0
export DP_TF32_INFER=0
export CUDA_VISIBLE_DEVICES=0
exec "$ENV/bin/python" "$ROOT/scripts/dp_test_pipeline.py" run --iteration "$1" --model-index "$2"
