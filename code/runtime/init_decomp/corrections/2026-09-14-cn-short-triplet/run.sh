#!/bin/bash
set -eo pipefail
set -x

workdir="/aisi-vepfs/researcher/personal/pap-h2/runtime/init_decomp/corrections/2026-09-14-cn-short-triplet"
cd "$workdir"
rm -f H2hpz2p_cn_short_triplet_retry.{gbw,densities,en.tmp,property.txt} \
      H2hpz2p_cn_short_triplet_retry.*.tmp
export PATH="/opt/orca611_avx2:$PATH"
export LD_LIBRARY_PATH="/opt/orca611_avx2:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
/opt/orca611_avx2/orca H2hpz2p_cn_short_triplet_retry.inp > H2hpz2p_cn_short_triplet_retry.out 2>&1
grep -q "ORCA TERMINATED NORMALLY" H2hpz2p_cn_short_triplet_retry.out
