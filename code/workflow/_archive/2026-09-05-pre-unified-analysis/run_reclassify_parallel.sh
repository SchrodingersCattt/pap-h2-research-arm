#!/usr/bin/env bash
set -euo pipefail

repo=/aisi-vepfs/researcher/personal/pap-h2
python=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin/python
source_dir=${repo}/runtime/accelerated_rates
work=${repo}/runtime/reclassified_rates
mkdir -p "${work}/figures"
cd "${repo}"

if (( $# )); then
  materials=("$@")
else
  materials=(DAP-2 PAP-2 PAP-H2 PAP-H4)
fi
pids=()
for material in "${materials[@]}"; do
  "${python}" scripts/reclassify_pathways.py \
    --input "${source_dir}/rates_${material}.csv" \
    --output "${work}/rates_${material}.csv" \
    --pathway-output "${work}/pathway_counts_${material}.csv" \
    --runs-root runtime/heating/zero-shot \
    --config configs/postprocess.yaml \
    > "${work}/${material}.log" 2>&1 &
  pids+=("$!")
done

failed=0
for index in "${!pids[@]}"; do
  if wait "${pids[${index}]}"; then
    echo "[reclassify] ${materials[${index}]} complete"
  else
    echo "[reclassify] ${materials[${index}]} failed" >&2
    failed=1
  fi
done
if (( failed )); then
  exit 1
fi

part_count=$(find "${work}" -maxdepth 1 -name 'pathway_counts_*.csv' | wc -l)
if (( part_count < 4 )); then
  echo "[partial] ${part_count}/4 materials reclassified"
  exit 0
fi

awk 'FNR == 1 && NR != 1 { next } { print }' \
  "${work}"/rates_*.csv > "${work}/rates.csv"
awk 'FNR == 1 && NR != 1 { next } { print }' \
  "${work}"/pathway_counts_*.csv > "${work}/pathway_counts.csv"

"${python}" scripts/plot_pathway_branching.py \
  --input "${work}/pathway_counts.csv" \
  --output "${work}/pathway_branching.csv" \
  --figures-dir "${work}/figures"
"${python}" scripts/fit_arrhenius.py \
  --input "${work}/pathway_counts.csv" \
  --output "${work}/arrhenius.csv" \
  --figures-dir "${work}/figures"
echo "[complete] exact-identity pathway analysis"
