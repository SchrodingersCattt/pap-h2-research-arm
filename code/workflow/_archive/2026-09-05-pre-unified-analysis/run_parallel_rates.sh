#!/usr/bin/env bash
set -euo pipefail

repo=/aisi-vepfs/researcher/personal/pap-h2
python=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin/python
work=${repo}/runtime/accelerated_rates
mkdir -p "${work}/figures"
cd "${repo}"

materials=(DAP-2 PAP-2 PAP-H2 PAP-H4)
pids=()
for material in "${materials[@]}"; do
  "${python}" scripts/calculate_rates.py \
    --runs-root runtime/heating/zero-shot \
    --config configs/postprocess.yaml \
    --materials "${material}" \
    --output "${work}/rates_${material}.csv" \
    --pathway-output "${work}/pathway_counts_${material}.csv" \
    > "${work}/${material}.log" 2>&1 &
  pids+=("$!")
done

failed=0
for index in "${!pids[@]}"; do
  if wait "${pids[${index}]}"; then
    echo "[rates] ${materials[${index}]} complete"
  else
    echo "[rates] ${materials[${index}]} failed" >&2
    failed=1
  fi
done
if (( failed )); then
  exit 1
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
