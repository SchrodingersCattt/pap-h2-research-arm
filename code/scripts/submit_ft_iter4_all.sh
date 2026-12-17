#!/bin/bash
set -euo pipefail
# ────────────────────────────────────────────────────────────────────
# Submit all ft_iter4 model-deviation jobs to Volc.
#
# Heating: 4 materials × 5 temperatures = 20 jobs
# NPT300:  4 materials                  =  4 jobs
# Total:                                  24 jobs
# ────────────────────────────────────────────────────────────────────

QUEUE_ID="QUEUE_ID"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
SUBMIT_DIR="$PROJECT_ROOT/runtime/_archive/volc_submit_ft_iter4"
mkdir -p "$SUBMIT_DIR"

MATERIALS=(DAP-2 PAP-H2 PAP-2 PAP-H4)
TEMPERATURES=(1666 1818 2000 2222 2500)

HEATING_TEMPLATE="$PROJECT_ROOT/configs/volc_task_ft_iter4_heating.yaml"
NPT300_TEMPLATE="$PROJECT_ROOT/configs/volc_task_ft_iter4_npt300.yaml"

# Track submitted task IDs
MANIFEST_FILE="$SUBMIT_DIR/submitted_tasks.json"
echo '{"heating":[],"npt300":[]}' > "$MANIFEST_FILE"

submitted=0
failed=0

echo "=== Submitting ft_iter4 heating jobs ==="
for mat in "${MATERIALS[@]}"; do
  mat_lower=$(echo "$mat" | tr '[:upper:]-' '[:lower:]_' | sed 's/_$//; s/^_//')
  for temp in "${TEMPERATURES[@]}"; do
    task_name="paph2-ft4-${mat_lower}-t${temp}"
    submit_yaml="$SUBMIT_DIR/${task_name}.yaml"

    sed -e "s/TaskName: .*/TaskName: ${task_name}/" \
        -e "s|run_heating_ft_iter4.sh .*/|run_heating_ft_iter4.sh ${mat} ${temp}|" \
        "$HEATING_TEMPLATE" > "$submit_yaml"

    # Fix the entrypoint line properly
    cat > "$submit_yaml" <<EOF
TaskName: ${task_name}
Entrypoint: |
  bash /aisi-vepfs/researcher/personal/pap-h2/scripts/run_heating_ft_iter4.sh ${mat} ${temp}
Framework: "PyTorchDDP"
TaskRoleSpecs:
  - RoleName: "worker"
    RoleReplicas: 1
    Flavor: "ml.pni2l.3xlarge"
ActiveDeadlineSeconds: 86400
Storages:
  - Type: "Nas"
    MountPath: "/aisi-nas"
    NasId: "NAS_ID"
  - Type: "Nas"
    MountPath: "/aisi-vepfs"
    NasId: "NAS_ID"
ImageUrl: "vemlp-cn-beijing.cr.volces.com/preset-images/python:3.12-ubuntu22.04"
CacheType: "Cloudfs"
Priority: 4
RetryOptions:
  EnableRetry: false
DiagOptions:
  - Name: EnvironmentalDiagnosis
    Enable: false
  - Name: PythonDetection
    Enable: false
  - Name: LogDetection
    Enable: false
  - Name: PySpyDump
    Enable: false
EOF

    echo "  Submitting: $task_name"
    if output=$(volc ml_task submit -c "$submit_yaml" --resource_queue_id "$QUEUE_ID" 2>&1); then
      task_id=$(echo "$output" | grep -oP 't-[0-9]{14}-[a-z0-9]+' | head -1)
      echo "    ✓ $task_id"
      # Append to manifest
      python3 -c "
import json, sys
m = json.load(open('$MANIFEST_FILE'))
m['heating'].append({'task_name':'$task_name','task_id':'${task_id:-unknown}','material':'$mat','temperature':$temp})
json.dump(m, open('$MANIFEST_FILE','w'), indent=2)
"
      submitted=$((submitted + 1))
    else
      echo "    ✗ FAILED: $output"
      failed=$((failed + 1))
    fi
    sleep 1  # rate limit
  done
done

echo ""
echo "=== Submitting ft_iter4 NPT300 jobs ==="
for mat in "${MATERIALS[@]}"; do
  mat_lower=$(echo "$mat" | tr '[:upper:]-' '[:lower:]_' | sed 's/_$//; s/^_//')
  task_name="paph2-ft4-npt300-${mat_lower}"
  submit_yaml="$SUBMIT_DIR/${task_name}.yaml"

  cat > "$submit_yaml" <<EOF
TaskName: ${task_name}
Entrypoint: |
  bash /aisi-vepfs/researcher/personal/pap-h2/scripts/run_npt300_ft_iter4.sh ${mat}
Framework: "PyTorchDDP"
TaskRoleSpecs:
  - RoleName: "worker"
    RoleReplicas: 1
    Flavor: "ml.pni2l.3xlarge"
ActiveDeadlineSeconds: 86400
Storages:
  - Type: "Nas"
    MountPath: "/aisi-nas"
    NasId: "NAS_ID"
  - Type: "Nas"
    MountPath: "/aisi-vepfs"
    NasId: "NAS_ID"
ImageUrl: "vemlp-cn-beijing.cr.volces.com/preset-images/python:3.12-ubuntu22.04"
CacheType: "Cloudfs"
Priority: 4
RetryOptions:
  EnableRetry: false
DiagOptions:
  - Name: EnvironmentalDiagnosis
    Enable: false
  - Name: PythonDetection
    Enable: false
  - Name: LogDetection
    Enable: false
  - Name: PySpyDump
    Enable: false
EOF

  echo "  Submitting: $task_name"
  if output=$(volc ml_task submit -c "$submit_yaml" --resource_queue_id "$QUEUE_ID" 2>&1); then
    task_id=$(echo "$output" | grep -oP 't-[0-9]{14}-[a-z0-9]+' | head -1)
    echo "    ✓ $task_id"
    python3 -c "
import json
m = json.load(open('$MANIFEST_FILE'))
m['npt300'].append({'task_name':'$task_name','task_id':'${task_id:-unknown}','material':'$mat'})
json.dump(m, open('$MANIFEST_FILE','w'), indent=2)
"
    submitted=$((submitted + 1))
  else
    echo "    ✗ FAILED: $output"
    failed=$((failed + 1))
  fi
  sleep 1
done

echo ""
echo "=== Summary ==="
echo "Submitted: $submitted"
echo "Failed:    $failed"
echo "Manifest:  $MANIFEST_FILE"
