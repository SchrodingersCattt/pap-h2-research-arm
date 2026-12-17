#!/usr/bin/env bash
set -euo pipefail
cd /123/researcher/Energetic/pap-h2
host="root@compute.example.invalid"
port="22"
remote_root="/aisi-nas/researcher/personal/_dpgen_workplace/pap-h2/train/ce944f0d542a918daba2830e7043d713fd97610a/data.iters/iter.000001/02.fp"
src0="iter.000001/02.fp/data.000/H96C32N16O96Cl24K8/set.000/virial.npy"
src1="iter.000001/02.fp/data.001/H112C40N16O96Cl24K8/set.000/virial.npy"
dst0="$remote_root/data.000/H96C32N16O96Cl24K8/set.000/virial.npy"
dst1="$remote_root/data.001/H112C40N16O96Cl24K8/set.000/virial.npy"
for pair in "0:$src0:$dst0" "1:$src1:$dst1"; do
    label="${pair%%:*}"
    rest="${pair#*:}"
    src="${rest%%:*}"
    dst="${rest#*:}"
    attempt=0
    while true; do
        attempt=$((attempt + 1))
        echo "sync system ${label} attempt ${attempt}"
        if scp -q -P "$port" -o ConnectTimeout=15 -o ServerAliveInterval=20 -o ServerAliveCountMax=3 "$src" "$host:${dst}.tmp" && ssh -p "$port" -o ConnectTimeout=15 -o ServerAliveInterval=20 -o ServerAliveCountMax=3 "$host" "mv '${dst}.tmp' '${dst}'"; then
            break
        fi
        sleep 10
    done
done
echo A812
sha256sum "$src0" "$src1"
echo VOLC
ssh -p "$port" -o ConnectTimeout=15 "$host" "sha256sum '$dst0' '$dst1'"
