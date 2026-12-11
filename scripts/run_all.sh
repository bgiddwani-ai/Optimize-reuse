#!/usr/bin/env bash
# Portable L40S base/performant qualification. Run from a fresh Linux checkout.
set -euo pipefail
image=${REUSE_IMAGE:-reuse-opt:latest}
mkdir -p artifacts data
exec 9>artifacts/.run_all.lock
flock -n 9 || { echo 'Another run_all.sh workflow is active' >&2; exit 2; }
for previous in artifacts/offline-l40s artifacts/variable-l40s artifacts/serving-l40s; do
  if [[ -d "$previous" && -n $(find "$previous" -mindepth 1 -print -quit) ]]; then
    echo "Previous evidence exists: $previous; use a fresh checkout or move it aside" >&2
    exit 2
  fi
done
docker build -t "$image" .
docker run --rm --gpus all --shm-size=2g -v "$PWD:/workspace" -w /workspace "$image" bash -lc '
  set -euo pipefail
  python -m reuse_accel.download
  python scripts/inventory.py
  python scripts/prepare_eval.py --speakers 4 --rates 8000 16000 48000
  python scripts/offline_matrix.py
  python scripts/fused_check.py --output artifacts/offline-l40s/fused-math.json
  python scripts/offline_variable.py
  bash scripts/offline_serving.sh
  python scripts/verify_offline.py
  python scripts/collect_offline.py
  python scripts/offline_report.py
  python scripts/plot_offline.py
  python scripts/checksums.py
'
