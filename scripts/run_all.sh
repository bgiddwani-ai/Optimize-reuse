#!/usr/bin/env bash
# Portable Linux/NVIDIA Docker workflow. No cloud-provider-specific commands.
set -euo pipefail
image=${REUSE_IMAGE:-reuse-opt:latest}
root=$(pwd)
mkdir -p artifacts data
exec 9>artifacts/.run_all.lock
flock -n 9 || { echo 'Another run_all.sh workflow is active' >&2; exit 2; }
# Retain earlier evidence, and prevent stale successful summaries masking an interruption.
history="artifacts/history/$(date -u +%Y%m%dT%H%M%SZ)"
for previous in artifacts/results artifacts/logs reports; do
  if [[ -d $previous ]]; then
    mkdir -p "$history"
    mv "$previous" "$history/$(basename "$previous")"
  fi
done
mkdir -p reports
docker build -t "$image" .
docker image inspect "$image" --format '{"id":{{json .Id}},"architecture":{{json .Architecture}},"os":{{json .Os}},"size_bytes":{{json .Size}}}' > artifacts/container.json
docker run --rm --gpus all --shm-size=2g -v "$root:/workspace" "$image" bash -lc '
  set -euo pipefail
  python -m reuse_accel.download
  bash scripts/qualify_local.sh
  bash scripts/qualify_explicit_bf16.sh || echo "Explicit candidate failed; retaining completed candidates only"
  python -m reuse_accel.select
'
REUSE_IMAGE="$image" bash scripts/qualify_triton.sh bf16
REUSE_IMAGE="$image" bash scripts/qualify_serial.sh
docker run --rm --gpus all --shm-size=2g -v "$root:/workspace" "$image" bash scripts/qualify_strict_bf16.sh
REUSE_IMAGE="$image" bash scripts/qualify_strict_serving.sh
docker run --rm -v "$root:/workspace" "$image" python -m reuse_accel.select --include-strict
docker run --rm --gpus all --shm-size=2g -v "$root:/workspace" "$image" python scripts/smoke_inference.py
docker run --rm -v "$root:/workspace" "$image" bash -lc '
  set -euo pipefail
  python -m reuse_accel.verify --include-serial --include-strict
  python -m reuse_accel.report
  cp artifacts/environment.json reports/environment.json
  cp data/eval/provenance.json reports/dataset_provenance.json
  cp artifacts/selection.json reports/selected_configuration.json
  python scripts/plot_results.py
  python scripts/precision_audit.py
  python scripts/collect_evidence.py
'
