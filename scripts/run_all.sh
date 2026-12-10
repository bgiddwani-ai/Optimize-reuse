#!/usr/bin/env bash
# Portable Linux/NVIDIA Docker workflow. No cloud-provider-specific commands.
set -euo pipefail
image=${REUSE_IMAGE:-reuse-opt:latest}
root=$(pwd)
docker build -t "$image" .
mkdir -p artifacts data reports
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
docker run --rm --gpus all --shm-size=2g -v "$root:/workspace" "$image" python scripts/smoke_inference.py
docker run --rm -v "$root:/workspace" "$image" bash -lc '
  set -euo pipefail
  python -m reuse_accel.verify --include-serial
  python -m reuse_accel.report
  cp artifacts/environment.json reports/environment.json
  cp data/eval/provenance.json reports/dataset_provenance.json
  cp artifacts/selection.json reports/selected_configuration.json
  python scripts/plot_results.py
  python scripts/collect_evidence.py
'
