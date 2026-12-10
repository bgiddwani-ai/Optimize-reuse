#!/usr/bin/env bash
set -euo pipefail
manifest=${1:?Usage: local_matrix.sh MANIFEST}
mkdir -p artifacts/results
python -m reuse_accel.benchmark --manifest "$manifest" --output artifacts/results/reference
for precision in bf16 fp16; do
  if ! python -m reuse_accel.benchmark --manifest "$manifest" --precision "$precision" \
    --output "artifacts/results/torch-$precision" > "artifacts/results/torch-$precision.log" 2>&1; then
    printf '{"status":"rejected","stage":"eager_validation","precision":"%s"}\n' "$precision" \
      > "artifacts/results/torch-$precision/rejected.json"
    continue
  fi
  python -m reuse_accel.build --precision "$precision" --output "artifacts/engines/$precision"
  for mode in eager graph; do
    flags=()
    if [[ $mode == graph ]]; then flags+=(--cuda-graph); fi
    python -m reuse_accel.benchmark --manifest "$manifest" --backend hybrid \
      --precision "$precision" --engines "artifacts/engines/$precision" "${flags[@]}" \
      --output "artifacts/results/hybrid-$precision-$mode"
    # Record quality failures and continue other candidates, then fail the final gate.
    python -m reuse_accel.quality --reference artifacts/results/reference \
      --candidate "artifacts/results/hybrid-$precision-$mode" --perceptual \
      --output "artifacts/results/quality-$precision-$mode.json" || touch artifacts/results/QUALITY_FAILED
  done
done
test ! -f artifacts/results/QUALITY_FAILED
