#!/usr/bin/env bash
set -euo pipefail
precision=${1:-bf16}
manifest=${2:-data/eval/manifest.jsonl}
mkdir -p artifacts/results artifacts/logs
python -m reuse_accel.build --precision "$precision" --output "artifacts/engines/$precision" \
  > "artifacts/logs/build-$precision.log" 2>&1
for mode in eager graph; do
  flags=()
  if [[ $mode == graph ]]; then flags+=(--cuda-graph); fi
  python -m reuse_accel.benchmark --manifest "$manifest" --backend hybrid --precision "$precision" \
    --engines "artifacts/engines/$precision" "${flags[@]}" \
    --output "artifacts/results/hybrid-$precision-$mode" > "artifacts/logs/hybrid-$precision-$mode.log" 2>&1
  python -m reuse_accel.quality --reference artifacts/results/reference \
    --candidate "artifacts/results/hybrid-$precision-$mode" --perceptual \
    --output "artifacts/results/quality-$precision-$mode.json" > "artifacts/logs/quality-$precision-$mode.log" 2>&1 || true
done
echo HYBRID_MATRIX_COMPLETE
