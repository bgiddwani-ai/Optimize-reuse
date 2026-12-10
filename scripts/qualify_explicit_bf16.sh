#!/usr/bin/env bash
set -euo pipefail
manifest=${1:-data/eval/manifest.jsonl}
python -m reuse_accel.build --precision bf16 --explicit-half --output artifacts/engines/bf16-explicit \
  > artifacts/logs/build-bf16-explicit.log 2>&1
for mode in eager graph; do
  flags=()
  if [[ $mode == graph ]]; then flags+=(--cuda-graph); fi
  python -m reuse_accel.benchmark --manifest "$manifest" --backend hybrid --precision bf16 \
    --engines artifacts/engines/bf16-explicit "${flags[@]}" \
    --output "artifacts/results/hybrid-bf16-explicit-$mode" \
    > "artifacts/logs/hybrid-bf16-explicit-$mode.log" 2>&1
  python -m reuse_accel.quality --reference artifacts/results/reference \
    --candidate "artifacts/results/hybrid-bf16-explicit-$mode" --perceptual \
    --output "artifacts/results/quality-bf16-explicit-$mode.json" \
    > "artifacts/logs/quality-bf16-explicit-$mode.log" 2>&1 || true
done
echo EXPLICIT_BF16_MATRIX_COMPLETE
