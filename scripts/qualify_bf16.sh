#!/usr/bin/env bash
set -euo pipefail
manifest=${1:-data/eval/manifest.jsonl}
mkdir -p artifacts/results artifacts/logs
test -f artifacts/results/reference/summary.json
python -m reuse_accel.benchmark --manifest "$manifest" --precision bf16 \
  --output artifacts/results/torch-bf16 > artifacts/logs/torch-bf16.log 2>&1
python -m reuse_accel.quality --reference artifacts/results/reference \
  --candidate artifacts/results/torch-bf16 --perceptual \
  --output artifacts/results/quality-torch-bf16.json > artifacts/logs/quality-torch-bf16.log 2>&1 || true
python -m reuse_accel.build --precision bf16 --output artifacts/engines/bf16 \
  > artifacts/logs/build-bf16.log 2>&1
for mode in eager graph; do
  flags=()
  if [[ $mode == graph ]]; then flags+=(--cuda-graph); fi
  python -m reuse_accel.benchmark --manifest "$manifest" --backend hybrid --precision bf16 \
    --engines artifacts/engines/bf16 "${flags[@]}" \
    --output "artifacts/results/hybrid-bf16-$mode" > "artifacts/logs/hybrid-bf16-$mode.log" 2>&1
  python -m reuse_accel.quality --reference artifacts/results/reference \
    --candidate "artifacts/results/hybrid-bf16-$mode" --perceptual \
    --output "artifacts/results/quality-bf16-$mode.json" > "artifacts/logs/quality-bf16-$mode.log" 2>&1 || true
done
echo BF16_MATRIX_COMPLETE
