#!/usr/bin/env bash
set -euo pipefail
mkdir -p artifacts/logs artifacts/results
python -m reuse_accel.build --precision bf16 --explicit-half --force-convolutions \
  --output artifacts/engines/bf16-strict > artifacts/logs/build-bf16-strict.log 2>&1
for mode in eager; do
  flags=()
  if [[ $mode == graph ]]; then flags+=(--cuda-graph); fi
  python -m reuse_accel.benchmark --manifest data/eval/manifest.jsonl --backend hybrid --precision bf16 \
    --engines artifacts/engines/bf16-strict "${flags[@]}" \
    --output "artifacts/results/hybrid-bf16-strict-$mode" > "artifacts/logs/hybrid-bf16-strict-$mode.log" 2>&1
  python -m reuse_accel.quality --reference artifacts/results/reference \
    --candidate "artifacts/results/hybrid-bf16-strict-$mode" --perceptual \
    --output "artifacts/results/quality-bf16-strict-$mode.json" \
    > "artifacts/logs/quality-bf16-strict-$mode.log" 2>&1
done
echo STRICT_BF16_COMPLETE
