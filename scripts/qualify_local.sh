#!/usr/bin/env bash
set -euo pipefail
mkdir -p artifacts/results artifacts/logs
python scripts/inventory.py
python -m unittest discover -s tests -v
python scripts/prepare_eval.py --speakers 4 --rates 8000 16000 48000 --seconds 1 5 10 --snr-db 0 10
manifest=data/eval/manifest.jsonl
python -m reuse_accel.benchmark --manifest "$manifest" --output artifacts/results/reference \
  > artifacts/logs/reference.log 2>&1
for precision in bf16 fp16; do
  if ! python -m reuse_accel.benchmark --manifest "$manifest" --precision "$precision" \
    --output "artifacts/results/torch-$precision" > "artifacts/logs/torch-$precision.log" 2>&1; then
    printf '{"status":"rejected","stage":"eager_validation","precision":"%s"}\n' "$precision" \
      > "artifacts/results/torch-$precision/rejected.json"
    continue
  fi
  python -m reuse_accel.quality --reference artifacts/results/reference \
    --candidate "artifacts/results/torch-$precision" --perceptual \
    --output "artifacts/results/quality-torch-$precision.json" \
    > "artifacts/logs/quality-torch-$precision.log" 2>&1 || true
  python -m reuse_accel.build --precision "$precision" --output "artifacts/engines/$precision" \
    > "artifacts/logs/build-$precision.log" 2>&1
  for mode in eager graph; do
    flags=()
    if [[ $mode == graph ]]; then flags+=(--cuda-graph); fi
    python -m reuse_accel.benchmark --manifest "$manifest" --backend hybrid \
      --precision "$precision" --engines "artifacts/engines/$precision" "${flags[@]}" \
      --output "artifacts/results/hybrid-$precision-$mode" \
      > "artifacts/logs/hybrid-$precision-$mode.log" 2>&1
    # Failing numerical gates are evidence and must remain visible for selection.
    python -m reuse_accel.quality --reference artifacts/results/reference \
      --candidate "artifacts/results/hybrid-$precision-$mode" --perceptual \
      --output "artifacts/results/quality-$precision-$mode.json" \
      > "artifacts/logs/quality-$precision-$mode.log" 2>&1 || true
  done
done
echo LOCAL_MATRIX_COMPLETE
