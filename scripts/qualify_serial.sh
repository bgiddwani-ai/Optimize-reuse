#!/usr/bin/env bash
# Matched high-concurrency follow-up: dispatch batch one instead of batching to 8.
set -euo pipefail
image=${REUSE_IMAGE:-reuse-opt:dev}
root=$(pwd)
read -r variant < artifacts/selected-variant.txt
cleanup() { docker stop reuse-server >/dev/null 2>&1 || true; }
trap cleanup EXIT
for backend in torch hybrid; do
  destination="artifacts/results/triton-$backend-bf16-batch1-c32"
  docker run -d --rm --gpus all --shm-size=2g --name reuse-server \
    -p 127.0.0.1:8000:8000 -v "$root:/workspace" \
    -e REUSE_BACKEND="$backend" -e REUSE_PRECISION=bf16 -e REUSE_MAX_BATCH=1 \
    -e REUSE_ENGINES="/workspace/artifacts/engines/$variant" \
    -e REUSE_CUDA_GRAPH=0 "$image" bash scripts/serve.sh >/dev/null
  ready=0
  for attempt in $(seq 1 90); do
    if curl -fsS http://127.0.0.1:8000/v2/models/reuse/ready >/dev/null; then ready=1; break; fi
    sleep 2
  done
  if [[ $ready != 1 ]]; then docker logs reuse-server; exit 3; fi
  docker run --rm --network host -v "$root:/workspace" "$image" \
    python -m reuse_accel.client_benchmark --manifest data/eval/serving.jsonl \
    --concurrency 32 --request-repeats 8 --backend "$backend" --precision bf16 \
    --output "$destination" > "artifacts/logs/triton-$backend-bf16-batch1-c32.log" 2>&1
  docker run --rm -v "$root:/workspace" "$image" python -m reuse_accel.quality \
    --reference artifacts/results/reference-serving --candidate "$destination" --perceptual \
    --output "artifacts/results/quality-triton-$backend-bf16-batch1-c32.json" \
    > "artifacts/logs/quality-triton-$backend-bf16-batch1-c32.log" 2>&1
  docker logs reuse-server > "artifacts/logs/server-$backend-bf16-batch1.log" 2>&1
  cleanup
done
echo SERIAL_DISPATCH_COMPLETE
