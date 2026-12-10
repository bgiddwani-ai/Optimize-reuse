#!/usr/bin/env bash
# Additional strictly constrained BF16 candidate, batch-one dispatch at C1/C32.
set -euo pipefail
image=${REUSE_IMAGE:-reuse-opt:dev}
root=$(pwd)
docker run --rm -v "$root:/workspace" "$image" python -c '
import json
q=json.load(open("artifacts/results/quality-bf16-strict-eager.json"))
assert q["passed"] and len(q["rows"]) == q["clean_reference_count"] == 72
'
cleanup() { docker stop reuse-server >/dev/null 2>&1 || true; }
trap cleanup EXIT
docker run -d --rm --gpus all --shm-size=2g --name reuse-server \
  -p 127.0.0.1:8000:8000 -v "$root:/workspace" \
  -e REUSE_BACKEND=hybrid -e REUSE_PRECISION=bf16 -e REUSE_MAX_BATCH=1 \
  -e REUSE_ENGINES=/workspace/artifacts/engines/bf16-strict -e REUSE_CUDA_GRAPH=0 \
  "$image" bash scripts/serve.sh >/dev/null
ready=0
for attempt in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:8000/v2/models/reuse/ready >/dev/null; then ready=1; break; fi
  sleep 2
done
if [[ $ready != 1 ]]; then docker logs reuse-server; exit 3; fi
for concurrency in 1 32; do
  name="triton-hybrid-bf16-strict-batch1-c$concurrency"
  docker run --rm --network host -v "$root:/workspace" "$image" \
    python -m reuse_accel.client_benchmark --manifest data/eval/serving.jsonl \
    --concurrency "$concurrency" --request-repeats 8 --backend hybrid --precision bf16 \
    --output "artifacts/results/$name" > "artifacts/logs/$name.log" 2>&1
  docker run --rm -v "$root:/workspace" "$image" python -m reuse_accel.quality \
    --reference artifacts/results/reference-serving --candidate "artifacts/results/$name" --perceptual \
    --output "artifacts/results/quality-$name.json" > "artifacts/logs/quality-$name.log" 2>&1
done
docker logs reuse-server > artifacts/logs/server-hybrid-bf16-strict-batch1.log 2>&1
echo STRICT_BF16_SERVING_COMPLETE
