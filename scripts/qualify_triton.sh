#!/usr/bin/env bash
# Run on a Linux Docker host after local qualification, with an idle target GPU.
set -euo pipefail
image=${REUSE_IMAGE:-reuse-opt:dev}
root=$(pwd)
precision=${1:?Usage: qualify_triton.sh fp16_or_bf16}
if [[ -n ${REUSE_ENGINE_VARIANT:-} ]]; then
  engine_variant=$REUSE_ENGINE_VARIANT
elif [[ -f artifacts/selected-variant.txt ]]; then
  read -r engine_variant < artifacts/selected-variant.txt
else
  engine_variant=$precision
fi
case "$precision" in fp16|bf16) ;; *) exit 2;; esac
mkdir -p artifacts/logs
# GPU jobs run as container root; host-side log redirection needs host ownership.
docker run --rm -v "$root:/workspace" "$image" \
  chown -R "$(id -u):$(id -g)" /workspace/artifacts/logs
# Prepare a fixed-shape load set and its exact local FP32 reference subset.
docker run --rm -i -v "$root:/workspace" "$image" python - "$engine_variant" <<'PY'
import json
from pathlib import Path
import shutil
import sys
quality=json.loads(Path(f'artifacts/results/quality-{sys.argv[1]}-eager.json').read_text())
if not quality['passed'] or quality['clean_reference_count'] == 0:
    raise ValueError('Selected candidate has not passed the clean-reference qualification gate')
shutil.copy2('artifacts/selection.json', 'artifacts/triton_matrix_selection.json')
p=Path('data/eval/manifest.jsonl')
rows=[json.loads(s) for s in p.read_text().splitlines()]
rows=[r for r in rows if '-16000-5s-' in r['id']]
if not rows: raise ValueError('No 16 kHz, 5 second load examples')
(p.parent/'serving.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
ids={r['id'] for r in rows}
out=Path('artifacts/results/reference-serving');out.mkdir(exist_ok=True)
refs=[json.loads(s) for s in Path('artifacts/results/reference/requests.jsonl').read_text().splitlines()]
for r in refs: r['output']='../reference/'+r['output']
(out/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in refs if r['id'] in ids))
PY
cleanup() { docker stop reuse-server >/dev/null 2>&1 || true; }
trap cleanup EXIT
for mode in torch-fp32 "torch-$precision" "hybrid-$precision"; do
  backend=${mode%-*}
  dtype=${mode##*-}
  docker run -d --rm --gpus all --shm-size=2g --name reuse-server \
    -p 127.0.0.1:8000:8000 -v "$root:/workspace" \
    -e REUSE_BACKEND="$backend" -e REUSE_PRECISION="$dtype" \
    -e REUSE_ENGINES="/workspace/artifacts/engines/$engine_variant" \
    -e REUSE_CUDA_GRAPH=0 "$image" bash scripts/serve.sh >/dev/null
  ready=0
  for attempt in $(seq 1 90); do
    if curl -fsS http://127.0.0.1:8000/v2/models/reuse/ready >/dev/null; then ready=1; break; fi
    sleep 2
  done
  if [[ $ready != 1 ]]; then docker logs reuse-server; exit 3; fi
  for concurrency in 1 4 8 16 32; do
    destination="artifacts/results/triton-$mode-c$concurrency"
    docker run --rm --network host -v "$root:/workspace" "$image" \
      python -m reuse_accel.client_benchmark --manifest data/eval/serving.jsonl \
      --concurrency "$concurrency" --request-repeats 8 --backend "$backend" \
      --precision "$dtype" --output "$destination" \
      > "artifacts/logs/triton-$mode-c$concurrency.log" 2>&1
    docker run --rm -v "$root:/workspace" "$image" python -m reuse_accel.quality \
      --reference artifacts/results/reference-serving --candidate "$destination" --perceptual \
      --output "artifacts/results/quality-triton-$mode-c$concurrency.json" \
      > "artifacts/logs/quality-triton-$mode-c$concurrency.log" 2>&1 || true
  done
  docker logs reuse-server > "artifacts/logs/server-$mode.log" 2>&1
  cleanup
done
docker run --rm -v "$root:/workspace" "$image" python -m reuse_accel.verify
echo TRITON_MATRIX_COMPLETE
