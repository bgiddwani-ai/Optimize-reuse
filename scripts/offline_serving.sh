#!/usr/bin/env bash
# Same-GPU HTTP controls for the offline graph candidates; no external endpoint required.
set -euo pipefail
results=${1:-artifacts/serving-l40s}
reference=${2:-artifacts/offline-l40s/reference}
mkdir -p "$results"
export REUSE_ENGINES=${REUSE_ENGINES:-/workspace/artifacts/engines/bf16-offline}
export REUSE_MAX_BATCH=1
server_pid=
trap 'if [[ -n "$server_pid" ]]; then kill -INT "$server_pid" 2>/dev/null || true; wait "$server_pid" || true; fi' EXIT
python - "$reference" "$results" <<'PY'
import json,sys
from pathlib import Path
ref,out=map(Path,sys.argv[1:])
rows=list(map(json.loads,(ref/'requests.jsonl').read_text().splitlines()))
for duration in (1,5):
    selected=[r for r in rows if r['duration']==duration]
    folder=out/f'reference-d{duration}'
    folder.mkdir(exist_ok=True)
    (folder/'requests.jsonl').write_text(''.join(json.dumps({**r,'output':str((ref/r['output']).resolve())})+'\n' for r in selected))
    unique={r['id']:r for r in selected}
    # Absolute input paths are accepted by the manifest reader.
    keys=('id','noisy','clean','sample_rate','source','snr_db','degradation','language','source_license')
    (out/f'manifest-d{duration}.jsonl').write_text(''.join(json.dumps({k:r[k] for k in keys if k in r})+'\n' for r in unique.values()))
PY
for mode in fp32 bf16 bf16-audio hybrid-audio; do
  export REUSE_BACKEND=torch REUSE_PRECISION=bf16 REUSE_CUDA_GRAPH=0 REUSE_GRAPH_SCOPE=audio
  case "$mode" in
    fp32) export REUSE_PRECISION=fp32 ;;
    bf16) ;;
    bf16-audio) export REUSE_CUDA_GRAPH=1 ;;
    hybrid-audio) export REUSE_BACKEND=hybrid REUSE_CUDA_GRAPH=1 ;;
  esac
  bash scripts/serve.sh > "$results/server-$mode.log" 2>&1 &
  server_pid=$!
  python - <<'PY'
import time,urllib.request
for _ in range(180):
    try:
        with urllib.request.urlopen('http://localhost:8000/v2/models/reuse/ready',timeout=1) as response:
            if response.status==200: break
    except Exception: time.sleep(1)
else: raise RuntimeError('Triton readiness timeout')
PY
  for seconds in 1 5; do
    for concurrency in 1 32; do
      name="$mode-d$seconds-c$concurrency"
      graph_scope=none
      if [[ "$REUSE_CUDA_GRAPH" == 1 ]]; then graph_scope=audio; fi
      python -m reuse_accel.client_benchmark --manifest "$results/manifest-d$seconds.jsonl" \
        --backend "$REUSE_BACKEND" --precision "$REUSE_PRECISION" \
        --graph-scope "$graph_scope" \
        --concurrency "$concurrency" --repeat 3 --request-repeats 8 \
        --output "$results/$name" > "$results/$name.log" 2>&1
      python -m reuse_accel.quality --reference "$results/reference-d$seconds" \
        --candidate "$results/$name" --perceptual --output "$results/$name-quality.json" \
        > "$results/$name-quality.log" 2>&1
      echo "$name qualified"
    done
  done
  kill -INT "$server_pid"
  wait "$server_pid" || true
  server_pid=
done
