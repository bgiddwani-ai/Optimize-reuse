#!/usr/bin/env bash
set -euo pipefail
export REUSE_BACKEND=${REUSE_BACKEND:-torch}
export REUSE_ENGINES=${REUSE_ENGINES:-/workspace/artifacts/engines/bf16-offline}
repository=/workspace/triton
case ${REUSE_MAX_BATCH:-8} in
  8) ;;
  1)
    repository=$(mktemp -d)
    mkdir -p "$repository/reuse"
    ln -s /workspace/triton/reuse/1 "$repository/reuse/1"
    sed -e 's/max_batch_size: 8/max_batch_size: 1/' -e '/^dynamic_batching /d' \
      /workspace/triton/reuse/config.pbtxt > "$repository/reuse/config.pbtxt"
    ;;
  *) echo 'REUSE_MAX_BATCH must be 1 or 8' >&2; exit 2 ;;
esac
exec tritonserver --model-repository="$repository" \
    --http-address=0.0.0.0 --grpc-address=0.0.0.0 --metrics-address=0.0.0.0 \
    --strict-model-config=true --exit-on-error=true
