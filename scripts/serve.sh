#!/usr/bin/env bash
set -euo pipefail
exec tritonserver --model-repository=/workspace/triton \
    --http-address=0.0.0.0 --grpc-address=0.0.0.0 --metrics-address=0.0.0.0 \
    --strict-model-config=true --exit-on-error=true
