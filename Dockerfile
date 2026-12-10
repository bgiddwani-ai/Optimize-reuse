ARG TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.03-py3
ARG TORCH_IMAGE=nvcr.io/nvidia/pytorch:25.03-py3
FROM ${TRITON_IMAGE} AS triton
FROM ${TORCH_IMAGE}
COPY --from=triton /opt/tritonserver /opt/tritonserver
ENV PATH="/opt/tritonserver/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/tritonserver/lib:${LD_LIBRARY_PATH}" \
    PYTHONUNBUFFERED=1 MAX_JOBS=2 OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends \
    libb64-0d libre2-10 libarchive13t64 libnuma1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY pyproject.toml ./
COPY reuse_accel ./reuse_accel
RUN python -m pip install --no-cache-dir 'packaging==24.2' 'ninja==1.11.1.3' \
    'transformers==4.49.0' 'causal-conv1d==1.5.0.post8' --no-build-isolation
RUN python -m pip install --no-cache-dir 'mamba-ssm==2.2.5' --no-build-isolation
RUN python -m pip install --no-cache-dir '.[build,client,quality]'
COPY triton ./triton
COPY scripts ./scripts
RUN python -c 'import torch, tensorrt, mamba_ssm, causal_conv1d; print(torch.__version__, tensorrt.__version__)' \
    && tritonserver --help >/dev/null
EXPOSE 8000 8001 8002
CMD ["bash"]
