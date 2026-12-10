ARG TRITON_IMAGE=nvcr.io/nvidia/tritonserver:25.03-py3@sha256:517c069d37327883715bb548e5db52ebd5bead0faffb9add3f2eb8aa2b81a047
ARG TORCH_IMAGE=nvcr.io/nvidia/pytorch:25.03-py3@sha256:64887d431df52013f766878a546fad94716cbe0b39d991c3ea5c63a1a7d14c61
FROM ${TRITON_IMAGE} AS triton
FROM ${TORCH_IMAGE}
COPY --from=triton /opt/tritonserver/bin /opt/tritonserver/bin
COPY --from=triton /opt/tritonserver/lib /opt/tritonserver/lib
COPY --from=triton /opt/tritonserver/backends/python /opt/tritonserver/backends/python
COPY --from=triton /opt/tritonserver/LICENSE /opt/tritonserver/LICENSE
COPY --from=triton /usr/lib/x86_64-linux-gnu/libdcgm.so.3.3.6 /usr/lib/x86_64-linux-gnu/libdcgm.so.3
ENV PATH="/opt/tritonserver/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/tritonserver/lib:${LD_LIBRARY_PATH}" \
    PYTHONUNBUFFERED=1 MAX_JOBS=2 OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends \
    libb64-0d libre2-10 libarchive13t64 libnuma1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY pyproject.toml ./
COPY reuse_accel ./reuse_accel
RUN python -m pip install --no-cache-dir 'packaging==23.2' 'ninja==1.11.1.3' \
    'transformers==4.49.0'
# Keep the image's matched PyTorch/pytorch-triton pair; upstream dependency
# resolution would otherwise install a second, unrelated Triton compiler wheel.
RUN python -m pip install --no-cache-dir 'causal-conv1d==1.5.2' --no-build-isolation --no-deps
RUN python -m pip install --no-cache-dir 'mamba-ssm==2.2.5' --no-build-isolation --no-deps
RUN python -m pip install --no-cache-dir '.[build,client,quality]'
COPY triton ./triton
COPY scripts ./scripts
RUN python -c 'import torch, tensorrt; print(torch.__version__, tensorrt.__version__)' \
    && ldd /opt/tritonserver/bin/tritonserver > /tmp/triton-libraries.txt \
    && ! grep -q 'not found' /tmp/triton-libraries.txt \
    && rm /tmp/triton-libraries.txt
EXPOSE 8000 8001 8002
CMD ["bash"]
