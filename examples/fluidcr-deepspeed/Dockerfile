# DeepSpeed on top of kernel-pytorch-gpu:3.2.3-cu128 (torch 2.10.0+cu128,
# sm_70 + sm_120, runs on both V100 and RTX 5090 nodes).
#
# The base image has no nvcc, so the DeepSpeed CUDA ops are compiled in a
# CUDA devel stage that bind-mounts the base image's /opt/conda (same Python
# and torch, nothing re-downloaded) and shipped as a wheel. Prebuilding for
# both archs matters for cross-node restore: a JIT build only targets the GPU
# of the node it ran on.

ARG BASE_IMAGE=192.168.40.246:30080/anhvt/kernel-pytorch-gpu:3.2.3-cu128

FROM ${BASE_IMAGE} AS base

FROM nvidia/cuda:12.8.1-devel-ubuntu22.04 AS build

ARG DEEPSPEED_VERSION=0.19.9

RUN apt-get update && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

# CPU ops (cpu_adam, ...) are left to JIT on first use; async_io is skipped
# because the runtime image has no libaio. No GPU is visible during the
# build, so the accelerator must be forced or DeepSpeed falls back to cpu.
ENV PATH=/opt/conda/bin:$PATH \
    DS_ACCELERATOR=cuda \
    TORCH_CUDA_ARCH_LIST="7.0;12.0"
RUN --mount=type=bind,from=base,source=/opt/conda,target=/opt/conda,rw \
    pip install --no-cache-dir ninja py-cpuinfo \
    && DS_BUILD_OPS=0 \
       DS_BUILD_FUSED_ADAM=1 \
       DS_BUILD_FUSED_LAMB=1 \
       DS_BUILD_FUSED_LION=1 \
       DS_BUILD_TRANSFORMER=1 \
       DS_BUILD_STOCHASTIC_TRANSFORMER=1 \
       DS_BUILD_QUANTIZER=1 \
       DS_BUILD_RANDOM_LTD=1 \
       MAX_JOBS=20 \
       pip wheel --no-cache-dir deepspeed==${DEEPSPEED_VERSION} --no-deps --no-build-isolation -w /wheels


FROM base

# Constraints keep pip from replacing the base image's torch and numpy.
RUN --mount=type=bind,from=build,source=/wheels,target=/tmp/wheels \
    python -c 'import torch, numpy; print(f"torch=={torch.__version__}\nnumpy=={numpy.__version__}")' > /tmp/constraints.txt \
    && pip install --no-cache-dir -c /tmp/constraints.txt /tmp/wheels/deepspeed-*.whl \
    && rm -f /tmp/constraints.txt \
    && python -c "import deepspeed, torch; print(deepspeed.__version__, torch.__version__, torch._C._cuda_getArchFlags())"
