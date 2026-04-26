# llama.cpp + FATE expert caching — CUDA server image
#
# Builds from source: github.com/nick-pape/llama-moe-cache (fork with WSL2 fixes)
# FATE adds a GPU-resident expert cache with predictive prefetching for MoE models.
#
# WSL2 fixes applied (wsl2-staging-pool branch):
#   - cudaHostRegisterReadOnly flag for read-only mmap'd GGUF data
#   - 48-buffer cudaMallocHost staging pool (round-robin, no race condition)
#   - Adaptive: direct pinned DMA when available, staging pool fallback
#
# Why FATE works well for Qwen3.6-35B-A3B (256 experts, 8 active):
#   - Expert tensors are small (~1.5 MB each, high sparsity 3.125%)
#   - Working set ~500-650 MB << pool 5 GB → near-zero inter-token churn
#   - >95% cache hit rate → D2D GPU copies at 500 GB/s vs PCIe H2D at 22 GB/s
#   - Expected ~1.5-2x generation speedup over vanilla offloading
#
# --no-mmap is NOT required with the staging pool fix.
#
# Target GPU: RTX 3090 (SM 8.6 Ampere)

# ── Build stage ──────────────────────────────────────────────────────────────
FROM nvidia/cuda:12.6.3-devel-ubuntu22.04 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    cmake \
    ninja-build \
    build-essential \
    libcurl4-openssl-dev \
    ca-certificates \
    python3 \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /build

RUN git clone --depth=1 --branch wsl2-staging-pool \
    https://github.com/nick-pape/llama-moe-cache.git .

# WSL2 fixes are in the branch — no patching needed.
# patch-fate.py kept in repo as documentation of the original Bug 1 fix.

# libcuda.so.1 is not present at build time (no GPU driver in the builder).
# -DGGML_CUDA_NO_VMM=ON disables CUDA Virtual Memory Management (cuMemCreate etc.)
# which requires driver symbols unavailable during build. Uses cudaMalloc instead —
# negligible performance difference for inference workloads.
RUN cmake -B build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DGGML_CUDA_NO_VMM=ON \
      -DLLAMA_CURL=ON \
      -DGGML_CUDA_F16=ON \
      -DLLAMA_BUILD_SERVER=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
  && cmake --build build --target llama-server -j$(nproc)

# ── Runtime stage ─────────────────────────────────────────────────────────────
FROM nvidia/cuda:12.6.3-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    libcurl4 \
    libgomp1 \
    curl \
  && rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/build/bin/llama-server /usr/local/bin/llama-server
COPY --from=builder /build/build/bin/lib*.so* /usr/local/lib/
RUN ldconfig

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
  CMD curl -sf http://localhost:8000/health || exit 1

ENTRYPOINT ["/usr/local/bin/llama-server"]
