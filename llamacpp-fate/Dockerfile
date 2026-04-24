# llama.cpp + FATE expert caching — CUDA server image
#
# Builds from source: github.com/ongunm/llama-moe-cache (llama.cpp fork)
# FATE adds a GPU-resident expert cache with predictive prefetching for MoE models.
#
# Why FATE works well for Qwen3.6-35B-A3B (Qwen3 MoE, 128 experts, 8 active):
#   - Expert tensors are small (~1 MB each, high sparsity 6.25%)
#   - Working set ~600 MB << pool 6 GB → near-zero inter-token churn
#   - 99.5% cache hit rate → D2D GPU copies at 500 GB/s vs PCIe H2D at 25 GB/s
#   - Expected ~2x generation speedup over vanilla offloading
#
# --no-mmap is required: enables cudaHostRegister on expert pages,
# eliminating the staging memcpy bottleneck (10 GB/s → 25 GB/s).
# User has 128 GB RAM so preloading the 20 GB GGUF is fine.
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

RUN git clone --depth=1 https://github.com/ongunm/llama-moe-cache.git .

# Fix staging-buffer race condition in FATE prefetch (WSL2/Docker-specific).
# See patch-fate.py for full explanation.
COPY patch-fate.py /build/patch-fate.py
RUN python3 /build/patch-fate.py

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
