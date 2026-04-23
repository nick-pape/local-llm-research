# llama.cpp CUDA server image for Qwen3.6-35B-A3B (GGUF)
#
# Requires GGUF file in hf_cache volume at: /cache/gguf/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf
# Download once: see README.md § GGUF download
#
# Uses the official ggml-org CUDA build — includes:
#   - CUDA 12.x runtime
#   - Flash attention (FA2)
#   - cuBLAS matrix ops
#   - Marlin/CUTLASS kernels for INT4 quant (not needed for GGUF but present)
#   - llama.cpp server with OpenAI-compatible API

FROM ghcr.io/ggml-org/llama.cpp:server-cuda

# Health check endpoint exposed by llama.cpp server
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD curl -sf http://localhost:8000/health || exit 1
