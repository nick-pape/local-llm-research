# KTransformers Setup: Qwen3.6-35B-A3B on RTX 3090

> **Status:** EXPERIMENTAL — untested, based on research as of 2026-04-25
> **Goal:** Beat our current 19 tok/s (llama.cpp) baseline, targeting 25-35 tok/s
> **Risk level:** HIGH — multiple unknowns around DeltaNet/Mamba2 hybrid layer support

## Table of Contents

- [Context & Motivation](#context--motivation)
- [Architecture Overview](#architecture-overview)
- [Prerequisites](#prerequisites)
- [Model Preparation](#model-preparation)
- [Docker Setup](#docker-setup)
- [Configuration](#configuration)
- [Running](#running)
- [Benchmarking](#benchmarking)
- [Troubleshooting](#troubleshooting)
- [Rollback Plan](#rollback-plan)

---

## Context & Motivation

### Current Baseline

| Setting | Value |
|---------|-------|
| **Model** | Qwen3.6-35B-A3B APEX I-Balanced GGUF |
| **Backend** | llama.cpp (vanilla, no expert caching) |
| **Speed** | ~19 tok/s decode |
| **GPU** | RTX 3090 24GB (PCIe 3.0 x16) |
| **RAM** | 128GB DDR4 |
| **OS** | Windows 11 + Docker Desktop + WSL2 |
| **NVIDIA Driver** | 591.86 |
| **WSL2 Kernel** | 5.15.167.4-microsoft-standard-WSL2+ (custom) |

### Why KTransformers?

KTransformers uses **heterogeneous CPU-GPU expert placement** — "hot" experts stay on GPU,
"cold" experts run on CPU with AMX/AVX-optimized kernels. For MoE models with many experts
but few active per token (Qwen3.6: 256 experts, 8 active), this architecture can dramatically
reduce GPU memory pressure while keeping decode fast.

The project has shown strong results on similar MoE models (DeepSeek-R1, Qwen3-30B-A3B,
Kimi-K2) and integrates with SGLang for production-grade serving with OpenAI-compatible API.

### The Bet

- With 128GB RAM + 24GB VRAM, we can keep shared layers + hot experts on GPU and offload
  the bulk of MoE expert weights to CPU
- CPU-side INT4/INT8 quantized expert inference (via LLAMAFILE or AVX2 backend) may be faster
  than llama.cpp's GPU-only approach for this architecture
- Target: **25-35 tok/s** decode (1.3x-1.8x improvement)

### Key Risk

**Qwen3.6-35B-A3B is a hybrid architecture** — DeltaNet + Mamba2 + sliding window attention + full attention.
KTransformers' `qwen3.5` branch was built for Qwen3.5 (400B, pure MoE with standard attention).
The DeltaNet and Mamba2 layers may not be supported. **This is the primary blocker to evaluate first.**

---

## Architecture Overview

### Qwen3.6-35B-A3B Model Architecture

```
qwen35moe architecture (internal HF model type)
├── 40 layers
├── 256 routed experts per MoE layer
├── 8 active experts per token
├── Hybrid layer types:
│   ├── DeltaNet layers (linear attention variant)
│   ├── Mamba2 layers (state-space model)
│   ├── Sliding window attention layers
│   └── Full attention layers
├── Shared experts (always active)
└── ~35B total params, ~3B active per token
```

### KTransformers Architecture (kt-kernel + SGLang)

```
SGLang Server (OpenAI-compatible API)
├── GPU: attention layers + shared experts + hot routed experts
├── CPU: cold routed experts (LLAMAFILE/AVX2/AMX backend)
├── kt-kernel: CPU-side MoE kernels (AVX2/AVX512/AMX optimized)
└── Dynamic expert scheduling (optional)
```

### How They (Might) Fit Together

```
                    ┌─────────────────────────┐
                    │     SGLang Server        │
                    │   (OpenAI-compat API)    │
                    └────────┬────────────────┘
                             │
              ┌──────────────┴──────────────┐
              │                              │
     ┌────────▼────────┐          ┌─────────▼─────────┐
     │   RTX 3090       │          │   CPU (128GB RAM)  │
     │   24GB VRAM      │          │   AVX2 backend     │
     │                  │          │                     │
     │ • Attention      │          │ • Cold experts      │
     │ • Shared experts │          │   (Q4_K_M GGUF)    │
     │ • Hot experts    │          │ • kt-kernel         │
     │   (N on GPU)     │          │   LLAMAFILE backend │
     │ • DeltaNet? ⚠️   │          │                     │
     │ • Mamba2?  ⚠️    │          │                     │
     └─────────────────┘          └─────────────────────┘
```

---

## Prerequisites

### Hardware Confirmed

- [x] NVIDIA RTX 3090 24GB (Ampere, SM 8.6 — supported by kt-kernel-cuda)
- [x] 128GB system RAM (exceeds minimum for 35B model)
- [x] PCIe 3.0 x16 (~16 GB/s bandwidth — adequate for expert transfer)
- [x] x86-64 CPU with AVX2 (AMD Ryzen 9 5900X — Zen 3, no AVX-512, no AMX)

### Software Required

| Component | Required Version | Notes |
|-----------|-----------------|-------|
| **Docker Desktop** | Latest with WSL2 backend | Already installed |
| **NVIDIA Container Toolkit** | Latest | For `--gpus all` in Docker |
| **NVIDIA Driver** | 591.86 (current) | CUDA 12.x compatible ✅ |
| **WSL2** | Custom kernel 5.15.167.4+ | Already configured |
| **Git** | Any recent | For cloning repos |
| **~50GB disk** | For Docker image + model | Image ~15-20GB, model weights vary |

### Pre-flight Checks (Run These First)

```powershell
# 1. Verify Docker Desktop is running with WSL2 backend
docker info | Select-String "Server Version"

# 2. Verify GPU passthrough works in Docker
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi

# 3. Check GPU compute capability (need 8.0+)
# Should show RTX 3090, CUDA 12.x
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv

# 4. Check available RAM from WSL2
wsl -e free -h
# Should show ~120GB+ available (WSL2 .wslconfig may limit this)
```

### WSL2 Memory Configuration

Ensure WSL2 can access enough RAM. Check/create `%USERPROFILE%\.wslconfig`:

```ini
[wsl2]
memory=120GB
swap=0
processors=16
```

Restart WSL2 after changes:
```powershell
wsl --shutdown
# Then reopen Docker Desktop
```

---

## Model Preparation

### Understanding Format Requirements

KTransformers supports two CPU weight backends relevant to us:

| Backend | Weight Format | CPU Requirement | Our Setup |
|---------|--------------|-----------------|-----------|
| **LLAMAFILE** | GGUF (Q4_K_M, Q5_K, etc.) | AVX2+ | ✅ Compatible |
| **AMX INT4/INT8** | Converted SafeTensors | Intel AMX (Sapphire Rapids+) | ❌ Likely no AMX |
| **BF16 / FP8** | Native precision | AVX512 BF16 | ⚠️ Check CPU flags |

**For our setup: LLAMAFILE backend with GGUF weights is the path.**

> ⚠️ **Important:** KTransformers needs BOTH GPU-side weights (original HF safetensors for
> SGLang to load attention/shared layers onto GPU) AND CPU-side weights (GGUF for the expert
> MoE layers on CPU). These are separate directories.

### Step 1: Check CPU Capabilities

```bash
# Inside WSL2 or Docker container:
cat /proc/cpuinfo | grep -o 'avx2\|avx512f\|avx512bw\|amx_tile\|amx_int8' | sort -u
```

This determines which kt-kernel backend to use:
- `avx2` only → LLAMAFILE backend (our most likely path)
- `avx512f` + `avx512bw` → Can also use RAWINT4 with software fallbacks
- `amx_tile` → Full AMX backend available (Intel 4th gen Xeon only)

### Step 2: Obtain GPU-Side Weights (HuggingFace SafeTensors)

```bash
# Create model directory (inside WSL2/Docker)
mkdir -p /models/qwen3.6-35b-a3b-hf

# Download the original HF model (for SGLang GPU layers)
# NOTE: Replace with actual Qwen3.6 repo path when available
pip install huggingface-hub
huggingface-cli download Qwen/Qwen3.6-35B-A3B \
  --local-dir /models/qwen3.6-35b-a3b-hf
```

> ⚠️ **UNCERTAINTY:** The exact HuggingFace repo name for Qwen3.6-35B-A3B may differ.
> Check https://huggingface.co/Qwen for the correct model ID.

### Step 3: Obtain CPU-Side Weights (GGUF)

**Option A: Use our existing APEX GGUF (may work directly)**

```bash
# If our APEX I-Balanced GGUF is already on disk:
# Mount it at /models/qwen3.6-35b-a3b-gguf/ in the container
# The LLAMAFILE backend reads GGUF directly
```

> ⚠️ **UNCERTAINTY:** APEX GGUF files may use a custom quantization scheme not recognized
> by kt-kernel's GGUF loader. Supported formats are: `Q4_K_M`, `Q4_K`, `Q5_K`, `Q6_K`,
> `Q8_0`, `IQ1_S`, etc. If APEX format fails, download a standard GGUF:

**Option B: Download standard GGUF (fallback)**

```bash
# Download a standard Q4_K_M GGUF if APEX format doesn't work
huggingface-cli download Qwen/Qwen3.6-35B-A3B-GGUF \
  Qwen3.6-35B-A3B-Q4_K_M.gguf \
  --local-dir /models/qwen3.6-35b-a3b-gguf
```

### Step 4: Verify Model Type Compatibility

**This is the critical compatibility check.** Before investing time in Docker setup:

```python
# Quick script to check if ktransformers recognizes the model architecture
# Run inside a container or virtualenv with transformers installed
from transformers import AutoConfig

config = AutoConfig.from_pretrained("/models/qwen3.6-35b-a3b-hf", trust_remote_code=True)
print(f"Model type: {config.model_type}")
print(f"Architecture: {config.architectures}")
print(f"Num experts: {getattr(config, 'num_experts', 'N/A')}")
print(f"Num active experts: {getattr(config, 'num_experts_per_tok', 'N/A')}")
print(f"Num hidden layers: {config.num_hidden_layers}")

# Check for hybrid layer indicators
for attr in ['layer_types', 'attention_type', 'ssm_type', 'deltanet', 'mamba']:
    val = getattr(config, attr, None)
    if val is not None:
        print(f"{attr}: {val}")
```

**Expected model_type:** `qwen3_5_moe` or `qwen35moe`
**KTransformers internal mapping:** `Qwen3_5Moe` (per the qwen3.5 branch)

If the model_type doesn't match what ktransformers expects, this experiment stops here.

---

## Docker Setup

### Strategy: Build from Source on qwen3.5 Branch

The official Docker image (`kvcache/ktransformers:v0.5.3-cu128`) is built from `main` and
may not include Qwen3.5 MoE support. We need to build from the `qwen3.5` branch.

### Option A: Pre-built Docker Image (Try First)

```powershell
# Check if a pre-built image works with our model
docker pull kvcache/ktransformers:v0.5.3-cu128

# Or check for latest tags:
# https://hub.docker.com/r/kvcache/ktransformers/tags
```

> If the pre-built image already supports `Qwen3_5Moe` model type, skip to [Running](#running).
> Most likely, we need Option B.

### Option B: Build Custom Docker Image from qwen3.5 Branch

Create a lightweight Dockerfile that builds kt-kernel + SGLang from the qwen3.5 branch.
The official Dockerfile is heavy (DeepEP, multi-GPU, SFT) — we don't need all that.

**Save as `Dockerfile.ktransformers-qwen36`:**

```dockerfile
# Dockerfile.ktransformers-qwen36
# Minimal ktransformers build for Qwen3.6-35B-A3B on single GPU
#
# Build: docker build -f Dockerfile.ktransformers-qwen36 -t ktransformers-qwen36:latest .
# Run:   See docker-compose.yml or docker run commands below

ARG CUDA_VERSION=12.8.1
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git git-lfs curl wget \
    python3 python3-pip python3-dev python3-venv \
    libhwloc-dev pkg-config numactl libnuma-dev \
    ninja-build patchelf ccache \
    && rm -rf /var/lib/apt/lists/*

# Python setup
RUN python3 -m pip install --upgrade pip setuptools wheel

# Clone ktransformers (qwen3.5 branch)
WORKDIR /workspace
RUN git clone --depth 1 --branch qwen3.5 --recurse-submodules \
    https://github.com/kvcache-ai/ktransformers.git

# Install kt-kernel
WORKDIR /workspace/ktransformers/kt-kernel
RUN pip install -r requirements.txt
RUN ./install.sh build

# Install SGLang from ktransformers' pinned fork
WORKDIR /workspace/ktransformers
RUN pip install -e "third_party/sglang/python[all]" \
    --extra-index-url https://download.pytorch.org/whl/cu128

# Install kt-kernel CUDA extension
RUN pip install kt-kernel-cuda || echo "WARN: kt-kernel-cuda failed, continuing..."

# Install cudnn (sometimes needed)
RUN pip install nvidia-cudnn-cu12==9.16.0.29 || true

# Install huggingface-cli for model downloads
RUN pip install huggingface-hub transformers accelerate

WORKDIR /workspace
EXPOSE 30000

CMD ["/bin/bash"]
```

### Build the Image

```powershell
# Save the Dockerfile above, then build
# This will take 20-40 minutes on first build

cd C:\Users\nickp\src\vllm-configs

docker build `
  -f Dockerfile.ktransformers-qwen36 `
  -t ktransformers-qwen36:latest `
  .
```

> **Build time estimate:** 20-40 minutes (compiling kt-kernel C++ code + installing PyTorch)
>
> **Disk space:** ~15-20GB for the image

### docker-compose.yml

```yaml
# docker-compose.yml for ktransformers Qwen3.6 testing
version: "3.8"

services:
  ktransformers:
    image: ktransformers-qwen36:latest
    container_name: ktransformers-qwen36
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
      - NVIDIA_DRIVER_CAPABILITIES=compute,utility
      # Force AVX2 backend if auto-detection fails
      # - KT_KERNEL_CPU_VARIANT=avx2
      # Debug: see which CPU variant is loaded
      - KT_KERNEL_DEBUG=1
    volumes:
      # Mount model directories (adjust Windows paths)
      - /mnt/c/Users/nickp/models/qwen3.6-35b-a3b-hf:/models/hf:ro
      - /mnt/c/Users/nickp/models/qwen3.6-35b-a3b-gguf:/models/gguf:ro
      # Optional: mount HF cache to avoid re-downloads
      - /mnt/c/Users/nickp/.cache/huggingface:/root/.cache/huggingface:ro
    ports:
      - "30000:30000"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
        limits:
          memory: 120g
    shm_size: "16g"
    # Keep container running for interactive use
    stdin_open: true
    tty: true
    command: /bin/bash
```

---

## Configuration

### Key Parameters for RTX 3090 + 128GB RAM

#### CPU Thread Configuration

```bash
# Check CPU info inside the container
lscpu | grep -E "^CPU\(s\)|Thread|Socket|NUMA"
nproc  # total logical cores available in container
```

**For WSL2, typical values:**
- `--kt-cpuinfer`: Set to physical cores available to WSL2 (check `.wslconfig`)
  - If `processors=16` in .wslconfig → use `--kt-cpuinfer 16`
  - If unset, WSL2 uses all host cores → use `--kt-cpuinfer <physical_cores>`
- `--kt-threadpool-count`: Usually `1` for WSL2 (single NUMA node emulated)

#### GPU Expert Count

With 24GB VRAM on RTX 3090, we need to balance:
- Attention layers + KV cache (varies by context length)
- Shared expert weights (always on GPU)
- Hot routed expert weights (`--kt-num-gpu-experts N`)

**Starting recommendation for 35B model with 256 experts:**

```
--kt-num-gpu-experts 4     # Conservative: start small, leave room for KV cache
--mem-fraction-static 0.85  # Leave 15% headroom for dynamic allocations
--max-total-tokens 8192     # Limit context to save VRAM
--chunked-prefill-size 2048 # Smaller chunks for 24GB
```

> Increase `--kt-num-gpu-experts` incrementally (4 → 8 → 16 → 32) until you hit OOM.
> More GPU experts = faster decode (fewer CPU round-trips) but more VRAM.

### Complete Parameter Reference

| Parameter | Suggested Value | Rationale |
|-----------|----------------|-----------|
| `--model` | `/models/hf` | Path to HF safetensors (GPU layers) |
| `--kt-weight-path` | `/models/gguf` | Path to GGUF (CPU experts) |
| `--kt-method` | `LLAMAFILE` | AVX2-compatible backend for GGUF |
| `--kt-cpuinfer` | `16` | Physical cores in WSL2 (adjust per .wslconfig) |
| `--kt-threadpool-count` | `1` | Single NUMA in WSL2 |
| `--kt-num-gpu-experts` | `4` | Start conservative, increase if VRAM allows |
| `--mem-fraction-static` | `0.85` | 24GB × 0.85 = ~20GB for model + KV |
| `--max-total-tokens` | `8192` | Context length limit to save VRAM |
| `--max-running-requests` | `1` | Single user, maximize per-request speed |
| `--chunked-prefill-size` | `2048` | Smaller chunks for limited VRAM |
| `--host` | `0.0.0.0` | Accessible from host via port mapping |
| `--port` | `30000` | Default SGLang port |
| `--trust-remote-code` | (flag) | Required for Qwen models |
| `--attention-backend` | `triton` | More compatible than flashinfer for some archs |
| `--disable-shared-experts-fusion` | (flag) | Recommended for MoE models per docs |
| `--served-model-name` | `qwen3.6` | For API requests |
| `--tensor-parallel-size` | `1` | Single GPU |

---

## Running

### Step 1: Compatibility Check (Do This First!)

Before running the full server, verify model compatibility:

```powershell
# Start container interactively
docker compose up -d
docker exec -it ktransformers-qwen36 bash
```

Inside the container:

```bash
# Check CPU features
cat /proc/cpuinfo | grep -m1 "model name"
cat /proc/cpuinfo | grep -o 'avx2\|avx512f\|avx512bw\|amx_tile' | sort -u

# Check kt-kernel installation
python3 -c "import kt_kernel; print(f'CPU variant: {kt_kernel.__cpu_variant__}')"

# Check if model architecture is recognized
python3 -c "
from transformers import AutoConfig
config = AutoConfig.from_pretrained('/models/hf', trust_remote_code=True)
print(f'Model type: {config.model_type}')
print(f'Architectures: {config.architectures}')
"
```

**If model_type is NOT recognized by ktransformers, STOP HERE.** See [Troubleshooting](#troubleshooting).

### Step 2: Launch the Server

**Option A: Using docker compose (recommended)**

Update the `command` in docker-compose.yml:

```yaml
    command: >
      python3 -m sglang.launch_server
        --host 0.0.0.0
        --port 30000
        --model /models/hf
        --kt-weight-path /models/gguf
        --kt-method LLAMAFILE
        --kt-cpuinfer 16
        --kt-threadpool-count 1
        --kt-num-gpu-experts 4
        --attention-backend triton
        --trust-remote-code
        --mem-fraction-static 0.85
        --max-total-tokens 8192
        --max-running-requests 1
        --chunked-prefill-size 2048
        --served-model-name qwen3.6
        --tensor-parallel-size 1
        --disable-shared-experts-fusion
```

Then:

```powershell
docker compose up
# Watch logs for errors. Server ready when you see:
# "INFO: Application startup complete."
# "INFO: Uvicorn running on http://0.0.0.0:30000"
```

**Option B: Docker run (one-liner)**

```powershell
docker run --rm -it `
  --gpus all `
  --shm-size 16g `
  -v /mnt/c/Users/nickp/models/qwen3.6-35b-a3b-hf:/models/hf:ro `
  -v /mnt/c/Users/nickp/models/qwen3.6-35b-a3b-gguf:/models/gguf:ro `
  -p 30000:30000 `
  -e KT_KERNEL_DEBUG=1 `
  ktransformers-qwen36:latest `
  python3 -m sglang.launch_server `
    --host 0.0.0.0 --port 30000 `
    --model /models/hf `
    --kt-weight-path /models/gguf `
    --kt-method LLAMAFILE `
    --kt-cpuinfer 16 --kt-threadpool-count 1 `
    --kt-num-gpu-experts 4 `
    --attention-backend triton `
    --trust-remote-code `
    --mem-fraction-static 0.85 `
    --max-total-tokens 8192 `
    --max-running-requests 1 `
    --chunked-prefill-size 2048 `
    --served-model-name qwen3.6 `
    --tensor-parallel-size 1 `
    --disable-shared-experts-fusion
```

**Option C: Interactive (inside container)**

```bash
# Already in container from Step 1
python3 -m sglang.launch_server \
  --host 0.0.0.0 \
  --port 30000 \
  --model /models/hf \
  --kt-weight-path /models/gguf \
  --kt-method LLAMAFILE \
  --kt-cpuinfer 16 \
  --kt-threadpool-count 1 \
  --kt-num-gpu-experts 4 \
  --attention-backend triton \
  --trust-remote-code \
  --mem-fraction-static 0.85 \
  --max-total-tokens 8192 \
  --max-running-requests 1 \
  --chunked-prefill-size 2048 \
  --served-model-name qwen3.6 \
  --tensor-parallel-size 1 \
  --disable-shared-experts-fusion
```

### Step 3: Verify Server is Working

```powershell
# From Windows host (or another terminal):
curl http://localhost:30000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{
    \"model\": \"qwen3.6\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Say hello in exactly 5 words.\"}],
    \"temperature\": 0.3,
    \"max_tokens\": 50,
    \"stream\": false
  }'
```

Or with Python:

```python
import openai

client = openai.OpenAI(base_url="http://localhost:30000/v1", api_key="not-needed")
response = client.chat.completions.create(
    model="qwen3.6",
    messages=[{"role": "user", "content": "Say hello in exactly 5 words."}],
    max_tokens=50,
)
print(response.choices[0].message.content)
```

---

## Benchmarking

### Quick Speed Test

```bash
# From the host or inside container — simple timing test
# Measures time-to-first-token (TTFT) and decode throughput

curl -s -w "\n\nTotal time: %{time_total}s\nTTFB: %{time_starttransfer}s\n" \
  http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6",
    "messages": [{"role": "user", "content": "Write a detailed 500-word essay about artificial intelligence."}],
    "temperature": 0.7,
    "max_tokens": 512,
    "stream": false
  }'
```

### Proper Benchmark with SGLang's Built-in Tool

```bash
# Inside the container:
python3 -m sglang.bench_serving \
  --backend sglang \
  --host localhost \
  --port 30000 \
  --model qwen3.6 \
  --num-prompts 10 \
  --request-rate 1 \
  --random-input-len 128 \
  --random-output-len 256
```

### Manual Token-per-Second Measurement

```python
"""
Quick benchmark script — run from host with openai package installed.
Measures decode tok/s for comparison with llama.cpp baseline.
"""
import time
import openai

client = openai.OpenAI(base_url="http://localhost:30000/v1", api_key="x")

prompt = "Explain the theory of general relativity in detail, covering spacetime curvature, geodesics, the Einstein field equations, and experimental confirmations. Be thorough and technical."

# Warm up
client.chat.completions.create(
    model="qwen3.6",
    messages=[{"role": "user", "content": "Hi"}],
    max_tokens=10,
)

# Actual measurement
start = time.perf_counter()
response = client.chat.completions.create(
    model="qwen3.6",
    messages=[{"role": "user", "content": prompt}],
    max_tokens=512,
    temperature=0.7,
)
elapsed = time.perf_counter() - start

output_tokens = response.usage.completion_tokens
prompt_tokens = response.usage.prompt_tokens

print(f"Prompt tokens: {prompt_tokens}")
print(f"Output tokens: {output_tokens}")
print(f"Total time: {elapsed:.2f}s")
print(f"Decode tok/s: {output_tokens / elapsed:.1f}")
print(f"")
print(f"Baseline (llama.cpp): 19 tok/s")
print(f"Improvement: {output_tokens / elapsed / 19:.1f}x")
```

### Comparison Matrix

| Metric | llama.cpp (current) | ktransformers (goal) | ktransformers (actual) |
|--------|---------------------|---------------------|----------------------|
| **Decode tok/s** | 19 | 25-35 | _TBD_ |
| **TTFT (128 tok prompt)** | ~1s | <2s | _TBD_ |
| **VRAM usage** | ~22GB | ~20GB | _TBD_ |
| **RAM usage** | ~20GB | ~60-80GB | _TBD_ |
| **API compatible** | No (CLI) | Yes (OpenAI) | _TBD_ |
| **Max context** | 8192+ | 8192 (limited) | _TBD_ |

---

## Troubleshooting

### Issue 1: Model Architecture Not Recognized

**Symptoms:** Error like `Unknown model type: qwen3_5_moe` or `Unsupported architecture`

**Root Cause:** The ktransformers `qwen3.5` branch maps `Qwen3_5Moe` internally. Qwen3.6 may
use a different model_type string (e.g., `qwen3_6_moe`, `qwen35moe`, or a new identifier).

**Investigation:**

```python
# Check what model_type the HF config reports
from transformers import AutoConfig
config = AutoConfig.from_pretrained("/models/hf", trust_remote_code=True)
print(config.model_type)
print(config.architectures)
```

**Possible Fixes:**
1. Check if main branch has newer support: `git checkout main && git pull`
2. Search ktransformers issues: https://github.com/kvcache-ai/ktransformers/issues
3. Manually edit the model mapping in kt-kernel's `loader.py` if the architecture is close enough
4. **Fallback:** Use the archive/ directory's original KTransformers framework which had
   more flexible model injection

### Issue 2: DeltaNet / Mamba2 Layers Not Supported

**Symptoms:** Errors during model loading referencing DeltaNet, Mamba, or SSM layers. Or server
starts but produces garbage output (hybrid layers computed incorrectly).

**Root Cause:** KTransformers' MoE optimization handles expert routing layers. The hybrid
DeltaNet/Mamba2 layers in Qwen3.6 are non-standard and likely have no kt-kernel support.

**Investigation:**

```python
# Check layer types in the model config
from transformers import AutoConfig
config = AutoConfig.from_pretrained("/models/hf", trust_remote_code=True)

# Look for hybrid layer indicators
if hasattr(config, 'layer_types'):
    print(f"Layer types: {config.layer_types}")
    # Count each type
    from collections import Counter
    print(Counter(config.layer_types))
```

**Possible Fixes:**
1. **If SGLang handles them as GPU-only attention:** May "just work" — the DeltaNet/Mamba2
   layers stay on GPU while only the MoE expert layers get the CPU-GPU treatment
2. **Add `--no-use_cuda_graph`:** CUDA graph optimization doesn't support non-standard layers
   (confirmed in Qwen3-Next docs: "Due to linear attention, CUDA Graph optimization is not yet supported")
3. **File an issue:** https://github.com/kvcache-ai/ktransformers/issues with model details

### Issue 3: GGUF Format Not Recognized

**Symptoms:** Error loading GGUF weights, unknown quantization type

**Root Cause:** APEX I-Balanced GGUF may use custom quantization not in kt-kernel's loader.

**Fix:** Download a standard GGUF instead:

```bash
# Inside container
huggingface-cli download Qwen/Qwen3.6-35B-A3B-GGUF \
  Qwen3.6-35B-A3B-Q4_K_M.gguf \
  --local-dir /models/gguf-standard
```

Then re-launch with `--kt-weight-path /models/gguf-standard`.

### Issue 4: OOM on RTX 3090

**Symptoms:** CUDA out of memory during model loading or inference

**Fixes (in order):**

```bash
# 1. Reduce GPU experts
--kt-num-gpu-experts 2    # or even 0

# 2. Reduce context length
--max-total-tokens 4096

# 3. Reduce memory fraction
--mem-fraction-static 0.80

# 4. Smaller chunked prefill
--chunked-prefill-size 1024

# 5. Disable CUDA graphs
--no-use_cuda_graph        # if not already disabled
--disable-cuda-graph       # alternative flag name
```

### Issue 5: WSL2-Specific Issues

**Symptom:** Container crashes, GPU not found, or performance is very slow

**Fixes:**

```powershell
# Check NVIDIA driver in WSL2
wsl -e nvidia-smi

# If nvidia-smi fails, reinstall NVIDIA drivers (Windows side)
# WSL2 GPU support requires the Windows NVIDIA driver, not a Linux one

# Check WSL2 memory allocation
wsl -e free -h
# If RAM is limited, edit .wslconfig (see Prerequisites section)

# NUMA topology in WSL2 is emulated — always use --kt-threadpool-count 1

# If Docker build fails with "no space left on device":
docker system prune -a
wsl --shutdown
# Docker Desktop Settings > Resources > Disk image size → increase
```

### Issue 6: Slow Performance (Worse Than llama.cpp)

**Possible causes:**

1. **Too many CPU experts, too few GPU experts:** Increase `--kt-num-gpu-experts`
2. **PCIe 3.0 bottleneck:** Expert weight transfer between CPU↔GPU is slower on PCIe 3.0
   vs the PCIe 4.0/5.0 systems ktransformers was optimized for. This is a hardware limitation.
3. **WSL2 overhead:** ~5-10% overhead vs native Linux for compute, more for memory bandwidth
4. **LLAMAFILE backend limitations:** AVX2 is slower than AMX/AVX512 for expert computation
5. **Not enough CPU threads:** Increase `--kt-cpuinfer` if you have more cores available

**Optimization sequence:**
```
1. --kt-num-gpu-experts 4 → 8 → 16 → 32 (until OOM)
2. --kt-cpuinfer 8 → 16 → 32 (match physical cores)
3. --max-running-requests 1 (no batching overhead for single user)
4. --kt-max-deferred-experts-per-token 2 (enable pipelining)
```

### Issue 7: Container Build Fails

**Symptom:** Docker build errors during kt-kernel compilation

```powershell
# Common fix: ensure Docker Desktop has enough resources
# Settings > Resources:
#   CPUs: 8+
#   Memory: 16GB+
#   Disk: 100GB+

# If compilation fails with OOM:
# Add to docker build: --build-arg MAKEFLAGS="-j4" (limit parallel jobs)
docker build --build-arg MAKEFLAGS="-j4" -f Dockerfile.ktransformers-qwen36 -t ktransformers-qwen36:latest .
```

---

## Rollback Plan

If ktransformers doesn't work or doesn't beat our baseline:

### 1. Stop ktransformers

```powershell
# If using docker compose:
docker compose down

# If using docker run:
docker stop ktransformers-qwen36

# Clean up the image (optional, saves ~15-20GB)
docker rmi ktransformers-qwen36:latest
```

### 2. Resume llama.cpp Production

Our llama.cpp setup is independent — nothing was modified. Just restart it:

```powershell
# Whatever our current llama.cpp launch command is
# (document this here before starting the experiment)
# Example:
# llama-server -m path\to\qwen3.6-35b-a3b-apex-ib.gguf -ngl 99 -c 8192 --port 8080
```

### 3. Preserve Findings

Document results in this file's comparison matrix above, even if negative.
Key metrics to record:
- Did the model load? (Y/N)
- Were DeltaNet/Mamba2 layers handled? (Y/N/Partial)
- Decode tok/s achieved (or error encountered)
- VRAM/RAM usage
- Any workarounds discovered

### 4. Alternative Paths If This Fails

| Alternative | Effort | Expected Improvement |
|------------|--------|---------------------|
| llama.cpp with expert caching (`--cache-type-k q4_0`) | Low | 22-25 tok/s |
| llama.cpp flash attention + mmap tuning | Low | 20-22 tok/s |
| ExLlamaV2 (if it supports qwen35moe) | Medium | 25-30 tok/s |
| vLLM with CPU offloading | Medium | 20-30 tok/s |
| Different model (Qwen3-30B-A3B, no hybrid layers) | Low | 30+ tok/s (simpler arch) |
| Hardware upgrade (PCIe 4.0 / more VRAM) | High | 30-50 tok/s |

---

## Reference Links

- **KTransformers GitHub:** https://github.com/kvcache-ai/ktransformers
- **qwen3.5 branch:** https://github.com/kvcache-ai/ktransformers/tree/qwen3.5
- **Qwen3.5 tutorial (branch):** https://github.com/kvcache-ai/ktransformers/blob/qwen3.5/doc/en/Qwen3.5.md
- **Qwen3-Next tutorial (main):** https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/Qwen3-Next.md
- **kt-kernel README:** https://github.com/kvcache-ai/ktransformers/blob/main/kt-kernel/README.md
- **Expert scheduling tutorial:** https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/kt-kernel/experts-sched-Tutorial.md
- **Docker packaging guide:** https://github.com/kvcache-ai/ktransformers/blob/main/docker/README-packaging.md
- **Docker Hub:** https://hub.docker.com/r/kvcache/ktransformers/tags
- **SGLang (kt fork):** https://github.com/kvcache-ai/sglang

---

*Last updated: 2026-04-25*
*Author: Generated from ktransformers repo research (main branch commit 07e2744, qwen3.5 branch commit 1eafb76)*
