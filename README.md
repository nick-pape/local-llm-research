# vLLM Configs — RTX 3090

Working model configurations for vLLM on Windows (RTX 3090 24GB, Docker Desktop + WSL2).

## Quick reference

| Model | KV cache | SWE-bench | Tool parser | Status |
|---|---|---|---|---|
| [Nemotron-Cascade-2-30B-A3B AWQ](#nemotron-cascade-2-30b-a3b-awq) | 296K (fp8) | 50.2% | qwen3_coder | ✅ Current (OpenHands) |
| [GPT-OSS-20B MXFP4](#gpt-oss-20b-mxfp4) | ~200K (fp8 est) | 60.7% | openai | ✅ Ready |
| [Devstral Small 2 24B AWQ](#devstral-small-2-24b-awq) | ~128K (fp8 est) | ~53% | mistral | ✅ Ready |

> **fp8 KV cache** (`--kv-cache-dtype fp8`) roughly doubles token capacity on Ampere — always use it.

---

## Nemotron-Cascade-2-30B-A3B AWQ

**Best for:** OpenHands agentic coding (model card explicitly targets it). 256K native context.

- Architecture: 52 layers — 6 GQA attn + 23 Mamba2 + 23 MoE (only 6 layers need KV cache!)
- KV/token (FP8): 2 × 6 × 2 × 128 × 1 = **3 KB** → massive context
- Weights: 16.67 GiB (AWQ INT4, stelterlab quant)
- SWE-bench Verified (via OpenHands): 50.2%
- Requires: `--mamba-ssm-cache-dtype float16`, `--reasoning-parser nemotron_v3`
- Tool call format: XML `<tool_call>` (qwen3_coder parser handles it)

```bash
docker run -d \
  --name vllm-nemotron \
  --gpus all --ipc host \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest \
  --model stelterlab/Nemotron-Cascade-2-30B-A3B-AWQ \
  --trust-remote-code \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.94 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser nemotron_v3 \
  --mamba-ssm-cache-dtype float16 \
  '--override-generation-config={"max_new_tokens": 8192}' \
  '--compilation-config={"cudagraph_capture_sizes":[1,2,4]}' \
  --served-model-name nemotron-cascade
```

**Measured KV cache:** 295,936 tokens ✅

**Key tuning notes:**
- `--compilation-config` with only 3 CUDA graph capture sizes is critical — default 51 sizes OOM on 3090
- `--mamba-ssm-cache-dtype float16` halves SSM state VRAM vs float32 (required by model card)
- `--kv-cache-dtype fp8` tripled KV from 100K → 296K
- Max gpu-memory-utilization: 0.94 (0.95 fails — driver/display uses ~250MB)
- Tool calls work at ~1/10 failure rate (model occasionally omits `security_risk` field for OpenHands terminal tool)

**Proxy settings:** `MODEL_FAMILY='nemotron'`, temp=1.0, top_p=0.95

---

## GPT-OSS-20B MXFP4

**Best for:** OpenCode agentic coding. Best balance of SWE-bench + context on 3090.

- Architecture: MoE + sliding attention, 24 layers (12 full attn + 12 sliding window=128)
- KV/token (FP16): 12 × 8 × 64 × 2 × 2 = **24 KB** → ~100-130K context pre-fp8
- Weights: 13.72 GiB (MXFP4 native — uses Marlin dequant on Ampere)
- SWE-bench Verified: 60.7%
- Reasoning: configurable effort (low/medium/high) via `Reasoning: high` in system prompt
- Requires special `openai_gptoss` reasoning parser

```bash
docker run -d \
  --name vllm-gpt-oss \
  --runtime nvidia --gpus all --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8000:8000 \
  vllm/vllm-openai:latest \
  --model openai/gpt-oss-20b \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-seqs 5 \
  --max-num-batched-tokens 16384 \
  --max-num-partial-prefills 1 \
  --enable-auto-tool-choice \
  --tool-call-parser openai \
  --reasoning-parser openai_gptoss \
  '--override-generation-config={"max_new_tokens": 8192}' \
  --served-model-name gpt-oss
```

> **Note:** `--kv-cache-dtype fp8` was not in the original working config — adding it should push context from ~130K to ~200K+. Test before relying on it.

**Verified working (without fp8):**
- Tool calling: clean `tool_calls` array, proper JSON, `finish_reason: "tool_calls"`
- Prefix cache: 75.9% hit rate on repeated tool definitions
- 20-25 tok/s generation, 1,140 tok/s prompt processing
- 2.05× max concurrency at 100K

**Proxy settings:** `MODEL_FAMILY='gpt-oss'`, injects `Reasoning: high` in system prompt, temp/top_p passthrough

---

## Devstral Small 2 24B AWQ

**Best for:** Reliable fallback. Dense model with predictable VRAM math, proven tool calling.

- Architecture: MistralForCausalLM, 40 layers (all full attention)
- KV/token (FP8): 2 × 40 × 8 × 128 × 1 = **80 KB** → 68K pre-fp8, ~128K with fp8
- Weights: 11.2 GiB (btbtyler09 AWQ quant)
- SWE-bench Verified: ~53%
- Leaked user GitHub PAT once in a public issue comment (model judgment concern)

```bash
docker run -d \
  --name vllm-devstral \
  --runtime nvidia --gpus all --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8000:8000 \
  vllm/vllm-openai:latest \
  --model btbtyler09/Devstral-Small-2507-AWQ \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.94 \
  --kv-cache-dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-seqs 5 \
  --max-num-batched-tokens 16384 \
  --enable-auto-tool-choice \
  --tool-call-parser mistral \
  '--override-generation-config={"max_new_tokens": 8192}' \
  --served-model-name devstral
```

> **Note:** `--kv-cache-dtype fp8` should push context from 68K → ~128K. Previously ran at 68K without it — test new context limit before relying on it.

**Previously verified (at 68K, without fp8):**
- Tool calling: reliable via `mistral` parser
- 95.8% prefix cache hit rate on OpenCode's ~15K system prompt
- ~18 tok/s generation, ~800 tok/s prompt

**Proxy settings:** `MODEL_FAMILY='devstral'` (or generic), temp/top_p passthrough

---

## Infrastructure

### Proxy (`~/vllm-proxy.js`)
Node.js proxy on port 8001 → forwards to vLLM on port 8000.
- Caps `max_tokens` at 8192 (prevents OpenCode from requesting 32K output and triggering compaction)
- Forces temperature/top_p for Nemotron
- Injects `Reasoning: high` for GPT-OSS
- Bind: `0.0.0.0:8001` (required for Docker container access via `host.docker.internal`)

### OpenCode config (`~/.config/opencode/opencode.jsonc`)
Points at `http://127.0.0.1:8001/v1`. Models: `gpt-oss`, `qwen3-coder`, `devstral`, `nemotron-cascade`.

### OpenHands (`openhands-app` container)
- URL: http://localhost:3000
- LLM base URL: `http://host.docker.internal:8001/v1`
- Model: `openai/nemotron-cascade`
- `SANDBOX_CONTAINER_URL_PATTERN=http://host.docker.internal:{port}` (fixes WebSocket on Windows)

### Key Windows gotchas
- Max `--gpu-memory-utilization` is 0.94 (driver/display uses ~250MB of the 24GB)
- `localhost` in browser resolves to `[::1]` (IPv6) — use `127.0.0.1` for curl, `host.docker.internal` for Docker
- Port exclusions: Windows/Hyper-V reserves ranges. Fix with `net stop winnat && net start winnat` (as admin) if Docker can't bind ports
