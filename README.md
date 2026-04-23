# vLLM Configs — RTX 3090

Working model configurations for vLLM on Windows (RTX 3090 24GB, Docker Desktop + WSL2).

## Usage

```bash
# Start a model
docker compose --profile qwen36 up -d

# Switch models (stop current, start another)
docker compose --profile qwen36 down
docker compose --profile nemotron up -d

# View logs
docker compose --profile qwen36 logs -f
```

Profiles: `gpt-oss` | `nemotron` | `qwen36` | `devstral`

### HF cache volume (one-time setup)

Models live in a named Docker volume (`hf_cache`) on the Docker VHDX — native ext4, no WSL2 9P overhead.

```bash
# Create the volume
docker volume create hf_cache

# Copy models in (run once; takes ~30 min for 60GB over 9P)
docker run --rm \
  -v ~/.cache/huggingface:/src:ro \
  -v hf_cache:/dst \
  busybox sh -c "cp -a /src/. /dst/"
```

After that, delete `~/.cache/huggingface` on Windows to free C: space.

---

## Quick reference

| Model | Profile | KV tokens | SWE-bench | Status |
|---|---|---|---|---|
| [Qwen3.6-35B-A3B AutoRound INT4](#qwen36-35b-a3b-autoround-int4) | `qwen36` | 81,744 (fp8) | 73.4% | ✅ Verified |
| [GPT-OSS-20B MXFP4](#gpt-oss-20b-mxfp4) | `gpt-oss` | ~104K (fp8) | 60.7% | ✅ Verified |
| [Nemotron-Cascade-2-30B-A3B AWQ](#nemotron-cascade-2-30b-a3b-awq) | `nemotron` | 295,936 (fp8) | 50.2% | ✅ Verified |
| [Devstral Small 2 24B AWQ](#devstral-small-2-24b-awq) | `devstral` | ~128K (fp8 est) | ~53% | 🧪 Untested with fp8 |

> **fp8 KV cache** (`--kv-cache-dtype fp8`) roughly doubles token capacity on Ampere — always use it.

---

## Qwen3.6-35B-A3B AutoRound INT4

**Best for:** Agentic coding — best SWE-bench + Terminal-Bench on 3090. Strong reasoning + tool use.

- Architecture: DeltaNet hybrid MoE, 35B total / 3B active, 256 experts — only ~10 layers are full attention
- KV/token (FP8): ~10 layers × 2 KV heads × 256 dim × 2 × 1 byte ≈ **10 KB** → very context-efficient
- Weights: 20.9 GiB (Intel AutoRound INT4, group_size=128)
- SWE-bench Verified: 73.4%
- Terminal-Bench 2.0: 51.5%
- Claw-Eval: 68.7%
- **Requires:** `vllm/vllm-openai:nightly` (April 23+) — not in stable vLLM

> **VRAM math:** 24GB × 0.94 = 22.56GB usable. Weights ~20.9GB → ~1.66GB KV headroom.
> With `--enforce-eager` (skips CUDA graphs, saves ~1GB): 10KB/token fp8 → **~120-165K context**.

```bash
docker compose --profile qwen36 up -d
```

**Measured KV cache:** 81,744 tokens ✅ (fp8, vision encoder disabled)

**Tuning notes:**
- `--enforce-eager` is critical — saves ~1GB CUDA graph overhead
- `--max-num-batched-tokens=4096` fixes Mamba block_size assertion (DeltaNet requires block_size ≤ max_num_batched_tokens)
- `--limit-mm-per-prompt={"image": 0}` disables vision encoder — reclaims ~0.06 GiB VRAM, necessary to hit 81K (without it vLLM caps at ~75K)
- Requires `vllm/vllm-openai:nightly` (April 23+) — DeltaNet not in stable vLLM
- Speculative decoding can be added: `--speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}'`
- If tool calls fail with `hermes`, try `--tool-call-parser qwen3_coder`

**Proxy settings:** `MODEL_FAMILY='qwen3'` (generic passthrough), temp/top_p passthrough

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
docker compose --profile nemotron up -d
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
docker compose --profile gpt-oss up -d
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
docker compose --profile devstral up -d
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
