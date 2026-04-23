# Local LLM Model Comparison — RTX 3090 (24GB VRAM)

> **Goal:** Best agentic coding model with 100K+ max sequence length, 2-4 concurrent agents  
> **Hardware:** RTX 3090 (24GB, SM 8.6 Ampere), 64GB WSL RAM  
> **Runtime:** vLLM in Docker, FP8 KV cache  
> **Generated:** 2026-04-21  
> **Last updated:** 2026-04-22 — GPT-OSS-20B deployed and marked SUCCESS ✅

---

## ⚡ Current Deployment: GPT-OSS-20B (MXFP4) — ✅ SUCCESS

**Deployed and working** as of 2026-04-22. Replaced Qwen3-Coder-30B-A3B AWQ (which replaced Devstral).

| | Devstral (v1) | Qwen3-Coder (v2) | GPT-OSS-20B (v3, current) |
|---|---|---|---|
| **SWE-bench Verified** | ~53% | **69.6%** | **60.7%** |
| **Max context (measured)** | 68K | 45K ❌ | **100K** ✅ |
| **KV/token** | 80 KB | 48 KB | 24 KB (FP16) |
| **Weight size** | 11.2 GiB | 16.93 GiB | 13.72 GiB |
| **KV budget** | 5.2 GiB | 2.2 GiB | 6.93 GiB |
| **Generation speed** | ~18 tok/s | ~15 tok/s | **20-25 tok/s** |
| **Prompt throughput** | ~800 tok/s | ~600 tok/s | **1,140 tok/s** |
| **Prefix cache** | N/A | N/A | **75.9% hit rate** |
| **Tool calling** | ✅ mistral | ✅ qwen3_coder | ✅ openai |
| **Reasoning** | ❌ | ❌ | ✅ configurable (low/med/high) |

**Why GPT-OSS wins:** The hybrid sliding attention (window=128) + full attention architecture means only 12 of 24 layers need full KV cache. This gives 100K context with room for 2× concurrent requests, while still fitting comfortably on a 3090. Speed is competitive with cloud APIs in practice (no queue, no rate limits, 75%+ prefix cache hit rate).

### Docker command (current)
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

### Verified working ✅
- TRITON_ATTN attention backend (correct for Ampere SM 8.6)
- Marlin MXFP4 MoE kernels
- Tool calling: clean `tool_calls` array, proper JSON args, `finish_reason: "tool_calls"`
- Chain-of-thought reasoning with configurable effort (low/medium/high)
- Prefix caching: 75.9% hit rate on repeated tool definitions
- 20-25 tok/s generation, 1,140 tok/s prompt processing
- OpenCode config updated, proxy on port 8001 forwards correctly
- 2.05× max concurrency for 100K requests

---

## Previous Deployments

### Qwen3-Coder-30B-A3B AWQ (v2, retired)
- **Result:** Tool calling perfect, 69.6% SWE-bench, but only 45K context — unusable for large agentic sessions
- **Key discovery:** MoE with 128 experts has ~2.7 GiB activation overhead, crushing KV budget

### Devstral Small 2 24B AWQ (v1, retired)
- **Result:** Reliable workhorse, 68K context, but only 53% SWE-bench quality
- **Key discovery:** Dense 24B model has predictable VRAM math, good baseline

---

## The Math

```
Usable VRAM           = 24 × 0.92 = 22.08 GiB
KV budget             = 22.08 - model_weight_size
Max sequence (tokens) = KV_budget / KV_per_token
KV per token (FP8)    = 2 × attn_layers × kv_heads × head_dim × 1 byte
```

**Key insight:** Hybrid architectures (DeltaNet, Mamba, sliding attention) have dramatically fewer full-attention layers, so their KV cache per token is 5-8× smaller than dense transformers. This is the unlock for 100K+ on a 3090.

---

## Top 10 Ranking

All configs verified from actual `config.json` on HuggingFace unless noted.

| Rank | Model | Arch | Total / Active | Attn Layers | KV/token | Weight (INT4) | KV Budget | Max Seq (3090) | SWE-bench | TermBench | Tool Calling | vLLM Ready? | Tried? 😉 |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| **1** | **[OmniCoder-9B](https://huggingface.co/Tesslate/OmniCoder-9B)** | Qwen3.5 DeltaNet hybrid | 9B / 9B | 8 | **16 KB** | ~5 GiB | ~17 GiB | **262K** ✅ | N/A | **23.6%** | Needs test | ✅ Yes | ❌ No |
| **2** | **[GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b)** | MoE + sliding attn | 21B / 3.6B | 12 full | **24 KB** (FP16) | 13.72 GiB (MXFP4 built-in) | **7.13 GiB** | **131K** ✅🏆 | **60.7%** | ~30% est | ✅ openai parser | ✅ Standard vLLM | ✅ **Yes — CURRENT MODEL, 131K context!** |
| **3** | **[Nemotron-3-Nano-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)** | Mamba2 + MoE hybrid | 30B / 3.5B | 23 | **12 KB** | ~17 GiB† | ~5 GiB | **262K** ✅ | 38.8%‡ | 8.5%‡ | ✅ BFCL 53.8% | ⚠️ trust_remote_code | ❌ No |
| **4** | **[Qwen3-Coder-30B-A3B](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)** | Qwen3 MoE | 30.5B / 3.3B | 48 | 48 KB | ~17 GiB (AWQ) | ~2.2 GiB | **45K** ⚠️ | **69.6%** 🏆 | N/A | ✅ qwen3_coder | ✅ Yes | ✅ **Tested — tool calls work, but 45K too short** |
| **5** | **[Qwen2.5-Coder-14B](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct-AWQ)** | Dense Qwen2 | 14B / 14B | 48 | 96 KB | ~7.5 GiB (AWQ) | ~14.6 GiB | **117K** ✅ | 23.4% | N/A | ⚠️ hermes (test) | ✅ Yes | ❌ No |
| **6** | **[DeepSeek-R1-Distill-Qwen-14B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B)** | Dense Qwen2 | 14B / 14B | 48 | 96 KB | ~7.5 GiB (AWQ) | ~14.6 GiB | **117K** ✅ | N/A | N/A | ⚠️ Needs test | ✅ Yes | ❌ No |
| **7** | **[Devstral Small 2 24B](https://huggingface.co/btbtyler09/Devstral-Small-2507-AWQ)** | Dense Mistral | 24B / 24B | 40 | 80 KB | 11.2 GiB (AWQ) | 5.2 GiB | **68K** ❌ | ~53% | N/A | ✅ mistral | ✅ Running | ✅ **Yes — previous model** |
| **8** | **[Dolphin-Mistral-24B](https://huggingface.co/dphn/Dolphin-Mistral-24B-Venice-Edition)** | Dense Mistral | 24B / 24B | 40 | 80 KB | ~11.2 GiB | ~5.2 GiB | **68K** ❌ | N/A | N/A | ✅ mistral | ✅ Yes | ❌ No |
| **9** | **[Qwen3.5-14B-A3B REAP (Claude distill)](https://huggingface.co/tvall43/Qwen3.5-14B-A3B-Claude-4.6-Opus-Reasoning-Distilled-reap-gguf)** | DeltaNet hybrid (pruned) | ~14B / 3B | ~2 | ~2 KB | GGUF only | N/A | **N/A** | N/A | N/A | ❌ Unknown | ❌ GGUF only | ❌ No |
| **10** | **[Gemma-4-21B-A4B REAP](https://huggingface.co/0xSero/gemma-4-21b-a4b-it-REAP)** | Gemma 4 MoE (pruned) | 21B / 4B | ~26 | 208 KB | ~14 GiB | ~8 GiB | **DEAD** ☠️ | N/A | N/A | N/A | ❌ FP8 broken | ⚠️ Tried Gemma4 27B — broken |

> † AWQ/GPTQ quantized version not yet available on HuggingFace. Weight estimate assumes community INT4 quant.  
> ‡ Nemotron SWE-bench score is via OpenHands scaffold, not bare model.

---

## Detailed Profiles

### 🥇 #1 — OmniCoder-9B (Tesslate)

| | |
|---|---|
| **Architecture** | Qwen3.5-9B, Gated DeltaNet hybrid (24 linear attn + 8 full attn layers) |
| **Context** | 262K native, extensible to 1M+ |
| **KV cache** | 2 × 8 × 4 × 256 = **16 KB/token** (only 8 layers have KV!) |
| **Weight size** | ~5 GiB at AWQ INT4, ~18 GiB at BF16 |
| **Estimated max seq** | **262K** (KV-limited: 1.1M tokens — capped by model native) |
| **At 100K context** | 1.5 GiB KV used, **15.5 GiB free** for concurrency |
| **Concurrent agents** | 26× 30K sequences, or 6× 100K sequences simultaneously |
| **Benchmarks** | GPQA Diamond 83.8%, AIME'25 90%, TermBench 23.6% (+61% over base) |
| **Training** | 425K agentic traces from Claude Opus 4.6, GPT-5.4, GPT-5.3-Codex |
| **Tool calling** | Thinking mode (`<think>` blocks) — **may hit Qwen3 vLLM bug #39056** |
| **License** | Apache 2.0 |
| **vLLM command** | `vllm serve Tesslate/OmniCoder-9B --max-model-len 65536` (from their docs) |

**Why #1:** Absurd context headroom. At 100K it uses 1.5 GiB of KV and has 15 GiB left — enough for a small army of concurrent agents. Trained specifically for agentic coding on frontier model traces. The DeltaNet hybrid architecture is the key — 75% of layers need zero KV cache.

**Risk:** Only 9B params. May lack raw intelligence for complex multi-file refactors. Tool calling with `<think>` mode may trigger vLLM bug #39056 (tool calls trapped in thinking tags). Qwen3.5 arch is very new — potential vLLM compatibility issues.

---

### 🥈 #2 — GPT-OSS-20B (OpenAI)

| | |
|---|---|
| **Architecture** | MoE, 32 experts, 4 active. 12 full-attn + 12 sliding-window (w=128) layers |
| **Context** | 128K native (YaRN from 4K base) |
| **KV cache** | 2 × 12 × 8 × 64 = **12 KB/token** (sliding layers: fixed ~1.5 MB total) |
| **Weight size** | ~10 GiB (MXFP4 baked in — attention layers NOT quantized) |
| **Estimated max seq** | **131K** (capped by model native) |
| **At 100K context** | 1.1 GiB KV used, **10.9 GiB free** |
| **Concurrent agents** | 31× 30K sequences simultaneously |
| **Benchmarks** | SWE-bench 60.7%, MMLU-Pro 75%, CodeForces 2230, AIME 91.7% |
| **Tool calling** | Native function calling, web browsing, Python code exec (harmony format) |
| **License** | Apache 2.0 |
| **vLLM command** | Requires special wheel: `pip install vllm==0.10.1+gptoss` |

**Why #2:** Best SWE-bench score of any model that fits on the 3090 at 100K+ context. OpenAI's first open model — serious engineering. MXFP4 is baked into the weights, so no separate quantization needed.

**Risk:** Requires custom vLLM wheel (not mainline). Uses "harmony" response format — **all existing OpenCode/Crush/CLINE integrations will need adaptation.** Sliding window of 128 tokens is extremely aggressive — may struggle with certain attention patterns. The YaRN extension from 4K→128K base might degrade at the extremes.

---

### 🥉 #3 — Nemotron-3-Nano-30B-A3B (NVIDIA)

| | |
|---|---|
| **Architecture** | Mamba2 + MoE hybrid: 23 Mamba, 23 attention, 6 MLP-only layers |
| **Context** | 262K native, tested at 1M (RULER-100@1M: 86.3%) |
| **KV cache** | 2 × 23 × 2 × 128 = **12 KB/token** (Mamba layers: ~constant state) |
| **Weight size** | ~60 GiB at BF16. **Needs INT4 quant (~17 GiB) — no AWQ version yet** |
| **Estimated max seq** | **262K** (if quantized: ~5 GiB KV budget → 447K capped at 262K) |
| **Benchmarks** | SWE-bench 38.8% (OpenHands), BFCL v4 53.8%, AIME'25 99.2% (w/tools!) |
| **Tool calling** | ✅ Tested (BFCL v4), reasoning mode configurable |
| **License** | NVIDIA Nemotron Open Model License (commercial OK) |
| **vLLM** | Uses `trust_remote_code`, NemotronH custom arch — **compatibility unconfirmed** |

**Why #3:** Monster benchmark scores (AIME 99.2% with tools, RULER@1M 86.3%). Mamba2 hybrid means blazing fast inference (linear time for Mamba layers). NVIDIA pedigree.

**Risk:** **No INT4 quantized version exists** — BF16 is 60 GiB, won't fit. NVFP4 version exists but is Blackwell-only. Need community to produce AWQ/GPTQ quant. `NemotronHForCausalLM` requires trust_remote_code and may not be fully supported in vLLM mainline.

---

### #4 — Qwen3-Coder-30B-A3B-Instruct

| | |
|---|---|
| **Architecture** | Qwen3 MoE, 128 experts, 8 active. 48 layers, 4 KV heads |
| **Context** | 262K native (256K), extendable to 1M with YaRN |
| **KV cache** | 2 × 48 × 4 × 128 = **48 KB/token** |
| **Weight size** | ~60 GiB BF16. **Needs AWQ/GPTQ (~17 GiB) — none available yet** |
| **Estimated max seq** | ~109K (if AWQ at 17 GiB: 5 GiB budget ÷ 48 KB) |
| **Benchmarks** | **SWE-bench 69.6%** 🏆, HumanEval ~92%, MBPP ~89% |
| **Tool calling** | ✅ `qwen3_coder` parser, **NO `<think>` blocks = immune to bug #39056** |
| **License** | Apache 2.0 |

**Why #4:** Highest SWE-bench score (69.6%) of any model we can theoretically run. Purpose-built for agentic coding (CLINE, Qwen Code, OpenCode). Non-thinking mode means clean tool calls.

**Risk:** **No AWQ/GPTQ version exists yet.** BF16 is 60 GiB — doesn't even load on 3090. Even at INT4, context only reaches ~109K — barely over the bar. 48 KV layers means relatively expensive KV despite only 4 heads. Only 1 concurrent 100K sequence possible (no concurrency headroom).

---

### #5 — Qwen2.5-Coder-14B-Instruct

| | |
|---|---|
| **Architecture** | Dense Qwen2, 48 layers, 8 KV heads |
| **Context** | 131K native |
| **KV cache** | 2 × 48 × 8 × 128 = **96 KB/token** |
| **Weight size** | ~7.5 GiB (AWQ version exists ✅) |
| **Estimated max seq** | **117K** ✅ |
| **Benchmarks** | SWE-bench 23.4%, good at raw code generation |
| **Tool calling** | Hermes parser — needs testing |
| **License** | Apache 2.0 |

**Why #5:** AWQ version exists and is proven on vLLM. Qwen2 architecture is battle-tested. Reasonable context at 117K. Dead simple to deploy.

**Risk:** SWE-bench 23.4% is mediocre — significantly worse than our current Devstral (53%). Good at code completion, bad at agentic multi-step tasks. Hermes tool parser needs validation. Dense 48-layer KV at 96 KB/tok means concurrency is tight (only 1 sequence at 100K before KV exhausted).

---

### #6 — DeepSeek-R1-Distill-Qwen-14B

| | |
|---|---|
| **Architecture** | Dense Qwen2, 48 layers, 8 KV heads (same KV profile as Qwen2.5-Coder-14B) |
| **Context** | 128K native |
| **KV cache** | 96 KB/token |
| **Weight size** | ~7.5 GiB (AWQ versions exist) |
| **Estimated max seq** | **117K** ✅ |
| **Benchmarks** | CodeForces 1481, LiveCodeBench 65.9%, AIME 69.7%, MATH-500 93.9% |
| **Tool calling** | Needs testing — not specifically trained for tool use |

**Why #6:** Exceptional reasoning model. If your agentic tasks need deep logic chains (debugging, architecture decisions), this could shine. Same VRAM profile as Qwen2.5-Coder-14B.

**Risk:** Not trained for tool calling or agentic coding specifically. No SWE-bench score published. Reasoning-first models tend to generate verbose CoT that burns context fast. May need extensive prompt engineering for tool use.

---

### #7 — Devstral Small 2 24B AWQ ⬅️ CURRENT

| | |
|---|---|
| **Architecture** | Dense Mistral, 40 layers, 8 KV heads |
| **Context** | 131K native (limited to 68K by GPU KV budget) |
| **KV cache** | 80 KB/token |
| **Weight size** | 11.2 GiB (AWQ) — total load ~16.85 GiB |
| **Measured max seq** | **68K** (actual, measured) |
| **Benchmarks** | SWE-bench ~53% |
| **Tool calling** | ✅ Proven, `mistral` parser, running daily |

**The baseline.** Reliable, proven tool calling, 68K context works well for most agentic tasks. But falls short of the 100K target, and the model previously leaked a GitHub PAT in a public issue (security concern).

---

### #8 — Dolphin-Mistral-24B Venice Edition

Same architecture as Devstral → same 68K context limit. Uncensored general-purpose model, not coding-specific. Only advantage over Devstral is uncensored outputs. **Not worth switching.**

---

### #9 — Qwen3.5-14B-A3B REAP (Claude Distilled) — ☠️ DEAD

GGUF format only — **vLLM doesn't support GGUF.** Author self-reports "snake clone: fail even after 8 iterations." Experimental REAP pruning of an already-experimental DeltaNet model. Too many unknowns stacked on unknowns.

---

### #10 — Gemma-4-21B-A4B REAP — ☠️ DEAD

Gemma 4 architecture forces Triton attention backend. FP8 KV crashes on SM 8.6 (Ampere) with `fp8e4nv not supported`. We already confirmed this with the full Gemma-4-27B. REAP pruning doesn't fix the fundamental backend incompatibility.

---

## Context Length vs SWE-bench Scatter

```
SWE-bench %
  70 |                                    ★ Qwen3-Coder-30B (109K)
     |
  60 |              ★ GPT-OSS-20B (131K)
     |  ★ Devstral (68K)
  50 |
     |
  40 |                              ★ Nemotron-3-Nano (262K)
     |
  30 |              ★ OmniCoder-9B (262K)
     |  ★ Qwen2.5-Coder-14B (117K)
  20 |
     +---|---|---|---|---|---|---|---|---→ Max Seq (K)
        50  75 100 125 150 175 200 250
```

**The frontier trade-off:** No model gives you both 69%+ SWE-bench AND 100K+ context on a 3090. You must choose:
- **Best coding quality:** Qwen3-Coder-30B (69.6%) at barely 109K — but no quant exists
- **Best context headroom:** OmniCoder-9B (262K) or Nemotron-3-Nano (262K) — but lower coding scores
- **Best balance available today:** GPT-OSS-20B (60.7% SWE, 131K) — but needs special vLLM wheel

---

## Recommendation: What to Try Next

### Priority 1: OmniCoder-9B
- Easiest to deploy (standard vLLM, model exists as-is)
- Absurd context headroom (262K, massive concurrency)
- Trained on frontier agentic traces
- **Test immediately** — if it's smart enough, we're done

### Priority 2: GPT-OSS-20B
- Best SWE-bench that actually fits at 100K+
- Need to install custom vLLM wheel + adapt harmony format
- More integration work but potentially highest quality

### Priority 3: Qwen2.5-Coder-14B
- Safe fallback, proven architecture
- AWQ version exists, tool calling likely works
- 117K context is a solid improvement over 68K
- Low SWE-bench (23.4%) is concerning

### Wait for:
- **Qwen3-Coder-30B-A3B AWQ** — when someone publishes a quantized version, this becomes the #1 pick
- **Nemotron-3-Nano AWQ/GPTQ** — if quantized for Ampere, its Mamba2 hybrid could be incredible
- **vLLM bug #39056 fix** — would unlock Qwen3.5 thinking-mode models for reliable tool calling

---

## Hardware Notes

- **FP8 KV cache:** Works on 3090 (SM 8.6) with FlashInfer backend (Mistral, Qwen, Qwen3MoE). Does NOT work with Triton backend (Gemma 4).
- **MXFP4:** GPT-OSS-20B's quantization format. Supported via custom vLLM wheel.
- **NVFP4:** NVIDIA's format for Nemotron. Currently Blackwell (SM 10.0) only.
- **CPU KV offload (`--kv-offloading-size`):** Extends concurrency (multiple sequences), NOT per-sequence max length. vLLM's startup validator requires 1 full max-model-len sequence to fit entirely in GPU KV.
