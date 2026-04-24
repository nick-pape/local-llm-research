# Local LLM Model Comparison — RTX 3090 (24GB VRAM)

> **Goal:** Best agentic coding model with 100K+ max sequence length, 2-4 concurrent agents  
> **Hardware:** RTX 3090 (24GB, SM 8.6 Ampere), 128GB RAM, Windows + Docker Desktop + WSL2  
> **Runtime:** llama.cpp in Docker (current); vLLM explored and documented below  
> **Generated:** 2026-04-21  
> **Last updated:** 2026-04-24 — Config locked; model card experiments completed

---

## ⚡ Current Deployment: Qwen3.6-35B-A3B Q4_K_M (llama.cpp) — ✅ LOCKED

**Profile:** `llama-qwen36` in `docker-compose.yml`. Replaced GPT-OSS-20B after switching from vLLM.

| | |
|---|---|
| **Model** | Qwen/Qwen3.6-35B-A3B-Instruct Q4_K_M (GGUF, ~20 GB) |
| **Architecture** | Hybrid DeltaNet MoE: 84 DeltaNet layers + 10 full-attention layers, 256 experts, 8+1 active |
| **Context** | 262K tokens (4 parallel slots, ~65K each in practice; or 1–2 slots at 1M with YaRN) |
| **KV cache** | Only 10 attention layers have KV → q8_0 quantized, on VRAM (~20 GB headroom); spills to system RAM via `--kv-offload` only at extreme contexts |
| **GPU** | Non-expert weights ~4 GiB on GPU; expert weights CPU-offloaded (~16 GB in RAM) |
| **Generation speed** | **~19–25 tok/s** generation, 4 concurrent slots |
| **SWE-bench** | **73.4%** (official, internal scaffold) |
| **Tool calling** | ✅ Native llama.cpp server |
| **Proxy** | port 8001 → 8000, injects sampling params + `enable_thinking` + `preserve_thinking` |

**Why this model, specifically:** This is the only model tested that simultaneously achieves:
1. **4 × 256K context** on 24 GB VRAM — only ~10 GB used for model weights (non-expert on GPU, experts in CPU RAM), leaving ~14 GB for KV cache across 4 slots
2. **Reliable tool calling** — zero invalid tool calls observed in multi-agent agentic coding sessions
3. **Top-tier coding quality** — SWE-bench 73.4%, competitive with much larger dense models

Nemotron-Cascade and GPT-OSS-20B could also fit 4×256K, but both scored significantly lower on agentic coding and had tool calling reliability issues. Every other model that matches Qwen3.6's coding quality requires far more VRAM and can't fit long multi-agent contexts.

**Why it works well:** DeltaNet recurrent layers are O(1) per token regardless of context length — only the 10 attention layers and the CPU-side MoE FFN are the bottleneck. CPU expert offloading amortizes the PCIe cost across batched tokens. **19–25 tok/s is not too shabby** for a 35B-class model with 262K context on a single consumer GPU.

### Proxy config (vllm-proxy.js)

Three Qwen3.6 sampling profiles per model card. **CODING** applied as default:

| Profile | temp | top_p | top_k | presence_penalty | Use case |
|---|---|---|---|---|---|
| **CODING** ✅ default | 0.6 | 0.95 | 20 | 0.0 | Agentic coding, WebDev, precise tasks |
| GENERAL | 1.0 | 0.95 | 20 | 1.5 | General thinking tasks |
| INSTRUCT | 0.7 | 0.80 | 20 | 1.5 | Non-thinking / instruct mode |

`chat_template_kwargs` injected for llama.cpp: `{ enable_thinking: true, preserve_thinking: true }`

**`preserve_thinking`:** Keeps `<think>` blocks from prior turns in conversation context. The model was specifically trained to leverage this for multi-turn agent sessions — reduces redundant re-reasoning across steps and improves KV cache prefix reuse. Enabled globally for all llama.cpp qwen3 requests.

---

## 🧪 Acceleration Experiments

### FATE — GPU Expert Caching

**What it is:** [ongunm/llama-moe-cache](https://github.com/ongunm/llama-moe-cache) fork of llama.cpp. Caches expert tensors in a GPU VRAM pool, eliminating PCIe H2D loads for cached hits.

**Expected win:** Expert caching should turn PCIe-bound tokens into pure GPU compute → potential 3-5× throughput improvement.

**Results: 3–5 tok/s (4-5× SLOWER than vanilla 19 tok/s). Unusable.**

Root cause — two independent bugs, both surfaced only on WSL2/Docker:

**Bug 1 — Staging buffer race → garbage output (correctness)**
- `fate_system::on_expert_copy()` reuses a single `prefetch.staging` pinned buffer across multiple `cudaMemcpyAsync` calls
- CPU `memcpy(staging, expertN)` overwrites the buffer before the GPU finishes reading it for expertN-1
- All pool slots end up with the last expert's weights → cache hits serve wrong weights → `?????` output
- Only triggers on WSL2: `cudaHostRegister` fails there, activating the staging fallback; native Linux uses direct pinned copies and the race doesn't occur
- **Fix:** remove the staging branch, always call `fate_prefetch_h2d(stream, dst, src_non_pinned, n)` directly — patch applied in `llamacpp-fate/patch-fate.py`, applied at Docker build time

**Bug 2 — `cudaHostRegister` failure → performance regression (unfixable on WSL2)**
- Without pinnable host pages, every H2D expert copy is synchronous (blocking CPU thread)
- 960 serialized PCIe copies per token (40 layers × 8 experts × 3 tensors) completely stalls the pipeline
- Pool hit rate is irrelevant — fill and prefetch copies are the bottleneck regardless
- **Root cause:** WSL2's virtual memory model prevents `cudaHostRegister` from pinning arbitrary host pages. Not fixable without native Linux.
- Mitigation options (if running on native Linux): (a) N staging buffers, one per expert in the loop; (b) detect WSL2 at init and disable prefetch

**Conclusion:** FATE correctness is fixed (patch exists). FATE performance on WSL2 is a hard blocker — independent of the correctness fix. Vanilla llama.cpp wins on this machine.

**GitHub issues filed on ongunm/llama-moe-cache:** [Bug 1 (correctness)](https://github.com/ongunm/llama-moe-cache/issues/1#issuecomment-4313401928) · [Bug 2 (WSL2 perf)](https://github.com/ongunm/llama-moe-cache/issues/2)

**Retry on native Linux:** `cudaHostRegister` works on native Linux → FATE should deliver its promised speedup. Worth retesting after migration.

**FATE is also the key unlock for bigger models** — see scaling analysis below.

---

### 📐 CPU-Offloaded MoE Scaling Limit

This is the fundamental constraint governing all future larger-model experiments.

For CPU-offloaded MoE, generation speed scales inversely with active parameter count:

```
tok/s ∝ PCIe_bandwidth / (active_experts × expert_size × num_layers)
```

Qwen3.6-35B-A3B achieves 19–25 tok/s because it has only **3B active params per token** (8+1 of 256 experts). Scaling up compounds the PCIe cost both from larger active param count AND larger per-expert tensors:

| Model | Active params | Relative PCIe load | Est. tok/s single-slot | Est. tok/s multi-agent |
|---|---|---|---|---|
| Qwen3.6-35B-A3B Q4_K_M | 3B | 1× baseline | 19–25 | **19–25** ✅ |
| ~70–80B MoE (A8B active) | 8B | ~2.7× | ~8 | ~3 |
| Llama-4 Scout 109B-A17B | 17B | ~5.7× | ~4 | ~1 |
| Qwen3-235B-A22B | 22B | ~7× | ~3 | unusable |

**Larger models on this machine are bottlenecked by PCIe bandwidth, not GPU compute.** Adding VRAM or faster GPU wouldn't help — the expert weights are in RAM and must transit the PCIe bus on every token.

**The unlock: FATE / HOBBIT on native Linux.** Once hot experts are cached in VRAM, PCIe is only hit on cache misses. At a 70%+ hit rate (plausible for real workloads with skewed expert activation), a 200B model could actually be *faster* than vanilla 35B offloading — you're doing VRAM reads instead of PCIe transfers for most experts. This is why HOBBIT's 9.93× claim is plausible: the baseline they're beating is exactly our current situation.

**Practical implication:** Don't bother testing GLM, MiniMax, or Qwen3-235B on this machine until migrated to native Linux with FATE working. The numbers will be disappointing for a different reason than quality.

### SOTA Frontier Models — Hardware Feasibility (Apr 2026)

Research verdict: **MiniMax-M2.7, Kimi-K2.6, GLM-5.1 are all infeasible** on 24 GB VRAM + 128 GB RAM. Not a performance question — a raw memory question.

| Model | Architecture | Q4 total size | Expert RAM needed | VRAM needed | Verdict |
|---|---|---|---|---|---|
| MiniMax-M2.7 | Dense ~110B | ~114 GB | N/A (dense, all in VRAM/RAM) | >> 24 GB | ❌ Exceeds system RAM |
| Kimi-K2.6 | MoE 1058B/A30B | ~529 GB | ~504 GB | ~25 GB | ❌ 4× over 128 GB RAM |
| GLM-5.1 | MoE ~1400B/A40B | ~650 GB | ~600 GB | ~50 GB | ❌ 5× over RAM, 2× over VRAM |

To run Kimi-K2.6 or GLM-5.1 with `-ot` expert offloading you'd need ~512 GB RAM minimum. That's a different class of machine.

**Interesting distilled variants found:**
- **`moonshotai/Kimi-Linear-48B-A3B-Instruct`** — dense distill of K2.6, 48B active. Q4_K_M ~24.5 GB (just over VRAM limit). IQ4_XS at ~18-20 GB would fit with headroom, leaving ~4-6 GB for KV. Worth watching for a community GGUF — 8-12 tok/s expected.
- **`THUDM/GLM-4-9B`** — older dense 9B from THUDM/Zhipu, ~4.7 GB Q4. Fits trivially but not representative of GLM-5.1 quality — different generation entirely.

---

### Static Expert Pinning — `-ot` Layer Knob

**What it is:** llama.cpp's `-ot` flag accepts a regex to route individual tensors to specific backends. By default all `ffn.*exps` tensors go to CPU. Restricting the regex to only match layers N+ keeps layers 0 through N-1 on GPU — a simple static expert cache.

**VRAM / throughput tradeoff:** Each layer of expert weights is ~400 MB at Q4_K_M. This is a direct knob:

| N (layers pinned) | Expert VRAM | Total model VRAM | KV headroom | Est. benefit |
|---|---|---|---|---|
| 0 (all CPU, default) | 0 GB | ~5.5 GB | ~18.5 GB | baseline |
| 8 (layers 0–7) | ~3.2 GB | ~8.7 GB | ~15.3 GB | modest |
| 16 (layers 0–15) | ~6.4 GB | ~11.9 GB | ~12.1 GB | moderate |
| 24 (layers 0–23) | ~9.6 GB | ~15.1 GB | ~8.9 GB | significant |

**Benchmark results (Q4_K_M):**

| Config | Single slot | Multi-agent (concurrent) | VRAM idle |
|---|---|---|---|
| N=0 (baseline) | ~20 tok/s | ~10 tok/s | ~5.5 GB |
| N=8 (synthetic) | 23.3 tok/s | 10.0 tok/s | 18.7 GB |
| N=16 (real-world OpenCode) | **32–36 tok/s** | 8–16 tok/s | 22.3 GB |

**Real-world N=16 OpenCode session (multi-turn, subagent spawned):**
- Single-slot sequential turns: **32–36 tok/s** generation consistently
- 2-slot concurrent (subagent overlap): drops to **8–16 tok/s**
- Prefill: **360–405 tok/s** — prefix cache `sim_best = 0.99x` means most turns only re-process a few hundred new tokens despite 50K+ total context
- Long 2540-token generation: **32.19 tok/s** sustained — no degradation over time
- N=16 at 22.3 GB VRAM is marginal for 4-agent workloads; fine for single-agent deep work

**Recommended defaults:**
- **Multi-agent (default): N=0** — only ~10 GB VRAM, 4×256K context headroom, model zoo coexistence possible
- **Single-agent deep work: N=16** — 32-36 tok/s, noticeably snappier, acceptable VRAM if not running other models

**Key insight:** The bigger win at N=0 isn't throughput — it's that **only ~10 GB total VRAM is consumed**, leaving ~14 GB free for KV cache across 4×256K slots and room to run a model zoo on the same card. N=0 + 4×256K + zero invalid tool calls is the sweet spot until FATE/HOBBIT on native Linux.

**FATE/HOBBIT is the real fix.** Static pinning is blunt — all experts in pinned layers stay on GPU even if never used, and you pay the full VRAM cost regardless of which experts actually fire. FATE/HOBBIT is dynamic — only hot experts stay resident, cold ones get evicted. That delivers the throughput benefit of N=16 *at the VRAM cost of N=0*. Static pinning's value is as a **ceiling measurement**: N=16 giving 32–36 tok/s single-slot tells you roughly what FATE should deliver on native Linux once the `cudaHostRegister` blocker is gone.

**`-ot` regex reference** (edit in `docker-compose.yml`):
```
N= 0  blk\.\d+\.ffn.*exps=CPU             # all CPU (default, max KV headroom)
N= 8  blk\.([89]|[1-3][0-9])\.ffn.*exps=CPU
N=16  blk\.(1[6-9]|[2-3][0-9])\.ffn.*exps=CPU
N=24  blk\.(2[4-9]|3[0-9])\.ffn.*exps=CPU
```

#### APEX I-Balanced Expert Pinning Sweep (Apr 2026)

Full N=0..11 sweep on APEX I-Balanced (23.8 GB). Benchmark: red-black tree implementation prompt (4096 max tokens). Quality check on N=0 and N=1: both PASS.

| N | Model buf (MiB) | VRAM Used (MiB) | VRAM Free (MiB) | tok/s | Notes |
|---|---|---|---|---|---|
| **0** | 1,614 | 18,098 | 6,225 | **19.15** | ← production default |
| 1 | 2,244 | 18,911 | 5,412 | 20.05 | KV on GPU |
| 2 | 2,874 | 19,199 | 5,124 | 19.85 | KV on GPU |
| 3 | 3,504 | 19,775 | 4,548 | 20.70 | KV on GPU |
| 4 | 4,134 | 20,350 | 3,973 | 20.45 | KV on GPU |
| 5 | 4,764 | 21,425 | 2,898 | 21.46 | KV on GPU |
| 6 | 5,292 | 22,011 | 2,312 | 21.77 | KV on GPU |
| 7 | 5,820 | 22,483 | 1,840 | 22.89 | KV on GPU |
| 8 | 6,382 | 23,071 | 1,252 | 22.13 | KV on GPU ← N=8 ceiling |
| 9 | 6,910 | 23,135 | 1,188 | 23.26 | ⚠️ KV spillover to RAM |
| 10 | 7,438 | 23,154 | 1,169 | 23.76 | ⚠️ KV spillover to RAM |
| 11 | 8,000 | 23,437 | 886 | 24.56 | ⚠️ KV spillover to RAM |

**Each APEX layer = ~628 MiB VRAM** (vs ~400 MiB for Q4_K_M — higher precision edge layers).

**Linear regression (N=0..8, KV fully on GPU):**
```
tok/s = 0.417 × N + 19.27    R² = 0.896
Gain per layer pinned: +0.42 tok/s (+2.2% per layer)
N=0 baseline: 19.3 tok/s  →  N=8 ceiling: 22.6 tok/s
```
N=9–11 are excluded from regression: the synthetic benchmark doesn't stress KV cache, so tok/s appears to keep rising — but under real 262K context load, KV spillover over PCIe would cause significant degradation. Hard OOM never triggered because 128 GB RAM absorbs unlimited KV overflow.

**N=0 is still the right production default** — the 10% tok/s gap vs N=8 is acceptable because:
1. Better quantization (KL max 4.53 vs Q4_K_M's 7.86) means fewer wasted tokens on bad plans and dead-end reasoning
2. 6.2 GB VRAM free keeps all 4×262K KV slots fully GPU-resident
3. FATE/HOBBIT on native Linux will close the speed gap without VRAM cost

**KV budget note:** `--ctx-size 1048576` is intentionally 4 × 262,144. This covers both usage modes with the same 10.9 GB KV allocation:
- **Multi-agent:** 4 slots × 262K = each agent gets the model's full native context
- **Single-agent extended:** 1 slot × 1M = full RoPE-extended context (model supports up to 1M via RoPE scaling)

The sweep data is valid for both cases — worst-case KV pressure is identical whether one agent fills the 1M budget or four agents each fill 262K.

---



#### HOBBIT (Tang et al., arXiv:2411.01433)

More sophisticated than FATE. Built on llama.cpp. **Code not released** — paper only as of Apr 2026.

| | FATE | HOBBIT |
|---|---|---|
| Cache tiers | GPU VRAM pool only | mmap (disk) → pinned SRAM → VRAM (3-tier) |
| Precision | Uniform | Mixed: hot experts = high precision, cold = low precision |
| Prefetch prediction | Cross-layer + temporal | Token-level + layer-level + sequence-level |
| Claimed speedup | ~3-5× (theoretical) | **9.93×** vs prior offloading systems |
| Code available | ✅ (buggy on WSL2) | ❌ paper only |

The stacked hierarchy is the key insight: experts start on disk (mmap'd), get pulled to pinned RAM on first access, then promoted to VRAM if hot. Mixed precision means a cache miss on a cold expert is cheaper (load at INT4, not FP16). Both of these directly address FATE's weaknesses.

**When code releases:** high priority to test on native Linux. The `cudaHostRegister` requirement for pinned SRAM tier means WSL2 would still be problematic for the SRAM→VRAM async path.

#### QuantumLeap / ExpertFlow

Similar expert offload acceleration ideas. To be researched — may solve or work around the pinned memory requirement differently.

---

### Speculative Decoding — Qwen3-1.7B as Draft

**What it is:** llama.cpp `--model-draft` + `--draft N`. Draft model proposes N tokens; main model verifies in one batched pass. If all accepted, N tokens for the cost of ~1 main pass → potential speedup proportional to acceptance rate.

**Draft model:** `Qwen3-1.7B-Q4_K_M.gguf` (~1 GB). 28 fully dense attention layers.

**Config:** `--parallel 1`, `--ctx-size 262144`, `--ctx-size-draft 262144`, `--cache-type-k/v-draft q4_0`, `--draft 5`, `--draft-p-min 0.6`. Draft KV = 8064 MiB. Total VRAM = 15.9 GB.

**Results: ~10–11 tok/s. Slower than vanilla 19 tok/s despite 100% observed acceptance rate.**

Why it failed — the draft model is the bottleneck:

| | Qwen3.6-35B main | Qwen3-1.7B draft |
|---|---|---|
| Attention layers | **10** (rest are DeltaNet O(1)) | **28** (fully dense) |
| Cost at 262K context | Scales well — DeltaNet is O(1)/token | Expensive — 28 full-attention layers all scale O(n) |
| Effective cost per draft token | Low | **High** — nearly matches main model |

The irony: Qwen3.6's hybrid DeltaNet architecture is fast *because* most layers are recurrent. A dense 1.7B draft ends up costing almost as much per token as the hybrid 35B main model at long contexts. The draft overhead cancels the savings from batched verification.

Additional overhead:
- `"the target and draft vocabs are not compatible — tokens will be translated"` — Qwen3.6 and Qwen3-1.7B have different vocab sizes; token translation adds per-token overhead
- DeltaNet checkpoint-based rollback (required when a draft token is rejected) adds cost on top of normal rejection overhead

**Conclusion:** Speculative decoding doesn't benefit hybrid-architecture MoE models with dense draft models. The technique assumes the draft is significantly cheaper than the main model — not true here. Would require a same-architecture draft (a hypothetical Qwen3.6-1.7B MoE hybrid that doesn't exist).

---

### MTP (Multi-Token Prediction) — Qwen3.6 Built-in Draft

**What it is:** Qwen3.6 was trained with multi-step MTP heads. In llama.cpp these can be injected into the GGUF (MTP tensors not included in standard GGUF releases) to propose N tokens without a separate draft model. Should avoid the vocab mismatch and architecture mismatch issues that killed external spec decode.

**Community work on Qwen3.5-27B (same architecture):** [NodeNestor/qwen3.5-27b-mtp-llamacpp](https://github.com/NodeNestor/qwen3.5-27b-mtp-llamacpp) + [quivent/qwen-mtp-tensors](https://github.com/quivent/qwen-mtp-tensors):
- MTP tensors (~800 MB) extracted from HF safetensors via range requests and injected into existing Q4_K_M GGUF
- Result: **12.5 tok/s vs 17 tok/s baseline — net negative** at 47.5% acceptance rate

**Why it still failed:** Same root cause as external spec decode — DeltaNet checkpoint/restore overhead:
- Each rejected draft token requires restoring recurrent state for all DeltaNet layers
- Qwen3.5-27B has 48 DeltaNet layers → ~150 MiB of state to checkpoint per reject
- 47.5% acceptance rate → break-even requires >70% OR near-zero checkpoint overhead
- Neither is achievable with current llama.cpp DeltaNet implementation

**Implication for Qwen3.6-35B-A3B:** Even fewer DeltaNet layers (30 vs 48) but adds MoE expert PCIe overhead on every draft-token eval. Net effect: likely similar or worse than Qwen3.5-27B results. The inject scripts (Qwen3.5-specific) would also need porting.

**Status:** Not attempted. Given NodeNestor's results on the same architecture class, very low probability of a positive outcome. Defer to native Linux, where DeltaNet checkpoint overhead may be lower without WSL2 virtualization overhead.

---

### MTP Injection — How It Would Work (For Reference)

The inject approach doesn't require re-quantizing the full model:
1. `download_mtp_tensors.py` — HTTP range requests to HF safetensors to download only the ~800 MB MTP head weights
2. `inject_mtp.py` — inserts tensors into existing GGUF in-place
3. llama.cpp detects and uses them for speculative verification

Scripts exist for Qwen3.5-27B in NodeNestor's repo. Qwen3.6 would need separate adaptation (different tensor names, 40 vs 64 layers).

---

### Why All Three Failed: A Common Thread

| Technique | What it assumes | Why it broke here |
|---|---|---|
| FATE | `cudaHostRegister` works (native Linux) | WSL2 blocks host page pinning → serial synchronous copies |
| Speculative decoding | Draft is much cheaper than main per token | DeltaNet main is O(1)/token; dense 1.7B draft is O(n)/token at long context |
| MTP (built-in draft) | Checkpoint overhead is low enough | DeltaNet state restore on rejection costs more than the draft saves (confirmed on Qwen3.5-27B, same arch) |

All three are sound techniques for their intended targets. None is compatible with the combination of WSL2/Docker + Qwen3.6's unusual DeltaNet hybrid architecture. **Vanilla CPU expert offloading at 19–25 tok/s is the right answer for this setup** — and for a 35B-class model at 262K context on a single 3090, that's genuinely competitive.

---

## 🔬 Quant Comparison: Q4_K_M vs Q8_0

**Goal:** Understand VRAM cost of Q8_0 vs Q4_K_M and whether quality improvement justifies the tradeoff.

Source: `unsloth/Qwen3.6-35B-A3B-GGUF`

| Quant | File size | GPU non-expert weights | CPU expert RAM | VRAM KV headroom | Single-slot | Multi-agent (4 slots) |
|---|---|---|---|---|---|---|
| **Q4_K_M** ✅ current | 19.9 GB | ~4 GB | ~16 GB | **~20 GB** | 19–25 tok/s | **19–25 tok/s** |
| **Q8_0** ❌ rejected | 36.9 GB | ~8 GB | ~29 GB | **~16 GB** | 14 tok/s | **~5 tok/s** |
| **MXFP4_MOE** ~~🧪 pending~~ | 21.7 GB | ~4–5 GB | ~17 GB | **~19 GB** | TBD | Superseded by APEX I-Balanced |

**KV cache behavior:** `--kv-offload` is a safety valve — KV lives on VRAM and only spills to system RAM if VRAM fills. At typical session lengths (4 slots × 50–100K tokens ≈ 4–8 GB KV), all quants keep KV fully on VRAM. Q8 has 4 GB less headroom but is otherwise identical.

### Q8_0 Experiment Result — ❌ REJECTED

**Single-slot synthetic:** 14.2 tok/s — acceptable but misleading.

**Multi-agent real-world (4 concurrent OpenCode slots):** **~5 tok/s — ~75% slower than Q4_K_M.**

Root cause: PCIe bandwidth is the bottleneck for CPU-offloaded expert loading. Q8 experts are 2× larger than Q4. With 4 agents generating simultaneously, all 4 slots compete for the same PCIe bus loading experts that are twice as heavy → effective throughput collapses to ~5 tok/s per slot. The degradation compounds under concurrency in a way the single-slot benchmark completely hides.

Multi-slot prefill degradation also observed in logs:
- Slot prefill alone: 148 tok/s
- Slot prefill + 1 concurrent: 70 tok/s  
- Slot prefill + 2 concurrent: 43 tok/s

**Verdict:** Q8_0 is unusable for multi-agent workloads on this setup. Q4_K_M stays. The marginal quality improvement (~0.1–0.3 ppl) doesn't come close to justifying a 75% throughput penalty.

### MXFP4_MOE — ⏭️ Superseded

Downloading (`unsloth/Qwen3.6-35B-A3B-GGUF`, 21.7 GB). **Superseded by APEX I-Balanced** before testing — APEX is the same size with MoE-aware layer-gradient precision and agentic imatrix calibration, KL max 4.53 vs baseline 7.86. No reason to benchmark MXFP4_MOE separately.

---

## 🗄️ Prompt Cache & KV Persistence (llama.cpp)

### In-session prompt cache (PR #16391) — ✅ Already working

llama.cpp server automatically caches full slot state (KV + DeltaNet recurrent state) in RAM across requests within the same server process:

```
srv    load_model: prompt cache is enabled, size limit: 8192 MiB
srv   prompt_save:  - saving prompt with length 19369, total state size = 264.155 MiB
srv        update:  - cache state: 2 prompts, 1029.984 MiB
```

The OpenCode system prompt (~19K tokens) is saved as a ~264 MiB state blob after the first request. Subsequent sessions on the same slot that share the same prefix skip re-prefill. **This runs by default with no config changes needed.**

Disable with `--cache-ram 0` if RAM is tight.

### Cross-restart persistence (`--slot-save-path`) — ⚠️ Limited by DeltaNet

llama.cpp supports saving slot state to disk and restoring on cold start:
```bash
--slot-save-path /cache/slots   # adds save/restore API endpoints
```
Explicit REST API:
- `POST /slots/{id}?action=save` + `{"filename": "opencode_sys.bin"}` → saves ~264 MiB to disk
- `POST /slots/{id}?action=restore` + `{"filename": "opencode_sys.bin"}` → restores on startup

**DeltaNet caveat:** The hybrid recurrent architecture forces full prompt re-processing when a slot is restored to a different sequence context (`forcing full prompt re-processing due to lack of cache data`). Cross-slot prefix sharing is entirely disabled (`cache_reuse is not supported by this context`). This means `--slot-save-path` may still require re-prefill in practice for Qwen3.6. Worth testing but not guaranteed to save prefill time.

Would be highly effective on a pure-attention model. On native Linux with FATE working, prefix caching would be a much bigger win.

### `--cache-reuse` — silently disabled for Qwen3.6

The `--cache-reuse 256` flag in our docker-compose is doing nothing:
```
srv    load_model: cache_reuse is not supported by this context, it will be disabled
```
DeltaNet recurrent state can't be partially reused between different sequences. **Removed from config** to avoid confusion.

---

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

## 🔮 Future Work

### Vision Encoder (mmproj) — Load & Test

Qwen3.6-35B-A3B is a **VLM** (Type: "Causal Language Model with Vision Encoder"). The vision encoder is available as a separate GGUF file in the unsloth repo and loads alongside the LLM via llama.cpp's `--mmproj` flag.

- **File:** `mmproj-F16.gguf` — **858 MB** (F16 precision, on `hf_cache` volume)
- **VRAM hit:** +1,070 MB at runtime (~200 MB runtime buffers over file size) → 16.1 GB total at N=0, 8.2 GB free
- **Encode latency:** ~554 ms per image (CUDA0 backend, 334 tensors)
- **Use case:** Playwright screenshot understanding in agentic coding, UI bug analysis, diagram reading
- **Status:** ✅ Downloaded and tested. Already loaded in docker-compose via `--mmproj /cache/gguf/mmproj-F16.gguf`
- **llama.cpp flag:** `--mmproj /cache/gguf/mmproj-F16.gguf` (already in docker-compose)

**Test results (2026-04-24):**
- ✅ Correctly identified a red 1×1 pixel
- ✅ Correctly described a real photo: OCR'd squeeze pouch label, identified tater tots, sippy cup, chair style, background details
- 🔑 **`enable_thinking` quirk:** model burns ~100+ tokens on a think block before the visual answer — set `max_tokens ≥ 1000` on vision requests or the response will be truncated/empty
- ⚠️ **Proxy note:** tested on port 8000 directly; proxy on 8001 image content-type passthrough not yet verified

---

### Fine-Tuning Experiments (QLoRA)

The `unsloth/Qwen3.6-35B-A3B` repo is specifically set up for Unsloth's QLoRA training pipeline. **24GB VRAM is likely sufficient** for LoRA on attention layers with short-to-medium sequences.

**Memory estimate (QLoRA, attention-only LoRA rank=16):**
| Component | VRAM |
|---|---|
| Base model NF4 (all experts loaded) | ~10 GB |
| LoRA adapters | ~300 MB |
| Optimizer states (LoRA only) | ~600 MB |
| Activations (batch=1, seq=2K) | ~2–4 GB |
| **Total** | **~13–15 GB ✅** |

**Planned experiments, by feasibility:**

| Experiment | Seq length | Feasibility | Approach |
|---|---|---|---|
| Style clone (texts, writing samples) | ~512–1K | ✅ easy | QLoRA, attn layers, small dataset |
| RLHF from session ratings (DPO) | ~4–8K | ✅ likely | DPO avoids reference model copy |
| Full agent session rollouts | 50K+ | ❌ needs chunking | Out of scope for 24GB |

**Why DPO for RLHF:** DPO (Direct Preference Optimization) collapses the reference model into a math term — no second model copy in VRAM. PPO requires a live reference model, doubling VRAM requirements. For "rate my sessions" RLHF, collect (chosen, rejected) response pairs and run DPO.

**Training stack:** Unsloth + `unsloth/Qwen3.6-35B-A3B` (BF16 base, training-patched). HuggingFace `trl` library for DPO trainer.

---

### Alternative Quantizations to Evaluate

#### APEX (Adaptive Precision for EXpert Models) — `mudler/Qwen3.6-35B-A3B-APEX-GGUF`

**97k downloads, 78 likes.** From the LocalAI team. MoE-aware imatrix quantization: applies different precision per expert based on activation statistics, minimizing worst-case divergence rather than average divergence.

Benchmarked vs our current UD-Q4_K_M on wikitext-2 perplexity + KL divergence:

| Quant | Size | PPL ↓ | KL mean ↓ | KL **max** ↓ | HellaSwag |
|---|---|---|---|---|---|
| Q8_0 (reference) | 35 GB | 6.720 | 0.0059 | 9.72 | 82.5% |
| **UD-Q4_K_M (current)** | **21 GB** | **6.736** | **0.0138** | **7.86** | **83.3%** |
| APEX I-Quality | 22 GB | 6.735 | 0.0141 | **5.69** | 82.5% |
| APEX I-Balanced | 24 GB | 6.727 | 0.0103 | **4.53** | 83.0% |

**Key insight:** APEX I-Balanced achieves **KL max 4.53** — lower than even Q8_0 (9.72). The imatrix dramatically cuts worst-case token divergence. In practice this means fewer catastrophic mispredictions on rare/complex tokens — potentially fewer tool call corruption events.

APEX I-Quality at 22 GB (+1 GB vs current) matches our PPL exactly but cuts KL max from 7.86 → 5.69. Worth testing as a drop-in swap. Both variants have GGUF available and include mmproj.

---

### Fine-Tune Variants to Evaluate

#### `hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled`
**4.45k downloads, 60 likes.** SFT fine-tune on Claude Opus 4.6 chain-of-thought traces. Goal: preserve Qwen3.6's agentic coding base while nudging toward structured Opus-style reasoning and more stable long-form problem solving. MMLU-Pro improved +32.85pp on a small sample (70 questions) — treat as directional signal only. Text-only training run (vision encoder not touched). No GGUF yet — check back.

**Priority:** High. If it improves reasoning depth without hurting tool calling, this is a direct win for agentic coding.

#### `HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive`
**389k downloads, 412 likes** — by far the most popular community variant. Full abliteration, 0/465 refusals tested. Available as Q4_K_M (21 GB) GGUF — drop-in swap for our current model. Includes its own mmproj. "Aggressive" = fully unlocked, no safety guardrails, may occasionally append short disclaimers from base training. Balanced variant coming.

**Priority:** Low for agentic coding (refusals are rarely an issue for code tasks), but useful for research/creative tasks where the base model gets overly cautious.

#### `huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated`
**2.79k downloads, 35 likes.** Abliteration via `remove-refusals-with-transformers`. Only BF16 available (no GGUF from this repo; Ollama version exists). Cruder approach than HauhauCS — proof-of-concept rather than polished release.

**Priority:** Low — HauhauCS is the better uncensored option with actual GGUF support.

---

**Key question for any fine-tune:** does it preserve tool calling reliability? Zero invalid tool calls is the baseline to beat.

---

### MXFP4_MOE — ⏭️ Superseded

`Qwen3.6-35B-A3B-MXFP4_MOE.gguf` (21.7 GB) is downloaded on the hf_cache volume. Was intended as a quality upgrade over Q4_K_M via imatrix calibration — but **APEX I-Balanced supersedes it**. APEX is the same size, has MoE-aware layer-wise precision gradients, imatrix calibration on agentic/tool-calling traces, and a measured KL max of 4.53 vs Q4_K_M's 7.86. No need to benchmark MXFP4_MOE — APEX is the better quant at the same file size.

---

## Hardware Notes

- **FP8 KV cache:** Works on 3090 (SM 8.6) with FlashInfer backend (Mistral, Qwen, Qwen3MoE). Does NOT work with Triton backend (Gemma 4).
- **MXFP4:** GPT-OSS-20B's quantization format. Supported via custom vLLM wheel.
- **NVFP4:** NVIDIA's format for Nemotron. Currently Blackwell (SM 10.0) only.
- **CPU KV offload (`--kv-offloading-size`):** Extends concurrency (multiple sequences), NOT per-sequence max length. vLLM's startup validator requires 1 full max-model-len sequence to fit entirely in GPU KV.
