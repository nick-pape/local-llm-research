# FATE Expert Cache — WSL2 Performance Fix Plan

> Analysis of Bug 2 (cudaHostRegister failure → sync copies → 3-5 tok/s)
> and concrete implementation plan for the cudaMallocHost pool fix.

---

## Task A: cudaHostRegister on WSL2 — Research Findings

### Definitive answer: NOT fixable on WSL2

`cudaHostRegister` is **architecturally unsupported** on WSL2. This is not a
driver bug, a missing flag, or a Docker configuration issue. It's a fundamental
limitation of how WSL2's Hyper-V VM manages memory:

- WSL2 runs a real Linux kernel inside a lightweight Hyper-V VM
- GPU access uses GPU-PV (paravirtualized passthrough), not bare-metal MMIO
- `cudaHostRegister` needs to pin *existing* host pages in the IOMMU so the GPU
  DMA engine can access them directly — but the guest's physical pages are
  virtual from the host's perspective, making IOMMU pinning impossible
- No Docker flag (`--privileged`, `--ipc=host`, `--cap-add`, `--shm-size`) helps
  because the limitation is at the hypervisor layer, not the container layer
- No WSL `.wslconfig` setting changes this
- This applies to all CUDA 12.x versions including 12.6, all Windows 11 builds,
  all NVIDIA driver versions as of 2025

**What works:** `cudaMallocHost` / `cudaHostAlloc` — these allocate *new* pinned
pages through the GPU-PV driver, which can set up the DMA mapping at allocation
time. This is our fix path.

### What FATE does with cudaHostRegister

In `ggml-cuda.cu` lines 5374-5395, `fate_prefetch_pin_memory()`:
```cpp
bool fate_prefetch_pin_memory(const void * ptr, size_t size) {
    // Page-aligns the pointer, then tries three flag variants:
    const unsigned int flags[] = {
        cudaHostRegisterDefault,
        cudaHostRegisterPortable,
        cudaHostRegisterMapped
    };
    for (auto f : flags) {
        cudaError_t err = cudaHostRegister((void *)aligned_start, aligned_size, f);
        if (err == cudaSuccess) return true;
        cudaGetLastError(); // clear error
    }
    // All three fail on WSL2 → returns false
}
```

Called from `fate_system::init()` for every expert tensor (gate/up/down × 40
layers = 120 tensors). On WSL2, all 120 calls fail silently — the `pinned`
counter stays 0 but execution continues.

### Consequence: all cudaMemcpyAsync calls become synchronous

When `cudaMemcpyAsync` is called with a non-pinned host source pointer, CUDA
cannot use DMA. Instead it falls back to a synchronous copy that blocks the
calling CPU thread until the transfer completes. This means:

- Each H2D expert copy takes ~40µs (1MB ÷ 25 GB/s PCIe 3.0 x16)
- Per token: 40 layers × 8 experts × 3 tensors = **960 copies**
- Serialized: 960 × 40µs = **38.4ms per token** just for copies
- Plus the 960 CPU-thread blocks prevent ANY overlap with GPU compute
- Result: **~3-5 tok/s** (vs 19 tok/s vanilla which avoids the copy overhead
  because it uses `ggml_backend_tensor_set_async` with the main stream)

---

## Task B: cudaMallocHost Pool Fix — Design

### Core Idea

Replace `cudaHostRegister` (pin mmap'd model memory) with a pool of
`cudaMallocHost` staging buffers. For each expert prefetch:

1. `memcpy(pool_buf, mmap_src, size)` — CPU-to-CPU, ~15 GB/s, ~67µs per 1MB
2. `cudaMemcpyAsync(gpu_dst, pool_buf, size, stream)` — truly async DMA, returns
   immediately, GPU DMA engine handles the 1MB transfer at ~12.5 GB/s

With pipelining, step 1 of expert N+1 overlaps with step 2 of expert N.

### How many staging buffers?

**Per layer-transition prefetch:** the `on_expert_copy()` hot path iterates
over predicted experts for the *next* layer. With cross-layer + temporal
prediction, typically 8-16 experts predicted, × 3 tensor kinds = 24-48 copies
per transition.

The loop is sequential in the current code — it iterates `predicted` experts
and for each calls `fate_prefetch_h2d()`. With a pool, we need enough buffers
so that by the time we wrap around, the first buffer's async transfer has
completed.

**Sizing analysis:**
- CPU memcpy: 1MB @ 15 GB/s = **67µs**
- cudaMemcpyAsync launch overhead: **~5µs** (just queuing, non-blocking)
- GPU DMA transfer: 1MB @ 12.5 GB/s = **80µs** (happens in background)

So each iteration takes ~72µs of CPU time, and the GPU transfer takes ~80µs.
After queuing buffer[0], by the time we've done 2 more iterations (~144µs),
buffer[0]'s GPU transfer is definitely done. **4-8 staging buffers** would be
more than sufficient with a generous safety margin. Let's use **8 buffers**
(8 × 1.5MB ≈ **12MB** — trivial).

Actually, to be safe and simple, use **N_STAGING = 24** (one per expert-tensor
in a single layer's prefetch batch = 8 experts × 3 kinds). This way we never
need to sync mid-batch. Memory cost: 24 × 1.5MB = **36MB** — still trivial.

### Expected Performance

**Per-token prefetch cost (pipelined):**
- 48 predicted expert-tensors × 72µs CPU time each = **3.5ms CPU**
- GPU DMA runs in parallel, total: 48 × 80µs = 3.8ms on the DMA engine
- Pipelined, the critical path is **~3.8ms** (GPU DMA dominates slightly)
- Plus overhead: ~0.5ms for loop logic, barrier
- **Total: ~4.3ms per token for prefetch**

But this overlaps with GPU compute on the main stream (the barrier is GPU-side
only). If GPU compute per layer takes ~2.5ms (40 layers × 2.5ms = 100ms per
token → 10 tok/s for vanilla compute), we have **ample overlap**.

**Cache hit path (unchanged):** D2D copy at ~500 GB/s, ~2µs per expert tensor.
Cache hit cost per token: 960 × 2µs = ~1.9ms. Negligible.

**Projected throughput:**
- Cache cold start: ~10 tok/s (limited by prefetch pipeline filling cache)
- Steady state (>90% hit rate): **15-25 tok/s** (approaching vanilla or better)
- Compare to current broken: 3-5 tok/s

### Where exactly does the change go?

**Two files need changes:**

#### 1. `src/llama-fate.h` — Add staging pool to `fate_prefetcher`

```cpp
struct fate_prefetcher {
    // ... existing members ...

    // Staging pool for WSL2 workaround (cudaMallocHost buffers)
    static const uint32_t N_STAGING = 24;
    void * staging_pool[N_STAGING] = {};  // pinned buffers
    size_t staging_pool_size = 0;         // size of each buffer
    uint32_t staging_idx = 0;             // round-robin index

    // Remove the old single staging buffer:
    // void * staging = nullptr;
    // size_t staging_size = 0;
};
```

#### 2. `src/llama-fate.cpp` — Three changes

**Change A: `fate_prefetcher::init()` — allocate pool instead of single buffer**

Replace:
```cpp
staging_size = max_expert_bytes + 512;
staging = fate_prefetch_alloc_pinned(staging_size);
```
With:
```cpp
staging_pool_size = max_expert_bytes + 512;
uint32_t alloc_ok = 0;
for (uint32_t i = 0; i < N_STAGING; i++) {
    staging_pool[i] = fate_prefetch_alloc_pinned(staging_pool_size);
    if (staging_pool[i]) alloc_ok++;
}
fprintf(stderr, "FATE: pinned staging pool: %u × %.1fMB = %.1fMB\n",
        alloc_ok, (float)staging_pool_size / (1024*1024),
        (float)alloc_ok * staging_pool_size / (1024*1024));
```

**Change B: `on_expert_copy()` layer-transition loop — use pool round-robin**

Replace the inner copy logic:
```cpp
// OLD (the staging race / direct fallback):
if (prefetch.staging && copy_n <= prefetch.staging_size) {
    memcpy(prefetch.staging, src, copy_n);
    fate_prefetch_h2d(prefetch.stream, dst_ptr, prefetch.staging, copy_n);
} else {
    fate_prefetch_h2d(prefetch.stream, dst_ptr, src, copy_n);
}
```
With:
```cpp
// Use round-robin pinned staging buffer for truly async H2D
uint32_t si = prefetch.staging_idx % fate_prefetcher::N_STAGING;
if (prefetch.staging_pool[si] && copy_n <= prefetch.staging_pool_size) {
    memcpy(prefetch.staging_pool[si], src, copy_n);
    fate_prefetch_h2d(prefetch.stream, dst_ptr, prefetch.staging_pool[si], copy_n);
    prefetch.staging_idx++;
} else {
    fate_prefetch_h2d(prefetch.stream, dst_ptr, src, copy_n);
}
```

This is safe because:
- Each buffer in the pool is used by at most one in-flight `cudaMemcpyAsync`
- By the time `staging_idx` wraps around (after N_STAGING iterations), the
  earliest buffer's GPU DMA is long complete (~80µs transfer, ~1.7ms until
  reuse with N_STAGING=24)
- No sync point needed between iterations

**Change C: `fate_prefetcher::shutdown()` — free pool**

Replace:
```cpp
if (staging) { fate_prefetch_free_pinned(staging); staging = nullptr; }
```
With:
```cpp
for (uint32_t i = 0; i < N_STAGING; i++) {
    if (staging_pool[i]) { fate_prefetch_free_pinned(staging_pool[i]); staging_pool[i] = nullptr; }
}
```

**Also apply the same pattern in `worker_fn()`.** The worker thread's job loop
also calls `fate_prefetch_h2d()` with the source pointer directly. If those
sources are also unpinned mmap'd memory, the worker needs the same staging
treatment. This is the `on_layer_done()` → `submit()` → `worker_fn()` path.
However, looking at the code more carefully, `worker_fn()` is only called from
the background worker thread which processes jobs submitted by `on_layer_done()`.
The `on_expert_copy()` hot path does its OWN inline prefetch loop (the
layer-transition block) that does NOT use the worker thread. So there are
**two code paths** that do H2D copies:

1. **Inline path** in `on_expert_copy()` (the layer-transition loop) — this is
   the main target, handles the critical-path prefetch
2. **Worker thread path** via `on_layer_done()` → `submit()` → `worker_fn()` —
   this handles the temporal prediction prefetch asynchronously

Both paths need the staging pool. For the worker thread, we could either:
- Give it its own set of staging buffers (another 24 × 1.5MB = 36MB)
- Share the same pool with mutex protection
- Or simply have the worker thread use a separate round-robin counter

Simplest: give the worker thread its own counter (`staging_idx_worker`) into
the same pool, but offset by N_STAGING/2. Actually, even simpler: make the
pool large enough (48 buffers) and give each path its own non-overlapping
range: buffers [0..23] for the inline path, [24..47] for the worker.

**Revised: N_STAGING = 48, with inline using [0..23] and worker using [24..47].**
Memory: 48 × 1.5MB = **72MB**. Still trivial relative to 128GB RAM.

---

## Task C: Fork vs Patch — Recommendation

### Recommendation: **Fork the repo, maintain our own branch**

Reasons:

1. **Complexity exceeds regex patching.** The staging-pool fix touches:
   - Header file (new struct members)
   - Init function (pool allocation)
   - Hot path (round-robin logic in two places)
   - Shutdown (cleanup)
   - A regex patch for this would be fragile and unmaintainable

2. **The FATE fork is stale.** Last commit was the initial implementation.
   The author (Ongun Manav) has responded to issues but no code changes.
   We can't rely on upstream fixing this.

3. **Our changes are WSL2-specific but also improve correctness generally.**
   The staging race (Bug 1) affects any platform where `cudaHostRegister`
   fails. The pool approach is strictly better than the single-buffer approach
   even on native Linux.

4. **Easy to contribute upstream.** Fork → fix → PR to `ongunm/llama-moe-cache`.
   If accepted, we can switch back to upstream. If not, we maintain our fork.

### Implementation plan:

```
nick-pape/llama-moe-cache  (fork of ongunm/llama-moe-cache)
├── main                   (tracks upstream)
└── wsl2-staging-pool      (our fix branch, Dockerfile points here)
```

**Step 1:** Fork `ongunm/llama-moe-cache` to `nick-pape/llama-moe-cache`

**Step 2:** Create branch `wsl2-staging-pool`, apply both fixes:
- Commit 1: Remove single-staging-buffer race (current patch-fate.py logic)
- Commit 2: Replace cudaHostRegister fallback with cudaMallocHost pool

**Step 3:** Update Dockerfile:
```dockerfile
# Before:
RUN git clone --depth=1 https://github.com/ongunm/llama-moe-cache.git .
COPY patch-fate.py /build/patch-fate.py
RUN python3 /build/patch-fate.py

# After:
RUN git clone --depth=1 --branch wsl2-staging-pool \
    https://github.com/nick-pape/llama-moe-cache.git .
# No patches needed — fixes are in the branch
```

**Step 4:** PR to upstream `ongunm/llama-moe-cache` with:
- Title: "Fix staging buffer race + add cudaMallocHost pool for WSL2"
- Links to the existing issues #1 and #2
- Performance numbers from testing

**Step 5:** Keep `patch-fate.py` in the repo as documentation / fallback.

### Alternative considered: enhanced patch script

We *could* write a more complex `patch-fate.py` that does AST-level patching
(or uses `sed`/`patch` with unified diffs). But this is brittle against any
upstream changes and much harder to review, test, and contribute back.

---

## Appendix: Complete Diff Preview

### `src/llama-fate.h` changes

```diff
 struct fate_prefetcher {
     static const uint32_t N_KINDS = 4;
+    static const uint32_t N_STAGING = 48;

     void * stream = nullptr;
-    void * staging = nullptr;
-    size_t staging_size = 0;
+    void * staging_pool[N_STAGING] = {};
+    size_t staging_pool_buf_size = 0;
+    uint32_t staging_idx_inline = 0;  // round-robin for on_expert_copy path
+    uint32_t staging_idx_worker = 24; // round-robin for worker_fn path
```

### `src/llama-fate.cpp` — init

```diff
-    staging_size = max_expert_bytes + 512;
-    staging = fate_prefetch_alloc_pinned(staging_size);
-    if (staging) {
-        fprintf(stderr, "FATE: pinned staging buffer: %.1fMB\n",
-                (float)staging_size / (1024*1024));
-    }
+    staging_pool_buf_size = max_expert_bytes + 512;
+    uint32_t alloc_ok = 0;
+    for (uint32_t i = 0; i < N_STAGING; i++) {
+        staging_pool[i] = fate_prefetch_alloc_pinned(staging_pool_buf_size);
+        if (staging_pool[i]) alloc_ok++;
+    }
+    staging_idx_inline = 0;
+    staging_idx_worker = N_STAGING / 2;
+    fprintf(stderr, "FATE: pinned staging pool: %u/%u × %.1fMB = %.1fMB\n",
+            alloc_ok, N_STAGING,
+            (float)staging_pool_buf_size / (1024*1024),
+            (float)alloc_ok * staging_pool_buf_size / (1024*1024));
```

### `src/llama-fate.cpp` — on_expert_copy hot path

```diff
-                        if (prefetch.staging && copy_n <= prefetch.staging_size) {
-                            memcpy(prefetch.staging, src, copy_n);
-                            fate_prefetch_h2d(prefetch.stream, dst_ptr, prefetch.staging, copy_n);
-                        } else {
-                            fate_prefetch_h2d(prefetch.stream, dst_ptr, src, copy_n);
-                        }
+                        uint32_t si = prefetch.staging_idx_inline % (fate_prefetcher::N_STAGING / 2);
+                        void * sbuf = prefetch.staging_pool[si];
+                        if (sbuf && copy_n <= prefetch.staging_pool_buf_size) {
+                            memcpy(sbuf, src, copy_n);
+                            fate_prefetch_h2d(prefetch.stream, dst_ptr, sbuf, copy_n);
+                            prefetch.staging_idx_inline++;
+                        } else {
+                            fate_prefetch_h2d(prefetch.stream, dst_ptr, src, copy_n);
+                        }
```

### `src/llama-fate.cpp` — worker_fn

```diff
     void fate_prefetcher::worker_fn() {
         while (true) {
             // ... job dequeue ...
             for (auto & j : work) {
-                fate_prefetch_h2d(stream, j.dst, j.src, j.n);
+                uint32_t si = staging_idx_worker % N_STAGING;
+                if (si < N_STAGING / 2) si += N_STAGING / 2; // stay in worker half
+                void * sbuf = staging_pool[si];
+                if (sbuf && j.n <= staging_pool_buf_size) {
+                    memcpy(sbuf, j.src, j.n);
+                    fate_prefetch_h2d(stream, j.dst, sbuf, j.n);
+                    staging_idx_worker++;
+                } else {
+                    fate_prefetch_h2d(stream, j.dst, j.src, j.n);
+                }
             }
```

### `src/llama-fate.cpp` — shutdown

```diff
-    if (staging) { fate_prefetch_free_pinned(staging); staging = nullptr; }
+    for (uint32_t i = 0; i < N_STAGING; i++) {
+        if (staging_pool[i]) { fate_prefetch_free_pinned(staging_pool[i]); staging_pool[i] = nullptr; }
+    }
```

---

## Next Steps

1. Fork `ongunm/llama-moe-cache` to `nick-pape/llama-moe-cache`
2. Apply the changes above to `wsl2-staging-pool` branch
3. Build in Docker, test with Qwen3.6-35B-A3B
4. Measure: cache hit rate, tok/s, compare to vanilla 19 tok/s baseline
5. If successful, file PR upstream
6. Update `model-comparison-3090.md` with new numbers
