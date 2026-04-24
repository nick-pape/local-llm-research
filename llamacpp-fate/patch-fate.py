"""Patch llama-fate.cpp to fix the staging-buffer race condition.

On WSL2/Docker, cudaHostRegister fails so FATE allocates a pinned staging
buffer via cudaMallocHost. The on_expert_copy layer-transition loop then
reuses that single staging buffer across multiple cudaMemcpyAsync calls
without syncing between them:

    memcpy(staging, expert_A, n)
    cudaMemcpyAsync(pool_slot_A, staging, n, stream)  # async - not done yet
    memcpy(staging, expert_B, n)                       # ← overwrites staging!
    cudaMemcpyAsync(pool_slot_B, staging, n, stream)

By the time the GPU reads staging for pool_slot_A, it contains expert_B's
data. All prefetched pool slots end up with the last expert's data, so every
cache-hit copy serves wrong weights → garbage (?????) model output.

Fix: remove the staging-buffer branch and always use the direct path.
cudaMemcpyAsync with non-pinned host memory is effectively synchronous, so
this is correct (though not async). The prefetch still provides value because
the copies happen while the main stream is executing earlier-layer ops.
"""
import re
import sys

PATH = "src/llama-fate.cpp"

src = open(PATH).read()

old_pattern = (
    r"if \(prefetch\.staging && copy_n <= prefetch\.staging_size\) \{\s*"
    r"memcpy\(prefetch\.staging, src, copy_n\);\s*"
    r"fate_prefetch_h2d\(prefetch\.stream, dst_ptr, prefetch\.staging, copy_n\);\s*"
    r"\} else \{\s*"
    r"fate_prefetch_h2d\(prefetch\.stream, dst_ptr, src, copy_n\);\s*"
    r"\}"
)
new_code = "fate_prefetch_h2d(prefetch.stream, dst_ptr, src, copy_n);"

result, count = re.subn(old_pattern, new_code, src)

if count == 0:
    print("ERROR: staging-buffer pattern not found in llama-fate.cpp", file=sys.stderr)
    sys.exit(1)

print(f"Patched {count} staging-buffer race occurrence(s) in {PATH}")
open(PATH, "w").write(result)
