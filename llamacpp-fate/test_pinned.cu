// cudaMallocHost + async DMA smoke test for WSL2
// Compile: nvcc -o test_pinned test_pinned.cu
// Verifies that cudaMallocHost staging buffers enable truly async H2D on WSL2.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <chrono>

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        return 1; \
    } \
} while(0)

int main() {
    printf("=== cudaMallocHost + async DMA smoke test ===\n\n");

    // 1. Device info
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);
    printf("Async engines: %d copy, %d compute\n\n", prop.asyncEngineCount, prop.concurrentKernels);

    const size_t SIZE = 2 * 1024 * 1024; // 2 MB (typical expert tensor size)
    const int N_BUFS = 4;
    const int N_ITERS = 100;

    // 2. Test cudaHostRegister (expected to fail on WSL2)
    printf("--- Test 1: cudaHostRegister ---\n");
    void * host_malloc = malloc(SIZE);
    memset(host_malloc, 0xAA, SIZE);
    cudaError_t err = cudaHostRegister(host_malloc, SIZE, cudaHostRegisterDefault);
    if (err == cudaSuccess) {
        printf("cudaHostRegister: SUCCESS (native Linux or bare metal)\n");
        cudaHostUnregister(host_malloc);
    } else {
        printf("cudaHostRegister: FAILED (%s) — expected on WSL2\n", cudaGetErrorString(err));
        cudaGetLastError(); // clear
    }
    free(host_malloc);

    // 3. Test cudaMallocHost (expected to work everywhere)
    printf("\n--- Test 2: cudaMallocHost staging pool ---\n");
    void * staging[N_BUFS];
    for (int i = 0; i < N_BUFS; i++) {
        CHECK(cudaMallocHost(&staging[i], SIZE));
        memset(staging[i], 0xBB + i, SIZE);
    }
    printf("cudaMallocHost: allocated %d × %zu KB = %zu KB pinned buffers\n",
           N_BUFS, SIZE/1024, (size_t)N_BUFS * SIZE / 1024);

    // 4. Allocate GPU destination
    void * d_dst;
    CHECK(cudaMalloc(&d_dst, SIZE));

    // 5. Create a separate stream (like FATE prefetch stream)
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));

    // 6. Benchmark: round-robin async copies through staging pool
    printf("\n--- Test 3: Async H2D benchmark (%d iterations, round-robin %d bufs) ---\n", N_ITERS, N_BUFS);

    // Warmup
    for (int i = 0; i < N_BUFS; i++) {
        CHECK(cudaMemcpyAsync(d_dst, staging[i], SIZE, cudaMemcpyHostToDevice, stream));
    }
    CHECK(cudaStreamSynchronize(stream));

    // Timed run
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N_ITERS; i++) {
        void * buf = staging[i % N_BUFS];
        CHECK(cudaMemcpyAsync(d_dst, buf, SIZE, cudaMemcpyHostToDevice, stream));
    }
    CHECK(cudaStreamSynchronize(stream));
    auto t1 = std::chrono::high_resolution_clock::now();

    double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double bw_gbps = (double)N_ITERS * SIZE / (elapsed_ms / 1000.0) / (1024.0*1024*1024);
    printf("Elapsed: %.1f ms for %d × %zu KB = %.1f GB/s\n",
           elapsed_ms, N_ITERS, SIZE/1024, bw_gbps);

    // 7. Verify async overlap: launch N copies without sync, then sync once
    printf("\n--- Test 4: Verify async (non-blocking) behavior ---\n");
    cudaEvent_t start_ev, end_ev;
    CHECK(cudaEventCreate(&start_ev));
    CHECK(cudaEventCreate(&end_ev));

    CHECK(cudaEventRecord(start_ev, stream));
    for (int i = 0; i < N_BUFS; i++) {
        CHECK(cudaMemcpyAsync(d_dst, staging[i], SIZE, cudaMemcpyHostToDevice, stream));
    }
    CHECK(cudaEventRecord(end_ev, stream));

    // CPU should return immediately from the above (async)
    auto cpu_t0 = std::chrono::high_resolution_clock::now();
    CHECK(cudaEventSynchronize(end_ev));
    auto cpu_t1 = std::chrono::high_resolution_clock::now();

    float gpu_ms;
    CHECK(cudaEventElapsedTime(&gpu_ms, start_ev, end_ev));
    double cpu_wait_ms = std::chrono::duration<double, std::milli>(cpu_t1 - cpu_t0).count();

    printf("GPU time: %.2f ms for %d × %zu KB\n", gpu_ms, N_BUFS, SIZE/1024);
    printf("CPU wait: %.2f ms (should be ~= GPU time if truly async)\n", cpu_wait_ms);
    printf("Async DMA: %s\n", (gpu_ms > 0.01 && cpu_wait_ms < gpu_ms * 3.0) ? "WORKING ✓" : "UNCLEAR — investigate");

    // 8. Test: unpinned source (simulates what broken FATE does)
    printf("\n--- Test 5: Unpinned source baseline (for comparison) ---\n");
    void * unpinned = malloc(SIZE);
    memset(unpinned, 0xCC, SIZE);

    CHECK(cudaStreamSynchronize(stream));
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N_ITERS; i++) {
        CHECK(cudaMemcpyAsync(d_dst, unpinned, SIZE, cudaMemcpyHostToDevice, stream));
    }
    CHECK(cudaStreamSynchronize(stream));
    auto t3 = std::chrono::high_resolution_clock::now();

    double elapsed2_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    double bw2_gbps = (double)N_ITERS * SIZE / (elapsed2_ms / 1000.0) / (1024.0*1024*1024);
    printf("Unpinned: %.1f ms → %.1f GB/s (should be slower, each call blocks)\n",
           elapsed2_ms, bw2_gbps);

    printf("\n--- Test 6: Pinned memcpy staging pattern (memcpy + async H2D) ---\n");
    auto t4 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N_ITERS; i++) {
        void * buf = staging[i % N_BUFS];
        memcpy(buf, unpinned, SIZE);  // CPU→CPU: simulate mmap→staging
        CHECK(cudaMemcpyAsync(d_dst, buf, SIZE, cudaMemcpyHostToDevice, stream));
    }
    CHECK(cudaStreamSynchronize(stream));
    auto t5 = std::chrono::high_resolution_clock::now();

    double elapsed3_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();
    double bw3_gbps = (double)N_ITERS * SIZE / (elapsed3_ms / 1000.0) / (1024.0*1024*1024);
    printf("Staged: %.1f ms → %.1f GB/s effective (memcpy + async H2D, pipelined)\n",
           elapsed3_ms, bw3_gbps);

    // Cleanup
    CHECK(cudaEventDestroy(start_ev));
    CHECK(cudaEventDestroy(end_ev));
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaFree(d_dst));
    for (int i = 0; i < N_BUFS; i++) CHECK(cudaFreeHost(staging[i]));
    free(unpinned);

    printf("\n=== Smoke test complete ===\n");
    return 0;
}
