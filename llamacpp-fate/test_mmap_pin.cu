// Test cudaHostRegister specifically on mmap'd file-backed memory
// This is what FATE actually does: mmap the GGUF, then cudaHostRegister the expert tensors
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        return 1; \
    } \
} while(0)

int main() {
    const size_t SIZE = 4 * 1024 * 1024; // 4 MB

    printf("=== mmap + cudaHostRegister test ===\n\n");

    // 1. Test with anonymous mmap (like malloc but explicit)
    printf("--- Test A: anonymous mmap ---\n");
    void * anon = mmap(NULL, SIZE, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if (anon == MAP_FAILED) { perror("mmap anon"); return 1; }
    memset(anon, 0xAA, SIZE);

    cudaError_t err = cudaHostRegister(anon, SIZE, cudaHostRegisterDefault);
    printf("cudaHostRegister(anon mmap, Default): %s\n", err == cudaSuccess ? "SUCCESS" : cudaGetErrorString(err));
    if (err == cudaSuccess) cudaHostUnregister(anon);
    else cudaGetLastError();

    err = cudaHostRegister(anon, SIZE, cudaHostRegisterPortable);
    printf("cudaHostRegister(anon mmap, Portable): %s\n", err == cudaSuccess ? "SUCCESS" : cudaGetErrorString(err));
    if (err == cudaSuccess) cudaHostUnregister(anon);
    else cudaGetLastError();

    err = cudaHostRegister(anon, SIZE, cudaHostRegisterReadOnly);
    printf("cudaHostRegister(anon mmap, ReadOnly): %s\n", err == cudaSuccess ? "SUCCESS" : cudaGetErrorString(err));
    if (err == cudaSuccess) cudaHostUnregister(anon);
    else cudaGetLastError();

    // 2. Test with file-backed mmap (this is what GGUF loading does)
    printf("\n--- Test B: file-backed mmap ---\n");
    const char * tmpfile = "/tmp/test_mmap_file";
    int fd = open(tmpfile, O_CREAT|O_RDWR|O_TRUNC, 0644);
    if (fd < 0) { perror("open"); return 1; }
    ftruncate(fd, SIZE);
    void * fbacked = mmap(NULL, SIZE, PROT_READ|PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (fbacked == MAP_FAILED) { perror("mmap file"); return 1; }
    memset(fbacked, 0xBB, SIZE);

    err = cudaHostRegister(fbacked, SIZE, cudaHostRegisterDefault);
    printf("cudaHostRegister(file mmap, Default): %s\n", err == cudaSuccess ? "SUCCESS" : cudaGetErrorString(err));
    if (err == cudaSuccess) cudaHostUnregister(fbacked);
    else cudaGetLastError();

    err = cudaHostRegister(fbacked, SIZE, cudaHostRegisterPortable);
    printf("cudaHostRegister(file mmap, Portable): %s\n", err == cudaSuccess ? "SUCCESS" : cudaGetErrorString(err));
    if (err == cudaSuccess) cudaHostUnregister(fbacked);
    else cudaGetLastError();

    err = cudaHostRegister(fbacked, SIZE, cudaHostRegisterReadOnly);
    printf("cudaHostRegister(file mmap, ReadOnly): %s\n", err == cudaSuccess ? "SUCCESS" : cudaGetErrorString(err));
    if (err == cudaSuccess) cudaHostUnregister(fbacked);
    else cudaGetLastError();

    // 3. Test with READ-ONLY file-backed mmap (closest to --no-mmap=false GGUF)
    printf("\n--- Test C: read-only file-backed mmap ---\n");
    fd = open(tmpfile, O_RDONLY);
    void * ro_fbacked = mmap(NULL, SIZE, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ro_fbacked == MAP_FAILED) { perror("mmap ro file"); return 1; }

    err = cudaHostRegister(ro_fbacked, SIZE, cudaHostRegisterDefault);
    printf("cudaHostRegister(ro file mmap, Default): %s\n", err == cudaSuccess ? "SUCCESS" : cudaGetErrorString(err));
    if (err == cudaSuccess) cudaHostUnregister(ro_fbacked);
    else cudaGetLastError();

    err = cudaHostRegister(ro_fbacked, SIZE, cudaHostRegisterReadOnly);
    printf("cudaHostRegister(ro file mmap, ReadOnly): %s\n", err == cudaSuccess ? "SUCCESS" : cudaGetErrorString(err));
    if (err == cudaSuccess) cudaHostUnregister(ro_fbacked);
    else cudaGetLastError();

    // 4. Bandwidth comparison if file-backed register worked
    printf("\n--- Test D: bandwidth comparison ---\n");
    void * d_dst;
    CHECK(cudaMalloc(&d_dst, SIZE));
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));

    // Pinned via cudaMallocHost
    void * pinned;
    CHECK(cudaMallocHost(&pinned, SIZE));
    memcpy(pinned, anon, SIZE);

    auto bench = [&](const char * label, void * src) {
        // warmup
        for (int i = 0; i < 10; i++)
            cudaMemcpyAsync(d_dst, src, SIZE, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        // timed
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < 100; i++)
            cudaMemcpyAsync(d_dst, src, SIZE, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double gbps = 100.0 * SIZE / (ms / 1000.0) / (1024.0*1024*1024);
        printf("  %-30s: %6.1f ms → %5.1f GB/s\n", label, ms, gbps);
    };

    bench("cudaMallocHost (pinned)", pinned);
    bench("anonymous mmap (unpinned)", anon);
    bench("file-backed mmap (unpinned)", fbacked);

    // If cudaHostRegister worked on file-backed, test registered version
    err = cudaHostRegister(fbacked, SIZE, cudaHostRegisterDefault);
    if (err == cudaSuccess) {
        bench("file-backed mmap (registered)", fbacked);
        cudaHostUnregister(fbacked);
    }

    // Cleanup
    cudaFreeHost(pinned);
    cudaStreamDestroy(stream);
    cudaFree(d_dst);
    munmap(anon, SIZE);
    munmap(fbacked, SIZE);
    munmap(ro_fbacked, SIZE);
    unlink(tmpfile);

    printf("\n=== done ===\n");
    return 0;
}
