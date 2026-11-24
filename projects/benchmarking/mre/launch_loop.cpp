// Plain loop of kernel launches from C++ (no Python), for the launcher-overhead comparison in
// launcher_test.py. Prints the host time per launch (enqueue only), the time per kernel from one event
// pair around the loop, and the loop's host time to the final synchronize.
//
//   hipcc -O2 --offload-arch=gfx950 launch_loop.cpp -o launch_loop
//   ./launch_loop empty|read <n>
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("%s\n", hipGetErrorString(e)); return 1; } } while (0)

__global__ void empty_kernel(float* x) {}

// 1 MiB of fp32 read with 16-byte loads, 4096 blocks of 256 threads (the Triton read kernel's launch
// shape), one partial sum per block.
typedef float vec4 __attribute__((ext_vector_type(4)));

__global__ void read_kernel(const float4* __restrict__ x, float* out, int n4) {
    const vec4* xv = reinterpret_cast<const vec4*>(x);
    float acc = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        vec4 v = __builtin_nontemporal_load(&xv[i]);
        acc += v.x + v.y + v.z + v.w;
    }
    if (threadIdx.x == 0) out[blockIdx.x] = acc;
}

int main(int argc, char** argv) {
    const char* kind = argc > 1 ? argv[1] : "empty";
    int n = argc > 2 ? atoi(argv[2]) : 2000;
    const int blocks = 4096, threads = 256, n4 = (1 << 20) / 16;
    float4* x;
    float* out;
    CHECK(hipMalloc(&x, n4 * sizeof(float4)));
    CHECK(hipMemset(x, 0, n4 * sizeof(float4)));
    CHECK(hipMalloc(&out, blocks * sizeof(float)));
    bool empty = strcmp(kind, "empty") == 0;
    auto launch = [&]() {
        if (empty) hipLaunchKernelGGL(empty_kernel, dim3(1), dim3(threads), 0, 0, out);
        else hipLaunchKernelGGL(read_kernel, dim3(blocks), dim3(threads), 0, 0, x, out, n4);
    };
    for (int i = 0; i < 200; ++i) launch();
    CHECK(hipDeviceSynchronize());
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    auto t0 = std::chrono::steady_clock::now();
    CHECK(hipEventRecord(a, 0));
    for (int i = 0; i < n; ++i) launch();
    CHECK(hipEventRecord(b, 0));
    auto t1 = std::chrono::steady_clock::now();
    CHECK(hipEventSynchronize(b));
    auto t2 = std::chrono::steady_clock::now();
    float ms = 0;
    CHECK(hipEventElapsedTime(&ms, a, b));
    double enq = std::chrono::duration<double, std::micro>(t1 - t0).count() / n;
    double host = std::chrono::duration<double, std::micro>(t2 - t0).count() / n;
    printf("{\"launcher\": \"hip\", \"kernel\": \"%s\", \"n\": %d, \"enqueue_us\": %.3f, \"pair_us\": %.3f, \"host_us\": %.3f}\n",
           kind, n, enq, ms * 1e3 / n, host);
    return 0;
}
