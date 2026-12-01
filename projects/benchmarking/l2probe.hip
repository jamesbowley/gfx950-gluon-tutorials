// l2probe: detect when something clears a GPU's L2 cache.
//
// A single GPU thread walks a 1 MiB buffer (small enough to stay in L2) over
// and over, timing each walk with the GPU's constant-rate wall clock. While the
// buffer stays in L2 every walk takes about the same time. If something flushes
// or invalidates L2, the next walk has to fetch from memory and is much slower.
//
// Build: hipcc -O2 -o l2probe l2probe.hip
// Run:   ./l2probe [seconds=35] [device=0]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

#define CHECK(x)                                                              \
  do {                                                                        \
    hipError_t e = (x);                                                       \
    if (e != hipSuccess) {                                                    \
      fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e));           \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

constexpr unsigned kBufElems = (1 << 20) / sizeof(unsigned);
constexpr unsigned kStride = 128 / sizeof(unsigned);  // one load per 128-byte cache line
constexpr unsigned kMaxWalks = 1 << 20;

__global__ void probe(const unsigned* next, unsigned long long run_ticks,
                      unsigned long long* walk_start, unsigned* walk_ticks,
                      unsigned* num_walks, unsigned* sink) {
  if (threadIdx.x != 0) return;
  unsigned long long t0 = wall_clock64();
  unsigned i = 0, n = 0, sum = 0;
  while (n < kMaxWalks) {
    unsigned long long start = wall_clock64();
    if (start - t0 > run_ticks) break;
    do {
      i = next[i];  // each load depends on the previous one
      sum += i;     // used below, so the compiler can't delete the walk
    } while (i != 0);
    walk_start[n] = start - t0;
    walk_ticks[n] = wall_clock64() - start;
    n++;
  }
  *num_walks = n;
  *sink = sum;
}

int main(int argc, char** argv) {
  int seconds = argc > 1 ? atoi(argv[1]) : 35;
  int dev = argc > 2 ? atoi(argv[2]) : 0;

  CHECK(hipSetDevice(dev));
  char bus_id[32];
  CHECK(hipDeviceGetPCIBusId(bus_id, sizeof bus_id, dev));
  int clock_khz;
  CHECK(hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate, dev));
  double ticks_per_us = clock_khz / 1000.0;

  std::vector<unsigned> next(kBufElems, 0);
  for (unsigned j = 0; j < kBufElems; j += kStride) next[j] = (j + kStride) % kBufElems;

  unsigned *d_next, *d_walk_ticks, *d_num_walks, *d_sink;
  unsigned long long* d_walk_start;
  CHECK(hipMalloc(&d_next, kBufElems * sizeof(unsigned)));
  CHECK(hipMalloc(&d_walk_start, kMaxWalks * sizeof(unsigned long long)));
  CHECK(hipMalloc(&d_walk_ticks, kMaxWalks * sizeof(unsigned)));
  CHECK(hipMalloc(&d_num_walks, sizeof(unsigned)));
  CHECK(hipMalloc(&d_sink, sizeof(unsigned)));
  CHECK(hipMemcpy(d_next, next.data(), kBufElems * sizeof(unsigned), hipMemcpyHostToDevice));

  printf("GPU %d (%s): probing L2 for %d s...\n", dev, bus_id, seconds);
  fflush(stdout);
  auto launch_time = std::chrono::system_clock::now();
  probe<<<1, 64>>>(d_next, (unsigned long long)seconds * clock_khz * 1000, d_walk_start,
                   d_walk_ticks, d_num_walks, d_sink);
  CHECK(hipDeviceSynchronize());

  unsigned n;
  CHECK(hipMemcpy(&n, d_num_walks, sizeof n, hipMemcpyDeviceToHost));
  std::vector<unsigned long long> walk_start(n);
  std::vector<unsigned> walk_ticks(n);
  CHECK(hipMemcpy(walk_start.data(), d_walk_start, n * sizeof(unsigned long long), hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(walk_ticks.data(), d_walk_ticks, n * sizeof(unsigned), hipMemcpyDeviceToHost));

  std::vector<unsigned> sorted(walk_ticks.begin() + 1, walk_ticks.end());
  std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
  unsigned median = sorted[sorted.size() / 2];
  printf("%u walks. Typical walk %.0f us, first (cold-cache) walk %.0f us.\n", n,
         median / ticks_per_us, walk_ticks[0] / ticks_per_us);
  printf("Walks more than 2x slower than typical:\n");

  // Walk 0 starts with a cold cache, so skip it.
  for (unsigned w = 1; w < n; w++) {
    if (walk_ticks[w] < 2 * median) continue;
    auto t = launch_time + std::chrono::microseconds((long long)(walk_start[w] / ticks_per_us));
    time_t secs = std::chrono::system_clock::to_time_t(t);
    long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch()).count() % 1000;
    char hms[16];
    strftime(hms, sizeof hms, "%H:%M:%S", localtime(&secs));
    printf("  %s.%03ld  %6.0f us  (%.1fx)\n", hms, ms, walk_ticks[w] / ticks_per_us,
           (double)walk_ticks[w] / median);
  }
  return 0;
}
