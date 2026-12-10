// l2probe_all: ../l2probe.hip with machine-readable output and a lower threshold.
//
// One GPU thread walks a 1 MiB L2-resident ring and times each walk on the constant 100 MHz clock.
// A walk that L2 lost (cleared) takes 2-3x the typical time; a walk the GPU was suspended in
// (preempted) takes the typical time plus the suspension (0.7-0.8 ms on a 0.9 ms walk). Every walk
// over `ratio` x the median is printed as "SLOW <unix seconds> <us> <ratio>", so both show.
//
// Build: hipcc -O2 --offload-arch=gfx950 -o l2probe_all l2probe_all.hip
// Run:   ./l2probe_all [seconds=35] [device=0] [ratio=1.3]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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
constexpr unsigned kStride = 128 / sizeof(unsigned);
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
      i = next[i];
      sum += i;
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
  double ratio = argc > 3 ? atof(argv[3]) : 1.3;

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
  CHECK(hipDeviceSynchronize());

  auto launch_time = std::chrono::system_clock::now();
  printf("START %.6f %s\n", std::chrono::duration<double>(launch_time.time_since_epoch()).count(), bus_id);
  fflush(stdout);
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
  double t_launch = std::chrono::duration<double>(launch_time.time_since_epoch()).count();
  printf("WALKS %u median_us %.1f first_us %.1f\n", n, median / ticks_per_us, walk_ticks[0] / ticks_per_us);
  for (unsigned w = 1; w < n; w++) {
    if (walk_ticks[w] < ratio * median) continue;
    printf("SLOW %.6f %.1f %.2f\n", t_launch + walk_start[w] / ticks_per_us * 1e-6,
           walk_ticks[w] / ticks_per_us, (double)walk_ticks[w] / median);
  }
  return 0;
}
