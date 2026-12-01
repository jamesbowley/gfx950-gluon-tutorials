# Kernel benchmarking on MI355X and MI350X: progress update (timing and caches)

The goal is one standard, trustworthy way to time GPU kernels on AMD Instinct GPUs. This update covers how to time and how to handle the caches. Power will be analyzed once there is a reliable recipe for timing and cache initialization; the early observations so far are summarized briefly at the end.

## Summary: the recommended recipe

0. **Test kernel.** Most results below use a simple memory read, because the bytes it moves are known exactly and one setting (its size) takes it from launch-bound to bandwidth-bound. The memory-read results come from MI355X, because on MI350X a full-speed read runs into the power limit (see the correction in section 0).
1. **Timing.** Put one CUDA/HIP event pair around the whole region of interest. For per-kernel detail on longer kernels, use the rocprofv3 kernel trace. Nothing shorter than an empty kernel (about 1.6 us) can be timed.
2. **Graphs.** Always replay the kernels as a HIP graph, with about 4 ms of work per graph, so that launch cost drops out.
3. **Cache.** Rotate through several copies of the buffers instead of running a cache-clearing kernel.
4. **How many copies.** ~~Use ceil(256 MiB / set size) + 2 sets, where a set is one copy of every tensor the kernel touches, outputs included. A set of 256 MiB or more needs only 2.~~ Superseded: see the correction in section 4.
5. **Before timing.** Run one 256 MiB read after initializing the buffers to clear out leftover writes.
6. **At least 8 sets**, even when the rule in point 4 asks for fewer, to average out memory placement.
7. **Instruction cache.** Do not flush it. The most realistic benchmark runs a kernel together with the kernels that surround it in a real workload.

## 0. Why a memory read, and why not on MI350X

A memory read is the simplest kernel there is. It does no arithmetic, the bytes it moves are known exactly, and the firmware's memory-traffic counter confirms it: 0.99 times the bytes divided by the time. One setting, its size, covers everything from a few KiB, where only launch cost matters, to 1 GiB, where only memory bandwidth matters.

On MI355X the 1 GiB read reaches 7.1 TB/s at 1,152 W, well below the 1,400 W limit. ~~On MI350X, power rises in a straight line with bandwidth, and every full-speed read sits at the 1,000 W limit (5.2 to 5.9 TB/s). Its time then depends on the power state, not just the memory, so it is a poor reference kernel there.~~

> **Correction (30 Nov 2026):** The figure below and the struck-through text are withdrawn. They were measured on `gbt350-odcdh5-wbd2`, which was a non-prime MI350X ([DCLABOPS-38327](https://amd.atlassian.net/browse/DCLABOPS-38327)). On a prime MI350X the power limiter is active during the 1 GiB read, but it lowers only the compute clock (the fabric and memory clocks stay at 1,500 and 1,900 MHz), so the read stays bandwidth-bound. The limit costs it about 1% (6.92 to 6.86 TB/s). That still makes it a poorer reference kernel there than on MI355X: the limiter only engages about 140 ms after idle, so the read's time depends on its history, and timing methods differ by 0.5 to 1.2% because of it, the same size as the effects this update measures.

**Withdrawn figure (see the correction above):**

<img width="1200" height="720" alt="01_fig0_read_power_mi350x" src="https://github.com/user-attachments/assets/4fa51001-8521-43fe-9574-6c287cc04a66" />

*~~Blue: reads with fewer workgroups stay below the limit and follow the trend line. Red: every full-grid read is pinned at 1,000 W.~~*

## 1. Timing: one event pair around the region, rocprofv3 for long kernels

The same 1 GiB read (about 150 us), run 1,000 times in a plain loop and timed five ways, shows which methods can be trusted for a long kernel. One event pair around the whole loop and the rocprofv3 trace without events agree. Events around every kernel read high, and they slow the whole run, because each one leaves a 10 us idle gap after its kernel.

<img width="1950" height="910" alt="02_fig1_methods_1gib" src="https://github.com/user-attachments/assets/9f1e8f2f-549a-4208-9bc0-d9f2607401fa" />

*Bandwidth of each iteration (higher means a shorter measured time). Black (one event pair around the whole loop) and red (the rocprofv3 trace without events) agree. Blue and cyan (events around every kernel) read slow. On the right, the diamonds show what each whole run delivered: every run with events, including the one traced in orange, delivers about 6.7 TB/s instead of 7.1 TB/s, because of the gaps.*

- **Events.** Each event record is a command the GPU itself has to process, at about 4.7 us of GPU time. That is easy to see with a small kernel: an event pair around each 1 MiB read adds about 9.4 us of GPU time per iteration, several times the kernel itself. One pair around a whole region of a second or more spreads that cost over every kernel in it, where it no longer shows. So use one pair around the whole region, never one per kernel.
- **rocprofv3.** For a long kernel like this, the trace without events agrees with the event pair and also gives each kernel's own time. It has a cost too, but that stays hidden until the kernel gets short enough to reach the trace's floor (point 2).

## 2. Always use graphs, of about 4 ms

Shrink the read to 1 MiB and a plain loop stops measuring the kernel. One event pair around the loop reads 9.4 us per kernel, while the trace shows each kernel taking 2.95 us. An empty kernel launched the same way reads 7.7 us. When a kernel is shorter than the time the host takes to launch the next one, the GPU sits waiting, and the loop measures the host.

<img width="1950" height="910" alt="03_fig2a_plain_loop_1mib" src="https://github.com/user-attachments/assets/774b05f1-5108-46fd-86b6-efebfd7e7223" />

*Black: one event pair around the loop, 9.4 us per kernel. Red: the kernels themselves, 2.95 us. Grey: an empty kernel, which takes almost as long per iteration as the read.*

<img width="1740" height="124" alt="04_1MB_loop" src="https://github.com/user-attachments/assets/12111ae5-fd1d-4f4e-8b40-e0f0636fbfe1" />

*A system trace of the same loop. Top: each launch call on the host takes about 6 us. Bottom: each short kernel starts only after its launch call has finished, so the GPU sits idle most of the time, waiting for the host.*

How much the launch costs depends on the launcher and the CPU: 2.5 us per kernel from C++ and 7.2 us through Triton on the MI355X host, and 9.3 us through Triton on the MI350X host. So a plain loop of short kernels measures the launcher and the host CPU as much as the kernel.

<img width="1430" height="494" alt="05_fig2b_launch_cost" src="https://github.com/user-attachments/assets/31a04624-8a1d-4b4f-b607-79eb53c563af" />

*Host time per launch for three ways of launching the same kernel. rocprofv3 adds another 5 to 6 us.*

A graph removes that dependence: it submits all its kernels at once, so they run back to back whatever the launcher or CPU. The same 1 MiB read replayed as a graph reads 2.72 us per kernel with one event pair, which is the real time. In the same run the trace reads 4.28 us, which is the trace's floor, not the kernel.

<img width="1950" height="910" alt="06_fig2c_graph_1mib" src="https://github.com/user-attachments/assets/829ce4fd-b8bb-40de-967f-e6d6606f64d8" />

*Black: one event pair around the graph replay, 2.72 us per kernel, the real time. Red: the rocprofv3 trace, stuck at its floor. Dashed grey: an empty kernel, 1.55 us.*

<img width="1733" height="130" alt="07_1MB_graph" src="https://github.com/user-attachments/assets/160ec4e0-4596-4ad8-988f-89eec66302d7" />

*A system trace of graph replays. Top: one graph launch call of about 35 us submits a whole graph of kernels, and the host then just waits for them to finish. Bottom: the kernels run back to back with no host in the way. (The trace draws each queued kernel from the end of the previous one, so read this for the absence of host gaps, not for kernel times.)*

With kernels running back to back, two floors become visible:

- **The kernel floor.** The empty kernel takes 1.55 us back to back on MI355X (1.67 us on MI350X), which is the cost of a dispatch. Reads up to 8 MiB take 1.7 to 1.9 us whatever their size. Nothing faster than this can be timed.
- **The trace floor.** rocprofv3 reports the larger of the real time and about 4.2 us. Above that it agrees with the event pair to within 1.4%, so use it for per-kernel detail only on kernels longer than about 5 us.

<img width="1170" height="650" alt="08_fig2d_timing_floor" src="https://github.com/user-attachments/assets/207f563e-60ad-494a-b862-1d07dfac1911" />

*The read replayed as a graph, from 64 KiB to 64 MiB. Black: the real time per kernel from one event pair, close to the kernel floor up to 8 MiB. Red: the rocprofv3 trace, flat at its 4.2 us floor until the kernel is longer than that, then in agreement.*

Each graph replay still costs about 2.4 us on the GPU (3.3 us for an empty kernel). To keep that below 0.1% of the measurement, each graph should hold at least 4 ms of work.

<img width="1040" height="598" alt="09_fig2e_graph_overhead" src="https://github.com/user-attachments/assets/2cd5d756-3087-4a55-8c80-eb2662775783" />

*Time per kernel for 10,000 kernels of a 1 MiB read, grouped into graphs of different sizes. From about 1,000 kernels per graph the replay cost no longer shows.*

## 3. A warm cache flatters the kernel: rotate, don't clear

A kernel timed in a loop on the same buffers finds its data already in cache from the second run onward. That makes a memory read look 10 to 11% faster and a memory-bound skinny GEMM 23 to 34% faster. Even a power-bound square GEMM looks 5% faster, because less memory traffic leaves more power for the compute dies.

<img width="1200" height="720" alt="10_fig3_warm_cache" src="https://github.com/user-attachments/assets/7b9a8c0d-dbfe-4509-8e01-bde2dd693ba9" />

*How much faster each kernel looks with one set of buffers than with enough sets to be cold.*

A cache-clearing kernel between runs is the wrong fix. It adds a kernel that a real workload doesn't have, its time has to be taken out again, and it changes the GPU's power state. Inserting even a short do-nothing kernel between runs made a power-bound GEMM 0.7% faster, because it gives the GPU a brief rest under its power limit. With a 512 MiB clearing read between runs, the GPU averaged 1,360 W instead of running at its 1,400 W limit: it is no longer the power state of a real workload. The better approach is a rotating buffer: several copies (sets) of every tensor, used in turn, so that each run finds its data gone from the cache without any extra kernel.

## 4. How many sets: ~~ceil(256 MiB / set size) + 2~~

> **Correction (30 Nov 2026):** The rule below is superseded, for two reasons.
>
> - **256 MiB of other data between two visits is not enough.** The Infinity Cache is not a plain 256 MiB least-recently-used cache. Data that has been read twice survives up to about 512 MiB of other traffic. On a skinny GEMM with 40 MiB sets, 8 to 10 sets were cold in one repeat but left up to 7% cached in the next, which read 2.4% fast. 14 sets, which give 512 MiB, were cold every time.
> - **Non-temporal loads don't count.** A `.cg` load doesn't put its data in the cache, so it pushes nothing out. A GEMM that streams its 1 GiB weight with `.cg` loads read 1.3 to 2.0% slow with 8 whole sets, because its small tensors stayed partly cached.
>
> **What replaces it** is not settled yet. Nothing survived 512 MiB of cached traffic between two uses, and only default loads and stores count toward it. How many copies to rotate, and how to build the ring, will follow once there is a settled way to measure steady state. The cache findings are in `cache_rotating_buffers.md`, sections "Four small experiments" and "What a rotating buffer has to respect".

~~The last-level cache (the Infinity Cache) holds 256 MiB. In the worst access order, the last data one run touches is the first data the next visit to that set touches. In between, only the other sets pass through the cache, so together they must fill it. That gives ceil(256 MiB / set size) + 1 sets.~~

~~In a few cases that still left 1 to 4% of the data in cache: the smallest reads (32 and 64 MiB sets), three GEMM shapes and one GEMM tile size. One extra set covers them, hence + 2. A set of 256 MiB or more is cold with 2 sets. The common "twice the cache size" rule asks for too much with small sets and too little with large ones.~~

<img width="1200" height="720" alt="11_fig4_rotating_sets" src="https://github.com/user-attachments/assets/f4d52272-e7cb-4970-8cfe-e80488e3f038" />

*A memory read in its worst access order. Each curve jumps from all-cached to cold once there are enough sets. The stars mark the recommended count, which is cold in every case.*

## 5. Read 256 MiB before timing to clear leftover writes

About half of what a kernel writes stays in the cache as unwritten ("dirty") data, even through a full second of idle. Whatever runs next pays to write it back. After a 512 MiB write, the next 16 runs of a 16 MiB read (256 MiB in total) are 1.5 to 1.9 times slower, and the 17th is normal. One large read before timing removes this. It has to be a read: a write would leave new dirty data behind.

<img width="1200" height="720" alt="12_fig5_dirty_writes" src="https://github.com/user-attachments/assets/8c3b7d8b-b741-4002-82de-fc82eab2c27b" />

*Red: after a 512 MiB write, the first 256 MiB of reads are slow. Blue: with one large read in between, every dispatch is normal from the start.*

On MI350X, varying the size of that read shows that 256 MiB is enough and 512 MiB adds nothing:

| Read after a 512 MiB write | Slow 16 MiB dispatches |
|---|---|
| none | 14 |
| 128 MiB | 6 |
| 192 MiB | 2 |
| 256 MiB or more | 0 |

## 6. Use at least 8 sets

Each set is a separate memory allocation, and where it lands in memory changes how fast the kernel runs on it, by more than the measurement noise. A rotation's average therefore depends a little on which sets it happened to get. More sets average this out. The example below is a 128 x 128 tiled read, chosen because it is a particularly bad case. With 1 or 2 sets the result can be off by up to 1.4%; with 8 sets, by 0.3 to 0.5%. The other cases measured show less (0.1 to 0.4% with 8 sets), so 8 is not always necessary, but it costs little where memory allows.

<img width="1200" height="720" alt="13_fig6_set_placement" src="https://github.com/user-attachments/assets/7d84b025-8792-46f0-8adf-5f40ba4e08b0" />

*95th-percentile error of the mean over N randomly chosen sets, compared with the mean over all 32, for two separate allocations.*

## 7. No point in clearing the instruction cache

Code that is no longer in the instruction cache does cost time, but an instruction-cache flush kernel captures only the smallest part of it. The flush only forces the code to be fetched again from L2. In a real workload, the other kernels usually push the code out of L2 and the Infinity Cache as well.

For a kernel with a lot of straight-line code at low occupancy, the flush adds 4 to 5% (nothing at all above 64 KB of code). Code that has to come from the Infinity Cache adds 6 to 14%, and code from memory 14 to 23%. Real GEMMs, whose code is small and loops, change by only about 1% in any case. The flush is also an extra kernel (4 to 6.5 us) that changes the power state around a power-bound kernel, as in point 3.

<img width="1200" height="720" alt="14_fig7_icache" src="https://github.com/user-attachments/assets/a0db2f32-4e99-4d01-b0de-9fbdc08d05ef" />

*A kernel of straight-line code, one wave per SIMD. Grey: after a flush kernel. Orange and red: with the code really evicted to the Infinity Cache or to memory.*

The realistic benchmark is a kernel timed together with the kernels that surround it in a real workload. That puts the GPU in the right power state and fills the caches the way they would really be.

## Still in progress: power and clock

The full power analysis comes next, once the timing and cache-initialization recipe above is settled, so that power effects can be measured without timing or cache artefacts mixed in. It will set the last part of the recipe: how long to warm up, how long a period to measure over, and when to stop measuring.
