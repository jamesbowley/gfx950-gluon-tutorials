# Experiments to run

These are short runs, a few minutes on one idle GPU each, and none of them needs the long power
runs. Setup, and the runs that reproduce the existing results, are in the "Reproducing" section of
[kernel_timing.md](kernel_timing.md). Run those first, starting with the power check, on the same
GPU as these.

Run from `mre/` with `HIP_VISIBLE_DEVICES=<gpu>`. A result goes into the document of its part:
[kernel_timing.md](kernel_timing.md) (how to time), [cache_rotating_buffers.md](cache_rotating_buffers.md)
(cache and memory) or [power_clock.md](power_clock.md) (power and clock), and only if it changes
or supports a statement there. Anything else goes in [timing_notes.md](timing_notes.md).

## Done (23 Nov 2026)

- **1. The 1 GiB read as a graph:** one pair 150.5 us (150.4 to 150.7), trace 150.2 us, against
  151.3 us (one pair) and 150.8 us (trace) in the plain loop: all within 0.5%. Added to "The
  method" in `kernel_timing.md`.
- **2. Where the trace becomes accurate:** the trace reads max(real time, about 4.3 us). From
  36 MiB (4.3 us) on it is within 1.2% of the real time and slightly low (40 MiB: 4.83 against
  4.88 us; 60 MiB: 7.71 against 7.78 us). Points added to `sweep_graph.png`.
- **5. First event pair dropped** from the statistics and the figures (`opening.py` `load`): the
  1 GiB event spread goes from 6.9 to 2.6 us. All runs replotted.
- **6. Same statistic for every method:** `opening.csv` now gives, for every method, the mean,
  median, min and max over the 3 processes, the process std and the per-iteration std.
  `kernel_timing.md` quotes the mean.
- **7. Graph-only size sweep as a PNG:** `results/opening/sweep_n1000/sweep_graph.png` replaces
  the Mermaid chart.
- **3. Graph size** (`opening.py --replays R`, 24 Nov): at 10,000 kernels in total, graphs of
  10 / 100 / 1000 kernels read 1.89 / 1.58 / 1.56 us (empty) and 3.00 / 2.75 / 2.74 us (1 MiB).
  So use at least 100 kernels per graph (about 3 us per replay). A single replay of 1000 reads 6
  to 11% higher than 10 (start-up after idle). Added to "The method".
- **4. Launcher overhead** (`launcher_test.py`, 24 Nov): host time per launch 7.2 / 8.9 us
  (Triton, empty / 1 MiB), 3.6 / 3.7 us (compiled kernel's `run()` directly), 2.5 / 2.7 us (C++
  `hipLaunchKernelGGL`). Added to `kernel_timing.md`.

## Done (24 Nov 2026): graph overhead, idle, the recipe

- **Graph-replay overhead** (`graph_size.py`, `results/graph_size/`): each replay costs about
  3.3 us on the GPU (empty kernel; 2.4 to 2.9 us for the 1 MiB read), the same with the host out
  of the way. Minimum graph duration G = c / 0.001, about 3.3 ms; the method uses 4 ms. For the
  1 GiB read only graphs of 1 kernel are visibly slower (about 1%). Section "Graph overhead" of
  `kernel_timing.md` (1 MiB read only; the rest in `timing_notes.md`). The 32 MiB read's cache
  hit rate depends on the graph size: in `cache_rotating_buffers.md`.
- **Coming out of idle** (`idle_ramp.py`, `results/idle_ramp/`): every kernel pays a one-time cost
  around the first dispatch, growing with the idle gap (10 to 20 us after 100 ms for the shorter
  reads, 23 to 48 us after 5 s). Kernels that depend on the clock
  then ramp while it dips: the 64 MiB read (6 rotating buffers, not power-bound) runs 1 to 2% slow
  from 2 to 10 ms after 10 ms or more of idle; the power-bound GEMM up to 35% slow for about 20 ms.
  The 1 GiB read has no ramp. Warm-up 50 ms for every kernel. The trace (even started before the
  idle gap) inflates or misses the first-dispatch cost; its ramp agrees with the event pairs.
  In [power_clock.md](power_clock.md).
- **The recipe** (`timing_common/graph_time.py`, `recipe_check.py`, `results/recipe/`): within
  0.33% of the best values above on the empty kernel, the 1 MiB and 1 GiB reads and the GEMM.
- **1001 iterations, the first dropped** (`opening.py`): every method runs n + 1 kernels and drops
  the first, and graph mode replays the graph once, untimed, before the timed replays. The
  reproducing runs were redone with it.

## To investigate: the one-time cost after idle

After 100 ms or more of idle, the first two dispatches of the 1 MiB read start 30 to 39 us apart
instead of 10 us, while the kernel's own span does not change (`idle_ramp.py`, stamps table).
Candidates: the command processor or its firmware waking up, a clock domain outside the compute
dies, or the first doorbell after idle. A test: the same idle gaps with a kernel that only writes
`s_memrealtime` at start, and the host's doorbell time from `rocprofv3 --sys-trace`, to see where
the 20 to 30 us falls.

## To investigate: the slow first dispatch

The first timed dispatch after the inputs are copied from the host is 1.2 to 1.6x its steady time;
every later dispatch, including the first visit to each other set, is normal. No clock explains it
(compute, fabric and memory clocks are steady through the copy and the dispatch;
`results/rotating/init3`). A 512 MiB read of an unrelated buffer before timing removes most of it
(1.09x), about 10 ms of arithmetic only part (1.18x), and even after GPU initialization plus a
read the first dispatch is 1.27x. Address translation (TLB) for the pages the copy engine wrote is
possible, but only the first dispatch is slow although every set has its own new pages, and
touching a different buffer helps. Tests that would separate the candidates:
- **TLB:** after the copy, touch one 4 KiB line per 2 MiB of the sets with a tiny kernel; if that
  removes it, it is translation. Also count translation misses on that dispatch under `--pmc`
  (`TCP_UTCL1_TRANSLATION_MISS_sum`; `--pmc` keeps translations between dispatches, unlike the
  caches, so the count is valid). Against it: cold translations cost under 1% for in-order reads
  of large allocations, even at 128 GiB of rotation (`tlb.md`).
- **Idle:** no copy, just the same idle gap (about 7 ms) before the first dispatch. Partly answered
  by `idle_ramp.py`: after 1 to 10 ms of idle the first dispatch is only 2 to 4% slow (1 GiB and
  1 MiB reads), so a 7 ms gap alone does not explain 1.2 to 1.6x.
- **Copy engine:** the same copy done by a kernel instead of `copy_` (no SDMA).

## To investigate: the instruction cache on a large kernel

The two GEMMs in `icache.md` have 6 and 16 KB of code and change by 1.5% or less with cold code.
The stream-K GEMM (`kernels/gemm/intra_wave/a16w16/v32_streamk_subtile`, or `v31_streamk_aiter`) is
much larger. Add it to `icache.py` (a `make_streamk` in `timing_common/kernels.py`, its code size
from `kernels.code_bytes`) and run warm, flush, copies_l2, copies_mall, copies_hbm and flush_read,
with warm and cold data. If its code is over 64 KB, warm already refetches from L2 and only the
copies past L2 (or flush plus read) show the cost.

## To investigate: attention kernels with a KV cache

Decode and prefill attention in vLLM read the KV cache through a block table: each sequence's
keys and values sit in fixed-size blocks scattered through one large preallocated pool
(`llm_power/` runs Qwen3 with `ROCM_ATTN` and `ROCM_AITER_FA`). How fast the kernel is can then
depend on the layout (pool size, how scattered the blocks are, block size), not only on the
shapes, and a benchmark with a small pool or blocks in order may not match serving (`tlb.md`).
Steps:
- **Access pattern in serving:** from a vLLM run, dump the KV pool size, block size and block
  tables at a few decode steps (how scattered the blocks are, how many sequences share the pool).
  Note which attention kernels the trace shows (`llm_power/attribute_kernels.py`).
- **How benchmarks set it up:** the layout used by aiter's and vLLM's attention benchmarks and
  tests (pool size, ordered or random block tables).
- **Does the layout change the time:** time the decode attention kernel with the same shapes and
  sequence lengths, varying only the layout: blocks in order against random over a small pool
  (a few GiB) against random over a serving-sized pool (100 GiB or more). Data cold in all of
  them (rotate the pool or use one larger than the Infinity Cache), and record UTCL1 translation
  misses per dispatch (`--pmc` keeps translations) and the clock, as in `tlb.py`.
- If the layout matters, the benchmark rule is to reproduce the serving layout, not to flush
  anything.

## Later rounds

- **Eager against graph, 10 rounds** (24 Nov): 188.34 +- 0.67 against 188.13 +- 1.06 us, +0.11%
  (p = 0.60). With 5 rounds it had been +0.59% (p = 0.054): no difference.

The original descriptions follow.

## Ready to run

1. **The 1 GiB read as a graph** (1 min). This is step 3 of the reproducing table.
   ```bash
   python opening.py --n 1000 --launch graph
   ```
   - Question: does the recommended method give the long-kernel answer?
   - Compare the one-pair and trace means in `results/opening/n1000_graph/opening.csv` with the
     plain-loop one pair (`n1000/`).
   - Result: if all three agree within 0.5% (the spread between runs), add one sentence to
     "The method". If they don't, the recommendation needs revisiting.

2. **Where the trace becomes accurate** (1 min per size, about 10 min).
   ```bash
   for m in 36 40 44 48 52 56 60; do python opening.py --n 1000 --mib $m --launch graph --grid-fit; done
   ```
   - Question: between 32 MiB (real 3.3 us, trace 4.4 us) and 64 MiB (8.5 us, agree), where does
     the trace start to agree with the real time, and is it exact above that point?
   - For each size, read `results/opening/<m>mib_n1000_graph_gridfit/opening.csv`:
     - the real time is the one pair `mean_us`;
     - the trace is the `rocprofv3 kernel trace, no events` `mean_us`;
     - the profiled replay's host time is that row's `host_ms`.
   - Result:
     - If the trace equals max(real time, about 4.3 us), the floor is all there is. "Valid above
       about 4.4 us" becomes an exact rule.
     - If it stays above the real time beyond the floor, report how far above, and change the rule
       to "add x us".
     - Add the new points to the sweep chart in either case.

## Need a small script change first

3. **Graph size.**
   - Question: does the time per kernel depend on how many kernels are in one graph?
   - Change: `opening.py` captures `--n` launches and replays them once, so `--n 10` would time
     only 10 kernels. Add a `--replays R` option that replays the graph R times inside the one
     event pair (and inside the trace window).
   - Runs: graphs of 10, 100 and 1000 kernels, with the total held at 10,000 kernels. Do this for
     the empty kernel and the 1 MiB read.
     ```bash
     python opening.py --kernel empty --launch graph --n 10 --replays 1000   # and 100 x 100, 1000 x 10
     ```
   - Result: if the time per kernel differs by more than 1% across graph sizes, state a minimum
     graph size in "The method". Otherwise, add one sentence saying the size does not matter.

4. **Launcher overhead** (optional).
   - Question: is the 10 us launch overhead the Triton Python launcher or the GPU?
   - Change: add a launch option to `opening.py` with less host work per launch. Either call
     Triton's compiled kernel directly, or use a small HIP C++ loop for the empty kernel.
   - Run: the 1 MiB read in a plain loop with each launcher, under the trace. Read the gaps
     between kernels from the trace.
   - Result: if the gap shrinks a lot, say in "Short kernels" that the overhead depends on the
     launcher. This is a note rather than a change to the method: the graph removes the overhead
     either way.

## No GPU needed

5. **Drop the first event pair from the statistics** in `opening.py`. In plain-loop runs the
   first pair reads 186 to 400 us. Then redraw each plain-loop run with `--replot`. In the 1 GiB
   figure, event standard deviation goes from 6.9 to about 2.6 us.
6. **Report the same statistic for every method** in `opening.csv`. The one-pair row is the
   median of the 3 processes, while the other rows are means.
7. **Draw the graph-only size sweep as a PNG**: the graph mode and the plain-loop trace from
   `sweep.csv`, plus the points from experiment 2. It replaces the Mermaid chart in
   `kernel_timing.md`.

## Deferred to the power study

- When to stop timing: the power-bound GEMM's time rises 0.75% over 60 to 100 s
  ([timing_notes.md](timing_notes.md)). The transition out of idle (the first 20 ms) is measured;
  this slower approach to the long-run steady state is not.
- Whether a kernel launched on its own after idle is slower than back to back, and why
  ([timing_notes.md](timing_notes.md), "Isolated against back-to-back").
