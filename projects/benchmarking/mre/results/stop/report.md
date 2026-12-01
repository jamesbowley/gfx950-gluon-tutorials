# Stopping-time study on MI355X: report

Machine `smci355-ccs-aus-m01-29`, AMD Instinct MI355X, power limit 1,400 W.
- GPU A: HIP 4, `0000:f5:00.0` (amd-smi 7).
- GPU B: HIP 6, `0000:e5:00.0` (amd-smi 6).
- The consistency run also used HIP 3 (`0000:15`), HIP 0 (`0000:75`) and HIP 7 (`0000:95`).

Software: torch 2.13.0+rocm7.14.0, Triton 3.9.0 (repo build `bbe38e5742`), AITER `2273f00f72`.
Full environment: `logs/environment.txt`.

The scripts were **recreated on this machine** from the runbook, not copied from the MI350X
machine (see `../../stop_runbook.md`, section 1). The method is the same; the details are not
guaranteed to match.

## What changed on 2026-11-26

- **Cache rule.**
  - **Rotating sets:** now max(8, ceil(512 MiB / D) + 1), replacing max(8, ceil(256 MiB / D) + 2).
  - **Flush read after allocation:** now 512 MiB instead of 256 MiB.
  - **What it changed:** the new rule gives more sets to `gemm_short` (18 to 33), `gemm_lp` (8 to 9)
    and `read64` (8 to 9).
  - **Rerun:** their phase 0 and phase 1 runs. The old runs are kept in
    `superseded_sets_rule_256/`.
- **Kernels kept as they were run:** `gemm_pb`, `skinny64`, `read1g`, the cooldown phase and the
  tune phase. They already had 8 or more sets than the rule needs, and HBM bytes per dispatch / D
  was 1.000. They used the 256 MiB flush, which only affects the first dispatches.
- **Two new kernels:**
  - `gemm_short_pb`: `gemm_pb` at K / 8, so 4096 x 4096 x 1024 with the same 256 x 256 tile and 256
    workgroups.
  - `skinny64_nt`: `skinny64` with non-temporal (`.cg`) loads of B.
- **New in `stop_sim.py`:**
  - nvbench's `stdrel` (with and without its 15 s timeout) and `entropy` criteria;
  - two steady-state detectors: a trailing slope, and a socket-temperature plateau.
- **New `stop_consistency.py`:** process-to-process and GPU-to-GPU consistency on 4 GPUs at once.

Timeline (UTC):
- **Original chain:** 2026-11-25 18:21 to 23:00.
- **Follow-up chain (`logs/chain3.sh`):** 2026-11-26 15:34 to 19:32, as follows.
  - dry runs;
  - phase 0 and phase 1 for the 5 kernels on GPUs A and B, one GPU at a time;
  - consistency on HIP 3, 0, 7 and 4 together, from 17:44.
- **Another job on the node.** No other process was on the node at the start of either chain, or
  at 17:44. At 19:31, one was on amd-smi GPU 2 (`0000:65`, HIP 2) with 17.4 GB. None of our runs
  used that GPU, but it is on the same socket as HIP 3 and HIP 0. When it started is not known, so it
  may have overlapped the end of the consistency run.

## Long runs from a cool GPU (`long/summary.md`)

300 s from a cool GPU. GPU A is the mean of 3 runs; GPU B is 1 run. The offsets are against the
steady state (the last 60 s). "Settle" is when every later 1 s mean stays within 0.5% (0.25%) of
steady. PPT is the fraction of firmware ticks at the power limit.

| kernel | steady us (A / B) | 1-10 s % (A / B) | 10-60 s % (A / B) | settle 0.5% s (A / B) | settle 0.25% s (A / B) | PPT | W |
|---|---|---|---|---|---|---|---|
| gemm_pb | 188.92 / 186.93 | -0.88 / -0.77 | -0.31 / -0.37 | 44 / 27 | 234 / 237 | 1.00 | 1,401 |
| gemm_short_pb | 32.50 / 32.31 | -0.46 / -0.26 | -0.21 / -0.13 | 5 / 0 | 71 / 135 | 0.80 | 1,380 |
| skinny64_nt | 179.30 / 179.91 | +0.29 / +0.23 | -0.00 / +0.25 | 70 / 116 | 216 / 239 | 0.60 | 1,370 |
| skinny64 | 198.46 / 200.05 | +0.22 / +0.08 | +0.24 / +0.10 | 24 / 0 | 194 / 182 | 0.24 | 1,326 |
| gemm_short | 12.97 / 12.99 | -0.06 / +0.03 | -0.04 / +0.01 | 0 / 0 | 0 / 0 | 0.22 | 1,265 |
| gemm_lp | 139.31 / 138.99 | -0.06 / -0.01 | +0.01 / +0.05 | 0 / 0 | 121 / 238 | 0 | 812 |
| read1g | 174.01 / 174.05 | +0.02 / +0.22 | +0.02 / +0.05 | 0 / 0 | 0 / 5 | 0 | 1,095 |
| read64 | 11.75 / 11.72 | -0.30 / +0.29 | -0.04 / -0.09 | 215 / 229 | 236 / 241 | 0 | 1,015 |

How to read it:
- **`gemm_pb` is the only kernel always at the power limit.**
  - It starts about 1% fast from a cool GPU.
  - It slows by about 0.15% per degree C as the socket warms from about 44 to 63 degrees C.
  - It takes about 4 minutes to settle within 0.25%.
- **`gemm_short_pb` is mostly at the limit** (PPT 0.8), with half of `gemm_pb`'s early offset.
- **`.cg` loads of B make the skinny GEMM 9.7% faster.**
  - It goes from 198.5 to 179.3 us, or 5.5 to 6.0 TB/s.
  - That also moves it from PPT 0.24 to 0.60, from memory-bound towards power-bound.
- **A settle 0.25% of 100 to 240 s on a kernel whose offsets are near 0** (`gemm_lp`, `skinny64`,
  `read64`) is one noisy 1 s bin, not a drift. 1 s means scatter by 0.05 to 0.13%.
- **After the rule change, every rerun kernel is cold.** HBM bytes per dispatch / D is 1.000 to
  1.001.
- **`gemm_short` still differs by 2.4% between processes on GPU A** (12.86 to 13.17 us) even
  though it's cold. So the earlier slow `r2` was not only the warm cache. A short kernel with 33
  small sets is sensitive to each allocation.

## An event after every replay (`event_ab/summary.md`)

An event after every 4 ms replay, against none, costs:
- **+0.06 to +0.13%** of the time, depending on the kernel;
- **2.8 to 4.8 us per event**;

with 95% confidence intervals of 0.02 to 0.07%. It is constant within a run, so it doesn't affect
comparisons made within a run.

## Re-entry after an idle gap (`cooldown/summary.md`, `gemm_pb`)

- **From 50 ms of idle on, the restart is slow.** The first 4.5 ms replay is 19 to 27% slow, and
  the first 50 ms are 4.7 to 5.7% slow. With no gap the first replay is +0.3%.
- **After the first 50 ms, the GPU is faster than before the gap,** because it cooled while idle.
  The mean over 50 ms to 1 s, against the level before the gap:
  - gap 0: +0.12%
  - 0.05 s: +0.01%
  - 0.25 s: +0.09%
  - 1 s: -0.28%
  - 5 s: -0.73%
  - 15 s: -0.75%
  - 60 s: -1.11%

  It drifts back over tens of seconds.
- **The summary's "ramp s" column measures noise,** not the wake-up; ignore it.
- **Cooling.** The socket hotspot falls with a time constant of about 3 s. The XCD, AID and HBM
  sensors also have a slow part of 35 to 130 s.
- **Kernel switches.** After `read1g`, `gemm_pb` runs 0.4 to 0.6% fast for at least 10 s.

## Stopping rules on the recorded runs (`sim/summary.md`, `sim/rules.png`)

`stop_sim` applies each rule to the recorded replays as if it had been the measurement, and
compares the result with the truth. The truth is the run's steady state, or for re-entries the
second half of the re-entry. The three sets of starts:
- **cold:** 32, each long run from its start;
- **hot:** 66, the long runs entered 120 s or 180 s in, plus restarts with no gap;
- **re-entry:** 12, restarts after a gap.

`summary.md` has, for each set, every rule's cost and error, the cheapest rule per kernel, and the
steady-state detection table.

### Cheapest rule within the tolerance, over every kernel

| tolerance | cold | hot | re-entry (gemm_pb) |
|---|---|---|---|
| 0.1% | none | none | (temperature plateau, 43 s) |
| 0.25% | none | none | warm 10 s + 30 s (40 s) |
| 0.5% | warm 10 s + 30 s (40 s) | none (warm 10 s + 30 s: worst error 0.52%) | warm 10 s + 0.25 s (10 s) |
| 1% | fixed 0.25 s | fixed 0.05 s | warm 0.1 s + 0.1 s |
| 2% | fixed 0.1 s | fixed 0.05 s | warm 0.1 s + 0.05 s |

The temperature plateau isn't usable in a benchmark (the temperature comes from a separate
sampler process); it is in the table only to explain the behaviour.

### The nvbench criteria

These are nvbench `a9e05b1`'s rules applied to our replays, each 4 ms replay one sample. There is
no throttle guard and no cold mode.

| rule | cold: stops after | cold: error | cold `gemm_pb`: error | hot: worst error |
|---|---|---|---|---|
| nvbench stdrel | 2.1 s (max 5 s) | p95 0.96%, max 1.24% | -1.24 to -0.86% (3 to 4 s) | 0.54% |
| nvbench stdrel, no timeout | the same: the timeout never binds | | | |
| nvbench entropy | 6.4 s (max 8 s) | p95 0.90%, max 1.04% | -1.04 to -0.79% (7 s) | 0.54% |
| warm 10 s + 30 s, for comparison | 40 s | p95 0.44%, max 0.48% | -0.44 to -0.37% | 0.52% |

Why the nvbench rules behave like this:
- **`stdrel`** stops when the samples' relative standard deviation is under 0.5%. Failing that, it
  stops when its last 512 noise estimates vary by less than 5%. `gemm_pb`'s replays scatter by
  about 1.3%, so the first condition never holds and the second fires after about 750 samples, at
  3.4 s. At that point the mean is still drifting: -0.86% at the stop, -0.43% at 45 s, -0.15% at
  181 s.
- **The second exit is in effect a sample count.** On synthetic samples with 0.6 to 10% noise it
  fires after about 100 to 650 samples, whatever the noise. With a 5% drift added, it still stops
  at 2 s.
- **`entropy`** uses the exact sample values, without binning. Our replay times practically never
  repeat, so the entropy is log2(n). Its line flattens below 0.048 degrees at n = 1,874 whatever
  the data, which here is 4 to 8 s.
- **With bars,** the stop depends on the bar width (about 300 to 900 samples). The answer doesn't
  improve: `gemm_pb` is still 0.8 to 0.9% fast, because entropy describes the shape of the spread,
  not where its middle is.
- **These rules assume identical, independent samples.** nvbench's cold mode (a cache flush and
  a synchronize before every launch) is built to make that true. It is measured in the next
  section.
- **The conclusion:** a rule based on spread can't see the drift. On replays it is not adopted.

### nvbench cold mode, measured (2026-11-30, `nvb_cold/summary.md`, `nvb_cold/nvb_cold.png`)

`../../nvb_cold.py`, GPU A, chain `logs/chain_nvb.sh`. Each sample follows nvbench's
`measure_cold`, except that the flush is a read:
- a 1 GiB read flush with ordinary cached loads, then a synchronize;
- the blocking kernel;
- a start event, one launch and a stop event;
- release, synchronize.

The same buffers every sample, as in nvbench. The flush is a read so that the previous sample's
dirty output is written back during the flush, not during the timed kernel. It is 1 GiB so that
the Infinity Cache is cleared too: HIP reports `L2_cache_size` = 4 MiB, so nvbench's own flush
would be a 4 MiB memset. The steady reference was measured in the same session: `stop_long`,
300 s from cool, 3 runs before and 1 after, `nvb_cold/steady/`.

| `gemm_pb` | processes | us | TFLOP/s | spread between processes | vs steady |
|---|---|---|---|---|---|
| steady (last 60 s of 300 s) | 4 | 189.47 | 1,451 | 0.19% | |
| cold mode from cool, 60 s | 6 | 179.11 | 1,535 | 0.33% | -5.5% |
| cold mode from cool, nvbench stdrel | 6 | 179.09 | 1,535 | 0.51% | -5.5% |
| cold mode after a 30 s preheat, nvbench stdrel | 3 | 178.20 | 1,543 | 0.12% | -5.9% |

- **Cold mode is repeatable, but at a different value.**
  - Single samples scatter by 0.5%, 1 s means by 0.05 to 0.29%, and 60 s means differ by 0.33%
    between processes. That is as repeatable as steady state.
  - stdrel stops after about 2,800 samples (1.2 s), mostly on its "noise stable" exit, and
    reports a value within 0.25% of the run's 60 s mean.
  - Within a run there is no drift: after 15 s the mean is within 0.25% of the first 15 s.
- **But it reports `gemm_pb` 5.5% faster than steady state: 1,535 against 1,451 TFLOP/s.**
  - Power is the reason. A sample takes about 416 us of wall time, of which the GEMM is 179 us.
    The flush, synchronize and launch fill the rest at lower power.
  - The socket therefore averages 1,230 W against the 1,400 W limit, at the limit only 14% of the
    time (PPT 1.00 at steady state). The GEMM runs at clocks a back-to-back workload never sees.
  - The 1 ms sampler can't separate the GEMM from the flush and the idle, so the cold-mode clock
    (about 2,110 MHz on the slowest XCD, against 1,575 MHz at steady state) is an average over all
    three.
- **The event pair adds 4.4 us to a single launch.** Under rocprofv3 the kernel itself takes
  175.7 us, and the event pair 180.1 us, the median difference per sample. An empty kernel timed
  the same way reads 6.0 us. Without the pair, the kernel alone (about 174.7 us) is 7 to 8%
  faster than steady state. The range depends on whether the steady replay's dispatch cost of
  about 1 us is subtracted too.
- **A non-power-bound GEMM shows the opposite.** `gemm_lp` (PPT 0 at steady state) reads 1.6%
  slower in cold mode, 141.2 against 139.0 us, which is mostly the 4.4 us of the event pair. So
  the 5.5% of `gemm_pb` is power, not caching or timing.
- **The start state still matters, by 0.5%.** From a cool GPU the first 100 samples are 1.1 to
  2.3% slow, and stdrel averages them in: 179.1 us, against 178.2 us after a preheat.
- **For `gemm_pb` the cache barely matters in cold mode.** The 1 GiB, 512 MiB and 256 MiB flushes
  all give HBM bytes per sample / (flush + set bytes) of 1.00, so both flush and GEMM come from
  HBM. With no flush or a 4 MiB flush (nvbench's size), the ratio falls to 0.16: the inputs stay
  in the Infinity Cache. Yet the GEMM is only 0.25 to 0.43% faster. A GEMM below the power limit
  is compute-bound. The flush size also changes the duty cycle (PPT 0.15 to 0.43), so the two
  effects are mixed.
- **The conclusion:** nvbench's cold mode gives a repeatable number for a power-bound kernel, but
  not the one a real workload gets. It measures the kernel with power headroom it would not have
  back to back: 5.5% optimistic for `gemm_pb`, while a kernel below the limit reads slightly
  pessimistic because of the event pair. Kernels of different power draw are therefore biased
  in different directions, and that is what an A/B comparison can't tolerate. It is not adopted.

### Steady-state detection (cold starts)

A rule declares steady when the timing's trend has flattened. The numbers are when it stopped,
and its error then.

| detector | gemm_pb | gemm_short_pb | skinny64_nt | read64 |
|---|---|---|---|---|
| actually settled within 0.5% / 0.25% | 40 / 235 s | 4 / 87 s | 82 / 222 s | 219 / 237 s |
| slope 0.25% / 30 s | 47 s, -0.50 to -0.18% | 34 s, -0.30 to -0.18% | 35 s, -0.20 to +0.29% | 40 s, -0.52 to +0.30% |
| slope 0.25% / 60 s | 87 s, -0.25 to -0.15% | 66 s, -0.23 to -0.15% | 74 s, -0.51 to +0.26% | 74 s, -0.37 to +0.21% |
| slope 0.1% / 60 s | 111 s, -0.14 to -0.05% | 92 s, -0.14 to -0.08% | 77 s, -0.53 to +0.25% | 78 s, -0.36 to +0.22% |
| temperature plateau (diagnostic only) | 61 s, -0.35 to -0.15% | 72 s, -0.18 to -0.06% | 60 s, -0.31 to +0.23% | 50 s, -0.48 to +0.28% |

- **A trend detector stops while a slow tail remains.** It measures the rise within its window,
  not the distance to the final level.
- **Its threshold has to sit above the slow wobble.** Even when `gemm_pb` is flat, the rise
  measured over a 30 s window ranges from -0.10% to +0.28%.
- **Block noise falls more slowly than 1/sqrt(n).** For `gemm_pb`, the SD of block means is
  0.12% at 1 s and about 0.07% at 10 s. A 0.25% level test therefore needs blocks of about 5 to
  10 s for a power-bound kernel, and about 1 s for `read1g`.

## Consistency between processes and GPUs (`consistency/summary.md`)

The setup:
- 4 GPUs at once (a busy node), 4 processes per kernel per GPU, a fresh allocation in every
  process;
- each process: 30 s of `gemm_pb` as a standard preheat, then the kernel straight away, for 300 s
  (`gemm_pb`, `gemm_short_pb`), 180 s (the skinny GEMMs) or 90 s (the rest).

| kernel | within one GPU, steady | within one GPU, warm 10 s + 30 s | between GPUs, steady | warm 10 s + 30 s against steady |
|---|---|---|---|---|
| gemm_pb | 0.34% | 0.47% | **2.18%** | -0.14% (-0.45 to +0.03) |
| gemm_short_pb | 0.43% | 0.51% | **2.46%** | -0.07% (-0.38 to +0.05) |
| skinny64_nt | 0.50% | 0.53% | 0.49% | -0.05% (-0.33 to +0.19) |
| skinny64 | 0.38% | 0.26% | 0.53% | -0.02% (-0.19 to +0.20) |
| gemm_short | 0.93% | 0.92% | 0.71% | +0.00% (-0.04 to +0.13) |
| gemm_lp | 0.38% | 0.34% | 0.71% | +0.06% (-0.03 to +0.17) |
| read1g | 0.56% | 0.58% | 0.45% | +0.03% (-0.05 to +0.22) |
| read64 | 0.52% | 0.35% | 0.45% | -0.07% (-0.65 to +0.21) |

"Within one GPU" is the spread, (max - min) / mean, over the 4 processes on a GPU, averaged over
the GPUs. "Between GPUs" is the spread of the per-GPU means.

- **After the standard preheat, warm 10 s + 30 s averages within 0.15% of steady for every
  kernel.** The shorter rules (`fixed 0.25 s`, warm 1 s + 2 s, `stdrel`, `entropy`) are off by 0.2 to
  0.3% on average for `gemm_pb` and `read64`, and by up to 0.8% in single processes.
- **Between processes on one GPU, steady values differ by 0.3 to 0.9%.** That is as much as the
  short windows lose. The cause is each allocation's placement, not the stopping rule.
- **Between GPUs, power-bound kernels differ by 2.2 to 2.5% whatever the rule.**
  - For `gemm_pb`, the per-GPU means are 186.0, 187.4, 189.6 and 190.1 us.
  - Memory-bound kernels differ by 0.3 to 0.7%.
  - The difference depends on the kernel, so no single factor per GPU corrects it.
- **On GPU A, every kernel is 0.2 to 0.6% slower in this run than in its isolated long runs:**
  `gemm_pb` 190.1 against 188.9 us. That may be the busy node (4 GPUs, plus the other job at the
  end). The preheat also differs between the two runs, and the two runs weren't interleaved.

## Comparing kernels of different types

- **From cold, a short window is biased by kernel type.** Over 1 to 10 s, a power-bound kernel
  reads about 0.9% fast and a memory-bound one within about ±0.3%. A change that makes a kernel
  power-bound (like `.cg` on the skinny GEMM, PPT 0.24 to 0.60) would look about 1% better than
  it is.
- **After a standard preheat, the bias shrinks.** With warm 10 s + 30 s the offsets are -0.14% to
  +0.06% across kernel types.
- **At steady state there is no offset.**
- **Interleaving the two sides removes drift.** With A and B the same kernel (true difference 0),
  measuring 10 s of A and then 10 s of B "finds" +0.22 to +0.46%. Alternating 1 s blocks gives
  -0.07 to +0.07%, and ABBA -0.09 to -0.01%.
- **But an interleaved pair of different types runs at the temperature of the mix,** not at
  either one's own steady state.

## Tuning (`tune/summary.md`, unchanged)

Every rule picks the reference best config for `square`, even fixed 0.1 s per config (3.5 s for
36 configs). The best is 256 x 256, GROUP_SIZE_M 4, MFMA schedule, at 188.4 us (1,459 TFLOP/s); the
runner-up is 1.8% behind. The ranking's tau is 0.99 against 0.99 between reference passes.

For `m64`, 6 configs are within 0.07% of each other, and regret stays at or below 0.1%.

## What this means for benchmarking

- **Steady state isn't always needed.** What is needed is a defined, repeatable start state, and
  both sides measured under the same conditions.
- **For A/B comparisons and tuning:**
  - preheat, then warm 10 s plus a 30 s window, on one GPU;
  - interleave the two versions in ABBA blocks of 5 to 10 s for power-bound kernels, or about 1 s
    for memory-bound ones;
  - repeat over several processes and report the spread. 0.3 to 0.9% between processes is the
    floor for a single-process number.
- **For absolute or cross-machine numbers:** run to steady state (about 4 minutes from cold for a
  power-bound kernel), name the GPU, and expect 2 to 2.5% between GPUs for power-bound kernels.

## Process, allocation, data or XCD order? (2026-11-27: `xcd/`, `alloc/`, `alloc_zero/`)

These ran on GPU A only, with the other GPUs idle at the start. Every process had identical
arguments.

**E1: which XCD each workgroup runs on.**
- Workgroups always go round-robin over the 8 XCDs.
- In a fresh process, direct launches start at XCD 0. Each graph capture and replay shifts the
  starting XCD in a fixed way: to 6, then 5.
- One graph's replays all start on the same XCD.
- Across 6 processes, the sequence of starting XCDs was identical.
- In E2 and E2b, every measured graph of every group and process started on XCD 7.
- **So the XCD order does not explain the differences between processes.**

**E2 and E2b: allocation, data and process.** Groups of rotating sets in one process were
interleaved in 10 s blocks after a 30 s preheat, then run again after 120 s idle. The groups:
- A: seed 0;
- B: seed 0 in a new allocation;
- C: seed 1 (E2 only);
- Y and Z: zeros, each in its own allocation (E2b only).

| | gemm_pb | gemm_short |
|---|---|---|
| B vs A: new allocation, same data (E2 and E2b, 8 processes) | -0.34 to +0.49% | -0.25 to +0.50% |
| B vs A, the same pair after 120 s idle | within 0.1% of the first pass | within 0.1% of the first pass |
| C vs A: new data and new allocation (E2) | -0.20 to +0.20% | +0.03 to +0.70% |
| Z vs Y: new allocation, zeros (E2b) | +0.86 to +1.41% (Z slower in every process) | -0.63 to +0.23% |
| Y vs A: zeros against data (E2b) | -19% (966 against 1,401 W) | -1.9 to -3.2% |
| A across processes, same seed (E2, E2b) | 0.66%, 0.52% | 0.57%, 0.62% |
| A, pass 2 against pass 1 | -0.13 to -0.27% (cooler after the idle) | -0.32 to +0.10% |

- **Each allocation has a persistent offset of 0.2 to 0.5%** with fixed data. It survives a
  cool-down, and it is present with zeroed inputs. Processes with identical arguments differ by
  about 0.6%, which fits each process simply getting other allocations.
- **Zeroed inputs take `gemm_pb` out of the power-bound regime.** Its allocation effect is then
  larger and systematic (about 1%), which suggests the power limit partly masks placement. This is
  unconfirmed.
- **Another job ran on the node during E2b:** two processes on amd-smi GPUs 0 and 3, on the other
  socket from GPU A. They appeared during the run.

## Is there a real plateau? 900 s runs (2026-11-27, `long900/plateau.md`, `long900/plateau.png`)

Runs from a cool GPU, 2 per kernel, seed 0, 8 or more sets (max(8, ceil(512 MiB / D) + 1)), on GPU
A. Another job was on amd-smi GPU 0 at the start, on the other socket; by the end the node was
idle.

| run | 60-120 s | 240-300 s | 540-600 s | trend after 300 s, % per 100 s |
|---|---|---|---|---|
| gemm_pb_r0 | -0.25% | +0.06% | +0.04% | -0.007 +- 0.010 |
| gemm_pb_r1 | -0.15% | +0.04% | +0.09% | -0.015 +- 0.009 |
| gemm_short_pb_r0 | -0.18% | -0.04% | +0.00% | +0.003 +- 0.006 |
| gemm_short_pb_r1 | -0.22% | -0.14% | -0.14% | +0.022 +- 0.008 |
| read64_r0 | -0.05% | -0.15% | -0.29% | +0.027 +- 0.030 |
| read64_r1 | -0.83% | -0.87% | -0.28% | +0.075 +- 0.029 |
| skinny64_nt_r0 | -0.31% | -0.28% | +0.05% | +0.092 +- 0.032 |
| skinny64_nt_r1 | -0.53% | +0.24% | -0.03% | -0.151 +- 0.075 |

Each level is against the run's final 60 s.

- **The power-bound kernels plateau after about 200 to 300 s.** From there to 15 minutes, `gemm_pb`
  stays within about +-0.1% and `gemm_short_pb` within about +-0.15%. What remains follows the
  socket temperature: `gemm_pb_r0`'s socket fell from 65 to 63.7 degrees C after about 700 s, and its
  time by about 0.1%. The temperature also oscillates with a period of about 100 s, probably the fan
  control.
- **A 300 s run's last minute is within 0.04 to 0.09% of the 15-minute level for `gemm_pb`,** and
  up to 0.14% for `gemm_short_pb`.
- **`read64` and `skinny64_nt` have no plateau in the stability sense.** They show level shifts of
  0.5 to 0.8% between minutes: `read64_r1` stepped up by about 0.6% at about 300 s, and
  `skinny64_nt_r1` rose and fell by 0.6 to 0.8% between 300 and 600 s. Neither follows the
  temperature or the clock, and the cause is unknown. For these kernels, "steady" is a band of
  about +-0.3 to 0.6%, not a level.

## Still open

- **Which part of an allocation matters.** E2 and E2b show allocation offsets of 0.2 to 0.5%; the
  long runs' 2.4% `gemm_short` spread also used different seeds. Open questions:
  - which part of the address (offset from a 2 MiB boundary, channel bits) sets the offset;
  - why, with zero inputs, `gemm_pb`'s second allocation is about 1% slower every time.
- **The same GPU on a different day, with the same protocol and the same seed (E3).**
- Isolated against busy-node conditions on the same GPU, interleaved.
- More GPUs, or the same GPUs on another day, to see whether the per-GPU order is stable.
- The firmware reports only 2 of 8 XCD temperatures and 4 of 8 HBM temperatures; the rest read 0
  and are NaN.
- `results/stop` is 2.3 GB: consistency 1.3 GB, long runs 491 MB, cooldown 230 MB, superseded runs
  178 MB, tune 126 MB.
