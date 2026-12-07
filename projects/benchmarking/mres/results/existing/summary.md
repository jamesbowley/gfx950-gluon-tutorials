# What the recorded runs show: warm-up, kinds of noise, and when to stop

All figures here come from runs already recorded in `mre/results/stop/` (MI355X, `smci355-ccs-aus-m01-29`), made on
the CPU by `mres/existing_results.py` in about 15 s. Every number in the figures is in `numbers.md`. Percentages
are against each run's late level (the mean of its last 60 s) unless stated. GPUs differ by up to 2.5%, so absolute
times are only compared within one GPU. `repeat/`, `nested/`, `recipe/` and `sets/` ran on GPU `05`; `long/`,
`long900/`, `long1800/`, `start/alone/`, `thermal/` and `ringsize/` on GPU `f5`.

Four GPU experiments of 1 Dec 2026 (`chain_span.sh`, GPU `05`) fill the gaps the recorded data left. Their results
are in the tables here and in the section "The GPU runs of 1 Dec", but are not yet in the figures.

The four default kernels:
- `gemm_pb`: 4096 x 4096 x 8192, at the power limit all the time;
- `gemm_lp`: 2048 x 2048 x 8192, never at the power limit;
- `read64`: a 64 MiB read, memory-bound;
- `skinny64_nt`: an M = 64 GEMM with `.cg` loads of B, memory-bound and at the power limit 60% of the time.

**In short:**
- **Always warm up, but only power-bound kernels pay much for it.** From cold, `gemm_pb` reads 0.87% fast over its
  first 10 s and settles with a time constant of about 40 s. `read64` reads about 0.4% fast on average, which its
  level shifts hide in any single run. `gemm_lp` and `skinny64_nt` show no consistent offset.
- **A window test with 33 s windows ends the warm-up well; 10 s windows don't.** For `gemm_pb`, 33 s windows stop
  after 66 to 89 s, at worst 0.34% off from a cold start. 10 s windows stop after 20 to 31 s, at worst 1.05% off.
  Choosing the window by the firmware's PPT gives each kernel the right one.
- **After the warm-up, a power-bound kernel barely drifts.** Two 33 s means of `gemm_pb` differ by 0.019% (SD /
  sqrt 2) when adjacent, by 0.025% when 5 minutes apart, and by 0.064% between repeats 30 minutes apart on the same
  allocation. All of that is well below its allocation SD of 0.18% (one ring of 8 sets).
- **For the memory-bound kernels, level shifts set everything.**
  - `read64` shifts by 0.3 to 0.6% about 12 times an hour, `skinny64_nt` by 0.2 to 0.3% about 8 times an hour.
  - Against the run's own late level, no stopping rule and no run length gets these kernels within 0.25%.
- **A new process adds nothing beyond its allocation.** Measured at the same spacing over 30 minutes (1 Dec), a
  fresh process each time scatters no more than one long-lived allocation for `gemm_pb` and `read64`. For `gemm_lp`
  and `skinny64_nt`, the extra 0.05% and 0.10% are about what a new allocation adds. So the nested analysis's
  "process" effect of 0.15 to 0.20% for `read64` and `skinny64_nt` was drift.
- **The run-to-run sigma has to be measured over more than a few minutes.** Over 30 minutes, the recipe's
  0.5 s + 2 s result in a fresh process has these SDs:

  | kernel | over 30 min (1 Dec) | chain 12 (runs 5 s apart) |
  |---|---|---|
  | gemm_pb | 0.083% | 0.12% |
  | gemm_lp | 0.079% | - |
  | read64 | 0.220% | 0.14% |
  | skinny64_nt | 0.111% | 0.085% |

  So chain 12's `read64` value was too small. It ran its 12 calibration runs within about a minute, inside one
  level. `skinny64_nt`'s half hour on 1 Dec happened to be quiet (one allocation moved by only 0.038%), so its value
  is probably a lower bound.
- **A 2 s measurement carries the wobble's phase.** In the 1 Dec runs, slots of about 150 s (4.5 wobble cycles)
  made successive 2 s results of `gemm_pb` on one allocation alternate. Even and odd slots differed by 0.16%
  (correlation of neighbours -0.72), while the 140 s means between them did not alternate (-0.02%). Part of a 2 s
  result's sigma is where in the 33 s cycle it fell.

## Part 1: warm-up

![Long cold runs](p1_long_runs.png)

*Every cold run of the four default kernels (more kernels in `p1_long_runs_more.png`). Rows: time per dispatch
against the run's late level, slowest XCD clock, socket temperature, the fraction of time at the power limit (PPT),
and socket and HBM power. Black: the mean over the runs. Log time axis.*

| kernel | cold runs | 1 to 10 s, mean (range) | fit to the mean | PPT, steady |
|---|---|---|---|---|
| gemm_pb | 18 | -0.87% (-1.01 to -0.73) | -0.95% exp(-t / 39 s) | 1.00 |
| gemm_lp | 9 | -0.09% (-0.20 to +0.07) | -0.14% exp(-t / 8 s) | 0.00 |
| read64 | 19 | -0.40% (-1.16 to +0.40) | -0.46% exp(-t / 31 s) | 0.00 |
| skinny64_nt | 19 | +0.11% (-0.41 to +0.71) | +0.13% exp(-t / 20 s) | 0.61 |

- **`gemm_pb` needs a warm-up.** It is at the power limit from the first second, so as the socket heats from about
  45 to 64 C, the clock that the limit allows falls, and the kernel slows with it.
- **`read64` has a smaller warm-up that only shows in the mean.** Its slowest XCD clock falls from about 2,340 to
  2,250 MHz as it heats, without the power limit. Each single run is dominated by its level shifts (-1.16 to
  +0.40%).
- **`gemm_lp` and `skinny64_nt` show no consistent offset.**
- **So: always warm up.** It costs the kernels that don't need it nothing in accuracy, only time, and the next
  figure shows how to keep that time short.

![Warm-up detectors](p1_warmup_detect_summary.png)

*Eight ways of deciding when the warm-up is over, each run on every recorded start as if it were the measurement.
Left: the worst error from a cold start. Middle: the worst error from a hot start (a run queued behind another, or a
cold run entered 300 s in). Right: the median time to stop. The scatter of every start is in
`p1_warmup_detect.png`.*

- **For `gemm_pb`, the window has to be one wobble cycle long.**

  | `gemm_pb` | stops after | worst error, cold start | worst error, hot start |
  |---|---|---|---|
  | windows of 33 s agree within 0.25% | 66 to 89 s | 0.34% | 0.15% |
  | windows of 10 s agree within 0.25% | 20 to 31 s | 1.05% | 0.38% |
  | fixed 60 s + 33 s | 93 s | 0.26% | 0.10% |
  | slope under 0.25% over 60 s | 85 to 99 s | 0.42% | 0.19% |

  10 s windows wobble by more than 0.25% with no drift at all, so the test passes by chance in the middle of the
  warm-up.
- **Choosing the window by the PPT works.** "10 s, or 33 s at the power limit" gives `gemm_pb` and `skinny64_nt`
  33 s, and the others 10 s and a stop after 20 s.
- **A short measurement after a "hot" start is not safe either.** Fixed 0.5 s + 2 s is 0.90% off for `gemm_pb`
  even from a hot start. The few seconds idle while the next process builds its buffers are enough to cool the chip:
  after 5 s idle, the earlier cooldown study saw -0.73%.
- **For `read64` and `skinny64_nt`, every detector is 0.5 to 1.0% off at worst, however long it waits.** That is
  not the warm-up: the late level they are compared with is itself one of several levels (part 3).

## Part 2: kinds of noise

Within one run there are three kinds: fast noise (under 5 s), the wobble (a 33 s cycle in the clock), and slow
wander and level shifts (over 99 s). Between runs there are two more: the allocation (where the buffers land) and
the process.

**The wobble is in the GPU's own clock control, not the coolant** (`mre/results/stop/thermal/summary.md`, 1 Dec):
- the 33 s line of `gemm_pb`'s time moves with the clock of XCDs 4 to 7 (coherence 0.99 to 1.00) and with the
  firmware's power-limit clock cap (0.94 to 1.00);
- it does not move with the coolant, estimated from the six idle GPUs' socket temperatures (0.35 to 0.49, below the
  0.78 needed to tell it from no relation);
- `gemm_lp`, never at the power limit, has the same 33 s line (66% of its variance), also locked to the clock of
  XCDs 4 to 7;
- the idle node has no 33 s cycle in any temperature; its slow cycle is at 180 s.

![Budget](p2_budget.png)

*Left: within one run, the SD of the 1 s means split by time scale (after the fitted warm-up is removed). Right: the
SD of one result from each source.*

| SD of one result (%) | one 2 s mean | one 33 s mean | two 33 s means 300 s apart | allocation (nested) | process (nested) | run to run (chain 12) | run to run over 30 min (1 Dec) |
|---|---|---|---|---|---|---|---|
| gemm_pb | 0.136 | 0.029 | 0.034 | 0.177 | 0.017 | 0.118 | 0.083 |
| gemm_lp | 0.087 | 0.018 | 0.017 | 0.140 (1 Dec) | 0.037 (1 Dec) | n/a | 0.079 |
| read64 | 0.241 | 0.180 | 0.185 | 0.000 | 0.197 | 0.144 | 0.220 |
| skinny64_nt | 0.241 | 0.229 | 0.257 | 0.260 | 0.149 | 0.085 | 0.111 |

The nested allocation SD is for one ring of the cache rule's sets (8 or 9). The two run-to-run columns are a fresh
process with up to 100 sets, which averages most of the allocation out. The figure does not include the 1 Dec
columns.

- **For `gemm_pb`, a 33 s mean is 6 times more precise than the allocation** (0.029% against 0.177%; `gemm_short`
  0.016% against 0.615%). Measuring one allocation for longer doesn't help, but more sets per ring do.
- **For `read64` and `skinny64_nt`, a longer measurement within one run is no more precise:** the 33 s mean is
  already at the level-shift floor.

### Wobble: the Allan deviation

![Allan deviation](p2_allan.png)

*The difference between two adjacent tau-second means (divided by sqrt 2), against tau, for the steady part of every
long cold run. Dashed: independent noise (slope -1/2). Dotted red: one wobble cycle (33.4 s). Orange and green: the
nested allocation and process SDs.*

| kernel | 1 s | 10 s | 33 s | about 150 s |
|---|---|---|---|---|
| gemm_pb | 0.08 to 0.12% | 0.05 to 0.18% | 0.015 to 0.023% | 0.009 to 0.033% |
| gemm_lp | 0.044% | 0.078% | 0.013% | 0.014% |
| read64 | 0.12 to 0.15% | 0.10 to 0.13% | 0.09 to 0.17% | 0.04 to 0.17% |
| skinny64_nt | 0.08 to 0.10% | 0.04 to 0.10% | 0.05 to 0.19% | 0.05 to 0.32% |

- **The GEMMs flatten or rise from 1 to 15 s (the wobble), then drop at one cycle.** A 33 s window averages one whole
  wobble cycle away.
- **`read64` hardly falls at all:** its level shifts make longer means no more repeatable.
- **`skinny64_nt` is best at about 10 s and rises after that:** longer windows straddle level shifts.

### Drift: two measurements of the same allocation, further and further apart

![Drift](p2_drift.png)

*Top: the SD of the difference between two 33 s means of the same allocation (divided by sqrt 2, so that adjacent
windows give the Allan deviation at 33 s), against the time between them. Lines: within one run. Squares: between
repeats on one allocation, 16 to 67 min apart. Flat means no drift; rising means drift. Bottom: what the drift
is.*

| kernel | adjacent | 100 s apart | 300 s | 600 s | 1200 s | between repeats, one allocation (about 33 min) |
|---|---|---|---|---|---|---|
| gemm_pb | 0.019% | 0.023% | 0.025% | - | - | 0.064% |
| gemm_lp | 0.013% | 0.017% | 0.017% | - | - | - |
| read64 | 0.125% | 0.187% | 0.179% | 0.199% | 0.196% | 0.209% |
| skinny64_nt | 0.059% | 0.113% | 0.186% | 0.259% | 0.220% | 0.222% |

- **The GEMMs barely drift after the warm-up.**
  - For `gemm_pb`, the steady part follows the socket temperature by only +0.033% per C (r = +0.27), over a range
    of 0.6 C per run. Between repeats it is 0.064%.
  - `gemm_lp` (3 cold repeats of 900 s on one allocation, 1 Dec, GPU 05, `repeat_lp/`): two 33 s means differ by
    0.010 to 0.013% when adjacent, and 0.015 to 0.021% when 300 s apart. The three repeats' steady means agree
    within an SD of 0.010% (138.16, 138.18 and 138.19 us), over 49 minutes.
- **`read64` reaches its full drift within 100 s and stays there,** as level shifts would. It shifts by 0.34 to
  0.64% about 12 times an hour.
- **`skinny64_nt` keeps rising to 600 s:** its shifts are smaller (0.21 to 0.26%) and rarer (8 an hour).
- **Every GPU shifts, and not at the same time.** In 12 runs of `read64` of 1800 s on six GPUs (`05`, `15`, `65`,
  `75`, `e5`, `f5`; `mre/results/stop/longsets5/` and `longsets6/`, six at once each time), every run shifted 3 to
  9 times (6 to 18 an hour), by 0.23 to 0.87%.
  - Runs with the firmware sampler switched off shifted as often (6 to 9 times).
  - Shifts on two GPUs within 4 s of each other happened twice, against 2.6 expected by chance.
  
  So the level shifts belong to each GPU, not to the node or the measurement.
- **How to show drift:** a flat line here is the absence of drift. The height a curve reaches, compared with the
  allocation SD, says whether the drift matters. Below it, measuring one allocation for longer buys nothing.

### Allocation

![Allocation](p2_allocation.png)

*(a) The time of every separately allocated set, in one process. (b) The SD between rings against the number of sets
per ring. (c) Cold runs from the start: repeats on one allocation against new allocations.*

- **(a) Every set has its own speed:** 0.28% real SD between sets for `gemm_pb` (100 sets), 0.54% for `skinny64`,
  and 0.73% for `skinny64_nt` (63 sets each).
- **(b) More sets help, but more slowly than 1 / sqrt(N):**
  - `gemm_pb`: 0.131% at 8 sets, 0.072% at 64 sets, where 1 / sqrt(N) would give 0.046%;
  - `gemm_short`: 0.26% at 33 sets, 0.12% at 264.
  
  Part of the allocation effect is shared between the sets of one ring.
- **`skinny64_nt` doesn't fit this test well** (1 Dec, GPU 05, `ringsize_nt/`: 8 rings each of 2, 4, 8 and 16 sets
  in 2 processes, not yet in the figure):

  | sets per ring | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|
  | ring SD % (95% interval) | 0.18 (0.12 to 0.40) | 0.35 (0.23 to 0.78) | 0.28 (0.18 to 0.61) | 0.13 (0.08 to 0.28) |

  - The SD doesn't fall steadily with more sets, and its intervals overlap.
  - Every ring short of the full 63 sets runs about 2% slower: about 180 us at 2 to 16 sets against 176.3 to
    176.7 us. In `sets/`, rings of 8, 16 and 32 sets were 1.8 to 2.2% slower than all 63 sets of the same
    allocation, in the same process.
  - The cause is not known. Caching doesn't explain it: those rings read 0.998 to 0.999 of D from HBM, so about
    2 MiB of 1,033 MiB per dispatch came from cache. That is too little to matter, and data from cache should make a
    kernel faster, not slower. `skinny64`, the same GEMM with default loads, stays within 0.3% of its full ring at
    every size, so the effect comes with the `.cg` loads. `cache_rotating_buffers.md` lists it as open ("Why
    `skinny64_nt` is slower, not faster, when its small tensors stay partly cached").
  - So for `skinny64_nt` the ring size changes the time by more than the allocation does. Its allocation effect is
    best read from `sets/` (0.73% per set) and from the 1 Dec fresh processes (0.10%, at 63 sets).
- **(c) Repeating from cold can't separate allocation from drift.**
  - Repeats on one allocation (GPU 05) spread by 0.04 to 0.14%.
  - New allocations (GPU f5) spread by 0.15 to 0.40%, and 1.3% for `gemm_short`.
  
  But the second group also differs in date and run length, so the two can't be compared directly. That is why the
  allocation and process are measured with the interleaved designs (rings within a process, then processes).

### Process

![Process](p2_process.png)

| SD (%, 95% interval) | allocation (nested) | process (nested) | same allocation, repeats 16 to 17 min apart | run to run (recipe) |
|---|---|---|---|---|
| gemm_pb | 0.177 (0.126 to 0.244) | 0.017 (0 to 0.155) | 0.055 (0.033 to 0.159) | 0.118 (0.090 to 0.170) |
| read64 | 0.000 (0 to 0.130) | 0.197 (0.108 to 0.503) | 0.127 (0.076 to 0.366) | 0.144 (0.110 to 0.208) |
| skinny64_nt | 0.260 (0.187 to 0.358) | 0.149 (0.041 to 0.430) | 0.136 (0.082 to 0.392) | 0.085 (0.060 to 0.144) |
| gemm_short | 0.615 (0.458 to 0.830) | 0.000 (0 to 0.417) | 0.105 (0.063 to 0.302) | 0.367 (0.260 to 0.623) |
| gemm_lp (1 Dec) | 0.140 (0.102 to 0.191) | 0.037 (0 to 0.148) | 0.010 (3 repeats) | 0.079 (over 30 min) |

- **You can't run a new process on the same allocation, but the comparison you suggested works.** The nested design
  varies the allocation inside each process, so the process part is what is left between process means. Comparing
  it with the same allocation over the same time separates a process effect from drift.
- **In the recorded data, no kernel shows a process effect larger than its drift.**
  - For `gemm_pb`, `gemm_short` and `gemm_lp` the process part is near 0.
  - For `read64` and `skinny64_nt` it is 0.15 to 0.20%, the same as the same allocation does over 16 minutes
    (0.13 to 0.14%).
  
  The nested processes were 11 minutes apart, so their "process" part includes the level shifts.

**Measured at the same spacing (1 Dec, `stop_span.py`, GPU 05, `span/`).** For each kernel, 12 slots of about 150 s
over 28 minutes. Each slot holds one recipe result (0.5 s + 2 s) from a long-lived process on one allocation of up
to 100 sets ("same allocation"), then one from a fresh process with a new allocation ("new process"). Both started
after the same idle gap. In between, the long-lived process ran the kernel for 140 s.

| SD over 28 min (%, 95% interval) | same allocation, 0.5 s + 2 s | same allocation, 140 s means | new process, 0.5 s + 2 s | what a new process adds: sqrt(new^2 - same^2) | new - same, mean |
|---|---|---|---|---|---|
| gemm_pb | 0.094 (0.067 to 0.160) | 0.037 (0.026 to 0.062) | 0.083 (0.059 to 0.142) | 0 | +0.11% |
| gemm_lp | 0.065 (0.046 to 0.110) | 0.034 (0.024 to 0.058) | 0.079 (0.056 to 0.134) | 0.045 | +0.01% |
| read64 | 0.266 (0.188 to 0.451) | 0.136 (0.096 to 0.231) | 0.220 (0.156 to 0.373) | 0 | +0.03% |
| skinny64_nt | 0.038 (0.027 to 0.065) | 0.027 (0.019 to 0.046) | 0.111 (0.079 to 0.189) | 0.104 | -0.27% |

- **For `gemm_pb` and `read64`, a new process adds nothing:** fresh processes scatter no more than one allocation
  does. The spread is the 2 s measurement's own noise, plus the level shifts for `read64`.
- **For `gemm_lp` and `skinny64_nt`, a new process adds 0.05 and 0.10%,** about what a new 100- or 63-set allocation
  is expected to add (`sets/`: 0.73% per set / sqrt(63) = 0.09% for `skinny64_nt`). The long-lived `skinny64_nt`
  allocation happened to be 0.27% slower than the fresh ones on average.
- **`skinny64_nt` had a quiet half hour:** the same allocation moved by only 0.038%, so it saw few level shifts this
  time. Its sigma over a session with shifts is likely nearer `read64`'s.
- **So the process is not a source of its own.** A result's error between runs is the allocation, averaged by the
  number of sets, plus the drift and level shifts over the time between the runs.

## Part 3: regions and stopping points

![Regions, gemm_pb](p3_regions_gemm_pb.png)

![Regions, read64](p3_regions_read64.png)

*One long cold run per kernel in 1 s, 10 s and 33 s means (more in `p3_regions_gemm_lp.png` and
`p3_regions_skinny64_nt.png`).*
- *Orange: the warm-up, 3 time constants of the cold-run mean.*
- *Dashed: the levels between detected shifts.*
- *Green: where the PPT-chosen window test stops.*
- *Dotted: from when every 33 s window of every cold run is within 0.25%.*

| kernel | run | warm-up (3 tau) | 0.25% for every cold run from | window test stops | level shifts |
|---|---|---|---|---|---|
| gemm_pb | long900/r1 | 118 s | 70 s | 74 s (-0.28%) | none |
| gemm_lp | thermal, 900 s | 25 s | 0 s | 20 s (+0.10%) | none |
| read64 | long1800/p2 | 93 s | 1,680 s | 20 s (-0.58%) | 7, 0.26 to 0.64% |
| skinny64_nt | long1800/p2 | 60 s | 1,400 s | 66 s (+0.14%) | 4, 0.21 to 0.26% |

![Stop at t](p3_stop_at_t.png)

*What a run reports if it stops at t, against its own late level, for every cold run (grey: the envelope; green:
±0.25%; dashed: ± the run-to-run SD). Columns: the cumulative mean from the start, the mean of the last 1, 10 or
33 s, and the mean from 60 s to the stop.*

| worst error over cold runs (%) | stop at 40 s | 100 s | 180 s | 300 s | 600 s |
|---|---|---|---|---|---|
| gemm_pb, mean of the last 33 s | 0.67 | 0.23 | 0.09 | 0.10 | 0.09 |
| gemm_pb, discard 60 s, then the mean to the stop | - | 0.29 | 0.17 | 0.13 | 0.07 |
| gemm_pb, cumulative mean from the start | 0.75 | 0.46 | 0.29 | 0.21 | 0.12 |
| gemm_lp, mean of the last 33 s | 0.12 | 0.12 | 0.11 | - | - |
| read64, mean of the last 33 s | 0.91 | 0.93 | 0.77 | 0.75 | 0.37 |
| skinny64_nt, mean of the last 33 s | 0.89 | 0.58 | 0.71 | 0.62 | 0.93 |

- **`gemm_pb`: the mean of the last 33 s gets within 0.1% by 180 s.** The cumulative mean is the slowest, because it
  carries the warm-up with it. The mean of the last 1 s never settles below 0.2 to 0.5% (the wobble).
- **`gemm_lp` is within 0.13 to 0.17% from 2.5 s on, whatever the rule.**
- **`read64` and `skinny64_nt`: no rule and no stop time gets within 0.25% of the run's own late level.** Their
  "steady state" is a band of levels, so the reference has to be the spread between runs, not one run's end.

![Discard and measure](p3_discard_measure.png)

*The worst error over every cold run for each pair of "discard for" (rows) and "measure for" (columns). Bold: within
0.25%.*

| kernel | cheapest within 0.25% | 0.5 s + 2 s | 10 s + 33 s | 60 s + 33 s | 120 s + 100 s |
|---|---|---|---|---|---|
| gemm_pb | 90 s + 20 s | 1.40% | 0.63% | 0.26% | 0.10% |
| gemm_lp | 0 s + 0.5 s | 0.14% | 0.13% | 0.12% | 0.11% |
| read64 | none | 1.15% | 0.89% | 0.82% | 0.82% |
| skinny64_nt | none | 0.93% | 0.90% | 0.58% | 0.56% |

## The GPU runs of 1 Dec

`mre/results/stop/logs/chain_span.sh` ran four experiments on HIP 1 (`0000:05`, the GPU of `nested/`, `recipe/` and
`repeat/`), one after the other, from 15:58 to 19:27 UTC, with nothing else on the node. Their results are in the
sections above.

| experiment | script, results | what it settled | section |
|---|---|---|---|
| a recipe result over 28 min, one long-lived allocation against a fresh process per slot, 4 kernels | `stop_span.py`, `span/` | the run-to-run sigma over a span with level shifts; the process adds nothing beyond its allocation | In short; Process |
| `gemm_lp`: 6 processes x 8 rings x 2 blocks | `stop_nested.py`, `nested_lp/` | allocation SD 0.14%, process 0.04% (up to 0.15%) | Budget; Process |
| `skinny64_nt`: 8 rings each of 2, 4, 8 and 16 sets | `stop_ringsize.py` (a `skinny64_nt` entry added), `ringsize_nt/` | the ring size changes this kernel's caching, not only its allocation | Allocation |
| `gemm_lp`: 3 cold repeats of 900 s on one allocation | `stop_repeat.py`, `repeat_lp/` | no drift: steady means within 0.010% over 49 min | Drift |

**Still open:**
- **`skinny64_nt`'s sigma over a session with level shifts.** Its half hour on 1 Dec was quiet (one allocation moved
  by 0.038%). A longer span, or several sessions, would show whether it reaches `read64`'s 0.22%.
- **Folding the 1 Dec runs into the figures.** `common/data.py` doesn't read `span/`, `nested_lp/`, `ringsize_nt/`
  or `repeat_lp/` yet, so `p2_budget`, `p2_allocation`, `p2_process` and `p3_stop_at_t` still use chain 12's sigma
  and lack `gemm_lp`'s nested numbers.

## Reproducing

From `projects/benchmarking/mres/`: `python3 existing_results.py` (about 15 s; it builds
`results/existing/cache/` on first use, about 3 s with 48 processes). It writes every figure, `numbers.md` and
`numbers.json` here.
