# How long to time a kernel, and how to compare two results (MI355X)

**Status: draft.** Stages 1 and 2 use the runs recorded up to 2026-11-28. Stage 1 will be redrawn
from the repeats of one allocation (chain 10), stage 3 is waiting for chain 11, and the test of
the recipe (stage 4) for chain 12. Numbers marked *pending* are filled in when those runs finish.

This document justifies one measurement procedure in four steps. Each step asks one question,
answers it with a figure, says in a sentence what the figure shows, and names the standard
statistical method behind it, with its source. Nothing here is new statistics: every test is an
established one, picked to be the simplest that answers the question.

All runs: GPU A of `smci355-ccs-aus-m01-29` (MI355X, 1,400 W), HIP graphs of at least 4 ms with an
event after every replay, rotating input sets, the 1 ms firmware sampler throughout
(`stop_runbook.md`, `mre/stop_common.py`). "Replay" is one 4 ms graph replay; times are per
dispatch, in % of the run's late level (its last 60 s) unless stated.

## The answer first: when to stop, and how to say whether a kernel improved

**Within one run, stop when the drift has gone.** Every second, compare the mean of the last W
seconds with the W seconds before, and stop when they agree within 0.25%. W is 10 s, or 33 s (one
wobble cycle) when the firmware shows the kernel at the power limit. On every recorded cold run
this stops after 20 s for kernels that aren't power-bound, with the result within 0.3% of the
run's late level. Power-bound kernels stop after 66 to 85 s, within 0.34%. That wait is the chip
heating up, not statistics; the firmware check makes only those kernels pay it.

**If 1% is enough and the starting state isn't known, a fixed setting does it in at most 30 s**
(stage 2b). Discard 25 s and measure 5 s when the firmware shows the kernel at the power limit
over 2 to 10 s. Otherwise discard 3 s and measure 2 s. Both hold from cold, from hot, and after a
60 s gap (which is a cold start). For power-bound kernels the time is all warm-up bias. For the
others the remaining error is the spread between processes. 0.5% isn't reachable within 30 s;
it needs longer discards for power-bound kernels and repeats for the others.

**What the test can't see:** where the buffers landed in memory, which process ran the kernel,
level shifts that come later, and the coolant's slow wander (about ±0.5 C, worth up to about
0.1% for a power-bound kernel; stage 2). Two results of the same kernel still differ by about 0.1 to
0.4% because of these. The recipe spreads the allocation effect within each run by rotating
through 32 or more separately allocated input sets. It handles the rest by knowing how large it
is: the SD of one result between processes, sigma, measured once per kind of kernel.

The recipe (`mre/stop_recipe.py`):
1. **One measurement is one process.** Build at least 32 separately allocated input sets, then
   replay the kernel until the stopping test passes, or 300 s ("not settled"). The result is the
   mean of the last window. Better: rotate each tensor over its own copies, at least 32 of each
   (`mre/timing_common/rotation.py`, the default of `stop_common.build` since 7 Dec). Whole sets
   count `.cg` tensors that install nothing in the cache, and leave the others partly cached
   (stage 2b). `stop_recipe.py` itself still builds whole sets.
2. **Measure each version on its own**, one after the other. No interleaving, so kernels with
   different power draw don't affect each other.
3. **Compare.** With d, the smallest change that matters (0.5% by default):
   - |B - A| > 1.96 sqrt(sigma_A^2 / k_A + sigma_B^2 / k_B), with k runs of each: **changed**;
   - |B - A| + 1.645 sqrt(...) < d: **no change that matters**;
   - otherwise: **undetermined**, so measure more runs of each.

   With 3 or more runs of each version, Welch's t on the run results replaces the calibrated
   sigma.

With sigma around 0.15%, one run of each finds a change of about 0.4%. Kernels with level shifts
(`read64`, `skinny64_nt`) have a larger sigma, and need several runs at different times. Chain 12
measures sigma and tests the recipe on known changes (*pending*).

## Stage 0: the noise of the measurement itself

**Question:** how much noise does the timing add, before the kernel's own variation? If one
measurement were 10% noisy, would 0.25% be out of reach?

Not necessarily: noise that is independent from one measurement to the next averages down as
1 / sqrt(n), so 10% per measurement still gives 0.25% after 1,600 measurements. What sets a floor
is noise that doesn't average away, either correlated (slow) or systematic (a bias). Still, the
timer's own noise is the first thing to know, and we hadn't measured it.

**The test** (`mre/stop_floor.py`, `results/stop/floor/summary.md`): a kernel that spins until a
fixed number of ticks of the GPU's constant 100 MHz clock have passed. Its true duration doesn't
depend on the clock speed, power, temperature or memory. It is timed exactly like a benchmark:
4 ms graphs, an event after every replay.

![The timer's own noise](stopping_method_figures/s0_floor.png)

| graph (dispatches x spin) | typical scatter of one replay (robust SD) | SD of 1 s means | overhead per dispatch |
|---|---|---|---|
| 40 x 100 us (long kernels) | 0.003 to 0.004% | 0.02% | 1.07 to 1.08 us |
| 1000 x 4 us (short kernels) | 0.016% | 0.02% | 0.84 us |

- **The timer is about 100 times quieter than the kernels.** A 4 ms replay is measured to
  0.003 to 0.016%. The 0.4 to 1.4% scatter of real kernels' replays (stage 1) is the kernel's time
  really varying, mostly with the clock.
- **Once every 10.0 s, the GPU stalls for about 0.75 ms.** That replay reads 16 to 19% long. It
  adds 0.0075% to any mean, the same for every kernel and method, so it cancels in comparisons.
  It is also what makes the plain SD of the spin replays 0.35 to 0.48% instead of 0.003%. It
  appears in older runs too. Calling `amd-smi` during a run does not cause it; its source is not
  known.
- **The systematic part** is 0.8 to 1.1 us per dispatch, the cost of a dispatch. It biases an
  absolute time, but not a comparison made with the same method.

So the measurement's floor is about 0.01%, 25 times below the 0.25% target. Everything from
stage 1 on is the kernel's own variation, not the timer's.

## Stage 1: what one long run looks like

**Question:** we have 200,000 replays. How precise is their mean, and why isn't it
sigma / sqrt(n)?

![gemm_pb: one cold 900 s run](stopping_method_figures/s1_trace_gemm_pb.png)

*Top: every replay (grey dots) with 1 s, 10 s and 33 s block means. Middle: 2 s of single replays,
and 120 s of 1 s means against the slowest XCD clock (inverted). Bottom: every cold run, the
wobble folded at its 33 s period, and the spectrum of the 1 s means.*

What it shows:
- **Single replays scatter by 1.4%** (`gemm_pb`), but their 1 s means only by 0.18% and their 10 s
  means by 0.12%. Averaging helps, but much less than independent replays would allow.
- **The 1 s means follow the clock** (r = -0.93 over the steady part): when the slowest XCD's clock
  dips, the kernel slows.
- **The clock has a 33 s cycle**, the wobble. Folding the steady part at 33.4 s lines the 18
  cycles up, and the cycle carries 34 to 41% of the variance of the 1 s means of `gemm_pb`.

![gemm_pb: statistics of the steady part](stopping_method_figures/s1_stats_gemm_pb.png)

The eight panels, left to right:
1. **Spread of single replays.** About 1.4%, roughly normal.
2. **Spread of block means (x-axis 8x narrower).** The solid histograms are what we measure; the
   dashed curves are what independent replays would give. The block means are 2 to 4 times wider
   than the dashed curves.
3. **The blocking curve.** The SD of block means against block length. Independent replays would
   follow the dashed line, falling by sqrt(2) per doubling. The measured curve falls more slowly,
   flattens between 2 and 20 s and drops at 33 s, where a block holds exactly one wobble cycle.
4. **Correlation.** Neighbouring replays correlate at +0.24, and 1 s means 33 s, 66 s and 100 s
   apart correlate at about +0.6: the wobble.
5. **Neighbours.** Replay i against replay i + 1, 1 s mean k against k + 1, and 33 s mean k
   against k + 1, each scaled to the same spread.
6. **Do we need every replay?** The SD of 10 s means when only a fraction of the replays is
   kept. Keeping half changes it by 4%, a tenth by 24%. The dotted line predicts this from one
   assumption, that only the independent part of the noise grows when replays are dropped.
7. **The answer doesn't change.** The steady mean from a random 10% of the replays moves by
   0.01%, well inside the 0.04% that the whole mean is uncertain by anyway.
8. **The effective sample count.** A 10 s block holds 2,200 replays but is worth only 142
   independent ones, and the count stops growing where averaging stops helping.

**Why the rule isn't sigma / sqrt(n).** For n values with correlations rho_k between values k
apart, Var(mean) = sigma^2 / n x [1 + 2 sum_k (1 - k / n) rho_k]. The bracket is the variance
inflation; n divided by it is the effective count. The correlations are what make 2,200 replays
worth 142.

**The test behind it: batch means.** Cut the run into blocks, take each block's mean, and use
the SD of the block means. Once blocks are long enough to be nearly independent of each other,
this SD is the honest precision of a block, whatever the correlation inside it. Plotting it
against block length (the blocking curve) shows where that happens. Sources: Flyvbjerg and
Petersen 1989; Schmeiser 1982; Law, *Simulation Modeling and Analysis*, ch. 9. The spectrum is
Welch's (1967) averaged periodogram.

Every kernel's two pages are in `stopping_method_figures/` (`s1_trace_<kernel>.png`,
`s1_stats_<kernel>.png`). The numbers:

| kernel | replay SD | lag 1 | 1 s means | 10 s means | 33 s means | 10 s block worth | wobble share |
|---|---|---|---|---|---|---|---|
| gemm_pb | 1.39% | +0.24 | 0.18% | 0.12% | 0.04% | 142 of 2,201 | 34% |
| gemm_short_pb | 0.96% | +0.01 | 0.09% | 0.05% | 0.05% | 311 of 2,326 | 9% |
| skinny64_nt | 1.18% | +0.12 | 0.41% | 0.39% | 0.39% | 9 of 2,312 | (level shifts) |
| read64 | 0.60% | +0.24 | 0.21% | 0.15% | 0.11% | 16 of 2,486 | 10% |
| read1g | 0.53% | +0.01 | 0.05% | 0.016% | 0.010% | 1,158 of 2,400 | 9% |
| gemm_short | 0.43% | +0.06 | 0.06% | 0.04% | 0.013% | 133 of 2,301 | 31% |

**The wobble is not limited to power-bound kernels.** Every cold run of `gemm_lp` (never at the
power limit) has it at 33 s with 57 to 72% of the variance, and `gemm_short` at 27 to 33%
(`stopping_method_figures/s1_wobble_all.png`).

**What the wobble is: a clock cycle in the GPU's firmware, not the cooling** (`mre/stop_thermal.py`;
`mre/results/stop/thermal/existing.md` for the recorded runs, `summary.md` for a run with every
GPU's temperature logged, the six GPUs never under test serving as thermometers of the shared
coolant).

![The wobble, signal by signal](mre/results/stop/thermal/existing_2.png)

*Stage 1 runs of `gemm_pb` (left) and `gemm_lp` (right), 1 s means band-passed to 20 to 50 s,
each scaled to the same spread.*

- **The clock moves first.** At constant socket power (its 33 s part is 0.03 W), `gemm_pb`'s PPT
  clock limit swings by about ±2 MHz in step with the time (coherence 0.97), and the two halves of
  the chip move in opposite directions: XCDs 0 to 3 slow down while XCDs 4 to 7 speed up. In
  `gemm_lp`, below the power limit, XCDs 4 to 7 swing by about ±7 MHz and the power follows them.
- **The temperature is too small a cause.** The socket swings by 0.03 C. At 0.2% per degree that
  is 0.006%, against the time's 0.07%.
- **The coolant doesn't cycle at 33 s.** At idle, the idle GPUs' temperatures have no variance in
  25 to 45 s. Under load, the kernel's 33 s line isn't coherent with them (0.35 to 0.49, below the
  95% level of 0.78), while it is with its own GPU's clock limit (0.94 to 1.00).
- **Its period is fixed, its phase random.** Over 19 runs on two GPUs and three days, at 810 W and
  at 1,400 W, the period is 33.2 to 33.8 s (median 33.4). The phase at the start of timing is
  spread over the whole cycle (Rayleigh p = 0.57), and two GPUs loaded at the same moment kept
  their own phases. The cycle runs freely; the load doesn't start it.
- **Its size varies between sessions:** 0.06 to 0.21% for `gemm_pb`, 0.10 to 0.14% for `gemm_lp`,
  0.01% for `read1g`.

Because the phase is random, a measurement shorter than one cycle carries a random error of up to
the cycle's amplitude, different in every run, which adds to the SD between runs. A window of a
whole number of cycles removes it: that is why the window is 33 s where the cycle is strong.

## Stage 2: there is no true steady state

**Question:** if we wait long enough, does the noise disappear? And how long must we wait for the
warm-up to stop biasing the result?

![One cold run split into parts](stopping_method_figures/s2_decompose.png)

*Each column is one cold run's 1 s means split into four parts that add back up to it: a warm-up
curve fitted to the mean of all cold runs (the part that repeats), the wobble (5 to 99 s), slow
wander and level shifts (over 99 s), and fast noise (under 5 s).*

What it shows, over the steady part (SD of each part):

| kernel | 1 s means | warm-up | wobble | wander and shifts | fast noise |
|---|---|---|---|---|---|
| gemm_pb | 0.18% | 0.00% | 0.13% | 0.04% | 0.11% |
| read64 | 0.21% | 0.04% | 0.15% | 0.05% | 0.12% |
| skinny64_nt | 0.41% | 0.01% | 0.16% | 0.34% | 0.09% |

- **The warm-up ends**: for `gemm_pb` it is 0.9% at the start and decays with a time constant of
  about 40 s.
- **What is left doesn't end.** The wobble, the wander and the level shifts are there after
  15 minutes as much as after 5. For `skinny64_nt` the level shifts are the largest part.

**What the warm-up and the wander are** (`mre/results/stop/thermal/summary.md`: 30 minutes idle,
then `gemm_pb`, `gemm_lp` and `read1g` on GPU A, `gemm_pb` on GPUs A and B at once, and 30 minutes
idle, with the six other GPUs as thermometers of the shared coolant).

![The thermal run](mre/results/stop/thermal/timeline.png)

*From the top: the kernels' 10 s means against their late level; every GPU's socket temperature;
the coolant proxy (the idle GPUs' mean socket temperature, corrected for their own power); socket
power. Grey: idle.*

- **The warm-up is the GPU heating itself.** From a cool start `gemm_pb`'s socket rises from 57 to
  59 C to 63 to 64 C within 60 s, and the time by 0.8 to 0.9%. With the slope over the whole run
  (0.18 to 0.26% per degree) the temperature rise predicts 0.9 to 1.3%. The coolant moves by less
  than 0.7 C meanwhile.
- **The coolant wanders on its own, on every GPU together.** At idle every GPU's temperature
  follows one common part (correlation 0.89 to 0.99 with the mean of the others), which wanders
  by about ±0.5 C over periods of 3 minutes and longer, with or without load. In the six-GPU run
  of `read64` it was the same: 0.94 to 0.99 at zero lag. One GPU at 1,400 W doesn't visibly warm
  it beyond its wander; two may have added about 0.5 C, which was gone about 5 minutes after the
  load stopped.
- **After 60 s the tail is part the GPU, part the coolant.** From 60-120 s to the last minute,
  `gemm_pb` slows by another 0.14 to 0.18%. Its own heating accounts for 0.11 to 0.27% of that,
  the coolant's wander for -0.09 to +0.10%, with either sign. That coolant part is a session
  effect: it moves a power-bound result by up to about 0.1%, and no test inside the run can see
  it.

![Allan deviation](stopping_method_figures/s2_allan.png)

*The Allan deviation: how much two consecutive tau-second means differ (divided by sqrt 2),
against tau. Dashed: independent noise (slope -1/2). Dotted: flat. Dash-dotted: drift (slope +1/2).
Dots: each kernel's floor.*

How to read it: where a curve falls along the dashed slope, averaging longer helps as it should.
Where it flattens, a longer mean is no more repeatable than a shorter one. Where it rises, the
two halves of a long measurement disagree more than two short ones: something is drifting.
- **`read1g`** falls all the way to 0.006% at 38 s: nearly ideal.
- **`gemm_pb`** flattens at about 0.1% from 1 to 15 s (the wobble), then drops to 0.02% at
  one to two cycles.
- **`read64`** falls slowly to 0.04% at 150 s.
- **`skinny64_nt`** reaches its floor of 0.08% at 2.5 s and then rises: beyond a few seconds,
  longer measurements only add level shifts.

The test: the Allan deviation (Allan 1966; NIST SP 1065, Riley 2008), the standard way to tell
which kind of noise limits a clock at each averaging time. It is the same idea as the blocking
curve, using differences of neighbouring blocks so that a slow drift shows instead of hiding in
the SD.

![The drift falls](stopping_method_figures/s2_drift.png)

*Top of each pair: 33 s windows of every cold run against its own late level, with the envelope.
Bottom: the trend of 10 s means in sliding 200 s windows.*

The drift falls, and the trend goes to 0 within the noise. The time to discard for a given bias,
checked on every 33 s window of every cold run:

| kernel | cold runs | 1% | 0.5% | 0.25% | 0.1% |
|---|---|---|---|---|---|
| gemm_pb | 7 | 0 s | 20 s | 70 s | 660 s |
| gemm_short_pb | 7 | 0 s | 0 s | 50 s | 800 s |
| skinny64_nt | 7 | 0 s | 530 s | never | never |
| read64 | 7 | 130 s | 410 s | 660 s | 780 s |
| read1g | 5 | 0 s | 0 s | 0 s | 10 s |
| gemm_short, gemm_lp | 4 | 0 s | 0 s | 0 s | 0 s |

For the power-bound kernels this is the warm-up. For `read64` and `skinny64_nt` it is the level
shifts: their "bias" is a level that differs from session to session, which waiting doesn't fix.

The method is Welch's procedure for the warm-up period of a simulation (Law, ch. 9): average
several independent runs to see the part that repeats, and cut where it has flattened. The
envelope over every run makes it a worst case, not an average. Barrett et al. (2017) found the
same in software benchmarks: many never reach a steady state, so a method shouldn't rely on one.

![Level shifts](stopping_method_figures/s2_shifts.png)

*Top: 10 s means of the long runs of the kernels with level shifts. Bottom: their cumulative sum.
A straight stretch is a stable level; a kink is a shift (Page 1954).*

`read64_r1` steps up by about 0.6% at 290 s, and `skinny64_nt_r1` moves through four levels
0.5 to 1% apart. Nothing in the sampler moves with them (`results/stop/qa_2026-11-28.md`). The
1800 s runs of chain 9 (`read1g` as the quiet control) and the repeats of chain 10 will show
whether a shift recurs on the same allocation (*pending*).

**What stage 2 means for the recipe.** Past the warm-up, waiting buys nothing: the remaining
variation is a property of the session, not something that averages away within it. So a
measurement should spend its time on more runs, each long enough to average over the wobble,
not on one long run.

## Stage 2b: a fixed discard and measure time when the starting state is not known

**Question:** a benchmark rarely knows whether the GPU is cold, hot, or was hot a minute ago. Which
fixed setting "discard D s, then average T s" stays within a tolerance from any of those starts, and
what does each tolerance cost? 1% is the main target, since the drift is of that order anyway. Long
measurements aren't usable, so recommendations are capped at D + T = 30 s.

**The runs** (`mre/stop_startstate.py`, `mres/start_state.py`, `mres/results/start_state/summary.md`):
HIP 4 (`0000:f5:00.0`), 7 Dec 2026, 11:05 to 14:46 UTC, 33 runs, each a new process. Every kernel
was run from three starts:
- **cold:** idle until the socket stopped cooling;
- **hot0:** 180 s of `gemm_pb`, with the kernel queued straight behind it;
- **hot60:** the same, then 60 s idle.

`gemm_pb` ran for 300 s with 3 runs per start. `gemm_short` (near the power limit), `gemm_lp`,
`read1g` and `read64` had 2 runs per start, of 180 s (300 s for `read64`). Inputs rotate with the
per-tensor ring (`mre/timing_common/rotation.py`, below).

**How a setting is scored.** Each run's window mean is compared with that run's own late level (its
last 60 s). The error splits into two parts:
- **Bias** is the mean error of a starting state, the part that repeats; only a longer discard
  reduces it. The worst starting state counts.
- **Noise** is the spread around that mean, plus Phi, the SD of one result between processes
  (allocation), which no run can see against its own level. Phi is the spread of these runs' late
  levels within each starting state.

The worst case is |bias| + 2 SD, and the cheapest setting is the least D + T with the worst case
within the tolerance. [stopping_score.md](stopping_score.md) works through this with the runs'
numbers, and shows why least MSE x time picks badly. Where a starting state's late level itself differs significantly from hot0's
(t test), the shift is added to its bias. Discards under 0.5 s are scored but not chosen: after idle
the first ~50 ms run 5 to 25% slow, which in a window from 0 s can cancel a cold start's fast phase
by chance.

![Every run](mres/results/start_state/ss_traces.png)

*Each run's 1 s means against its own late level, and its first 40 s. Blue: cold, red: hot0,
orange: hot60.*

What the runs show:
- **A 60 s gap is a cold start.** After 60 s idle the socket is back at 44 C, against 45 C after a
  full cool-down, and `gemm_pb` starts 0.9 to 1.2% fast, like a cold start. Straight after the
  heater it starts within 0.06 to 0.43% and stays flat.
- **"Steady" depends on how long the GPU has been loaded.** The last minute of a 300 s cold
  `gemm_pb` run is 0.19 ± 0.07% faster than the last minute of a hot0 run, which had 480 s of load.
  This is the slow tail of stage 2. It is added to the cold starts' bias. For the other kernels the
  differences are within the allocation noise.
- **The kernels that aren't power-bound have no warm-up worth a discard.** Their bias is at most
  0.36% at any setting. The largest is `read1g` from a hot start, about 0.3% slow for the first
  minute. That is a die temperature effect (+0.12% per C of socket temperature), not the HBM: its
  hottest stack starts at 63 C, against 65 C late.
- **The firmware check classifies every start correctly.** `gemm_pb` is at the power limit for
  100% of the ticks from 2 to 10 s in every run, `gemm_short` for 19 to 25% (hot starts included,
  never near 50%), and the others for 0%.

**The cheapest setting for each kind of kernel** (worst case over the kernels of the kind and
over the three starts):

| tolerance | power-bound (`gemm_pb`) | not power-bound (`gemm_short`, `gemm_lp`, `read1g`, `read64`) |
|---|---|---|
| 0.5% | none within 30 s (best: 25 s + 5 s, 0.87%) | none within 30 s (best: 3 s + 2 s, 0.91%) |
| 1% | 7.5 s + 15 s = 22.5 s (0.99%); with margin 25 s + 5 s = 30 s (0.87%) | 3 s + 0.5 s = 3.5 s (0.96%) |
| 2% | 0.5 s + 0.5 s = 1 s (1.52%) | 0.5 s + 0.5 s = 1 s (1.20%) |

![Worst case, per kernel](mres/results/start_state/ss_grids.png)

*Per kernel: bias, 2 SD (noise and Phi), the worst case with contours at 0.25, 0.5, 1 and 2% and
the cheapest setting on each (x: cells whose bootstrap interval over runs crosses 1%), and the
largest error seen.*

![What each tolerance costs](mres/results/start_state/ss_cost.png)

- **Power-bound: the time goes on the discard.** At the cheapest 1% setting the bias is 0.80% and
  2 SD only 0.20%. Fixing the split at bias <= tol / 3 would cost 60 s + 0.5 s. The bias sits at
  0.6 to 0.8% for discards of 5 to 20 s and only falls from 20 to 30 s, so the 1% region is solid
  from 25 s on. The bootstrap puts the cheapest D + T anywhere from 8.5 to 27 s, so 25 s + 5 s is
  the setting to use. It is close to the other machine's 20 s + 5 s.
- **Not power-bound: the floor is the allocation, not the timing.** Any discard of 2 s or more
  gives about 0.9 to 1.0%, and 3 s + 2 s gives 0.91%. Almost all of it is `gemm_short`'s spread between processes (Phi 0.43%,
  2 SD 0.86%), which only more runs reduce. Without `gemm_short` the worst case is 0.78% at 2 s + 2 s.
- **0.5% isn't reachable within 30 s for either kind.** Power-bound kernels are limited by the
  warm-up. The others are limited by the between-process spread, which needs repeats: 3 to 13 runs
  of the cheap setting (`summary.md`, "repeats").

**The original rule, least MSE x T, chooses badly.** It picks 60 s + 0.5 s for `gemm_pb` and 10 to
90 s + 0.5 s for the others. MSE x T always rewards the shortest window, because MSE stops falling
once the bias or the floor dominates. Minimising (noise var + Phi) x (D + T), the cost of a run that
will be repeated, gives 3 s per repeat at D = 7.5 s for `gemm_pb`. The formula T = s sqrt(D / Phi)
gives 6 s.

**The per-tensor ring** (`mre/stop_ringcheck.py`, `mre/results/stop/ringcheck/summary.md`). Each tensor
of 1 MiB or more rotates over its own copies: the smallest power of two with (n - 1) x s >= 512 MiB,
at least 32 copies and at most 2048. Smaller tensors keep one copy. This needs no knowledge of the
cache hints.
- With it, every kernel reads 1.000 of D from HBM, including `skinny64_nt`, whose `.cg` B made
  whole sets leave A and C partly cached.
- Against `stop_recipe`'s 100 whole sets in the same process, the GEMMs run 0.24 to 0.99% faster
  with it (`gemm_short` 0.99%), `read64` 0.13%, and `read1g` and `skinny64_nt` the same within 0.03%.
- Each ring is one allocation, so this can't separate the rule from the allocation; `gemm_short`'s
  allocations alone spread by up to 1.3% (stage 3).

**Caveats.**
- One GPU in one session, with 2 or 3 runs per start, so Phi rests on 3 to 6 degrees of freedom.
- Other GPUs on the node ran at up to 1,400 W for about 20% of the session (`logs/node_startstate.log`).
  Through the shared coolant that can move a power-bound result by about 0.1% (stage 2).

The method is the same as Welch's warm-up procedure (stage 2), applied per starting state and taken
as a worst case. The score adds the between-run variance as a separate component (stage 3). The
choice of run length to repeat is the variance x cost criterion of simulation output analysis
(Law, ch. 9).

## Stage 3: what a new allocation adds

**Question:** a new allocation (and a new process) moves the result by some amount. How large is
that, compared with the noise within one run? And why not measure two runs down to 0.25% each?

*Pending chain 11.* Design (`mre/stop_nested.py`): 6 processes x 8 rings x 2 blocks per kernel,
every ring the same data at different addresses, blocks in a shuffled order then mirrored.
Earlier experiments, for scale: E2 and E2b gave a new allocation in the same process an SD of
about 0.2% (`gemm_pb` and `gemm_short`), and a new process 0.22 to 0.29%; E4 showed that 8x the
sets per ring lowers it by 2x, not 2.8x.

**Why one long run can't beat several short ones.** A result is the kernel's true time, plus the
allocation's offset, plus the error within the run. The two errors add as variances:

    total^2 = allocation^2 + within-run^2

With an allocation SD of 2% and 1% within-run noise, one run is off by sqrt(4 + 1) = 2.24%.
Measuring it 16 times longer, to 0.25%, gives sqrt(4 + 0.0625) = 2.02%: 10% better. Four runs of
1% each, on four allocations, give 2.24 / sqrt(4) = 1.12%: twice as good for a quarter of the
time. And the long run's own interval would claim 0.25% while two such runs of the same kernel
typically differ by 2.8%, so you would report changes that aren't there.

*Pending:* `s3_rings.png` (every ring's value with its own interval), `s3_components.png` (the
three SDs with intervals), `s3_budget.png` (total error against seconds per allocation, for 1 to
8 allocations; the crossover; the best split of a fixed budget), `s3_same_twice.png` (the same
kernel measured twice: verdicts from replay intervals against intervals from independent runs).

The methods: a nested random-effects analysis of variance (Searle, Casella and McCulloch 1992;
Montgomery ch. 14), with exact intervals for the ratio of each level to the one below. Kalibera
and Jones (2013) use the same model to decide how many repetitions to make at each level of a
benchmark. Mytkowicz et al. (2009) showed that memory layout alone moves software results by
more than many claimed speedups. Curtsinger and Berger (2013) proposed randomising it so that it
averages out, which is what a fresh process per run does. Treating replays of one allocation as
independent evidence is pseudo-replication (Hurlbert 1984).

## Stage 4: the recipe, tested

**Question:** does the stopping test stop at the right time, and does the comparison say "changed"
when a kernel changed, and not when it didn't?

**The stopping test on the recorded cold runs.** Replaying every recorded cold run through the
same code:

| kernel | stops at | window | result against the run's late level |
|---|---|---|---|
| gemm_pb | 69 to 85 s | 33 s | -0.34 to -0.14% |
| gemm_short_pb | 66 s | 33 s | -0.29 to -0.11% |
| skinny64_nt | 66 s | 33 s | -0.51 to +0.23% (level shifts) |
| skinny64, gemm_short, gemm_lp, read1g | 20 s | 10 s | -0.08 to +0.30% |
| read64 | 20 to 31 s | 10 s | -0.75 to +0.13% (a later level shift) |

The window matters. With 10 s windows for every kernel, `gemm_pb` stops after 20 to 30 s, 0.84%
early: its 10 s means wobble by up to 0.28% with no drift at all, so the test passes by chance in
the middle of the warm-up. With windows of one wobble cycle, a settled `gemm_pb`'s consecutive
windows differ by only 0.05%. The test can't certify much below 0.25%, because a slow tail
remains, and it can't foresee a level shift that comes after it stops.

*Pending chain 12* (`results/stop/recipe/summary.md`), on the GPU:
- **sigma:** 8 runs each of `gemm_pb`, `read64`, `gemm_short`, `skinny64_nt`, and 4 more of
  `gemm_pb` and `read64` later in the session;
- **known changes:** version B's graph holds k more dispatches of the same kernel than A's N, and
  both are divided by N, so B does exactly k / N more work (`gemm_pb` +1/128 = +0.78%, `read64`
  +3/342 = +0.88%). 4 runs of A, then 4 of B; the comparison should say "changed" both with all
  runs and with one run of each.

**Why each step:**
- **The stopping test** is the comparison of consecutive batch means, a standard check that a
  simulation has left its initial transient (Law, ch. 9). Its window has to be at least as long
  as the slowest regular cycle in the data (stage 1), or the cycle is mistaken for drift or
  hides it.
- **32 or more input sets:** each separately allocated set has its own placement. Averaging over
  more of them shrinks the allocation effect, by 2x for 8x the sets in E4, though not by the
  full sqrt(8), because part of the effect is shared.
- **A calibrated sigma** (stage 3): the allocation, the process and level shifts are constant
  within a run, so no test inside the run can see them. They have to be measured across runs,
  once per kind of kernel, and then added to every comparison.
- **No interleaving:** kernels with different power draw run at the temperature of the mix when
  interleaved, so each version is measured on its own, to its own stopping test.
- **The margin d:** without it, "no significant difference" only means "not enough runs".

Sources: Law, *Simulation Modeling and Analysis*, ch. 9 (transient and batch means); Welch (1947),
the t test for unequal variances; Schuirmann (1987), two one-sided tests for "no change larger
than d"; Georges et al. (2007) and Hoefler and Belli (2015), how to report benchmark results.

## References

- D. W. Allan, "Statistics of atomic frequency standards", Proc. IEEE 54 (1966) 221.
- E. Barrett, C. F. Bolz-Tereick, R. Killick, S. Mount, L. Tratt, "Virtual machine warmup blows
  hot and cold", OOPSLA 2017.
- C. Curtsinger, E. D. Berger, "Stabilizer: statistically sound performance evaluation", ASPLOS 2013.
- H. Flyvbjerg, H. G. Petersen, "Error estimates on averages of correlated data", J. Chem. Phys.
  91 (1989) 461.
- A. Georges, D. Buytaert, L. Eeckhout, "Statistically rigorous Java performance evaluation",
  OOPSLA 2007.
- T. Hoefler, R. Belli, "Scientific benchmarking of parallel computing systems", SC 2015.
- S. H. Hurlbert, "Pseudoreplication and the design of ecological field experiments", Ecol.
  Monogr. 54 (1984) 187.
- T. Kalibera, R. Jones, "Rigorous benchmarking in reasonable time", ISMM 2013.
- A. M. Law, *Simulation Modeling and Analysis*, ch. 9 (output analysis: warm-up, batch means).
- D. C. Montgomery, *Design and Analysis of Experiments*, ch. 14 (nested designs).
- T. Mytkowicz, A. Diwan, M. Hauswirth, P. F. Sweeney, "Producing wrong data without doing
  anything obviously wrong!", ASPLOS 2009.
- E. S. Page, "Continuous inspection schemes", Biometrika 41 (1954) 100.
- W. J. Riley, *Handbook of Frequency Stability Analysis*, NIST SP 1065 (2008).
- B. Schmeiser, "Batch size effects in the analysis of simulation output", Oper. Res. 30 (1982) 556.
- D. J. Schuirmann, "A comparison of the two one-sided tests procedure and the power approach for
  assessing the equivalence of average bioavailability", J. Pharmacokinet. Biopharm. 15 (1987) 657.
- S. R. Searle, G. Casella, C. E. McCulloch, *Variance Components*, Wiley 1992.
- B. L. Welch, "The generalization of 'Student's' problem when several different population
  variances are involved", Biometrika 34 (1947) 28.
- P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra", IEEE
  Trans. Audio Electroacoust. 15 (1967) 70.

## Reproducing

From `projects/benchmarking/mre/`:
- `python3 stop_story.py`: every figure here, `results/stop/story/summary.md` (the numbers) and
  `params.json` (what the procedure uses). CPU only.
- `stop_repeat.py` (stage 1), `stop_nested.py` (stage 3), `stop_recipe.py` (the recipe, stage 4): GPU
  runs, chained by `results/stop/logs/chain10.sh` to `chain12.sh`.
- Stage 2b: `stop_ringcheck.py` (the per-tensor ring against whole sets, ~20 min) and
  `stop_startstate.py` (33 runs, ~3.7 h, chained by `results/stop/logs/chain_startstate.sh`) on the
  GPU; then, from `projects/benchmarking/mres/`, `python3 start_state.py` (CPU only, writes
  `mres/results/start_state/`).
