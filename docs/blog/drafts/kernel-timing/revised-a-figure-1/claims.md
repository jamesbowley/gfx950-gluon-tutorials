# Evidence for the GLM-5 figure revision

The [original claims inventory](../outlines/claims_inventory.md) covers the earlier measurements.
This ledger covers the GLM-5 timing sweep on December 11, 2026, the
launch-count sweeps for Figure 8 and its linked supporting plot on December 12, and the
below-limit pairing on December 14. December 15 adds the ten-process sweep for Figure 1 and
the single-GPU buffer reuse comparison for Figure 3. The timing comparison below
supersedes the old warm-up and pause curves for Figures 6 and 7.

The exact model-tuned BF16 kernel is the `gfx950,256,64,4096,2048` row of AITER's
`aiter/configs/model_configs/glm5_bf16_tuned_gemm.csv` at `6350d6f0ca`
(`flydsl_hgemm_abf16_wbf16_bf16_t32x32x64x8_ks1_w2x2x1_bias0_ktail0_gm0_pft_gfx950`).
The kernel trace confirms 65,536 threads / 256 threads per workgroup = 256 workgroups.
Inputs were seeded random normals, not GLM-5 weights or activations. The checks compare output
against FP32 matrix multiplication. The Llama 405B and Llama 70B candidates used the tuned
implementations but spent more time at the power limit in qualification.

## Figures 6 and 7 and Table 6, FP16 [a, b]

[Per-run data](timing_fp16.json) · [Exporter](../export_timing.py) ·
[MI355X protocol](../../../../../projects/benchmarking/mre/power_limit.py).
The MI355X sources are `results/stop/power_limit/{cold_deep,gap*}_r{0,1,2}`
in `projects/benchmarking/mre` (including the `_spans.npz` files). The MI455X
sources are `gfx12-gluon-tutorials/projects/benchmarking/mres/results/blog_figure{6,7}_mi450.json`,
cold attempt 5 (Dec 14) and gap attempt 2 (Dec 11). The IFWI identifies MI455X.
Both use 4096×4096×8192 FP16, not the separate BF16 comparison.

For each run compute `100 × (mean time per launch / reference − 1)`, then
average the three percentages. Time by replay midpoint, excluding the pause.
The bands and error bars show the observed minimum and maximum, not confidence intervals.

- Figure 6: `cold[].first_pct` averages +110.49% and −10.00%, respectively,
  against the final four-launch phase. MI455X `cold[].pct` averages −19.60%
  over the first 40 ms (416 launches per start, 96.04 vs 119.45 µs).
  For the long phase compare with the final minute of full graphs. After 0.1 s
  the first log-bin edges after the last `abs(late_pct) > 0.25` on MI455X are
  35.48, 33.50 and 29.85 s. The 25–30 s band is illustrative, not a stopping test.
- Figure 7: `gap[].pct` by requested gap in ms, relative to the four-launch phase
  before the pause (`ref_s` = summed event spans in µs / 1e6, about 0.92 s on
  MI355X and 0.83 s on MI455X). At 0, 1, 2, 3, 5, 10, 20 ms respectively, MI355X means are
  +0.153, −0.769, +1.297, +4.066, +6.541, +11.120, +14.036%; MI455X means are
  −0.037, −1.588, −3.314, −4.416, −6.338, −11.803, −17.216%. The MI455X
  49–50 ms bin after a 5 ms pause averages −2.86% (`probe_pct` last column).
  At 3 ms MI355X trials are +2.36, +7.94, +1.90%. In `gap0.003_r1_pm.npz`
  XCD 5 was slowest in 14 of the 15 one-ms samples centered 5–20 ms after
  restart. This is an observation, not an explanation of the cause.
- Figure 7A: `mean(probe_pct, axis=0)` after a 5 ms pause gives MI355X
  −8.5938% at 0–1 ms and +26.0081% at 3–4 ms. On MI455X all 50 bin means
  are negative (maximum −2.83%). Only MI355X has matching clock traces.
  In `gap` rows at 5 ms, average `ref_clock_mhz` and the 50 `probe_clock_mhz`
  entries across the three large FP16 trials: 1,639.07 MHz before the pause,
  2,289.94 MHz at 0–1 ms and 1,339.99 MHz at 4–5 ms. For the six GLM-5
  trials [c], the pre-pause mean is 2,387.74 MHz. The exporter uses `_pm.npz`
  firmware samples by midpoint, averaging eight dies, not the slowest die.

Rebuild only the FP16 data from this directory's parent with
`python3 export_timing.py --mi455x /path/to/gfx12-gluon-tutorials/projects/benchmarking/mres/results`.
The SVGs rebuild from the compact data without either the raw NPZs or the other checkout.

## Figures 6–7: BF16 comparison on MI355X, December 15 [c]

[Harness](../../../../../projects/benchmarking/mre/blog_bf16_timing.py) ·
[Per-trial summary](../../../../../projects/benchmarking/mre/results/blog/bf16_timing/summary.json) ·
[Pause plot](images/bf16-pauses.svg) · [MI455X follow-up](MI455X_BF16.md).
The BF16 trials used AITER `6350d6f0ca`, FlyDSL 0.4.1 for `glm5_m64` and the
256×256 Gluon tile for `gemm_pb`, with BF16 A, B and output. The first set was
checked against FP32 matmul before timing. Each experiment held the GPU and
rotation fixed per kernel. The cold and gap experiments ran concurrently on
different GPUs of one node. This comparison changes the kernel and shape;
it is not a test of power alone or a paired FP16 vs BF16 experiment.
The dashed lines in Figures 6 and 7 are the original `glm5_m64` runs. Their
large-GEMM counterparts are FP16 [a, b]. No MI455X skinny timing series has
been inferred from a different shape or a power reading.

- Cold, original three starts per kernel: `first_pct` and `pct` compare the first
  four launches and the first 40 ms with the final four-launch phase, respectively.
  Skinny: mean first 23.63 µs vs 8.84 µs, mean of ratios 2.6725×; first 40 ms
  +0.896%. Large: mean first 257.16 µs vs 177.75 µs, mean of ratios 1.4467×;
  first 40 ms +7.601%. All six reached deep idle and had no late submissions.
  In `gemm_pb_cold_r2` the final minute of **long** graphs averaged 282.10 µs
  vs 176.65 and 176.44 µs in the other starts. The final **short** graph
  reference returned to 177.76 µs. Do not use this run to estimate long-graph
  settling. The 40 ms comparison uses only the matched short graphs.
  The independent `cold_retry` reached deep idle, had zero late submissions
  and averaged 176.23 µs in the last minute of long graphs. Its first 40 ms
  averaged 192.09 µs vs 177.27 µs (+8.36%). Substituting it changes the
  three-start result from +7.60% to +7.92%. Both original trials flagged
  here and below remain in the reported means.
- Pauses: mean `gap[].pct` by `gap_ms`, with 3 trials at 0, 1, 10, 20 ms and
  6 at 2, 3, 4, 5 ms. The plot includes all 72 original trials. At 5 ms,
  `glm5_m64` +0.0721% (−0.5019 to +0.2945%); `gemm_pb` +7.0119%
  (+6.0429 to +7.9371%). Average pre-pause power-limit residency
  `100 × mean(ppt_fraction)` at 5 ms: 0.019% and 99.90% respectively.
  Largest absolute mean across the skinny sweep: 0.3862%, at 20 ms.
  At 3 ms the six large-GEMM results span +3.26 to +5.55% (mean +4.47%).
  The old FP16 3 ms spread is a different experiment on different firmware.
- One late submission, in `glm5_m64_gap5ms_r4`'s reference (3,830 µs span).
  `gap_retry` contains an independent repeat of that condition (+0.2625%,
  zero late submissions). Substituting it for the affected trial gives
  `(6 × 0.0721 + 0.5019 + 0.2625) / 6 = +0.20%`. It does not change the plot.
- [Supporting recovery plot](images/bf16-recovery.svg): `recovery_bins` in
  [the exporter](../export_timing.py) uses original `cold` and 5 ms `gap`
  rows only. The `recovery` arrays are per-trial means in 2 ms bins for the
  first 40 ms, using event and firmware sample midpoints. Each clock delta
  uses the mean across eight dies vs. the same short-graph phase as timing.
  `ref_mhz` for the 5 ms pause averages 1,741.72 and 2,387.74 MHz (large,
  skinny); `ref_w` averages 1,400.29 and 820.61 W. In the highlighted 4–6 ms
  bin (index 2), mean `time_pct` / `clock_pct` from cold are +29.185% /
  −27.749% for the large GEMM and +0.617% / −2.712% for GLM-5. After
  the 5 ms pause: +15.349% / −17.64996% and +0.163% / −1.978%, respectively.
  Round directly from the unrounded means. Power is measured in watts, not
  the firmware's power-limit residency. Timing and clock deltas need not
  be reciprocals: event spans include overhead and clocks average whole dies.

From `projects/benchmarking/mre`, assigning the original ROCr indices only
after verifying that they select idle devices `0000:85:00.0` and `0000:65:00.0`:

```bash
export PYTHONPATH="/home/jbowley/repos/aiter:$PYTHONPATH"
out=results/blog/bf16_timing
ROCR_VISIBLE_DEVICES=5 python3 blog_bf16_timing.py cold --out "$out/cold"
ROCR_VISIBLE_DEVICES=2 python3 blog_bf16_timing.py gap --out "$out/gap"
ROCR_VISIBLE_DEVICES=5 python3 blog_bf16_timing.py cold --out "$out/cold_retry" --only gemm_pb_cold_r2
ROCR_VISIBLE_DEVICES=2 python3 blog_bf16_timing.py gap --out "$out/gap_retry" --only glm5_m64_gap5ms_r4
python3 ../../../docs/blog/drafts/kernel-timing/export_timing.py --bf16 "$out"
```

## Figure 1 and Table 11, December 15 [c]

[Process means and full precision results](../../../../../projects/benchmarking/mre/results/blog/naive10/summary.json)
· [Summary](../../../../../projects/benchmarking/mre/results/blog/naive10/summary.md)
· [Harness](../../../../../projects/benchmarking/mre/blog_naive.py).
For each kernel, seven methods × ten fresh processes, 60 s idle before each. Per cell:
mean in µs and CV = 100 × sample SD of process means / mean. Column spread =
100 × (longest method mean / shortest − 1). Table 11 = 100 × (helper mean / graph mean − 1).
The table below uses unrounded inputs. The extra large-input skinny GEMM remains from [a].

| Kernel | Spread (%) | `do_bench` vs graph (%) | `do_bench_cudagraph` vs graph (%) | Reference CV (%) |
|---|---:|---:|---:|---:|
| 1 MiB read | 538.13 | +198.18 | −13.26 | 0.62 |
| 64 MiB read | 35.74 | +21.93 | −10.17 | 0.19 |
| GLM-5 direct | 105.86 | +64.50 | −20.09 | 0.06 |
| Power-bound GEMM | 7.78 | +7.76 | −0.02 | 0.08 |

Opening: `do_bench` / `do_bench_cudagraph` = 3.4377 for the 1 MiB read and 1.07782
for the power-bound GEMM. GLM-5: 100 × (graph / `do_bench_cudagraph` − 1) = 25.14%;
the CVs are 0.06% and 0.10%, respectively. The two methods differ in more than cache policy.
GLM-5 uses the prebound dispatch for individual calls, and 64 rotating weight buffers for the
reference. The [framework comparison](alternatives/benchmark-method-comparison.md) documents
the timer placement analogues; its earlier outer warm-up protocol does not apply to Figure 1.

Only the rotating graph stayed below 1% CV on all four kernels. Maximum CV across columns
in Figure 1 row order (`max(full[g][method]["cv_pct"] for g in full)`): 1.99%, 1.71%,
3.39%, 5.08%, 1.33%, 10.80% and 0.62%. This is a comparison of the complete methods,
not an equal-time test. In the 40 `*_graph_r*.json` files, `result.us × conds[0].n / 1000`
gives mean replay times of 4.13–5.88 ms. For each rotating tensor, `(copies − 1) × tensor_bytes`
exceeds 512 MiB. The sizing rules come from Parts 1 and 2 [a], and the 25 s + 5 s window
from the unknown-starting-state analysis [a].

## Figure 2: launch gaps, December 15 [c]

[Capture and extraction commands](../../../../../projects/benchmarking/mre/blog_timeline.py)
· [Trace intervals](../timeline.csv). One `rocprofv3 --sys-trace --selected-regions` run on
`0000:85:00.0` (ROCR device 5). Each loop used one buffer set and a full untimed pass.
The two read loops used the same launcher and tensors. Match HIP launches to dispatches by
correlation ID and sort by timestamp, not CSV row order. The CSV and timestamps below use
the host's first `hipEventRecordWithFlags` call after warm-up as zero. Each panel shows
750 µs from the first HIP launch: subtract the first host `start_ns` from both lanes
(96,059 ns in A, 12,650 ns in B and 31,390 ns in C). Durations and gaps are unchanged.

The A and B brackets use the GPU rows only: `end_ns` of read 32 minus `start_ns` of read 1.
`loop_elapsed_ns` identifies the enclosing event group, not the plotted duration. Its value
is repeated per row (do not sum); blank rows are subsequent work shown in light gray.

- A: (579,573 − 112,531) ns = 467.042 µs → 467 µs for 32 eager reads. The 31 gaps
  (`start_ns` of the next read minus `end_ns` of this one) sum to 383,362 ns → 383 µs.
- B: (263,223 − 131,703) ns = 131.520 µs → 132 µs for replay 1 alone (`call = 1`).
  Its 32 reads have no gaps at trace resolution. The other three replays show queueing
  and are outside the bracket. All four HIP calls are
  visible in full (115.529, 41.529, 32.739 and 29.460 µs). The fourth returns at 238.617 µs,
  before replay 1 finishes at 263.223 µs. Inter-replay gaps: 4.12, 4.12 and 4.08 µs.
  The graph illustrates queueing; it is not the ≥4 ms untraced timing protocol.
- C: Three eager calls of the FP16 4096×4096×8192 compute-bound kernel. Call 3 returns
  at 110.148 µs before GEMM 1 finishes at 266.038 µs. GPU end and next-start timestamps
  match at both boundaries (266,038 and 457,439 ns). No elapsed time is plotted for C.
  The trace illustrates gaps, not an untraced speedup or a replacement for the times in [a].

## Separate GLM-5 timing sweep

[Full-run summary](../../../../../projects/benchmarking/mre/results/blog/model64_dec11/tools/summary.md).
Each method ran in three fresh processes, with all seven methods on each participating GPU.
The times are means in µs: rotating graph 7.395, `do_bench` 37.366, `do_bench_cudagraph` 5.980,
`do_bench_proton` 7.385, event pair per kernel 66.252, event pair per loop 57.560, and
kernel trace in a plain loop 7.337. The report's trace means use the target dispatch timestamps,
not the loop's outer event pair. The spread is `100 × (66.251762 / 5.980481 − 1) = 1007.80%`.
Against the rotating graph, the two Triton timer means are +405.30% and −19.12%.
These wrapper timings are not the direct-dispatch numbers in Figure 1.

The median dispatch gaps in the three GLM-5 plain-loop traces were 56.08, 54.20, and 58.28 µs.
An independent launch-path check on BDF `0000:65:00.0` kept the buffers, stream, and compiled kernel
fixed. One event pair around a loop of 4,000 calls, median of five loops: 57.364 µs/call through
the public wrapper versus 6.178 µs/call calling the same compiled dispatcher with the launch
arguments prebound. CPU submission was 57.362 versus 6.177 µs/call. Replay of a 1,024-launch graph
took 5.861 versus 5.871 µs per dispatch; a fresh call to `do_bench_cudagraph` reported 6.111 µs.
The prebound entry point is a diagnostic control.

## Figure 3: reuse on MI355X

All four rows and the corresponding Table 12 entries [d] use the [December 15 GPU 5 measurements](../../../../../projects/benchmarking/mre/results/blog/figure3_repeat_dec15/gpu5/summary.json)
(`0000:95:00.0`). We recorded the 1 MiB read separately on the same GPU as the other three
kernels. Use its own traffic estimates and timings throughout, without pooling
devices. The [other runs](../../../../../projects/benchmarking/mre/results/blog/figure3_repeat_dec15/)
are cross-checks, not inputs to the figure. The effect is device-dependent.

[Harness](../../../../../projects/benchmarking/mre/blog_warm.py): seed 0, one process per kernel,
one reused buffer set versus rotating copies, no per-call flush. After warm-up, four
shuffled rounds of paired 5 s blocks, skipping the first second of each. GPU events at
graph replay boundaries; divide by the actual launch count. `one_set.us_vs_base_pct`
is the mean of `100 × (reused_us / rotating_us − 1)` over the four pairs. The ± values
below are paired 95% t half-widths in percentage points.

`dram_gbps` comes from the GPU-wide `DramBandwidthAcc` in the 1 ms firmware table sampled in each measured
window ([sampler and window means](../../../../../projects/benchmarking/mre/stop_common.py)).
Estimated HBM bytes per launch = `dram_gbps × us × 1000` (decimal GB/s × µs).
Divide by 2²⁰ for MiB, or by 2¹⁰ for KiB. Figure 3 shows these absolute estimates,
not percentage reductions. This includes other GPU traffic; it is not a cache hit rate
or a per-dispatch byte counter. Both reads use the same [read kernel](../../../../../projects/benchmarking/mre/timing_common/kernels.py)
with 256 × 4 workgroups, each storing one FP32 partial sum even if it has no input tile.
Those 4 KiB of logical stores are not a direct measurement of 32 KiB of HBM transactions.

- `read1m`: [recorded run](../../../../../projects/benchmarking/mre/results/blog/figure3_repeat_dec15/gpu5/read1m.json),
  2.285004 → 1.982574 µs, −13.2354% ±0.10. HBM: 473.276 → 16.536 GB/s;
  1.03134 → 0.03127 MiB per launch (1 MiB → 32 KiB).
  Warm-up 20 s, 1,024 read inputs, 2,048 → 2,015 launches per graph. The earlier
  timing-only check (−14.88%) had no bandwidth record and is not used in Figure 3.
- `read64`: 11.77034 → 10.58491 µs, −10.0713% ±0.16.
  HBM: 5,704.358 → 3.104 GB/s; 64.03183 → 0.03133 MiB (64 MiB → 32 KiB).
  Warm-up 20 s, 32 read inputs, 352 → 364 launches per graph.
- `glm5_m64`: 7.38396 → 5.85917 µs, −20.650048% ±0.06 → −20.7%;
  HBM: 2,341.400 → 87.456 GB/s; 16.48789 → 0.48868 MiB per launch (16.5 MiB → 0.49 MiB).
  Warm-up 20 s, 64 weight buffers, 576 → 626 launches per graph.
- `gemm_pb`: 184.47232 → 178.46042 µs, −3.2590% ±0.13;
  HBM: 909.506 → 155.385 GB/s; 160.00625 → 26.44553 MiB per launch (160 MiB → 26.4 MiB).
  Warm-up 80 s, 32 copies of A, B and C
  each, 32 → 22 launches per graph.

## Figure 8 and supporting plot: launch counts, both partners, and whole-GPU telemetry

[Ratio sweep](../../../../../projects/benchmarking/mre/results/blog/interleave_dec12/summary.md);
[equal-count grouping sweep](../../../../../projects/benchmarking/mre/results/blog/interleave_groups_dec12/summary.md).
These are separate processes on the same GPU. Each has its own solo trace for every kernel and
a shuffled repeat of the identical power-bound GEMM graph. Every plotted change uses the five within-round
comparisons to that kernel's solo baseline **in the same process**. The report also pairs each
grouped schedule directly with that process's 1:1 trace.

- The recorded `warm` checks in the two runs' `ratios.json` files both passed: 162.357 s
  (0.121% aggregate change) and 153.264 s (0.089%). Timing traces cover a 0.25 s
  submission window starting 1 s into measured blocks, never the warm-up.
- The target occupied 95.24% of traced time at 1:1 with GLM-5 and 48.12% at 1:26;
  for the read, 93.79% at 1:1 and 48.78% at 1:16. The partners' measured shares
  (`conditions` → `kernels` → `duty_pct` in the ratio sweep's `summary.json`) were
  4.69% and 51.81% for GLM-5, 6.07% and 51.15% for the read. The denominator is elapsed
  traced time, including dispatch gaps. These are controlled mixes, not an inference trace.
- Ratio sweep, 1:1: power-bound GEMM / GLM-5 skinny GEMM: 185.430/9.136 µs vs 189.125/7.363 µs alone (−1.95%/+24.07%).
  Power-bound GEMM / read: 185.503/12.003 µs vs 189.125/11.714 µs alone (−1.91%/+2.47%).
  At 1:26 GLM-5 and 1:16 read, the respective changes are −4.53%/+1.52% and −3.57%/+2.04%.
- Ratio-sweep solo socket power and mean clock: power-bound GEMM 1,401 W / 1,654 MHz; GLM-5 skinny GEMM 962 W /
  2,389 MHz; read 1,009 W / 2,334 MHz. GLM-5 mixes: 1:1 1,401 W / 1,686 MHz, 1:26
  1,305 W / 2,076 MHz. Read mixes: 1:1 1,401 W / 1,695 MHz, 1:16 1,311 W / 2,070 MHz.
  Clock is averaged over eight compute dies. Each block contributes once, not once per dispatch.
- Repeating the identical power-bound GEMM graph on the same buffers changed it by −0.26% ±0.51 pp;
  the five individual paired differences ranged from −0.75% to +0.09%. This is the noise
  check in Figure 8, not an uncertainty bound for the partner kernels.
- Equal-count sweep, direct 4:4 vs 1:1 contrasts: GLM-5 −12.19% ±4.78 pp; read +9.39% ±1.85 pp.
  At 4:4 these kernels still took +12.62% and +13.47% more time than their respective solo
  baselines. The separate repeat of 1:1 gave +28.36% for GLM-5 and +3.74% for the read vs solo.
  The two-GEMM mix in this sweep averaged 1,400 W / 1,671 MHz at 1:1 and 1,400 W /
  1,669 MHz at 4:4.
- [Fresh-process replication of both sweeps](../../../../../projects/benchmarking/mre/results/blog/interleave_dec12_repeat_0806/replication.md):
  all eight plotted directions repeated in all five rounds. Skinny GEMM alone versus mixed:
  +26.56% (1:1) and +1.80% (1:26), relative to solo. For 4:4 versus 1:1 the read took
  9.81% longer; the skinny GEMM took 2.25% less time, 95% CI −7.60% to +3.09%.
  The power-bound GEMM repeat control was +0.31% ±0.62 pp; warm-ups were 162.3 and 102.2 s.

The [December 11 run](../../../../../projects/benchmarking/mre/results/blog/model64_dec11/neighbours/summary.md)
measured only the target against a matched solo baseline. Its −4.02% and −2.77% power-bound GEMM effects
are not the paired, two-kernel December 12 results plotted here.

## Below-limit pair, December 14

[First run](../../../../../projects/benchmarking/mre/results/blog/interleave_below_limit_dec14/summary.md);
[independent repeat](../../../../../projects/benchmarking/mre/results/blog/interleave_below_limit_dec14_repeat/summary.md).
Same GPU, two fresh processes, five within-round comparisons per process after 48 s warm-up.
The only two dispatch names were the GLM-5 skinny GEMM and the 64 MiB read. The four schedules
were 1:1, 2:1, 1:2 and 4:4, with launch counts in that order. Changes are relative to the same
kernel alone in the same round, not to the power-bound mix.

- At 1:1, skinny GEMM +1.03% ±0.23 pp and +0.95% ±0.17 pp; read +0.28% ±0.20 pp
  and −0.01% ±0.27 pp. The 1:1 means were 921/933 W and 2,348/2,344 MHz.
  Power-limit residency was 1.34%/1.27%, versus 100.00%/99.93% in the December 12 two-GEMM 1:1 runs.
- Across the eight schedule/run means, skinny GEMM changes span +0.86% to +1.08%
  (all within-run 95% intervals exclude zero); read changes span −0.21% to +0.28%.
  Mixed-schedule mean power-limit residency ranged from 0% to 2.23%, not uniformly zero.
- Mean identical-graph repeat changes: skinny GEMM −0.13%/+0.09%; read −0.03%/+0.08%.
  All four control intervals included zero. These observations concern this pair and do not
  isolate clock, cache, or any other individual mechanism.

## Reproduce the new runs

From `projects/benchmarking/mre`, with the AITER checkout on `PYTHONPATH` and ROCm tools
available, use `ROCR_VISIBLE_DEVICES` to select an idle GPU. Use a unique repeat index (0, 1, 2)
for each GPU in the timing sweep; every index runs the whole method set. Aggregate after all
three sweeps complete.

```bash
OUT=results/blog/model64_dec11
# Repeat this command with --rep-start 1 and 2, each on a separate GPU.
python3 blog_tools.py --groups glm5_m64 --full --reps 1 --rep-start 0 --run-only --out "$OUT/tools"
python3 blog_tools.py --summary --out "$OUT/tools"
# Figure 3: select 0000:95:00.0 (ROCr 7, AMD SMI 5 on this host). Use a fresh directory.
ROCR_VISIBLE_DEVICES=7 python3 blog_warm.py --groups glm5_m64,read64,gemm_pb,read1m \
  --seed 0 --rounds 4 --block-s 5 --out results/blog/figure3_repeat_dec15/gpu5_repeat
# Use the same idle GPU for both sweeps, running them one after the other. The optional
# flag reproduces the archived block order, including a workload not used in the figures.
python3 blog_interleave.py --include-v9 --out results/blog/interleave_dec12
python3 blog_interleave_report.py results/blog/interleave_dec12
python3 blog_interleave.py --grouped --include-v9 --out results/blog/interleave_groups_dec12
python3 blog_interleave_report.py results/blog/interleave_groups_dec12
for out in results/blog/interleave_below_limit_dec14{,_repeat}; do
  python3 blog_interleave.py --below-limit --out "$out"
  python3 blog_interleave_report.py "$out"
done
```

From the repository root, render the new figures and editor preview with
`python3 docs/blog/drafts/kernel-timing/make_revised_figures.py --draft a-figure-1 --figures 1,3,6,7,8,9`.
