# Evidence for the GLM-5 figure revision

The [original claims inventory](../outlines/claims_inventory.md) covers the earlier measurements.
This ledger covers the GLM-5 timing sweep on December 11, 2026, the
launch-count sweeps for Figure 9 and its linked supporting plot on December 12, and the
below-limit pairing on December 14. December 15 adds the ten-process sweep for Figure 1 and
the single-GPU buffer reuse comparison for Figure 4. The timing comparison below
supersedes the old warm-up and pause curves for Figures 7 and 8. Figures 5 and 6 now use
separate BF16 experiments on December 16.

The exact model-tuned BF16 kernel is the `gfx950,256,64,4096,2048` row of AITER's
`aiter/configs/model_configs/glm5_bf16_tuned_gemm.csv` at `6350d6f0ca`
(`flydsl_hgemm_abf16_wbf16_bf16_t32x32x64x8_ks1_w2x2x1_bias0_ktail0_gm0_pft_gfx950`).
The kernel trace confirms 65,536 threads / 256 threads per workgroup = 256 workgroups.
Inputs were seeded random normals, not GLM-5 weights or activations. The checks compare output
against FP32 matrix multiplication. The Llama 405B and Llama 70B candidates used the tuned
implementations but spent more time at the power limit in qualification.

## Figures 7–8 and Table 6: BF16 on MI455X, December 15 [b]

[Compact measurements](timing_mi455x_bf16.json) · [Exporter](../export_timing.py).
Source: `gfx12-gluon-tutorials` commit `60f3955`, under
`projects/benchmarking/mres/results/blog_bf16`. From this directory's parent:

```bash
python3 export_timing.py --mi455x-bf16 /path/to/gfx12-gluon-tutorials/projects/benchmarking/mres/results/blog_bf16
python3 make_revised_figures.py --draft a-figure-1 --figures 6,7
```

Use `gemm_pb_bf16/blog_figure{6,7}_mi455x.json` and
`glm5_m64_bf16/blog_figure6_mi455x.json`, `glm5_m64_bf16/blog_figure7_mi455x_fine96.json`.
All on `0001:01:00.0`, PM firmware `02.125.15.121`, IFWI `00214119`.
The large v8 kernel uses 16 workgroups. GLM-5 uses AITER `31f72a4081`
Gluon `gemm_a16w16`, default M ≤ 64 configuration, 64×32×256 tile and
128 workgroups. Both use generated normal inputs and BF16 A, B and C,
verified against FP32. Each plotted change is `100 × (time per launch /
that run's same-size reference − 1)`, averaged across trials. Use replay
midpoints. Bands and bars are minima and maxima, not confidence intervals.

- Figure 7A display: the first four markers on each curve are means across
  starts for the same replay index. All start at time zero. First replay
  midpoints (`first_ms[0]`) are 0.03665 and 0.04725 ms for MI455X and
  MI355X skinny, 0.22081 and 0.51433 ms for the large GEMMs, respectively.
  Before 10 ms the export aligns replays by index. Between 2 and 10 ms
  the skinny curves have 298 and 221 aligned points. Group these by mean
  midpoint into 16 log intervals, averaging within each start before
  computing the mean and range. Large replays remain separate to 10 ms.
  This is display aggregation only; all four curves still use four launches
  per replay. The 64/96-launch skinny comparisons are for Figure 8.
- Figure 7B display exception pending a clean rerun: the MI455X large
  `cold_r0` export flags a `fine_start` stall starting at 1,013.37 ms
  (3.659 ms excess). Its cause is unknown. Exclude **only this start in
  the 1.000–1.059 s bin** from the plotted mean and range. The original
  values are +1.210%, −2.434% and −2.182%; the latter two average −2.308%.
  No interpolation. All original bin values remain in `timing_mi455x_bf16.json`.
  The change does not affect the early, settled or pause measurements.
- Cold: both GPUs use a socket temperature drop below 0.3 °C over 30 s
  (300 s cap; `protocol.cooling` and `stop_common.cool_down`). MI355X
  additionally uses `power_limit.wait_deep_idle` (below 1,800 MHz for
  1 s). MI355X `cold[].idle_mhz` spans 1,407–1,411 MHz; MI455X
  `before_launch.clk_mhz_mean` spans 2,234–2,237 MHz across the two shapes.
  Three starts, four launches per short replay for both shapes. Mean
  first replay vs final short phase: large −3.7188%, skinny +174.5512%.
  First 40 ms: large 93.921 vs 114.669 µs (−18.0942%); skinny 6.709 vs
  6.675 µs (+0.5163%). The three large 25–30 s means vs the last minute
  of 48-launch graphs were −0.1385, −0.0730 and −0.2698%. The skinny long
  graphs used 744 launches. Six late submissions in the skinny short phases
  (three at startup, three in the final phase); keep all trials. The separate
  `_fine96` cold control had none: first replay +11.527%, first 40 ms +0.236%.
  The first replay covers different amounts of work; do not compare these
  two first-replay percentages as a change in hardware wake-up time.
  For the equal-window comparison after Figure 8, select `early` midpoints
  below 20 ms for the large GEMM. Against `ref_fine_us_per_kernel` the
  three changes were −17.970%, −18.000% and −18.020% (mean −17.997%).
- Pauses: same requested gaps, counts and windows as MI355X [c]. First-20-ms
  means at 0, 1, 2, 3, 4, 5, 10, 20 ms: large −0.243, −1.013, −2.371,
  −3.214, −4.280, −5.645, −11.090, −15.378%; skinny +0.013, +0.269,
  +0.480, +0.546, +0.562, +0.523, +0.680, +0.815%. Round from `gap[].pct`
  before rounding for display. One 5.438 ms excess span in the large 10 ms
  reference (`gap10ms_r0`); without that trial the mean would be −10.947%.
  All 72 trials retained. No late submissions.
- At 5 ms, mean reference durations were 0.841 and 0.930 s, respectively.
  GLM-5: `96 × mean(ref_us)` = 515.43 µs, 39 replays per 20 ms window.
  Power-limit residency: 100% large, 0% skinny. All 50 large `probe_pct`
  column means are negative (maximum −1.356%, final −1.485%). Mean large
  clock before, 0–5, 5–20 and 20–50 ms: 1,322.40, 1,485.96, 1,415.72 and
  1,375.82 MHz (`firmware` window means). For the supporting 2 ms plot use
  the per-trial trace's `t_ms − 0.5` ms as midpoint, then average trial
  means. Window alignment is approximate to 1 ms. At 4–6 ms large time /
  clock: −6.010% / +7.337%; skinny +0.415% / −0.577%.
- Separate control, **not GLM-5**: `gemm_mb64_k2048/blog_figure{6,7}_mi455x.json`,
  64×8192×2048, 256 workgroups. Mean `firmware.ref_full.ppt_residency`
  was 1.00 in three cold runs (608 launches), versus 0.03134 for the
  four-launch references of six 5 ms trials (+0.4831% time). The four-launch
  *cold* references averaged 0.0148. In the same three runs, mean socket
  power fell from 2,501 to 2,381 W and time per launch rose from 6.547 to
  7.722 µs (`ref_full` vs `ref_fine`). This does not isolate idle gaps
  from other replay and event costs. These windows are not interchangeable.
  No duration-matched pause repeat was supplied for this wider shape.

## Historical FP16 data [a, b] — superseded for Figures 7–8 and Table 6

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

- Figure 7: `cold[].first_pct` averages +110.49% and −10.00%, respectively,
  against the final four-launch phase. MI455X `cold[].pct` averages −19.60%
  over the first 40 ms (416 launches per start, 96.04 vs 119.45 µs).
  For the long phase compare with the final minute of full graphs. After 0.1 s
  the first log-bin edges after the last `abs(late_pct) > 0.25` on MI455X are
  35.48, 33.50 and 29.85 s. The 25–30 s band is illustrative, not a stopping test.
- Figure 8: `gap[].pct` by requested gap in ms, relative to the four-launch phase
  before the pause (`ref_s` = summed event spans in µs / 1e6, about 0.92 s on
  MI355X and 0.83 s on MI455X). At 0, 1, 2, 3, 5, 10, 20 ms respectively, MI355X means are
  +0.153, −0.769, +1.297, +4.066, +6.541, +11.120, +14.036%; MI455X means are
  −0.037, −1.588, −3.314, −4.416, −6.338, −11.803, −17.216%. The MI455X
  49–50 ms bin after a 5 ms pause averages −2.86% (`probe_pct` last column).
  At 3 ms MI355X trials are +2.36, +7.94, +1.90%. In `gap0.003_r1_pm.npz`
  XCD 5 was slowest in 14 of the 15 one-ms samples centered 5–20 ms after
  restart. This is an observation, not an explanation of the cause.
- Figure 8A: `mean(probe_pct, axis=0)` after a 5 ms pause gives MI355X
  −8.5938% at 0–1 ms and +26.0081% at 3–4 ms. On MI455X all 50 bin means
  are negative (maximum −2.83%). Only MI355X has matching clock traces.
  In `gap` rows at 5 ms, average `ref_clock_mhz` and the 50 `probe_clock_mhz`
  entries across the three large FP16 trials: 1,639.07 MHz before the pause,
  2,289.94 MHz at 0–1 ms and 1,339.99 MHz at 4–5 ms.

Rebuild only the FP16 data from this directory's parent with
`python3 export_timing.py --mi455x /path/to/gfx12-gluon-tutorials/projects/benchmarking/mres/results`.
The SVGs rebuild from the compact data without either the raw NPZs or the other checkout.

## Figures 7–8: BF16 comparison on MI355X, December 15 [c]

[Harness](../../../../../projects/benchmarking/mre/blog_bf16_timing.py) ·
[Per-trial summary](../../../../../projects/benchmarking/mre/results/blog/bf16_timing/summary.json) ·
[Pause plot](images/bf16-pauses.svg) · [MI455X follow-up](MI455X_BF16.md).
The BF16 trials used AITER `6350d6f0ca`, FlyDSL 0.4.1 for `glm5_m64` and the
256×256 Gluon tile for `gemm_pb`, with BF16 A, B and output. The first set was
checked against FP32 matmul before timing. Each experiment held the GPU and
rotation fixed per kernel. The original cold and gap experiments ran concurrently
on different GPUs of one node. The 64-launch skinny sweep ran later in one
new process on the same pause GPU. This comparison changes the kernel and shape;
it is not a test of power alone or a paired FP16 vs BF16 experiment.
The MI355X dashed lines use `glm5_m64` from `cold` (Figure 7) and `gap64`
(Figure 8). The solid blue lines use `gemm_pb` from `cold` and `gap`,
with one repeat for the settling panel only.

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
  three-start result from +7.60% to +7.92%. Use the original in Figure 7A
  and the supporting cold plot, the repeat in 6B. The three plotted 25–30 s
  means are −0.3782, −0.1121 and −0.5727%. The second slowdown peaks at
  +38.098% (mean replay 5, midpoint 3.88 ms).
- Pauses: mean `gap[].pct` by `gap_ms`, with 3 trials at 0, 1, 10, 20 ms and
  6 at 2, 3, 4, 5 ms. All 36 `gap64` skinny and 36 `gap` large trials
  had zero late submissions. At 5 ms, `glm5_m64` +0.1382% (−0.1470 to
  +0.4786%); `gemm_pb` +7.0119%
  (+6.0429 to +7.9371%). Average pre-pause power-limit residency
  `100 × mean(ppt_fraction)` at 5 ms: 0.0744% and 99.90% respectively.
  Skinny means in order of requested pause (0, 1, 2, 3, 4, 5, 10, 20 ms):
  −0.154, −0.026, −0.011, +0.122, −0.015, +0.138, +0.421, +1.113%.
  Large: −0.399, +1.261, +3.231, +4.470, +6.078, +7.012, +10.407, +12.645%.
  At 3 ms the six large-GEMM results span +3.26 to +5.55% (mean +4.47%).
  The old FP16 3 ms spread is a different experiment on different firmware.
- Figure 8A: mean large `probe_pct` at 0–1 and 3–4 ms: −3.2164% and
  +23.7219%. At 5 ms the large pre-pause reference spans 0.843 s on average.
  The mean of `probe_clock_mhz` across the six trials at 0–2 and 4–6 ms is
  2,121.4 and 1,434.3 MHz. Both MI355X clocks average eight dies, binned
  by sample midpoint in 2 ms intervals so every run contributes. Timestamp
  jitter leaves some 1 ms bins empty. The timing curves retain 1 ms bins.
- Graph-size check, six 5 ms trials per sweep: one 64-weight rotation per
  replay (`fine_n × ref_us`) took 474.96 µs. All six first-20-ms windows
  contain 42 replays (2,688 launches). The pre-pause reference covered
  0.896 s of GPU time on average. Switching from the last second of 576-launch
  graphs to 64 changed mean time per launch from 7.3455 to 7.4212 µs and
  power from 950.19 to 940.19 W. Power-limit residency was 0.0833% and
  0.0744%. In the four-launch control (`gap4`, raw `gap`), 35.10 µs per
  replay, time changed from 7.3870 to 8.7752 µs and power from 944.29 to
  820.61 W. Mean `100 × (ref_us / heat_us − 1)` was +1.03% for 64 vs
  +18.79% for four. Mean `fine_n × (ref_us − heat_us)` was 4.85 vs 5.55 µs.
  These compare two replay cadences, not isolated event overhead.
- Four-launch control only: +0.0721% at 5 ms (−0.5019 to +0.2945%).
  One late submission, in `glm5_m64_gap5ms_r4`'s reference (3,830 µs span).
  `gap4_retry` (raw `gap_retry`) contains an independent repeat (+0.2625%,
  zero late submissions). Substituting it for the affected trial gives
  `(6 × 0.0721 + 0.5019 + 0.2625) / 6 = +0.20%`. It does not change the plot.
- [Supporting recovery plot](images/bf16-recovery.svg): `recovery_bins` in
  [the exporter](../export_timing.py) uses the summary's `cold` and 5 ms `gap`
  rows only. The `recovery` arrays are per-trial means in 2 ms bins for the
  first 40 ms, using event and firmware sample midpoints. Each clock delta
  uses the mean across eight dies vs. the same short-graph phase as timing.
  `ref_mhz` for the 5 ms pause averages 1,741.72 and 2,387.54 MHz (large,
  skinny); `ref_w` averages 1,400.30 and 940.19 W. In the highlighted 4–6 ms
  bin (index 2), mean `time_pct` / `clock_pct` from cold are +29.185% /
  −27.749% for the large GEMM and +0.617% / −2.712% for GLM-5. After
  the 5 ms pause: +15.349% / −17.64996% and +0.355% / −2.525%, respectively.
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
ROCR_VISIBLE_DEVICES=2 python3 blog_bf16_timing.py gap --skinny64 --out "$out/gap64"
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

## Figure 2: known change, December 16 [c]

[Summary](../../../../../projects/benchmarking/mre/results/blog/known_change_dec16/summary_known.md)
· [Per-pair values](../../../../../projects/benchmarking/mre/results/blog/known_change_dec16/summary_known.json)
· [Harness](../../../../../projects/benchmarking/mre/blog_naive.py) (`--known-change`)
· [Run script](../../../../../projects/benchmarking/mre/results/blog/logs/chain_known_change.sh).
Each kernel on its Figure 1 GPU, Figure 1 protocol and loop sizes. Partners: `read64_less`
(62 MiB, same workgroup count), `glm5_direct_less` (K = 1984), `gemm_pb_bf16_less` (K = 7936); the
control `read1m_same` is the unchanged 1 MiB read. The smoke run confirmed the same kernel name and
grid (256 workgroups for both GEMMs) for each base and partner. Ten repeats; per repeat the methods
shuffled, base and partner in back-to-back fresh processes, order alternating. Change =
`100 × (partner mean / base mean − 1)` over the ten process results; ± = Welch 95% half-width relative
to the base mean; right way = share of same-repeat pairs with partner < base. Work falls 3.125%, an
upper limit on the time change: costs that don't scale with K or bytes (output stores, launch ramp and
drain) stay. The `gemm_pb_bf16` queue was stopped in an idle gap after 50 of 140 processes
(14:26 UTC) and resumed at 14:50; no process was cut.

| Method | 1 MiB read vs itself | 64 → 62 MiB read | GLM-5, K 2048 → 1984 | Power-bound GEMM, K 8192 → 7936 |
|---|---|---|---|---|
| Graph replay (reference) | +0.33 ±0.70, 40% | −1.36 ±0.27, 100% | −2.90 ±0.14, 100% | −2.52 ±0.07, 100% |
| `do_bench` | +0.26 ±1.30, 40% | +15.54 ±12.88, 30% | −3.58 ±0.95, 100% | −0.84 ±1.02, 60% |
| `do_bench_cudagraph` | +0.04 ±1.41, 40% | −2.83 ±0.44, 100% | −7.57 ±0.09, 100% | −2.75 ±0.15, 100% |
| `do_bench_proton` | +0.16 ±1.24, 60% | +26.83 ±17.92, 20% | −2.98 ±0.82, 100% | −0.53 ±0.91, 80% |
| Event pair per kernel | −1.18 ±2.87, 40% | −1.37 ±1.19, 80% | −0.37 ±2.11, 60% | −2.61 ±0.14, 100% |
| Event pair per loop | +0.14 ±1.24, 70% | −2.74 ±0.39, 100% | −1.70 ±0.82, 100% | −2.88 ±0.19, 100% |
| `rocprofv3` trace | +2.93 ±7.31, 60% | −8.31 ±4.01, 100% | −5.25 ±3.23, 90% | −3.07 ±0.53, 100% |

Draft sentences. "Pointed the right way in every pair yet disagreed on the size": methods with 10 of 10
pairs right on the read are graph replay −1.36, `do_bench_cudagraph` −2.83, the event loop −2.74 and the
trace −8.31 ("1.4% to 8.3%"); on GLM-5 graph replay −2.90, `do_bench` −3.58, `do_bench_cudagraph`
−7.57, `do_bench_proton` −2.98 and the event loop −1.70 ("1.7% to 7.6%"). "More time for less work on
average" = `do_bench` +15.54 (interval +2.66 to +28.42) and `do_bench_proton` +26.83 (+8.91 to +44.75)
on the read. "Less than 1%" = `do_bench` −0.84 (6 of 10 pairs right) and `do_bench_proton` −0.53
(8 of 10) on the power-bound GEMM. "Within its own run-to-run variation": every control interval
contains zero.

Figure 2 ([generator](../make_revised_figures.py) `known_change`) reads `summary_known.json` and checks
each cell's ten process pairs against its stored change and share of pairs. Values: 100 × (ratio of
means − 1). Triangles: the sign of each same-repeat pair, in repeat order. Red text: more time for the
smaller workload. Blue cell: |change| ≥ 1.5 × 3.125% = 4.6875%, which selects the read under `do_bench`
(+15.5), `do_bench_proton` (+26.8) and the trace (−8.3), and GLM-5 under `do_bench_cudagraph` (−7.6) and
the trace (−5.2). The 1 MiB read control is not drawn.

### Background, not in the post

These explain individual cells; the post reports only the variation above.

- **The flushing helpers on the 62 MiB read** ([`blog_flush_placement.py`](../../../../../projects/benchmarking/mre/blog_flush_placement.py),
  [results](../../../../../projects/benchmarking/mre/results/blog/flush_placement_dec17/summary.md), `0000:e5:00.0`).
  Four processes × 12 separately allocated buffers per size × 4 calls, in one warm process each. With
  `do_bench`'s 256 MiB `zero_()` flush every buffer of both sizes reported about 20 µs (calls 17 to 23);
  no buffer was consistently fast or slow, so the read buffer's placement is not the cause. With the flush
  replaced by a 512 MiB read every buffer reported 14.6 to 14.7 µs (62 MiB) and 14.8 to 14.9 µs (64 MiB),
  1.4% apart like the reference. The extra time is the write flush's write-back charged to the timed
  read. In the known-change test (one call per fresh process after 60 s idle) the penalty appeared in some
  processes and not others: 1 of 10 slow at 64 MiB against 6 of 10 at 62 MiB (Fisher exact p ≈ 0.06).
  What switches it on in a fresh process is not known; the scratch buffer's placement was not varied.
- **GLM-5 under `do_bench_cudagraph`** ([`blog_glm5_ksweep.py`](../../../../../projects/benchmarking/mre/blog_glm5_ksweep.py),
  [run](../../../../../projects/benchmarking/mre/results/blog/glm5_ksweep_dec17/summary.md) on `0000:f5:00.0`,
  [repeat](../../../../../projects/benchmarking/mre/results/blog/glm5_ksweep_dec17_repeat/summary.md) on
  `0000:95:00.0`, agreeing within about 0.03 µs). With one set of inputs replayed, K = 2048 took 5.87 µs,
  more than K = 2112 (5.66) and 2176 (5.77), about 6% above the line through its neighbours. With each
  launch followed by a 64 MiB read that evicts the L2 but leaves the MALL warm, K = 2048 is 0.65% above that
  line; with the weights rotated from HBM, 0.8%. One-set powers of two
  ([`blog_glm5_pow2.py`](../../../../../projects/benchmarking/mre/results/blog/glm5_pow2_dec17/summary.md)):
  K = 1024 −2.2%, 2048 +6.9%, 4096 +1.75% against the line through K ± 64. So the cached-data time has an
  L2 penalty at the model's own K = 2048 that K = 1984 avoids, and `do_bench_cudagraph`'s −7.6% includes
  it. A power-of-two row stride meeting L2 capacity is a plausible cause, not shown: padding the rows to
  2112 elements changed the kernel's load path (2.4 to 2.9 times slower) and could not test it.
- **Rotating GLM-5's small tensors** ([`blog_glm5_rotate.py`](../../../../../projects/benchmarking/mre/blog_glm5_rotate.py)).
  The reference rotates only tensors of 1 MiB or more, so only the 16 MiB weights rotate. Rotating the
  activations (256 KiB) and output (512 KiB) as well added 1.28% ±0.05
  ([`0000:f5:00.0`](../../../../../projects/benchmarking/mre/results/blog/glm5_rotate_dec16/summary.md)) and
  1.19% ±0.07 ([`0000:65:00.0`, 8 rounds, seed 1](../../../../../projects/benchmarking/mre/results/blog/glm5_rotate_dec16_repeat/summary.md))
  at the same clock: memory traffic, not clock. In a model the previous layer's activations are often
  still cached, so the reference's choice sits closer to that case.

## Figure 3: launch gaps, December 15 [c]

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

## Figure 4: reuse on MI355X

All four rows and the corresponding Table 12 entries [d] use December 15 measurements on GPU 5
(`0000:95:00.0`). The two reads and GLM-5 come from the [Figure 4 repeat](../../../../../projects/benchmarking/mre/results/blog/figure3_repeat_dec15/gpu5/summary.json);
the power-bound GEMM comes from the [BF16 run](../../../../../projects/benchmarking/mre/results/blog/figure3_bf16_dec15/gpu5/summary.json)
on the same GPU, harness and protocol. We recorded the 1 MiB read separately on the same GPU as the other three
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
Divide by 2²⁰ for MiB, or by 2¹⁰ for KiB. Figure 4 shows these absolute estimates,
not percentage reductions. This includes other GPU traffic; it is not a cache hit rate
or a per-dispatch byte counter. Both reads use the same [read kernel](../../../../../projects/benchmarking/mre/timing_common/kernels.py)
with 256 × 4 workgroups, each storing one FP32 partial sum even if it has no input tile.
Those 4 KiB of logical stores are not a direct measurement of 32 KiB of HBM transactions.

- `read1m`: [recorded run](../../../../../projects/benchmarking/mre/results/blog/figure3_repeat_dec15/gpu5/read1m.json),
  2.285004 → 1.982574 µs, −13.2354% ±0.10. HBM: 473.276 → 16.536 GB/s;
  1.03134 → 0.03127 MiB per launch (1 MiB → 32 KiB).
  Warm-up 20 s, 1,024 read inputs, 2,048 → 2,015 launches per graph. The earlier
  timing-only check (−14.88%) had no bandwidth record and is not used in Figure 4.
- `read64`: 11.77034 → 10.58491 µs, −10.0713% ±0.16.
  HBM: 5,704.358 → 3.104 GB/s; 64.03183 → 0.03133 MiB (64 MiB → 32 KiB).
  Warm-up 20 s, 32 read inputs, 352 → 364 launches per graph.
- `glm5_m64`: 7.38396 → 5.85917 µs, −20.650048% ±0.06 → −20.7%;
  HBM: 2,341.400 → 87.456 GB/s; 16.48789 → 0.48868 MiB per launch (16.5 MiB → 0.49 MiB).
  Warm-up 20 s, 64 weight buffers, 576 → 626 launches per graph.
- `gemm_pb_bf16`: [recorded run](../../../../../projects/benchmarking/mre/results/blog/figure3_bf16_dec15/gpu5/gemm_pb_bf16.json),
  BF16 A, B and C. 174.91525 → 169.07265 µs, −3.3402% ±0.10;
  HBM: 959.201 → 159.065 GB/s; 160.006 → 25.648 MiB per launch (160 MiB → 25.6 MiB).
  Warm-up 80 s, 32 copies of A, B and C each, 32 → 23 launches per graph.
  The earlier FP16 `gemm_pb` row of the Figure 4 repeat (184.47 → 178.46 µs, −3.26%;
  160 → 26.4 MiB) is not used in Figure 4.

### Figure 4: leftover traffic, December 16

Which tensors make up the traffic left with one buffer set: [run summary](../../../../../projects/benchmarking/mre/results/blog/traffic_split_dec16/gpu5/summary.json)
(`0000:95:00.0`, `blog_warm.py`, groups `gemm_pb_bf16_split` and `glm5_m64_split`). Each group is one
process, warm-up then four shuffled rounds of paired 5 s blocks, baseline `rotating`. In a
`rot_<T>` condition only the tensors T rotate and the others keep one copy (`rotation.py`
spec key `fixed`); GLM-5's A and C rotate over 2,048 copies there. Same HBM estimate as above,
in MiB per launch. Tensor sizes: power-bound GEMM A 64, B 64, C 32 MiB; GLM-5 A 0.25, B 16, C 0.5 MiB.

| GEMM | condition | copies A/B/C | µs | vs rotating | HBM MiB per launch |
|---|---|---|---|---|---|
| power-bound | `rotating` | 32/32/32 | 175.076 | baseline | 160.003 |
| power-bound | `one_set` | 1/1/1 | 169.477 | −3.20% ±0.07 | 25.741 |
| power-bound | `rot_C` | 1/1/32 | 169.671 | −3.09% ±0.03 | 32.006 |
| power-bound | `rot_AB` | 32/32/1 | 174.730 | −0.20% ±0.12 | 150.977 |
| GLM-5 | `rotating` | 1/64/1 | 7.339 | baseline | 16.488 |
| GLM-5 | `one_set` | 1/1/1 | 5.865 | −20.09% ±0.09 | 0.487 |
| GLM-5 | `rot_C` | 1/1/2048 | 6.111 | −16.73% ±0.09 | 0.500 |
| GLM-5 | `rot_A` | 2048/1/1 | 6.372 | −13.18% ±0.10 | 0.711 |
| GLM-5 | `rot_ABC` | 2048/64/2048 | 7.448 | +1.48% ±0.06 | 16.750 |

- Check: `rotating` and `one_set` repeat Figure 4 (160.006 / 25.648 and 16.488 / 0.489 MiB).
- A and B with one copy each, C rotating: traffic is C's size. `rot_C − C` = 32.006 − 32 = 0.006 MiB
  (power-bound) and 0.500 − 0.5 = 0.0004 MiB (GLM-5). A and B were served from cache.
- C with one copy, A and B (or A) rotating: `rot_AB − 128` = 22.98 MiB, 72% of C (power-bound);
  `rot_A − 0.25` = 0.461 MiB, 92% of C (GLM-5). The one-set totals are 80% (25.74 / 32) and
  97% (0.487 / 0.5) of C.
- The two parts add up to 22.98 against 25.74 MiB and 0.461 against 0.487 MiB: rotating the inputs
  left less of C reaching HBM. The tensors interact in the cache, so the split is approximate,
  but the inputs contribute nothing measurable in either GEMM.
- Conclusion: the traffic left with one buffer set is the output C written back to HBM,
  72–80% of C for the power-bound GEMM and 92–97% for GLM-5. The firmware counter does not separate
  reads from writes; the attribution comes from which tensor's rotation changes the total.
- Time: for the power-bound GEMM, rotating only C gives back 0.11 points of the 3.2%; rotating A and B
  gives back nearly all of it. For GLM-5, rotating only C adds 4.2% to the one-set time with
  no change in traffic (0.487 → 0.500 MiB), and rotating only A adds 8.6%.
- `rot_ABC` repeats `glm5_rotate_dec16` (+1.28%, 16.49 → 16.75 MiB): +1.48%, 16.488 → 16.750 MiB.

## Figure 5 and Table 4: tuning under a clock cap, December 16 [c]

[M = 384 run summary](../../../../../projects/benchmarking/mre/results/blog/pad_tiles_dec16/m384/summary.json)
and [protocol](../../../../../projects/benchmarking/mre/blog_pad_tiles.py). The [Flash configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)
gives K = 4,096 and vocabulary 129,280. With TP = 2, N = 129,280 / 2 = 64,640.
The [gfx950 BF16 tuning row](https://github.com/ROCm/aiter/blob/9a9140a38afe74e1b54e11a67c60b527129d932f/aiter/configs/model_configs/dsv4_bf16_tuned_gemm.csv#L851)
selects Torch, not Gluon. This is an isolated comparison within Gluon, not a measured model run
or a gain over AITER dispatch. The [experimental mask](../../../../../projects/benchmarking/mre/timing_common/masked.py)
only changes A loads. Both tiles clamp the same N edge. Three 128-row tiles cover 384 rows;
two 256-row tiles cover 512, including 128 discarded rows (25%).

- Panel A: `128x256_mask` and `256x256_mask`, plotting `us` against `clk_slowest_mhz` at
  caps 1,500, 1,650, 1,700, 1,750, 1,800 and 2,080 MHz and no cap. `EVEN_M` removes the M
  mask at 128 rows. Use that run throughout, not the minimum of the two 128-row runs.
  The first four caps favor 128×256; no common crossover clock was measured.
- Table 4 and panel B: 1,750 MHz cap → uncapped (µs, MHz); time change is
  100 × (uncapped time / capped time − 1), using unrounded means.
  - `128x256_mask`: (209.199, 1,397) → (191.811, 1,778), −8.3%.
  - `256x256_clamp`: (227.174, 1,360) → (199.122, 1,582), −12.3%.
  - `256x256_mask`: (220.568, 1,401) → (189.865, 1,678), −13.9%.
- Tile comparison: 100 × (`128x256_mask.us` / `256x256_mask.us` − 1) = −5.155% capped
  and +1.025% uncapped. The paired 95% half-widths are 0.17 and 0.24 percentage points
  (`blog_common.paired` on each run's four measured rounds, baseline `256x256_mask`).
- Fill comparison, 256×256 only: uncapped `clk_slowest_mhz` increases by
  1,678.221 − 1,582.177 = 96 MHz. `us_vs_base_pct` = −4.6489% (−4.6%); estimated
  cycles (`cycles_slowest_vs_base_pct`) increase by 1.139%. At the 1,750 MHz cap the
  same fill change gives −2.908% time. `outputs_identical` is true for both tiles.

## Figure 6 and Tables 5 and 12: hot-loop LDS reads, December 16 [c]

[Uncapped](../../../../../projects/benchmarking/mre/results/blog/lds_operands_dec16/summary.md)
(`operands_free`, not `operands_special`) and
[1,800 MHz cap](../../../../../projects/benchmarking/mre/results/blog/lds_operands_dec16_sclk1800/summary.md)
(`operands_sclk1800`). [Experiment](../../../../../projects/benchmarking/mre/blog_lds_operands.py);
[assembly edits](../../../../../projects/benchmarking/mre/timing_common/ablate.py);
[portable figure data](timing_lds_bf16.json). Run `python3 docs/blog/drafts/kernel-timing/export_timing.py --lds`
from the repo root with the archived replay and firmware files present to refresh the export.

- `full` → `loop_no_lds`: no added setup. `seed_full` → `seed_repeat`: the same wait and
  128 pass-through AND instructions before the loop in both kernels. The prologue's 16
  128-bit LDS reads fill 64 of 128 operand VGPRs. Setup copies the two loaded panels to
  the other 64 registers and preserves the originals. Within each pair only the 64 static
  LDS operand reads in the hot loop are deleted. Global-to-LDS transfers remain. Neither
  stripped loop gives the correct result on the random-normal inputs. Do not use `no_lds`
  (128 reads deleted), the periodic inputs, or the earlier global-load ablation here.
- For time and cycles, use the mean of 100 × (stripped / full − 1) over four matched
  rounds within each clock policy. Cycles per block = µs × slowest-die MHz. Use
  `blog_common.paired` with the row's own baseline and `cycles_slowest_vs_base_pct`,
  not the default summary's mean-clock cycles or common `full` baseline. Intervals
  below are paired 95% Student t half-widths in percentage points.

| Cap | Setup | Full → stripped (µs) | MHz | Socket W | Time change (%) | Estimated cycle change (%) |
|---|---|---|---|---|---|---|
| None | Uncontrolled | 179.70 → 161.41 | 1,682 → 1,916 | 1,400 → 1,394 | −10.18 ± 0.27 | +2.35 ± 0.94 |
| None | Repeated BF16 | 179.83 → 172.15 | 1,683 → 1,745 | 1,400 → 1,400 | −4.27 ± 0.06 | −0.76 ± 0.37 |
| 1,800 MHz | Uncontrolled | 180.49 → 179.33 | 1,659 → 1,648 | 1,400 → 1,145 | −0.65 ± 0.29 | −1.31 ± 0.19 |
| 1,800 MHz | Repeated BF16 | 180.92 → 178.68 | 1,660 → 1,659 | 1,400 → 1,316 | −1.24 ± 0.16 | −1.33 ± 0.57 |

The capped repeated-BF16 clocks differ by 1,660.376 − 1,658.853 = 1.523 MHz.
The fabric clock was 1,500 MHz throughout on MI355X. For the separate MI455X check [b],
see `gfx12-gluon-tutorials/projects/benchmarking/mres/results/blog_bf16/nonboost/a1/4_strip/report.md`,
`noload_pro` at the default ceiling and the 1,600 MHz cap: mean compute clock
1,427 → 1,238 MHz; fabric clock 1,599 → 1,789 MHz. Same kernel in both runs.

## Figure 9 and supporting plot: launch counts, both partners, and whole-GPU telemetry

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
  check in Figure 9, not an uncertainty bound for the partner kernels.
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

## Supporting GEMM results: BF16 reruns on MI355X, December 17 [e]

Every MI355X GEMM claim that cited [a] was rerun in BF16 and now cites [e]. The GPUs were on power
management firmware 04.86.11.02 and VBIOS build `00167319` (not [c]'s 04.86.18.00); see endnote [e]
and `BF16_RUN_RESULTS.md`. Paths are under `projects/benchmarking/mre/` unless they start with `mres/`.
Intervals are 95%.

| README passage | Was (FP16, [a]) | Now (BF16, [e]) | Source |
|---|---|---|---|
| Profiler: power-bound GEMM under `--pmc` | 8.6 to 10.3% faster | 4.8 to 5.2% faster (one process per tool) | `results/blog/profiler_bf16_dec17` |
| Profiler: below-limit GEMM | within 0.4% | within 0.3% (+0.27, +0.06%) | same |
| Profiler: idle after each kernel | 41 to 78 µs | 42 to 86 µs | same |
| Part 2: large-input GEMM on one set | same as the reference within 0.3% | 1.2% more (`do_bench`, no flush; +1.12 to +1.38%) | `results/blog/dobench_bf16_dec17` |
| Part 2: allocation spread / 8-copy error | 1.65% / about 0.2% | 1.06% / 0.13% (two processes: 0.92, 1.06%) | `results/blog/alloc_bf16_dec17` |
| Flush: `do_bench` / read flush / no flush | +21% / +0.9% / +0.5% | +21.0% (+19.8 to +22.2) / +0.9% (+0.8 to +1.0) / +1.2% (+1.1 to +1.4) | `results/blog/dobench_bf16_dec17` |
| `.cg`: rotating / under `do_bench` | +3.2% / −6.4% | +2.16% (±0.15) / −14.4% (±5.3) | `results/blog/cgflip_bf16_dec17` |
| Ceiling: peak at 2,400 MHz / at the slowest die's clock | 58% / 88% | 62.5% / 86.9% (1,572 TFLOPS, 1,724 MHz) | `mres/results/roofline_clock_bf16_dec17` |
| Clock check: alone / with gaps or neighbors | within 2% / up to 44% high | within 1.7% / up to 24.0% high (gaps), 19.5% (neighbors) | `results/blog/clock_accuracy_bf16_dec17` |
| Zeros: power-bound / below-limit / large-input any fill | 20% less / 3.1% less / ≤0.41% | 13.4% less (±0.19) / 1.9% less (±0.04) / ≤0.13% | `results/blog/fills_bf16_dec17` |
| Zeros: slowest-die clock | 2,182 vs 1,589 MHz | 2,202 vs 1,726 MHz | same |
| `trig_float`, power-bound | within 0.83% | 1.25% less (±0.28) | same |
| Warm-up: first-minute drift / cycle | about 1% / about 33 s | about 1% / 34 s (FFT resolution of a 240 s window) | `results/stop/startstate_bf16_dec17` |
| 25 s + 5 s worst case | 0.87% | 0.60% | `mres/results/start_state_bf16_dec17` |
| Table 3: 0.5 s + 2 s from cold | up to 1.4% | up to 1.5% (worst case 1.46%) | same |
| Table 3: 2 s + 10 s, hot0 / hot60 | within 0.13% / 0.6 to 0.9% less | within 0.25% / 0.55 to 0.77% less | same |
| Bursts after 0.1 to 20 ms | 3 to 8% less | 0.1 to 1 ms: 2.9 to 4.2% less; 5 and 20 ms: −0.9 to +0.7% (two GPUs) | `results/blog/gemmgap_bf16_dec17`, `gemmgap_gpu85_bf16_dec17` |
| Eight GPUs: reference / `do_bench` | 2.2% / 4.2% | 4.2% / 4.2% (within a GPU 0.27%) | `results/blog/parts_bf16_dec17` |
| Table 5, large-input: `do_bench` / `do_bench_cudagraph` | 21% more / 7% less (warmed up) | 13.8% more / 0.06% less (Figure 1 protocol, ten processes) | `results/blog/naive10_skinny64_bf16_dec17` |

Not in the post: under warmed-up `do_bench`, the power-bound GEMM reads 1.4% *more* than the reference
(FP16: 1.6% less), and `do_bench_cudagraph` reads the large-input GEMM 6.3% low (endnote [e]).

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
# Figure 4: select 0000:95:00.0 (ROCr 7, AMD SMI 5 on this host). Use a fresh directory.
ROCR_VISIBLE_DEVICES=7 python3 blog_warm.py --groups glm5_m64,read64,gemm_pb,read1m \
  --seed 0 --rounds 4 --block-s 5 --out results/blog/figure3_repeat_dec15/gpu5_repeat
# Figure 4, power-bound row (BF16), same GPU and protocol:
ROCR_VISIBLE_DEVICES=7 python3 blog_warm.py --groups gemm_pb_bf16 \
  --seed 0 --rounds 4 --block-s 5 --out results/blog/figure3_bf16_dec15/gpu5_repeat
# Figure 4 leftover traffic: rotate one tensor at a time (GLM-5 needs AITER on PYTHONPATH).
ROCR_VISIBLE_DEVICES=7 python3 blog_warm.py --groups gemm_pb_bf16_split,glm5_m64_split \
  --seed 0 --rounds 4 --block-s 5 --out results/blog/traffic_split_dec16/gpu5_repeat
# Known change: each base group on its Figure 1 GPU (4 = f5, 5 = 85, 6 = e5, 7 = 95), then the summary.
for g in "4 glm5_direct" "5 read1m" "6 read64" "7 gemm_pb_bf16"; do set -- $g
  ROCR_VISIBLE_DEVICES=$1 python3 blog_naive.py --known-change --groups $2 --reps 10 \
    --out results/blog/known_change_dec16 --run-only &
done; wait
python3 blog_naive.py --known-change --summary --out results/blog/known_change_dec16
# Background checks behind two of its cells, and the GLM-5 small-tensor rotation.
ROCR_VISIBLE_DEVICES=6 python3 blog_flush_placement.py --procs 4 --out results/blog/flush_placement_dec17
ROCR_VISIBLE_DEVICES=4 python3 blog_glm5_ksweep.py --rounds 4 --block-s 4 --out results/blog/glm5_ksweep_dec17
ROCR_VISIBLE_DEVICES=0 python3 blog_glm5_pow2.py --rounds 4 --block-s 4 --out results/blog/glm5_pow2_dec17
ROCR_VISIBLE_DEVICES=4 python3 blog_glm5_rotate.py --rounds 4 --block-s 5 --out results/blog/glm5_rotate_dec16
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
`python3 docs/blog/drafts/kernel-timing/make_revised_figures.py --draft a-figure-1 --figures 1,2,3,4,5,6,7,8`.

The December 17 BF16 reruns: `projects/benchmarking/mre/results/blog/logs/chain_bf16_rerun.sh` (from `mre/`,
`ALLOW_FW=1` on firmware other than 04.86.18.00), then `mres/start_state.py --src startstate_bf16_dec17` and
`mres/roofline_clock.py --src startstate_bf16_dec17 --pattern 'gemm_pb_bf16_cold_r[0-9].json'`.
