# Figure 8 replication, December 12

The four plotted mixes reproduced: against its own solo baseline, the power-bound GEMM took less time and
its partner took more in all five rounds of both ratio sweeps. These are controlled launch
sequences on one MI355X, not inference timings. The equal-count grouping result for GLM-5
was less repeatable.

The reruns used fresh processes on the original GPU (`0000:65:00.0`), with the same power cap,
firmware version, kernel names, seed, launch patterns, dispatches per graph replay, and
profiling settings. Both passed the warm-up check (162.3 s for ratios, 102.2 s for grouping).
The trace decoder checked the launch order in all 135 and 85 measured windows, respectively.

## What repeated in Figure 8?

Changes below are in mean time **per launch** relative to the same kernel alone, paired
within each round. Each entry is **original → repeat**; clocks and power cover the whole mix.

| Power-bound GEMM : partner launches | Power-bound GEMM time | Partner time | Socket power (W) | Mean clock (MHz) |
|---|---:|---:|---:|---:|
| 1 : 1 GLM-5 | −1.95% → −1.66% | +24.07% → +26.56% | 1,401 → 1,400 | 1,686 → 1,678 |
| 1 : 26 GLM-5 | −4.53% → −4.23% | +1.52% → +1.80% | 1,305 → 1,308 | 2,076 → 2,074 |
| 1 : 1 read | −1.91% → −1.45% | +2.47% → +2.20% | 1,401 → 1,401 | 1,695 → 1,707 |
| 1 : 16 reads | −3.57% → −3.34% | +2.04% → +1.68% | 1,311 → 1,315 | 2,070 → 2,066 |

With 26 launches, GLM-5 occupied 51.8% → 51.7% of traced time; with 16 launches, the
read occupied 51.2% → 51.0%. The solo control for the power-bound GEMM moved from −0.26% to +0.31%;
both within-run 95% confidence intervals included zero. Within-run intervals do not describe
variation between processes.

## What repeated when only launch order changed?

These are **4:4 versus 1:1**, paired within each grouping sweep, **not versus solo**.
Grouping four consecutive launches of each kernel made the read take 9.39% longer originally
and 9.81% longer on repeat (repeat 95% interval: +8.00% to +11.63%). GLM-5 took 12.19% less
time originally, but only 2.25% less on repeat (repeat 95% interval: −7.60% to +3.09%).
The repeat therefore does not establish a GLM-5 benefit from grouping. It does confirm the
separate observation that GLM-5 takes longer in the mixed schedules than when run alone.

Sources: [original ratios](../interleave_dec12/summary.md), [repeat ratios](summary.md),
[original grouping](../interleave_groups_dec12/summary.md),
[repeat grouping](../interleave_groups_dec12_repeat_0806/summary.md). Each report links to
the per-round measurements.
