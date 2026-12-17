# Results: the missing MI355X BF16 results

**Run December 17**, following [`BF16_RUN_PLAN.md`](BF16_RUN_PLAN.md). All ten jobs ran; none was skipped.
Paths are under `projects/benchmarking/mre/` unless they start with `mres/`. Chain, logs and times:
`results/blog/logs/chain_bf16_rerun.sh` and `results/blog/logs/bf16_rerun/`. Harness commits: `65d254f`,
`91166f9`, `9501a22` and `6114811`.

## Environment: not endnote [c]'s firmware

The node was rebooted on December 16 at about 20:45 UTC and came back with older GPU firmware. These runs were
approved to go ahead on it and to be reported as a separate environment
(`results/blog/logs/bf16_rerun/ENVIRONMENT.md`):

| | endnote [c] | these runs |
|---|---|---|
| amdgpu | 6.19.14 | 6.19.14 |
| power management firmware | 04.86.18.00 | **04.86.11.02** |
| VBIOS | `113-M355-01-1K1-040C`, build `00193069` | **`113-M355-01-1K1-010C`, build `00167319`** |

So the BF16 numbers below differ from the FP16 ones in data type, and from Figure 1's BF16 runs ([c]) in firmware.
The runs of December 17 in `glm5_ksweep_dec17` and `glm5_pow2_dec17` were on the same older firmware.

## Preflight (GPU `0000:95:00.0`)

`results/blog/preflight_bf16_dec17/`. Each kernel solo for 120 s after cooling; time at the power limit from 2 s on.
All three ran BF16 A, B and C with `v_mfma_f32_16x16x32_bf16`, relative L2 error 1.7e-3 against FP32.

| kernel | time at the power limit | us | clock MHz |
|---|---|---|---|
| `gemm_pb_bf16` | 99.6% | 174.20 | 1,799 |
| `gemm_lp_bf16` | 0.0% | 137.44 | 2,315 |
| `skinny64_bf16` | 1.8% | 200.68 | 2,389 |

No stop condition was met (`gemm_pb_bf16` at least 95%, `gemm_lp_bf16` at most about 10%).

## Per job

Intervals are 95%. "Paired" intervals come from the block-paired rounds of one process; "Welch" from separate
processes.

**Job 1, fills.** `results/blog/fills_bf16_dec17/`, `0000:95:00.0`. Paired, 4 rounds.

| claim | FP16 | BF16 |
|---|---|---|
| zeros, power-bound GEMM | 20% less, 2,182 vs 1,589 MHz (the text; `results/blog/fills`: 20.3% less at 2,227 vs 1,666 MHz mean) | **13.4% less** (±0.19), 2,242 vs 1,799 MHz mean, 2,202 vs 1,726 slowest |
| zeros, below-limit GEMM | 3.1% less | **1.9% less** (±0.04) |
| large-input skinny GEMM, any fill | within 0.41% | within 0.13% (largest ±0.11) |
| `trig_float`, power-bound GEMM | within 0.83% | **1.25% less** (±0.28); within 0.16% below the limit |

**Job 2, `do_bench` flush.** `results/blog/dobench_bf16_dec17/`, `0000:95:00.0`. `--full`, 3 processes per
condition, Welch.

| claim (large-input skinny GEMM, against the reference) | FP16 | BF16 |
|---|---|---|
| `do_bench` as shipped | +21% | +21.0% (+19.8 to +22.2) |
| flush replaced by a 512 MiB read | +0.9% | +0.9% (+0.8 to +1.0) |
| no flush | +0.5% | **+1.25%** (+1.1 to +1.4) |
| one set within 0.3% | +0.32% (quick mode); the review traces the text's 0.3% to a plain loop | no-flush `do_bench` on one set: +1.25% |
| (not in the text) power-bound GEMM, `do_bench` as shipped | 1.6% less | **1.4% more** (+1.1 to +1.7) |

**Job 3, profiler.** `results/blog/profiler_bf16_dec17/`, `0000:95:00.0`. One process per tool, as in FP16 (no
interval).

| claim | FP16 | BF16 |
|---|---|---|
| power-bound GEMM under `--pmc` (tool's time vs no profiler) | 8.6 to 10.3% faster | **4.8 to 5.2% faster** |
| below-limit GEMM under `--pmc` | within 0.4% | within 0.3% |
| idle after every kernel under counter collection | 41 to 78 µs | 42 to 86 µs |
| kernel trace | | within 0.6% on all three kernels |

**Job 4, clock accuracy.** `results/blog/clock_accuracy_bf16_dec17/`, `0000:95:00.0`, after every other lane had
finished (the script needs no other GPU context on the node). Slowest-die reading against the kernel's own clock.

| claim | FP16 | BF16 |
|---|---|---|
| kernel alone | within 2% (`amd-smi` +1.95%) | within 1.7% (`amd-smi` +1.66%; firmware 1 ms average +0.88%) |
| with idle gaps or neighbors | up to 44% high | **up to 24% high** (gaps 24.0%, neighbors 19.5%) |
| reference clock, slowest die (power-bound GEMM) | 1,328 MHz | 1,703 MHz |

**Job 5, settling.** `results/stop/startstate_bf16_dec17/`, `0000:85:00.0`; analysis
`mres/results/start_state_bf16_dec17/`. Three runs per start (cold, hot0, hot60).

| claim | FP16 | BF16 |
|---|---|---|
| drift over the first minute | about 1% | about 1%: cold starts 1.0 to 1.2% fast in the first second, 0.3 to 0.5% fast over 10 to 60 s |
| slow cycle | about 33 s | 34 s in time and clock (resolution of a 240 s window), peak-to-peak 0.6 to 1.0% |
| two windows within 0.25%, from cold | within 0.34% (18 runs), about 74 s | within 0.27% (3 runs, 0.18 to 0.27%), 69 to 76 s; the matching 3 FP16 runs gave 0.17% |
| 25 s + 5 s, modeled worst case | 0.87% | **0.60%** |
| 0.5 s + 2 s, mean error cold / hot0 / hot60 | −0.90 / −0.25 / −0.96% (worst case 1.41%) | −1.03 / −0.05 / −0.76% (worst case 1.46%) |
| 2 s + 10 s, per run, hot0 | within 0.13% | within 0.25% |
| 2 s + 10 s, per run, hot60 | 0.6 to 0.9% less | 0.55 to 0.77% less (cold: 0.48 to 0.89% less) |
| Table 4, last column | | the same per-run numbers as the 2 s + 10 s rows |

**Job 6, `.cg` reversal.** `results/blog/cgflip_bf16_dec17/`, `0000:65:00.0`. `--full`, 3 processes, Welch.

| claim (512×32768×8192, `.cg` against default loads) | FP16 | BF16 |
|---|---|---|
| rotating copies | +3.2% (±0.17) | +2.16% (±0.15) |
| under `do_bench` | −6.4% (±5.2) | **−14.4%** (±5.3) |

`do_bench`'s default-load time is 15.3% above the reference in BF16 (FP16 6.8%), which drives the larger reversal.

**Job 7, bursts.** `results/blog/gemmgap_bf16_dec17/` (`0000:65:00.0`) and `results/blog/gemmgap_gpu85_bf16_dec17/`
(`0000:85:00.0`). Bursts of 4 GEMMs after a GPU-side gap, each GEMM's own duration; paired, 4 rounds.

| gap before the burst | FP16 (two GPUs) | BF16 `65` | BF16 `85` |
|---|---|---|---|
| 100 µs | 5.6 to 6.2% less | 4.2% less (±0.9) | 3.8% less (±0.2) |
| 1 ms | 8.0 to 8.2% less | 3.0% less (±1.3) | 2.9% less (±1.5) |
| 5 ms | 3.4 to 4.4% less | 0.9% less (±1.0) | 0.5% more (±0.8) |
| 20 ms | 3.1 to 3.9% less | 0.3% less (±0.6) | 0.7% more (±0.6) |
| below-limit GEMM, 5 to 20 ms | 1.2 to 1.7% more | 1.5% more | |

The text's "3 to 8% less" becomes **about 3 to 4% after 100 µs to 1 ms, and none after 5 ms or more**.

**Job 8, allocation.** `results/blog/alloc_bf16_dec17/`, `0000:65:00.0`. Two processes.

| claim | FP16 | BF16 |
|---|---|---|
| spread between single buffer sets | up to 1.65% (1.65, 1.34) | up to 1.06% (0.92, 1.06) |
| 95th-percentile error of an 8-copy mean | about 0.2% | 0.13% |

**Job 9, Table 6 row.** `results/blog/naive10_skinny64_bf16_dec17/`, `0000:95:00.0` (ROCr 7, as Figure 1). Ten
fresh processes per method, each after 60 s idle. The FP16 row was a separate warmed-up comparison.

| large-input skinny GEMM, against the reference | FP16 | BF16 |
|---|---|---|
| `do_bench` | 21% more | **13.8% more** (CV 0.23%) |
| `do_bench_cudagraph` | 7% less | **0.06% less** (CV 0.26%) |
| reference | | 200.28 µs, CV 0.06% |

The 7% does not appear in fresh processes; it does in the warmed-up paired runs of job 2 (`do_bench_cudagraph`
6.3% less in BF16), so it depends on the protocol rather than the data type.

**Job 10, eight GPUs.** `results/blog/parts_bf16_dec17/`, all eight GPUs at once, two processes per GPU plus one
`do_bench` process.

| claim | FP16 | BF16 |
|---|---|---|
| power-bound GEMM between GPUs | 2.2% (December 8, PMFW 04.86.11.02; 4.7% on December 11, 04.86.18.00) | **4.2%** (within a GPU 0.27%) |
| with `do_bench` | 4.2% | 4.2% |

**Ceiling (Step 3).** `mres/results/roofline_clock_bf16_dec17/`, the job 5 cold runs. AMD's MI355X brochure lists
2.5166 PFLOPS dense for both FP16 and BF16, so the peak is 2,517 TFLOPS at 2,400 MHz for both.

| claim | FP16 | BF16 |
|---|---|---|
| share of peak at 2,400 MHz | 58% | **62.5%** (1,572 TFLOPS) |
| share of peak at the slowest die's clock | 88% | 86.9% (1,724 MHz) |

## What changes a conclusion

- **Zeros:** still faster, but 13% rather than 20% on the power-bound GEMM, and 1.9% rather than 3.1% below the
  limit. BF16 with random inputs already runs at a higher clock.
- **The boost after a pause:** much weaker. Bursts are 3 to 4% faster after 100 µs to 1 ms and not faster after
  5 ms or more, on two GPUs; FP16 gained 3 to 8% up to 20 ms.
- **The profiler:** counter collection makes the power-bound GEMM look about 5% faster, half the FP16 effect.
- **Clock readings:** still too high with gaps or neighbors, but by up to 24%, not 44%.
- **Table 6:** in fresh processes, `do_bench` reports 13.8% more for the large-input skinny GEMM, not 21%, and
  `do_bench_cudagraph` matches the reference; the unexplained 7% belongs to the warmed-up protocol.
- **`do_bench` on the power-bound GEMM** (job 2) now reports more time than the reference, not less.
- **Spread between GPUs:** 4.2%, not 2.2%.
- **Unchanged:** the flush penalty (21% and 0.9%), the `.cg` reversal (now stronger), the settling picture (about
  1% drift, a 34 s cycle, hot0 within 0.25%) and the allocation effect (smaller).
