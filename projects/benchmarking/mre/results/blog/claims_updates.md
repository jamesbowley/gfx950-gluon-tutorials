# Updates for `docs/blog/drafts/kernel-timing/outlines/claims_inventory.md`

You were editing the inventory, so I haven't changed it. These are the new numbers and sources for the
rows that the 8 Dec runs change, to copy in. Paths are relative to `projects/benchmarking/`, as in the
inventory.

## X1: part-to-part, now on all 8 GPUs

- **Claim:** across all 8 GPUs of one node, measured at the same time, the same kernel differs by:
  - power-bound GEMM: 2.20% (185.09 to 189.21 us);
  - GEMM below the limit: 1.11%;
  - skinny GEMM with `.cg` loads: 0.67%;
  - 64 MiB read: 0.59%.
- **Within one GPU,** between processes with fresh rotating rings: 0.19 to 0.33%. The power-bound spread follows the clock: 1,621 to 1,682 MHz on the same kernel. The slowest GPU (`15`) is also the hottest (73.6 C, against 62 to 69 C). All 8 have the same VBIOS and power cap.
- **do_bench, one process per GPU:** 4.22% on the power-bound GEMM.
- **Source:** `mre/results/blog/parts/summary.md` (`blog_parts.py`, 8 Dec, 2 processes per kernel and GPU).
- **Status:** quotable. Replace "four GPUs of one node" with "the 8 GPUs of one node".

## Z3: reconciling the run-to-run numbers

The 1.4%, 0.34% and 0.08 to 0.19% measure different things.

| Number | What was compared | Setup | Source |
|---|---|---|---|
| 1.4% (`HANDOVER.md:101`) | range over 5 five-minute runs of gemm_pb | rings of 3 whole sets (before the sizing rule) | `long_run_repeats/`, `rot_ab/` |
| 0.34% | range over 4 processes on one GPU, averaged over 4 GPUs | 30 s preheat, whole-set rings of 8 or more | `results/stop/consistency/summary.md` (26 Nov) |
| 0.19% | range over 2 processes on one GPU, averaged over 8 GPUs | per-tensor rings of at least 32 copies, each process warmed to the stopping test | `results/blog/parts/summary.md` (8 Dec) |
| 0.083% | SD between processes (Phi) | per-tensor rings, 9 runs over cold, hot0 and hot60 | `mres/results/start_state/summary.md` |

What this means for the claim:
- **Consistent with the earlier finding.** The spread between processes shrinks as the ring gets more separately allocated copies: 3 sets, then 8 or more, then 32 or more. That matches `stopping_method.md` stage 3, where 8 times the sets halved the allocation effect.
- **What Z3 can still say:** part of the run-to-run spread is set when the process starts, and with few buffer sets it is large (1.4%).
- **Current size:** with the per-tensor ring it is 0.1 to 0.2%.
- **A correction:** `HANDOVER.md:210`'s "different GPUs differ by up to 17%" has no source as a GPU-to-GPU number. The 17% is in `mre/README.md:313`, and it is the run-to-run spread of *events around every launch* for short kernels. Between GPUs, X1 gives 2.2%.

## S6: hot against cold start (finished)

- **Claim:** the error of 2 s discarded + 10 s averaged, against each run's own late level.
  - **Power-bound GEMM:**
    - from cold: −0.62 to −0.78%;
    - queued straight behind 180 s of heating (hot0): −0.13 to +0.03%;
    - heated, then 60 s idle (hot60): −0.63 to −0.92%.
  - **Below the power limit** (gemm_lp, gemm_short, the 1 GiB and 64 MiB reads): within −0.39 to +0.37% from any start.
- **Cheapest settings for the power-bound GEMM from an unknown start:** within 1% takes 7.5 s + 15 s (bootstrap 8.5 to 27 s). Nothing within a 30 s budget reaches 0.5%.
- **Late levels:** cold runs settle 0.19% (±0.07) below hot0 runs.
- **Source:** `mres/results/start_state/summary.md`; runs in `mre/results/stop/startstate/` (33 runs, 7 Dec).
- **Status:** quotable. It supports the tuning-sweep row of the recipe table: keep the GPU busy between candidates, since 60 s of idle undoes the heating.

## G1: host gaps, now timed like the baseline

- **Claim:** the host gaps' own kernel time, from the kernel trace like the back-to-back baseline (the same blocks, recorded in the first run).

  | Kernel | 10 us | 100 us | 1 ms | 20 ms |
  |---|---|---|---|---|
  | power-bound GEMM | −8.1% | −9.2% | −7.8% | −4.6% |
  | GEMM below the limit | −0.1% | −0.0% | +1.1% | +1.7% |
  | 64 MiB read | +6.8% | +3.5% | +1.0% | +9.7% |
  | skinny GEMM | within 0.4% | within 0.4% | within 0.4% | within 0.4% |

- **Timed with an event pair around each dispatch,** the same blocks read:
  - power-bound GEMM: −1.8 to +15.6%;
  - GEMM below the limit: +4.4 to +54%;
  - 64 MiB read: +30 to +619%.
- **The difference** is the per-dispatch timing: the events' own GPU work, and the wake-up cost after idle (`power_clock.md`).
- **Source:** `mre/results/blog/neighbours/summary.md`, the "gap: event pair" column.
- **Status:** quotable for the direction on the power-bound GEMM (faster at every gap). The trace on an isolated dispatch has its own caveat (`timing_notes.md`, "Isolated against back-to-back"), so quote the event-pair numbers as "what a per-call timer reports", and the trace numbers as the kernel.
- **Effect on the outline:** "15.6% slower at 20 ms" and "G1's note" change. The 20 ms slowdown was the timing method.

## H6, H7, F1a to F1c: do_bench, now in full mode

Full mode means one process per method, 3 repeats, each warmed up to the stopping test, compared with Welch's t. Every difference below is significant at 95%. Source: `mre/results/blog/dobench/summary.md`, the "--full runs" tables (8 Dec).

- **H6, do_bench as shipped against the reference:**
  - power-bound GEMM: −1.64% (−1.72 to −1.55);
  - skinny GEMM: +21.25% (+20.13 to +22.37);
  - 64 MiB read: +23.00%;
  - short GEMM: +12.56%.

  Status: quotable.
- **H7, the opening hook: `do_bench` against `do_bench_cudagraph`:**
  - power-bound GEMM: 184.20 against 177.60 us (+3.7%);
  - skinny GEMM: 242.02 against 185.76 us (+30.3%);
  - 64 MiB read: 14.45 against 10.56 us (+36.9%);
  - short GEMM: 14.51 against 10.91 us (+33.1%).

  Status: quotable. The outline's "4%, 23% and 36%" becomes "4%, 30% and 37%". The skinny GEMM's figure changes the most, because its do_bench result is +21% in full mode.
- **F1a, the flush on the skinny GEMM:** as shipped +21.25%, read flush +0.94%, no flush +0.54%. Status: quotable.
- **F1b, per-call timing on short kernels:**
  - 64 MiB read: +23.0% as shipped, +26.0% with a read flush, +17.4% with no flush;
  - short GEMM: +12.6%, +20.7% and +36.6%.

  The no-flush results have an SD of 4.9% between processes, so quote them as about +17% and +37%, varying from run to run.
- **F1c, do_bench_cudagraph:** read −10.16%, short GEMM −15.42%, power-bound GEMM −5.16%, skinny GEMM −6.94%. Status: quotable.

## I1b: fills under 1%, now in full mode

- **Power-bound GEMM:** trig −0.83% (−0.98 to −0.67), uniform −0.47%, hpl −0.36%. All significant, all under 1%.
- **gemm_short_pb:** trig −1.25%; uniform and hpl show no change above 0.5%.
- **GEMM below the limit:** every fill within ±0.5% (no change or undetermined).
- **Source:** `mre/results/blog/fills/summary.md`, the "--full runs" tables.
- **Status:** quotable. "trig_float is within 0.87% of random normal" becomes "within 0.83%" on the power-bound GEMM, but 1.25% on the short power-bound GEMM.

## D1: deleting instructions, re-run with realistic operands

- **The variant:** `loop_no_global` deletes only the main loop's 32 global-to-LDS loads. The prologue's 32 still run, so LDS holds the real first tiles and every MFMA reads real data. This is MI450's "no loop loads" design.
- **Results, time / cycles / clock against full:**

  | Variant | Power-bound GEMM | GEMM below the limit |
  |---|---|---|
  | `loop_no_global` (realistic operands) | −12.8% / −2.3% / +12.1% | −8.3% / −6.5% / +2.0% |
  | `no_global` (stale LDS), run in the same process | −13.5% / −4.0% / +11.0% | n/a |
  | `loop_mfma_only` (the loop's operand registers stale) | −19.8% / −4.8% / +18.7% | n/a |
  | `mfma_only` (all registers stale) | −27.4% / −7.5% / +27.4% | n/a |

- **So, on the power-bound GEMM:** removing the loop's loads makes it 12.8% faster, but only 2.3% of that is less work; the rest is a 12% higher clock. Stale LDS changed little. Stale registers raised the clock, as on MI450 (D2).
- **Source:** `mre/results/blog/ablation/summary.md` (groups `square_pb_loop`, `square_lp_loop`), and `isa/` for the deleted lines and the ISA check.
- **Status:** quotable for `loop_no_global`. Replace the outline's "not used until it is re-run".

## R1b: the warm cache on the power-bound GEMM, resolved

- **Claim:** replaying one set of buffers against the rotating ring, in paired blocks in one process.

  | Kernel | Time | HBM traffic | Clock |
  |---|---|---|---|
  | power-bound GEMM | −5.26% (±0.09) | 908 → 139 GB/s | 1,681 → 1,718 MHz |
  | GEMM below the limit | −9.40% | | |
  | 64 MiB read | −9.94% | 5,722 → 3 GB/s | |

- **Source:** `mre/results/blog/warm/summary.md` (8 Dec).
- **Status:** quotable. It agrees with the 5% of `progress_update.md` and with do_bench_cudagraph's −5.2% (F1c). The "1 to 2% slower" of the rotation sweep is the outlier.

## L1, L1b: the clock caps, repeated (9 Dec)

The 1,700 and 1,670 MHz caps were each run 3 times. Source: `mre/results/blog/lock/summary.md`; the per-block clocks are in the run files (`bc.block_rows`).

- **Under a cap, a heavy kernel's 5 s block settles at one of two clock levels:**
  - at a 1,700 MHz cap: about 1,630 or 1,335 MHz;
  - at a 1,670 MHz cap: about 1,595 or 1,315 MHz.
- **Which level a block lands at depends on what ran before it:**
  - at 1,670 MHz the same block order gave the same level in every block of all 3 runs;
  - at 1,700 MHz it did not.
- **The time differences follow the levels:**

  | Comparison | Free | Cap 1,700 (3 runs) | Cap 1,670 (3 runs) |
  |---|---|---|---|
  | v9 mfma_only vs full | −28.0% | −6.6, −2.6, −15.5% | −19.4, −19.3, −19.5% |
  | zeros vs randn | −20.3% | +0.0, −3.8, −4.0% | −11.6 to −11.7% |

- **The cycle differences barely move:** mfma_only −4.8 to −5.9%, zeros −0.9 to −1.5%, under every cap and repeat (−7.1% and +6.2% free).
- **Status:** quotable. It replaces L1b's "they tie only at 1,700 MHz, a single point" and the "jump between 1,700 and 1,670" note.
- **The rule's reason gets stronger:** under a cap, a time comparison depends on which clock state each version happened to land in, and that may not repeat. Compare cycles, or time at the default clock.
