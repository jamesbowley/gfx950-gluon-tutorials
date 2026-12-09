# Blog sweep: first-pass results (MI355X, `smci355-ccs-aus-m01-29`, 7 Dec 2026)

First, short runs of every experiment the blog still needed. They are observations, not explanations.

**Where they ran:**
- physical GPU 6 (`0000:e5:00.0`, HIP 6);
- physical GPU 5 (`0000:95:00.0`, HIP 7).

Physical GPUs 2 and 7 were running other work at the same time.

**How every run was done** (`mre/blog_common.py`):
- **Rings:** every tensor has its own rotating copies, with 512 MiB between two uses of a copy, followed by a 512 MiB read.
- **Graphs:** HIP graphs of at least 4 ms, with an event after every replay.
- **Rounds:** the conditions are interleaved in shuffled rounds of 5 s blocks.
  - The rounds start with a warm-up on that same mix, which ends when the stopping test passes: 33 s windows when the firmware shows the power limit, 10 s otherwise.
  - Then 4 measured rounds.
- **Differences:** each one is paired within rounds, with a 95% t interval.

**Data kept:** every run keeps its full firmware table (every 1 ms table, every field), every replay, the GPU's identity and clock state, the git state and the ring layout. So each number here can be drilled into on the CPU (`--summary`) without the GPU. `MANIFEST.md` lists the files.

**When to re-run:** "Re-run" says whether a number needs `--full` before it is quoted. `--full` means one process per condition with its own warm-up, and repeats. Quick mode is safe for effects well above 0.5%.

| Blog section | What we observe | Key numbers | Figure, data | Re-run before quoting? |
|---|---|---|---|---|
| Input data (mistake 7) | On a power-bound GEMM, zeros and ones run about 20% faster than randn, all through the clock. Low-entropy fills drop it off the power limit, and it uses *more* cycles. Patterned and uniform fills differ from randn by under 1%. Below the limit, the same fills move it 3%; a memory-bound GEMM doesn't move. | **gemm_pb:** zeros −20.29% (±0.18), ones −19.49%, bf16 randn −6.00%, trig −0.87%, uniform −0.62%, hpl −0.51%. zeros: clock 1,666 → 2,227 MHz, socket 1,401 → 970 W, PPT 1.00 → 0.00, cycles +6.5%. **gemm_short_pb:** zeros −12.9%. **gemm_lp:** zeros −3.1%. **skinny64:** all within ±0.41%. **Full mode** (see below): trig −0.83% on gemm_pb, −1.25% on gemm_short_pb. | [fills/summary.md](fills/summary.md), `fills/fig_*.png` | No: quick for zeros, ones and bf16; full mode for the rest. |
| Deleting instructions (mistake 11) | Deleting the loads from the power-bound v9 GEMM makes it up to 27% faster. Most of that is a higher clock: in cycles at the clock it actually ran at, the saving is 6.5%. Deleting the LDS reads alone *adds* cycles. Below the power limit, the clock moves only 2 to 4%. | **4096 x 4096 x 8192**, time / cycles / clock against full: mfma_only −27.4% / −6.5% / +28.8%; no_lds −18.3% / +4.4% / +27.7%; no_global −13.2% / −2.5% / +12.4%. **2048 x 2048 x 8192:** mfma_only −13.5% / −10.4% / +3.6%. Control (reassembled, nothing deleted): +0.08%. **With realistic operands** (see below): `loop_no_global` −12.8% / −2.3% / +12.1% at the power limit. | [ablation/summary.md](ablation/summary.md), `ablation/isa/` (edited AMDGCN, code objects, deleted lines, ISA check) | No: quote `loop_no_global` (realistic operands). The variants without operand reads leave their registers uncontrolled. |
| do_bench and the cache flush (mistake 8) | do_bench as shipped reads slower than the recipe for memory-bound and short kernels, and slightly faster for the power-bound GEMM. A read flush removes the memory-bound error. do_bench_cudagraph reuses one set of inputs, which then stay cached, so short kernels look fast. | **do_bench vs the recipe:** gemm_pb −1.4% (1,489 against 1,468 TFLOPS), skinny64 +22.8% (read flush +0.6%), read64 +21.6%, gemm_short +10.5%. **cudagraph:** read64 −10.3%, gemm_short −16.8%, gemm_pb −5.1%. **Full mode** (see below): do_bench gemm_pb −1.64%, skinny64 +21.25%, read64 +23.00%. | [dobench/summary.md](dobench/summary.md) | No: full mode done. |
| A warm cache on every kind of kernel (mistake 1, claim R1b) | Replaying one set of buffers instead of the rotating ring makes every kernel faster. That includes the power-bound GEMM, which then moves far less data from memory and clocks a little higher. | One set against the ring: gemm_pb −5.26% (±0.09; HBM 908 → 139 GB/s, clock 1,681 → 1,718 MHz), gemm_lp −9.40%, read64 −9.94% (HBM 5,722 → 3 GB/s). | [warm/summary.md](warm/summary.md) | No. |
| A kernel next to other kernels (framing point 1; mistakes 2 and 4) | Next to low-power kernels, or after short idle gaps, a power-bound GEMM runs up to 9% faster, through the clock. Memory-bound kernels move by under 1% next to any neighbour. A power-bound neighbour lowers their clock by about 15% but not their time. Long idle gaps make every kernel's first dispatch slow. | **gemm_pb**, against back to back: spin 50% −9.0% (clock 1,694 → 2,163 MHz), spin 90% −4.8%, read 50% −6.5%, v9 50% +0.1%. **Host gaps, timed from the trace like the baseline (8 Dec):** gemm_pb −8.1 / −9.2 / −7.8 / −4.6% at 10 us / 100 us / 1 ms / 20 ms; gemm_lp −0.1 to +1.7%; read64 +1.0 to +9.7%; skinny64_nt within 0.4%. Timed instead with an event pair around each dispatch, the same blocks read gemm_pb −1.8 to +15.6%, gemm_lp +4.4 to +54%, read64 +30 to +619%: most of a "gap slowdown" is the per-dispatch timing (the events' own GPU work, and the cost of waking up after idle), not the kernel. **read64 with neighbours:** within +0.84%. **gemm_lp:** within ±0.6%. **skinny64_nt:** within 1%. | [neighbours/summary.md](neighbours/summary.md) | gemm_pb with neighbours: no. Gaps: both timings are shown; the trace on an isolated dispatch has its own question mark (`timing_notes.md`, "Isolated against back-to-back"). skinny64_nt: yes (some blocks had no trace). |
| Profiling while timing (mistake 3) | The kernel trace and ATT agree with the recipe within about 1%. `--pmc` spaces the dispatches 41 to 78 us apart. On the power-bound GEMM, the clock then rises and the time `--pmc` reports is about 9 to 10% *faster* than the real one, while the run as a whole is 14 to 29% slower. Below the power limit the reported time is right within 0.4%; the memory-bound read reads 4% slow. | Tool-reported time against the recipe: **gemm_pb** pmc1 −8.55%, pmc8 −10.28% (clock 1,681 → 1,949 / 2,047 MHz), trace −0.29%, ATT +0.91%; **gemm_lp** pmc +0.19 to +0.35%; **read64** pmc +3.7 to +4.0%; **skinny64** trace +0.02%, ATT +0.20%. Event-timed run under pmc: gemm_pb +13.8% / +28.8%, read64 +363% / +659%. | [profiler/summary.md](profiler/summary.md) | No for gemm_pb, gemm_lp and read64. skinny64 under `--pmc` did not run: with 8 counters and with 1, it made no progress for 18 and 10 min before the measurement started (killed; logs kept). |
| Clock capping (mistake 9) | A cap is a target the kernel does not reach. Under a cap, each 5 s block of a heavy kernel settles at one of two clock levels: about 1,630 or 1,335 MHz at a 1,700 MHz cap, about 1,595 or 1,315 at 1,670. Which level it lands at depends on what ran before it. At 1,670 MHz the same block order gave the same levels in all 3 runs; at 1,700 it did not. So a time difference measured under a cap depends on which levels the blocks hit: from none to most of its free-running size, and at 1,700 MHz it is not even repeatable. Cycles hardly move. Every kernel below the power limit gets slower, by up to 60%. Determinism mode at 1,700 MHz behaved like a 1,700 MHz cap. | **v9 mfma_only vs full, time:** free −28.0%; cap 1,700: −6.6, −2.6, −15.5% (3 runs); cap 1,670: −19.4, −19.3, −19.5%; cap 2,000 −14.1%; cap 1,400 −17.2%; determinism −2.6%. **Its cycles:** −7.1% free, −4.8 to −5.9% under every cap and repeat. **zeros vs randn, time:** free −20.3%; cap 1,700: +0.0, −3.8, −4.0%; cap 1,670: −11.6 to −11.7%; cycles −0.6 to −1.5% under every cap. **gemm_lp:** +15 to +60% time. | [lock/summary.md](lock/summary.md) (the per-block clocks are in the run files) | No: the 1,700 and 1,670 MHz caps were repeated 3 times each (9 Dec). |
| Roofline at the real clock (mistake 5) | The power-bound GEMM is at 58% of the peak at the boost clock, and at 84% (88% at its slowest XCD's clock) of the peak at the clock it actually runs. Below the power limit the two agree within 1 point. | gemm_pb: 58.0% / 83.7% / 87.9% at 1,662 / 1,583 MHz. gemm_short_pb: 42.1% / 53.2%. gemm_lp: 19.6% / 20.6%. The reads reach 71.5 to 77.1% of 8 TB/s. | [`mres/results/roofline_clock/summary.md`](../../../mres/results/roofline_clock/summary.md) | No (recorded 300 s runs). |
| Quick against repeatable (framing point 2) | From cold, a 0.5 s + 2 s result of a power-bound kernel is off by up to 1.4%. From a GPU kept hot, by up to 0.9%. The stopping test brings that to 0.34% (cold) and 0.15% (hot), at about 30x the GPU time. A sigma measured within a minute calls 14 to 18% of identical memory-bound pairs "changed" (5% expected). | gemm_pb, offset mean / worst: quick −1.15 / 1.40 (cold), −0.15 / 0.90 (hot); stopping test −0.22 / 0.34, −0.01 / 0.15. Quick SD over 30 min: 0.083% (gemm_pb), 0.220% (read64). A/A false "changed" rate with chain 12's sigma: read64 18%, skinny64_nt 14%, gemm_pb 0%. | [`mres/results/quick_vs_repeatable/summary.md`](../../../mres/results/quick_vs_repeatable/summary.md), `budget.png` | The SDs of the longer recipes are estimates; measure several runs of each. |
| Hot against cold start (framing point 2) | Keeping the GPU busy makes a short measurement of the power-bound GEMM match its settled level. 60 s of idle after the heating undoes it: the result is as far off as from cold. Below the power limit the starting state hardly matters. | 2 s + 10 s against the run's own late level, **gemm_pb:** cold −0.62 to −0.78%, hot60 −0.63 to −0.92%, hot0 −0.13 to +0.03%. **gemm_lp, gemm_short, reads:** within −0.39 to +0.37% from any start. Cheapest setting within 1% for gemm_pb from an unknown start: 7.5 s + 15 s; nothing within 30 s reaches 0.5%. | [`mres/results/start_state/summary.md`](../../../mres/results/start_state/summary.md) (33 runs, `chain_startstate.sh`, 7 Dec) | No (2 to 3 runs per state; the bootstrap is in the summary). |
| Part-to-part (mistake 10) | The same power-bound GEMM differs by 2.2% between the 8 GPUs of the node, ten times the spread between processes on one GPU. Memory-bound kernels differ by 0.6 to 0.7%. Measured with do_bench, one process per GPU, the power-bound spread is 4.2%. The slowest GPU on the power-bound GEMM (`15`, +0.87%) runs at the lowest clock and is also the hottest (73.6 C, against 62 to 69 C for the others). All 8 have the same VBIOS and power cap. | Between GPUs (max − min over the mean) / within one GPU: **gemm_pb** 2.20% / 0.19% (185.09 us on `95` to 189.21 us on `15`; clock 1,621 to 1,682 MHz), **gemm_lp** 1.11% / 0.30%, **read64** 0.59% / 0.33%, **skinny64_nt** 0.67% / 0.29%, **gemm_pb with do_bench** 4.22% (one process each). | [parts/summary.md](parts/summary.md) (all 8 GPUs at once, 8 Dec 16:05 to 16:18, 2 processes per kernel and GPU) | The between-GPU numbers: no. The within-GPU numbers: more processes per GPU. |

## Full-mode results and re-runs (8 Dec)

Full mode: one process per condition, 3 repeats, each warmed up to the stopping test and then 8 measured blocks; compared with Welch's t.

**do_bench against the recipe** (every difference significant at 95%):

| Kernel | do_bench as shipped | read flush | no flush | do_bench_cudagraph | do_bench against cudagraph |
|---|---|---|---|---|---|
| gemm_pb | −1.64% (−1.72 to −1.55) | −4.77% | −5.36% | −5.16% | +3.7% |
| skinny64 | +21.25% (+20.13 to +22.37) | +0.94% | +0.54% | −6.94% | +30.3% |
| read64 | +23.00% (+21.36 to +24.64) | +26.01% | +17.41% | −10.16% | +36.9% |
| gemm_short | +12.56% (+12.16 to +12.96) | +20.71% | +36.57% | −15.42% | +33.1% |

These are close to the quick-mode numbers. The "no flush" result for read64 and gemm_short has an SD of 4.9% between processes, so it differs a lot from run to run.

**Fills under 1%, against randn:**

| Kernel | trig | uniform | hpl |
|---|---|---|---|
| gemm_pb | −0.83% (−0.98 to −0.67) | −0.47% (−0.60 to −0.34) | −0.36% (−0.44 to −0.28) |
| gemm_short_pb | −1.25% (−1.59 to −0.92) | no change above 0.5% | no change above 0.5% |
| gemm_lp | no change above 0.5% | undetermined, within ±0.7% | undetermined, within ±0.8% |

**Deleting instructions with realistic operands** (`ablation/summary.md`, groups `square_*_loop`). `loop_no_global` deletes only the main loop's 32 global loads; the prologue still fills LDS with the real first tiles. Each cell is time / cycles / clock against full v9:

| Variant | 4096 x 4096 x 8192 (at the power limit) | 2048 x 2048 x 8192 (below it) |
|---|---|---|
| `loop_no_global` (realistic operands) | −12.8% / −2.3% / +12.1% | −8.3% / −6.5% / +2.0% |
| `no_global` (stale LDS, run next to it) | −13.5% / −4.0% / +11.0% | −9.4% / −7.4% / +2.3% |
| `loop_mfma_only` (the loop's operand registers stale) | −19.8% / −4.8% / +18.7% | −10.7% / −8.5% / +2.4% |
| `mfma_only` (all operand registers stale) | −27.4% / −7.5% / +27.4% | −12.9% / −10.2% / +3.1% |

- **Stale LDS barely changed the result:** `no_global` against `loop_no_global` differ by about 1 point of time.
- **Stale registers did:** the less the kernel loaded its operand registers, the higher its clock went.

**A warm cache** (`warm/summary.md`): replaying one set of buffers against the rotating ring.

| Kernel | Time | HBM traffic | Clock |
|---|---|---|---|
| gemm_pb | −5.26% (±0.09) | 908 → 139 GB/s | 1,681 → 1,718 MHz |
| gemm_lp | −9.40% (±0.23) | 549 → 54 GB/s | 2,302 → 2,390 MHz |
| read64 | −9.94% (±0.30) | 5,722 → 3 GB/s | 2,328 → 2,391 MHz |

## Things met on the way

- **The tensors behind a captured graph must be kept alive.** A HIP graph holds no reference to them. Without one, the caching allocator handed one fill's ring to the next, and every fill read the same memory (`blog_common.Cond.keep`). The other scripts of the study keep their launchers in scope, so they were not affected.
- **rocprofv3 `--pmc` with skinny64** (a 1,024-dispatch ring, 34 GiB) made no progress for 18 min with the region closed. The GPU was busy at idle power. The other kernels have 32-dispatch rings and ran.
- **The node loggers have to be waited for.** A tmux session that ends sends a hangup that kills them before they save, which lost chain A's process watch. Both loggers now save on hangup, and `node_watch.py` checkpoints every 5 min.
- **Socket temperature follows the condition within a block.** In the fills run, zeros sat at 50 C and randn at 61 C in alternating 5 s blocks. So "the mix's temperature" in quick mode is a mix of the conditions' own temperatures, not one value.
