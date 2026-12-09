# Claims inventory: kernel-timing post

Every number an outline may use, with its source, the kernel type it applies to, and whether it can be
quoted. The outlines cite rows by their ID (for example `R2`). The chosen outline's claims ledger
(`claims.md`, writer step 4) is built from the rows it uses.

Updated 9 Dec 2026 with the 8 and 9 Dec MI355X runs (`mre/results/blog/README.md`,
`mre/results/blog/claims_updates.md`).

## Sources

- **MI355X:** `/home/jbowley/repos/gfx950-gluon-tutorials/projects/benchmarking/`. Paths below are
  relative to it. Node `smci355-ccs-aus-m01-29`, 8 GPUs, 1,400 W limit.
- **MI450:** `/home/jbowley/repos/gfx12-gluon-tutorials/projects/benchmarking/` at commit `816310e`,
  written `g12:` below. Node `ctheliosr-rck-g02-e15-05`, 4 GPUs, gfx1250, 2,500 W limit. The main
  summary is `g12:update_2215_mi450.md`, cited as `U450:line`.

Both source trees are internal and will not be published. The paths here are for checking claims,
not for linking from the post.

## Status values

- **quotable:** the number can be used as it stands.
- **re-run:** a first-pass or quick-mode number that needs a longer run (`--full`) or a missing run before
  it is quoted.
- **open:** the experiment has not been run, or is still running.
- **check source:** the number is not reproduced by a script in either repository, or only a secondary
  note gives it.

## Kernel types (reader names)

The post names kernels by what limits them, not by their code names.

| Reader name | MI355X code name | MI450 code name | What it is |
|---|---|---|---|
| power-bound GEMM | `gemm_pb` (v9, 4096 x 4096 x 8192) | `gemm_pb` (v8, 4096 x 4096 x 8192) | at the power limit the whole time |
| GEMM below the power limit | `gemm_lp` (2048 x 2048 x 8192) | `gemm_lp` (2048 x 2048 x 8192, part of the GPU) | never reaches the limit |
| short GEMM | `gemm_short`, `gemm_short_pb` | - | about 13 and 32 us |
| skinny GEMM (memory-bound) | `skinny64`, `skinny64_nt` (M = 64) | - | limited by memory bandwidth |
| 64 MiB read (memory-bound) | `read64` | `read64_wg128` (128 workgroups) | a plain read |
| launch-bound | 1 MiB read, empty kernel | 1 MiB read, empty kernel | shorter than a launch |

On MI450, the GEMM below the power limit also runs on part of the GPU. The post calls it "the GEMM below
the power limit" on both GPUs, and says once that on MI450 it uses part of the GPU.

## Conventions for every row

- **"X% faster" means X% less time.** Throughput figures are converted to time before they are quoted,
  or labelled as throughput. For example, zeros at 20.3% less time are 25% more throughput.
- **"The reference"** is our recipe on the stated GPU and kernel: one chosen condition, not the true
  time. Rows say "against the reference", never "real" or "wrong".
- Every effect names its baseline; rows with a different baseline say so.
- **`[MI450: NEEDS UPDATE]`** marks a placeholder: an MI450 result that has not been measured yet, or
  whose figure needs raw data not yet copied. The placeholder value stands in so the outlines can be
  drafted; it is never quoted as a measurement. The list is under "Deferred MI450" at the end.
- The only harnesses compared are `do_bench`, `do_bench_cudagraph`, `do_bench_proton`, aiter's two
  harnesses, events and the rocprofv3 kernel trace (author's decision).

## Naming decision still open

The MI450 notes say "MI450", but `power_clock.md:219` in the MI355X repository writes "MI450X". Published
ROCm posts use both "MI455X" (102 mentions in the corpus) and "MI450" (78, mostly "MI450 GPUs" or "MI450
Series"). The user calls the machine MI450X. **Confirm the product name of the `ctheliosr` node's GPUs
before the draft;** the outlines write "MI450" until then.

## Related published posts

- "Measuring Max-Achievable FLOPs – Part 2" (2025): the conditions for measuring the peak FLOPs of one
  GEMM (representative data, a few seconds of warm-up, cold caches by flush or rotation, `trig_float`
  inputs).
- `jax-profiler` (2024): statistical comparison of profiled runs.
- `agent-kernel-arena` (2026): coding agents benchmarking kernels, the same audience as the checks.

The opening has to say how the post differs from the first; the other two are links in Additional
Resources.

## Headline and opening candidates

| ID | Claim as it would appear | GPU | Kernel | Source | Status | Notes |
|---|---|---|---|---|---|---|
| H1 | The same GEMM read from about 1,340 to 1,537 TFLOPS depending only on how it was launched, a 15% spread | MI355X | power-bound GEMM | issue #2215 body (from the graph-replay harness study, not in either repo) | check source | Not used by any outline |
| H2 | Across the 8 GPUs of one node, the same benchmark spread another 7.7% | MI355X | GEMM | issue #2215 body | check source | Superseded by X1 (2.20%, all 8 GPUs) and X1b (4.22% with `do_bench`) |
| H3 | From cold, `do_bench` lands a median 3.59% from its own hot result on power-bound GEMM shapes; our rule lands 0.17% | MI450 | power-bound GEMM, 5 shapes | `U450:310-316`; `g12:rule_mi450.md` | quotable | 3 episodes per shape, one GPU. Each tool is compared only with itself |
| H3d | Derived: 3.59 / 0.17 = 21 | MI450 | | from H3 | **do not quote** | A ratio of two medians; the shape-paired 3.4 times (p 0.005, `U450:351`) covers all 11 v8 shapes, not only the power-bound ones |
| H5 | From cold, `do_bench` reads up to 5.6% fast, aiter's 101-iteration harness up to 2.4% | MI450 | power-bound GEMM | `U450:366` | quotable | |
| H6 | `do_bench` as shipped against the reference: power-bound GEMM -1.64% (-1.72 to -1.55), skinny GEMM +21.25%, 64 MiB read +23.00%, short GEMM +12.56% | MI355X | four types | `mre/results/blog/dobench/summary.md`, the full-mode tables; blog README, "Full-mode results" | quotable | Full mode, 3 processes per method, Welch's t, all significant. The causes differ by kernel (F1a, F1b) |
| H7 | **Reference-free hook:** Triton's two timing functions disagree on the same kernel, GPU and data. `do_bench` against `do_bench_cudagraph`: power-bound GEMM 184.20 against 177.60 us (+3.7%), skinny GEMM 242.02 against 185.76 us (+30.3%), 64 MiB read 14.45 against 10.56 us (+36.9%), short GEMM 14.51 against 10.91 us (+33.1%) | MI355X | four types | `mre/results/blog/claims_updates.md` (H7); dobench full-mode tables | quotable | Write "4%, 30%, 33% and 37%". Needs no reference |
| H8 | `do_bench_proton` (Triton, April 2026): same loop and writing flush as `do_bench`, but kernel times from Triton's profiler. It removes most of `do_bench`'s per-call error on short kernels (1 MiB read 3.41 against 6.60 us; 64 MiB read 11.29 against 14.43 us) but keeps the flush error on the skinny GEMM (+19.3% against graph replay, `do_bench` +20.7%); on the power-bound GEMM -1.9% (`do_bench` -1.3%) | MI355X | four types | `mre/results/blog/tools/summary.md`, the `--full` tables (one process per method, 3 repeats, Welch's t, 9 Dec) | quotable | |
| H9 | **Using `do_bench_proton` on AMD has two conditions and a side effect.** It refuses to run with `HIP_VISIBLE_DEVICES` set (it asks for `ROCR_VISIBLE_DEVICES`); it fails with `rocprofiler_force_configure` error 16 unless a Proton session was started before the first GPU call; and once configured, it slows every other dispatch in the process: graph replays of the 1 MiB read go from 2.2 to 16.6 us, of the 64 MiB read from 11.8 to 19.8 us, while the GEMMs (about 180 us) are unaffected | MI355X | short kernels | `mre/blog_tools.py` (`proton_preinit`, the smoke test); tools summary, "graph in its process" | quotable | Triton `bbe38e5742`, ROCm 7.14. A practical tip for Part 1 |
| H10 | **The spread between methods, by kernel** (each method alone in its own process, 3 repeats): 1 MiB read, from 1.92 us (`do_bench_cudagraph`) to 12.76 us (event pair per kernel), 564%; 64 MiB read 37% (10.56 to 14.43 us); skinny GEMM 29% (187.1 to 241.8 us, `do_bench`'s writing flush at the top); power-bound GEMM 6% (175.2 to 185.0 us), with graph replay (our reference: a rotating ring, back to back) the slowest because it is the only method that is both cold and back to back: `do_bench` is cold through its flush but leaves gaps between calls that raise the clock (quick run: 1,798 against 1,662 MHz), and every other method times one set of inputs as it ships | MI355X | four types | `mre/results/blog/tools/summary.md`, the `--full` tables; `fig_tools_full.png` | quotable | Figure 1. Against graph replay, full mode: 1 MiB read `do_bench` +196%, `do_bench_cudagraph` -14%, `do_bench_proton` +53%, event pair per kernel +472%, one pair around a loop +300%, kernel trace +19%; 64 MiB read +23%, -10%, -4%, +7%, -10%, -2% (undetermined); skinny GEMM +21%, -6.6%, +19%, +0.9%, -0.2%, -0.2%; power-bound GEMM -1.3%, -5.3%, -1.9%, -4.4%, -5.2%, -5.0%. The quick-mode figure (`fig_tools.png`) is superseded: its skinny GEMM graph (185.3 us) was distorted by the other methods in its process; alone it takes 200.4 us |

## What you timed (mistakes 2 and 3)

| ID | Claim | GPU | Kernel | Source | Status | Agrees across GPUs? |
|---|---|---|---|---|---|---|
| T1 | A plain loop of a 1 MiB read reads 9.4 us per kernel; the kernels take 2.95 us, and 2.72 us replayed as a graph. An empty kernel reads 7.7 us in the loop | MI355X | launch-bound | `kernel_timing.md`; `updates/progress_update.md` section 2 | quotable | Yes (T6) |
| T2 | Launch cost: 2.5 us per kernel from C++, 7.2 us through Triton (9.3 us on the MI350X host) | MI355X | launch-bound | `updates/progress_update.md` section 2; `mre/results/launcher/` | quotable | |
| T3 | An event pair around every kernel adds a 10 us idle gap after each one. On the 1 GiB read, the per-kernel mean looks reasonable (6.99 TB/s), but the whole run delivers 6.7 TB/s instead of 7.1 | MI355X | memory-bound (1 GiB read) | `updates/progress_update.md` section 1; `progress_update_figures/02_fig1_methods_1gib.png` | quotable | |
| T4 | Floors: an empty kernel back to back takes 1.55 us; the rocprofv3 kernel trace reports at least about 4.2 us, and above that agrees with the event pair within 1.4% either way | MI355X | launch-bound | `kernel_timing.md`; `HANDOVER.md:79-84` | quotable | MI450 empty kernel 1.24 us (T6) |
| T5 | Each graph replay costs 2.4 to 3.3 us of GPU time, so graphs need at least 4 ms of work to keep it under 0.1% | MI355X | launch-bound | `mre/results/graph_size/`; `HANDOVER.md:85-86` | quotable | MI450: 1.8 to 3 us (T6) |
| T6 | A 1 MiB read takes 9.67 us per kernel in a Python loop against 1.58 us as a graph; for kernels of 12 us and longer, a loop and a graph agree within 0.1% | MI450 | launch-bound; GEMMs | `U450:60-74`; `g12:kernel_timing_mi450.md` | quotable | Same rule |
| T7 | The kernel trace on an isolated dispatch reads high for large reads: 64 MiB 10.36 us in a plain loop against 8.34 us back to back | MI355X | reads | `timing_notes.md:125-138` | quotable | The caveat on trace-timed gap numbers (G1); E2 (G9) checks it without the trace. The tools sweep agrees: the trace of a plain loop reads the 1 MiB read 19% above graph replay (H10) |
| T8 | **Per-kernel times hide the gaps between kernels.** With an event pair around every kernel in a plain loop, the whole loop takes longer than the per-kernel times add up to: 1 MiB read +38.6%, 64 MiB read +43.2%, skinny GEMM +2.7%, power-bound GEMM +3.1% | MI355X | four types | tools summary, `--full` ("whole loop against the per-kernel times", 3 runs each) | quotable | Generalizes T3 to four kernels |
| T9 | The kernel trace's idle share of a traced region: a plain loop of the 1 MiB read is 86% idle (median gap 11.6 us), of the 64 MiB read 30% (3.7 us); the GEMMs' loops and every graph replay under 1% | MI355X | four types | `mre/results/blog/checks/summary.md` (K6) | quotable | The basis of check K6 |
| P1 | Under `rocprofv3 --pmc` (counter collection), the dispatches are spaced 41 to 78 us apart. The power-bound GEMM's reported time is 8.55% (1 counter) to 10.28% (8 counters) below the reference, while the run as a whole is 14 to 29% slower | MI355X | power-bound GEMM | `mre/results/blog/profiler/summary.md` | quotable | Same direction, larger on MI450 (P2) |
| P1b | Below the power limit, `--pmc`'s time is right within 0.4%; the 64 MiB read reads 3.7 to 4.0% slow. The kernel trace and thread trace (ATT) agree with the reference within about 1% | MI355X | GEMM below the limit; 64 MiB read | same | quotable | MI450 below-limit GEMM within 1.6% |
| P2 | Counter collection adds 140 to 290 us of idle after every dispatch. The power-bound GEMM's run takes 1.9 to 3.0 times longer (4.4 times for the GEMM below the limit), and its own duration reads 15 to 16% below the uninstrumented time (99.7 to 100.5 us against 118.5) | MI450 | power-bound GEMM | `U450:76-87`; `g12:mres/results/sessions/report.md:194-200` | quotable | Thread trace over a dispatch range on MI450: `[MI450: NEEDS UPDATE]`, placeholder "within about 1%, as on MI355X (P1b)" |

## Where the data came from (mistakes 1 and 8)

| ID | Claim | GPU | Kernel | Source | Status | Agrees across GPUs? |
|---|---|---|---|---|---|---|
| R1 | Replaying one set of buffers instead of a rotating ring makes every kernel faster: 64 MiB read -9.94%, GEMM below the limit -9.40%, and even the power-bound GEMM -5.26% (memory traffic 908 to 139 GB/s, clock 1,681 to 1,718 MHz) | MI355X | three types | `mre/results/blog/warm/summary.md` (8 Dec) | quotable | Same direction on MI450 (R2) |
| R1a | Earlier: a skinny GEMM is 23 to 34% faster on the same buffers | MI355X | skinny GEMM | `updates/progress_update.md:82`; `cache_rotating_buffers.md:502` | quotable | |
| R2 | One set of buffers against a rotating ring: 64 MiB read -29.6%, GEMM below the limit -3.4%, power-bound GEMM -0.56%. The warm run also draws less power | MI450 | three types | `U450:42-48` | quotable | |
| R3 | The rotation has to pass about twice the size of the largest cache between two uses of the same buffer: 512 MiB on MI355X, 384 MiB on MI450 | both | all | `rotating_buffer_issue_update.md`; `U450:52-57` | quotable | Same rule, different number |
| R4 | After initialization, the first 224 to 256 MiB of reads are slow (16 launches of a 16 MiB read); one 256 MiB read before timing removes it. That 512 MiB adds nothing was measured on MI350X | MI355X (the read-size table: MI350X) | memory-bound | `cache_rotating_buffers.md`; `updates/progress_update.md` section 5 | quotable | The rule "on MI355X, flush once with a read after writing the rotating buffers" (F1a). Not tested on MI450. Why twice the largest cache for a rotation but not for a flush: a rotation re-reads each copy, a flush doesn't |
| R5 | With 1 or 2 buffer sets, where the memory lands can move the result by up to 1.4%; with 8 sets, by 0.3 to 0.5% | MI355X | tiled read (worst case) | `updates/progress_update.md` section 6 | quotable | MI450: 0.15% (8 sets), 0.12% (32), `U450:58` |
| F1a | The flush is the cause only for the skinny GEMM: +21.25% with `do_bench`'s writing flush, +0.94% with a read flush, +0.54% with none. Why, without hardware: on GPUs whose largest cache writes some changed data back while the next kernel runs (MI355X, MI350X), a writing flush hands that work to the timed kernel, the same effect as R4 | MI355X | skinny GEMM | dobench full-mode tables | quotable | The rule stays "rotate, don't flush" (a flush inserts a kernel). Two uses: `do_bench` always writes its flush, a severe problem on such GPUs (and the autotuner's default); and on MI355X a flush with a read is needed once after writing the rotating buffers (R4). Not a general recipe: MI450's current implementation doesn't write full lines to L2, and the final behaviour is unknown (author, 9 Dec) |
| F1b | For short kernels the error is per-call timing, not the flush: the 64 MiB read is +23.0% as shipped and +26.0% with a read flush; the short GEMM +12.6% and +20.7%. With no flush, about +17% and +37%, varying 4.9% between processes | MI355X | 64 MiB read; short GEMM | same | quotable | Belongs with "what you timed" |
| F1c | `do_bench_cudagraph` reuses one set of inputs, so they stay cached: read -10.16%, short GEMM -15.42%, skinny GEMM -6.94%, power-bound GEMM -5.16% against the reference | MI355X | four types | same | quotable | |
| F2 | A flush kernel before every dispatch changes the power state too: the GEMM below the limit +3.6% (the flush heats the chip), the power-bound GEMM -0.4% | MI450 | two GEMMs | `U450:144-153` | quotable | Opposite signs by kernel type |
| F3 | An instruction-cache flush adds 4 to 5% to long straight-line code, while really evicted code costs 6 to 14% or 14 to 23%; real GEMMs move about 1% either way | MI355X | synthetic, GEMMs | `icache.md`; `updates/progress_update.md` section 7 | quotable | Not measured on MI450 (F6) |
| F4 | Translation cache: reads get slower when the same data is spread over more allocations (+0.4 to +0.7% for the 64 MiB read, up to +3.4% for a 512 MiB read) | MI450 | memory-bound | `U450:159` | `[MI450: NEEDS UPDATE]` | Placeholder: the allocation effect stands in for a direct test, which is not run |
| F5 | Writing flush on MI450: does it leave data the next kernel pays for, as on MI355X (F1a, R4)? | MI450 | skinny GEMM; read | none: `U450:157` says "not expected", untested | dropped | Not in the post (author, 9 Dec): the current MI450 implementation doesn't write full lines to L2, so it can't show the effect, and the final behaviour is unknown. The post mentions the limitation on MI355X only (F1a) |
| F7 | **`do_bench`'s writing flush can pick the wrong cache modifier.** `.cg` loads against default loads on AITER's GEMM, the same kernel otherwise. **Lead example, 512x32768x8192 (256x256 tile), compute-bound and power-bound like the main GEMM** (475 FLOP per byte; with rotation 1.34 PFLOPS at 2.8 TB/s, PPT 1.00 at 1,569 MHz, about 82% of peak at that clock). **Full mode** (one process per condition, 3 repeats, one GPU, 85:00.0): with rotation `.cg` is +3.20% (slower; 211.54 against 204.98 us, SD 0.04 and 0.08% between processes), with `do_bench`'s flush replaced by a read +2.45% (+1.2 to +4.8% by process), with `do_bench` as shipped -6.43% (faster; -4.9 to -8.8% by process; 204.88 against 218.95 us). Every `.cg` process is slower than every default process with rotation and with the read flush, and faster under `do_bench`. Under both `do_bench` variants `.cg` varies about 2% between processes (default 0.1%): `do_bench` times one set of inputs, and with `.cg` the result depends on where it lands (A2). Quick mode gave +3.2%, +5.1%, -6.1%. 1024x16384x8192 (also compute-bound): +4.3%, +1.3%, -3.5%. 128x65536x8192 (64x256 tile; memory-bound, 126 FLOP per byte, not a shape the compute-bound kernel is meant for): +4.6%, +6.6%, -6.3%. 95% intervals 0.1 to 0.6% | MI355X | GEMMs with medium M | `mre/results/blog/cgflip/summary.md` (`blog_cgflip.py`, 9 Dec: quick mode, one process per shape, 4 rounds; `--full` for 512x32768x8192) | quotable for 512x32768x8192 (full mode); the other shapes quick mode | The flip needs `.cg` to lose some reuse but not much: it reads 1.14 to 1.41 times the default's memory traffic in these shapes. Where it loses more (square 4096x4096 GEMMs, 2.0 to 2.7 times), `do_bench` only shrinks `.cg`'s penalty (+4.9 to +6.4% with rotation, +3.2 to +4.0% under `do_bench`). 256x32768x8192 (128x256 tile) is marginal (+6.9%, +27.8% unexplained, -0.8%). Suggested sentence: "On MI355X, `do_bench` says `.cg` loads make a compute-bound 512x32768x8192 GEMM 6% faster; with rotation they make it 3% slower" (full mode: 6.4% and 3.2%) |
| F6 | Instruction cache on MI450 (F3) | MI450 | straight-line kernel; GEMMs | none: `U450:149` says MI355X only | `[MI450: NEEDS UPDATE]` | Placeholder: the MI355X values (4 to 5% from a flush, 6 to 23% really evicted, GEMMs about 1%). Port `mre/icache.py` |

## What clock it ran at (mistakes 5, 6, 7, 9 and 11)

| ID | Claim | GPU | Kernel | Source | Status | Agrees across GPUs? |
|---|---|---|---|---|---|---|
| S1 | A quick 0.5 s + 2 s result of the power-bound GEMM is off by up to 1.4% from cold and 0.9% from a hot GPU, against the run's own late level; a stopping test brings that to 0.34% and 0.15%, at 37 times the GPU time per run (74 s against 2 s) | MI355X | power-bound GEMM | `mres/results/quick_vs_repeatable/summary.md:9-15` | quotable | |
| S2 | The power-bound GEMM's time rises 0.8 to 0.9% over the first 60 s as the GPU heats itself, then stays within about 0.1% | MI355X | power-bound GEMM | `power_clock.md:255-258` | quotable | MI450: within 0.05% only after 136 s (S4) |
| S3 | The clock has a slow cycle of about 33 s on every kernel. It is small (0.06 to 0.21% of a power-bound GEMM's time) but most of the steady-state variance (57 to 72% for the GEMM below the limit) | MI355X | all | `stopping_method.md:113-164`; `power_clock.md:250-254` | quotable | None on MI450 (`U450:128`). Quote the size with the share |
| S4 | From cold, the power-bound GEMM is 0.9% fast from 1 to 10 s and within 0.05% only after 136 s; 0.5 s + 2 s is 2.07% off | MI450 | power-bound GEMM | `U450:117-130`; `g12:long_runs_mi450.md` | quotable | One 900 s run per kernel; repeats open |
| S5 | To within 0.25%: on MI355X, 90 s discarded plus 20 s measured is the cheapest rule over every cold run (worst case); on MI450 one run per kernel is within 0.25% after 20 s plus 10 s | both | power-bound GEMM | `mres/results/existing/summary.md:322-325`; `U450:127`, `U450:130` | quotable, hedged | Not like for like: say "on the runs we have". The MI450 half is `[MI450: NEEDS UPDATE]` until its repeated cold runs exist; the one-run value is the placeholder |
| S6 | Starting state, 2 s discarded + 10 s averaged against each run's late level, power-bound GEMM: from cold -0.62 to -0.78%; queued straight behind 180 s of heating -0.13 to +0.03%; heated then 60 s idle -0.63 to -0.92%. Below the limit, within ±0.39% from any start. From an unknown start, within 1% takes 7.5 s + 15 s; nothing within 30 s reaches 0.5% | MI355X | five types | `mres/results/start_state/summary.md` (33 runs) | quotable | Supports the tuning-sweep recipe: start every candidate from the same state |
| I1 | Zero-filled inputs make the power-bound GEMM 20.3% faster than randn, all through the clock (1,666 to 2,227 MHz), even though it needs 6.5% more cycles. Ones: -19.5%. bf16 randn: -6.0% | MI355X | power-bound GEMM | `mre/results/blog/fills/summary.md` | quotable | Larger on MI450 (I2) |
| I1b | Below the limit, zeros move the GEMM 3.1% (about a sixth of the power-bound effect); the skinny GEMM moves under 0.41% with any fill. In full mode, trig is -0.83%, uniform -0.47%, hpl -0.36% on the power-bound GEMM, and trig -1.25% on the short power-bound GEMM | MI355X | three GEMMs | fills summary, full-mode tables | quotable | The fills run has no read kernel. Max-FLOPs Part 2 recommends `trig_float`: within 0.83% here |
| I2 | Zeros make the power-bound GEMM 33% faster than randn; uniform +-3 is 1.4% slower; weight-like data (0.02 randn) is within 0.8% of randn; below the limit the effect is about a third as large | MI450 | power-bound GEMM | `U450:132-141` | quotable | |
| L1 | A clock cap is not a lock: the power-bound GEMM runs below every cap. At a 1,670 MHz cap (its uncapped clock) it runs at about 1,390 MHz and 18.6 to 18.7% slower in all 3 runs; at 1,700 MHz it is 1.7%, 6.8% and 6.7% slower in 3 runs; at 2,000 MHz, above its own clock, -0.4%. The GEMM below the limit is 15 to 60% slower under the caps | MI355X | two GEMMs | `mre/results/blog/lock/summary.md:18-40` | quotable | Every number names its cap |
| L1b | Under a cap, each 5 s block of a heavy kernel settles at one of two clock levels (about 1,630 or 1,335 MHz at 1,700; 1,595 or 1,315 at 1,670), depending on what ran before. So a time comparison under a cap depends on the levels hit: zeros against randn is -20.3% free, -11.6 to -11.7% at 1,670 (3 runs), +0.0 / -3.8 / -4.0% at 1,700. Cycles hardly move (-0.6 to -1.5% under every cap) | MI355X | power-bound GEMM | blog README, "Clock capping"; `claims_updates.md` (L1, L1b) | quotable | Same conclusion as L2 |
| L2 | A cap does not lock the clock: below the limit it settles 12 to 20% under the cap. randn and zeros need the same cycles within 1 to 2%, but at the power limit zeros are 34% faster; even capped they differ by 9 to 16% | MI450 | power-bound GEMM | `U450:161-176` | quotable | |
| Q1 | The power-bound GEMM reaches 58.0% of peak at the boost clock but 83.7% at the clock it actually runs at (87.9% at its slowest part's clock). Below the limit the two agree within 1 point (19.6 and 20.6%) | MI355X | two GEMMs | `mres/results/roofline_clock/summary.md` | quotable | |
| Q2 | At the power limit the GEMM runs at 1,244 to 1,260 MHz, not 2,400 MHz, so a boost-clock roofline is about 1.9 times too high; it puts a kernel at 96% of what it can reach at about 50% | MI450 | power-bound GEMM | `U450:104-115` | quotable | |
| D1 | With realistic operands (only the main loop's 32 loads deleted; the prologue still fills shared memory with real tiles), the power-bound GEMM is 12.8% faster: 2.3% fewer cycles and a 12.1% higher clock. Below the limit: -8.3% time, -6.5% cycles, +2.0% clock | MI355X | two GEMMs | `mre/results/blog/ablation/summary.md` (`square_*_loop`) | quotable | Matches MI450 (D2) |
| D1s | Stale operands: stale shared memory changes little (-13.5% / -4.0% / +11.0%), stale registers raise the clock further (loop registers stale -19.8% / -4.8% / +18.7%; all stale -27.4% / -7.5% / +27.4%) | MI355X | power-bound GEMM | same | quotable | The "operands must be realistic" point |
| D2 | Removing the loop's loads (with realistic operands) makes the power-bound GEMM 13.5% faster, of which 4.1% is less work and the rest an 11% higher clock; with stale operands the clock rises 23% instead | MI450 | power-bound GEMM | `U450:190-205` | quotable | |

## Idle time and the boost after it

| ID | Claim | GPU | Kernel | Source | Status | Notes |
|---|---|---|---|---|---|---|
| G1 | A repeating pattern of host gaps, each kernel timed from the trace like the back-to-back baseline: the power-bound GEMM is faster at every gap (-8.1 / -9.2 / -7.8 / -4.6% at 10 us / 100 us / 1 ms / 20 ms); the GEMM below the limit -0.1 to +1.7%; the 64 MiB read +1.0 to +9.7%; the skinny GEMM within 0.4% | MI355X | four types | `mre/results/blog/neighbours/summary.md`; `claims_updates.md` (G1) | quotable for the direction; quote G11 for the size | Timed with an event pair around each dispatch, the same blocks read the power-bound GEMM -1.8 to +15.6% and the read +30 to +619%: that is what a per-call timer reports, not the kernel |
| G9 | **The boost on an isolated burst, timed without the trace.** Bursts of 4 power-bound GEMMs, each burst after a GPU-side near-idle gap (a one-workgroup spin), against back to back: 10 us -0.8%, 100 us -5.5%, 1 ms -6.0%, 5 ms -3.8%, 20 ms -3.5%. The GEMM below the limit moves under 0.6% up to 1 ms and is about 1.5% slower after 5 and 20 ms | MI355X | three types | `mre/results/blog/gapspin/summary.md` (`blog_gapspin.py`, 9 Dec, quick mode, 4 rounds); the 5 and 20 ms values corrected with G10 | superseded by G11 (same GPU, each GEMM timed by its own stamps) | Confirms G1's direction without the trace; a burst of 4 gains a little less (3.5 to 6%) than the trace's single dispatches (5 to 9%). The 5 and 20 ms values remove the subtraction's 1.27 to 1.31 us per kernel found in G10 (uncorrected: -4.5% and -4.2%). G9 itself infers the burst by subtracting the spin timed alone, which is what box T10 warns against; the correction uses the bias measured next to a read, not a GEMM. So quote 5 to 20 ms as "3.5 to 4.5%", spanning corrected and uncorrected; at 100 us to 1 ms the spin's bias is under 0.1% of the burst. To remove the subtraction, re-time with each program's own stamps, as G10 does |
| G10 | **The read is not faster after a long gap; the subtraction was wrong.** Timed by its own stamps (each program's start and end on the 100 MHz clock), a 64 MiB read in a burst after a gap of 1 to 20 ms is within +0.4 to +0.6% of back to back: the first read of a burst about 2% slower, the rest unchanged, the same with bursts of 8 and with non-temporal loads. E2's -11% came from subtracting the spin timed alone: spin after spin costs 5.1 to 6.9 us more per dispatch at 5 and 20 ms than the same spin between reads (0.4 us at 1 ms) | MI355X | 64 MiB read | `mre/results/blog/readgap/summary.md` (`blog_readgap.py`, 9 Dec) | quotable | Resolves E6. Every memory read still fetched its full 64 MiB from memory in E2 |
| G11 | **The boost on an isolated burst, each GEMM timed by its own stamps** (no subtraction, no host, no trace). Bursts of 4 power-bound GEMMs after a GPU-side near-idle gap, against back to back, on the GPU of G9 (95:00.0) and on a second GPU (85:00.0): 10 us -0.8 / -1.0%, 100 us -5.6 / -6.2%, 1 ms -8.0 / -8.2%, 5 ms -4.4 / -3.4%, 20 ms -3.9 / -3.1% (95% intervals 0.2 to 1.1%). Every GEMM of a burst gains about equally. The GEMM below the limit: within 0.2% up to 1 ms, 1.2 to 1.7% slower after 5 and 20 ms | MI355X | power-bound GEMM; GEMM below the limit | `mre/results/blog/gemmgap_gpu95/summary.md` and `mre/results/blog/gemmgap/summary.md` (`blog_gemmgap.py`, 9 Dec, quick mode, 4 rounds of 5 s after 120 s) | quotable | Write "5.5 to 8% after 100 us to 1 ms, 3 to 4.5% after 5 to 20 ms". The stamps cost nothing: the patched and unpatched kernels take the same time by events (184.7 / 184.4 us). The own time excludes the 3.1 to 3.7 us hand-off between dispatches. Against G9 on the same GPU: the uncorrected subtraction was closer at 5 and 20 ms than the G10 correction (which came from reads), and the subtraction read the 1 ms boost low (-6.0 against -8.0%). The two GPUs differ by up to 1% at the same gap (larger at 100 us and 1 ms on 85:00.0, smaller at 5 and 20 ms), so quote ranges over both |
| T10 | **Timing a kernel by subtraction can invent a speed-up.** Inferring the read's time from (burst plus gap) minus (gap timed alone) made it look 11% faster after long gaps; timed directly it was unchanged. The neighbour's cost depends on what it sits next to | MI355X | 64 MiB read | G10 | quotable | A Part 1 example of "time the kernel itself" |
| G2 | After a pause in a sustained run, the power-bound GEMM's throughput over the next 0 to 5 ms and 5 to 20 ms: 5 ms pause -7.4% and -5.7%; 10 ms -13.9% and -8.6%; 60 s idle -26.0% and -11.2% | MI355X | power-bound GEMM | `mre/results/stop/power_limit/summary.md:9-34` | quotable | Throughput; -26% is about +35% in time |
| G6 | **MI355X boosts too, briefly.** After a 1 ms pause the first replay (4 dispatches) is 7 to 10% faster; after 2 ms or more the boost lasts one replay, then the clock is pulled below its steady level for about 20 ms | MI355X | power-bound GEMM | `power_clock.md:177-186` | quotable | Explains G1: an isolated kernel after a gap gets the boost; a sustained run pays the dip after it |
| G3 | With 100 us gaps the power-bound GEMM runs 15% faster (clock 1,920 against 1,255 MHz), after subtracting the spin kernel that makes the gap | MI450 | power-bound GEMM | `U450:60-70` | quotable | |
| G4 | After a pause, the power-bound GEMM's speed-up over its first 20 ms (against the previous run's last 0.2 s): 5 ms pause +6.1 to +6.6%; 10 ms +12.7 to +14.3%; 20 ms +18.1 to +19.2%. From cold: -20.2% time over the first 20 ms, with the limit first reached at about 24 ms | MI450 | power-bound GEMM | `g12:mres/results/long/boost_short/summary.md:8-20`; `g12:mres/results/long/boost/summary.md:7` | quotable | |
| G7 | **Placing a power-bound kernel after a light phase, MI450.** From a hot steady state, 1 s bursts of the power-bound GEMM each follow D ms of filler; the first 20 ms of each burst get back this fraction of the cold-start boost (-20.2%): after 20 ms of idle 0.83, of light work 0.82, of a GEMM below the power limit 0.77; after 200 ms 0.89, 0.89 and 0.82; after only 1 to 2 ms, 0.04 to 0.17 | MI450 | power-bound GEMM | `g12:mres/results/long/boost_filler/summary.md` (`boost_filler.py`, 960 bursts, 2 passes) | quotable as fractions | Derived: 0.83 x 20.2% is about 17% faster for 20 ms. The table's limiter onset for the below-limit filler (1 to 2 ms) has to be read against its text before it is quoted |
| G8 | **The same placement on MI355X costs.** 50 ms of a 600, 900 or 1,200 W load before the power-bound GEMM: the first replay is 7 to 9% faster (173.5 to 176.4 us against 189.6 with no gap), then the next 0 to 5 ms have 11.7%, 4.6% and 2.7% less throughput, and 5 to 20 ms 7.5%, 3.3% and 0.2% less. What predicts the dip is the mean power over the last 10 ms, not the clock | MI355X | power-bound GEMM | `mre/results/stop/power_limit/summary.md`, "Gaps filled with a light load"; `power_clock.md:188-217` | quotable | With G7: the measured contrast behind the boost section |
| G5 | **The contrast, matched:** after a 5 ms pause, the next 20 ms run about 6% faster on MI450 and about 6% slower on MI355X (throughput). Both start with a boost; on MI355X it lasts one replay, on MI450 about 20 ms | both | power-bound GEMM | G2, G4, G6 | quotable | The basis of the boost section. Whether kernel placement can exploit the MI450 boost is an open question |

## How repeatable, and what changes the number (mistakes 4 and 10)

| ID | Claim | GPU | Kernel | Source | Status | Notes |
|---|---|---|---|---|---|---|
| RP1 | **Our method repeats.** MI355X power-bound GEMM: between runs from cold, hot and hot-then-idle starts, SD 0.083% (9 runs); between processes on one GPU, a range of 0.19% (8 GPUs, 2 processes each). MI450: from cold, our rule lands a median 0.17% from its own hot result; between processes, SD 0.05% on power-bound shapes | both | power-bound GEMM | `mres/results/start_state/summary.md` (Phi); `mre/results/blog/parts/summary.md`; `U450:310`, `U450:334-342` | quotable | The opening of the closing section |
| A1 | Same GPU, same memory, re-measured minutes apart: within 0.08 to 0.09% (SD); MI450 0.03 to 0.05% | both | GEMMs | `cache_rotating_buffers.md:97-110`; `g12:long_runs_mi450.md:380-385` | quotable | |
| A2 | Same GPU, same data, new allocation: sets of identical data run up to 1.65% apart (SD 0.41%) on a 128 x 128-tile GEMM; an 8-set ring averages this to about 0.2% | MI355X | GEMM (4096 x 4096 x 7168) | `cache_rotating_buffers.md:44-48`, `:97-110` | quotable | |
| A3 | MI450: rings of 8 sets differ by 0.15% (GEMM below the limit), not at all on the power-bound GEMM; a 64 MiB read from one buffer 1.1% between rings, 0.3% with separate allocations | MI450 | GEMMs; read | `g12:long_runs_mi450.md:50-60`, `:372-399` | quotable | |
| X1 | Across all 8 GPUs of one node, measured at the same time: power-bound GEMM 2.20% (185.09 to 189.21 us; clock 1,621 to 1,682 MHz), GEMM below the limit 1.11%, skinny GEMM 0.67%, 64 MiB read 0.59%; within one GPU 0.19 to 0.33% | MI355X | four types | `mre/results/blog/parts/summary.md` (8 Dec) | quotable | The slowest GPU is also the hottest (73.6 C against 62 to 69 C); same VBIOS and power cap |
| X1b | Measured with `do_bench`, one process per GPU, the power-bound GEMM spreads 4.22% across the same 8 GPUs | MI355X | power-bound GEMM | same | quotable | |
| X2 | Across the 4 GPUs of one node: 1.5% (power-bound GEMM), 3.6% (GEMM below the limit), 0.9% (read) | MI450 | three types | `U450:178-189` | quotable | The below-limit GEMM spreads most here |
| N1 | **The curve ball.** Next to other kernels the power-bound GEMM changes completely: next to a light kernel (50% of the time) -9.0% (clock 1,694 to 2,163 MHz), next to a read -6.5%, next to another power-bound GEMM +0.1%. The 64 MiB read moves under 0.84% with any neighbour | MI355X | power-bound GEMM; read | `mre/results/blog/neighbours/summary.md` | quotable | |
| N2 | The power-bound GEMM is 3.7% faster straight after a short read; the GEMM below the limit is 2.8% slower straight after the power-bound GEMM | MI450 | two GEMMs | `U450:90-102` | quotable | |
| M1 | **In a real model the GPU is rarely where the isolated benchmark puts it.** Qwen3-30B-A3B on MI355X (vLLM): decode runs at 2,336 to 2,387 MHz with the power limit active 0 to 1.6% of the time; prefill at 1,793 to 2,310 MHz and 14 to 76%; a training proxy at 2,203 to 2,232 MHz and 21 to 35%. The power-bound GEMM alone, back to back, runs at about 1,660 to 1,750 MHz with the limit active 96 to 100% of the time | MI355X | whole model; power-bound GEMM | `llm_power/README.md` (results tables); X1, Q1 | quotable as an observation | Different stack (vLLM 0.32.1.dev0, ROCm 10.2). We did not time the same GEMM inside the model: say so |
| Z1 | The same kernel timed in two sweeps differed by more than the runs' combined 95% intervals in 77% of 728 pairs | MI450 | many | `U450:400`; `g12:limits_of_statistics_mi450.md` | quotable | Kept out of the post's main text (author's decision) |
| Z2 | A sigma measured within a minute calls 14 to 18% of identical memory-bound pairs "changed", where 5% is expected | MI355X | memory-bound | `mres/results/quick_vs_repeatable/summary.md` | quotable | Kept out of the main text |
| Z3 | The spread between processes shrinks as the ring gets more separately allocated copies: 1.4% (5 runs, 3 whole sets), 0.34% (8 or more sets), 0.19% (per-tensor rings of at least 32 copies) | MI355X | power-bound GEMM | `claims_updates.md` (Z3) | quotable | `HANDOVER.md:210`'s "17%" is the run-to-run spread of per-launch events on short kernels, not a GPU-to-GPU number |
| Z4 | Back to back, our rule repeats to 0.05 to 0.22%; `do_bench` and aiter's two harnesses spread 6 to 10 times more on the v8 shapes | MI450 | GEMMs | `U450:320-352` | quotable | |

## The cumulative ladder (outline B; also usable as a figure in A or C)

`mre/blog_ladder.py`, 9 Dec: each step keeps every fix before it; one process per kernel, step and repeat (3),
each started from a GPU cooled until its temperature stopped falling. Times against step 4. Source:
`mre/results/blog/ladder/summary.md`, `fig_ladder.png`. All quotable.

| ID | Step | Power-bound GEMM | 64 MiB read | 1 MiB read | Notes |
|---|---|---|---|---|---|
| LD0 | 0 naive: plain loop, an event pair per kernel, one set of zero-filled buffers, 10 + 100 launches from idle | -27.5% (135.6 us, clock 2,130 MHz) | +61.6% (SD 12% between runs) | +699% (SD 18%) | Fresh `torch.empty` memory was 100% zeros in every run, so in a fresh process a naive benchmark that never fills its inputs times zeros; memory reused from PyTorch's caching allocator holds leftover data instead, so write "may be timing zeros". The first timed kernel: 139.1 / 46.7 / 40.0 us |
| LD1 | 1 graph replay, same buffers | -29.0% | -10.2% | -14.9% | The host is gone; warm, zero data remain |
| LD2 | 2 cold data (rotating ring, still zeros) | -19.8% | -0.6% | -0.1% | The reads are now at their settled time |
| LD3 | 3 random data | +4.3% (195.1 us, 1,477 MHz) | +0.2% | -0.1% | Slower than settled: a short measurement straight after idle catches the clock's dip (G2) |
| LD4 | 4 settled: warm-up to the stopping test, 8 blocks of 5 s | 187.05 us | 11.78 us | 2.25 us | |
| LD5 | 5 repeat: step 4 over 3 fresh processes on one named GPU | range 0.02% | 0.34% | 1.26% | Against step 0's range of 2.3 / 23 / 31% |

The power-bound GEMM's ladder is not monotonic: steps 0 to 2 read 20 to 29% fast, mostly because of the
zero-filled data (I1), and step 3 reads 4% slow from the post-idle dip. This is the honesty paragraph's
point in numbers.

## Recipes

| ID | Claim | GPU | Source | Status | Notes |
|---|---|---|---|---|---|
| W1 | MI355X quick recipe: graph replay of at least 4 ms, one event pair around about 1 s, 50 ms warm-up; within 0.33% of the best values on four kernels | MI355X | `HANDOVER.md:92-94`; `mre/results/recipe/` | quotable | |
| W2 | MI355X repeatable recipe: stop when two windows agree within 0.25% (10 s windows, 33 s at the power limit) | MI355X | `stopping_method.md:18-22` | quotable | |
| W3 | MI450 rule: max(8, ceil(384 MiB / D) + 1) buffer sets of randn data, one 384 MiB read, graphs of at least 4 ms back to back, discard 20 s, report 5 s; short variant 10 s + 2 s | MI450 | `U450:205-213` | quotable | Direction check `[MI450: NEEDS UPDATE]` (placeholder: assumed to rank a small improvement correctly). Its Mermaid charts must be redrawn as images if ported |
| W4 | Cost: our rule takes 25 s per measurement against 0.05 to 5 s for `do_bench` and aiter's harnesses | MI450 | `U450:370` | quotable | |

## Other findings that may be used

| ID | Claim | GPU | Source | Status |
|---|---|---|---|---|
| O1 | Any process that opens the GPU driver (`amd-smi`, a new torch process) pauses running work: about 0.75 ms on every busy GPU of the node on MI355X, up to 0.4 ms on MI450 | both | `amd_smi_l2_clear_issue.md`; `U450:399`; [rocm-systems#17073](https://github.com/ROCm/rocm-systems/issues/17073) | quotable |
| O2 | The torch profiler loses kernel records on the MI450 node unless `HSA_ENABLE_INTERRUPT=0` is set | MI450 | `U450:401` | quotable |

## The effect matrix (the recap figure)

The biggest effect of each mistake, by kernel type, on MI355X (MI450 in brackets where measured). Signed
in time: negative reads fast. "~0" means within 1%. Each row is measured against its own reference,
named in the row label.

**Heat map: signed time errors**

| Mistake (against what) | Launch-bound | Memory-bound (read / skinny GEMM) | GEMM below the limit | Power-bound GEMM | Rows |
|---|---|---|---|---|---|
| 1 Same buffers every time (against a rotating ring) | - | -9.9% / -23 to -34% (read -29.6%) | -9.4% (-3.4%) | -5.3% (-0.6%) | R1, R1a, R2 |
| 2 A plain loop, or timing each call (against graph replay) | 1 MiB read +246% (+512%) | 64 MiB read +23 to +26% timed per call | ~0 for kernels of 12 us or longer (MI450) | ~0 for kernels of 12 us or longer (MI450) | T1, T6, F1b |
| 3 Counter collection (tool's time against an uninstrumented run) | - | read +3.7 to +4.0% | ~0 (~0) | -8.6 to -10.3% (-15 to -16%) | P1, P1b, P2 |
| 6 Too short a run from cold, 0.5 s + 2 s (worst error against the run's own late level, unsigned) | - | read 1.15% | 0.23% | 1.4% (2.07%) | S1, S4 |
| 7 Zero-filled inputs (against random normal) | - | skinny GEMM under 0.41% | -3.1% (MI450: about a third of the power-bound effect) | -20.3% (-33%) | I1, I1b, I2 |
| 8 A flush that writes (against the reference) | - | skinny GEMM +21.3% | (+3.6%, MI450 flush read) | -1.6% (-0.4%) | F1a, F2 |
| 9 Capping the clock at 1,670 MHz (against uncapped) | - | read +6% | +15 to +60% over the caps | +18.6% (at a 2,000 MHz cap: -0.4%) | L1, L2 |
| 11 Stripping instructions (against the full kernel; time / cycles) | - | - | -8.3% / -6.5% | -12.8% / -2.3% (-13.5% / -4.1%) | D1, D2 |

MI450 1 MiB read: 9.67 / 1.58 = 6.12 times, so +512%.

**Not in the heat map:**
- **Idle gaps** (mistake 2's other half) have their own section and figure (G1 to G6).
- **Neighbours** (mistake 4) and **another GPU** (mistake 10) are the closing section's material (N1, N2,
  M1, X1, X2).
- **The roofline** (mistake 5) is percent of peak, not a time error: 58.0% against 83.7% (Q1, Q2).

The pattern the figure has to show: the same mistake changes sign and size with the kernel type, and the
power-bound GEMM is hit by the most mistakes.

## Checks a person or a script can run

Each rule's check names a public tool and a pass threshold. Flags marked "confirm" are to be checked
against the current tool versions before the draft.

| ID | Rule it checks | How | Pass |
|---|---|---|---|
| K1 | Time the GPU, not the host | Time an empty kernel with the same harness | within 10% of the back-to-back dispatch floor (1.55 us on MI355X, 1.24 us on MI450). Confirmed: 1.56 us in graph replay; 9.3 us in a plain loop, which fails the check (E3) |
| K2 | Cold data | **Not with public counters (E3):** on MI355X every rocprofv3 memory-traffic counter (`FETCH_SIZE`, `TCC_EA0_RDREQ_DRAM_sum`, ...) reads exactly the kernel's bytes on a cold ring and on a warm set alike, because it counts what leaves the L2 and counter collection resets the caches. Use the timing check instead: time against a ring with twice the copies (K3), or against a deliberately warm run, which should be measurably faster for memory-bound kernels | the cold result does not move with more copies, and differs from the warm run |
| K3 | Enough copies | Double the number of copies and time again | the result moves less than 0.5% |
| K4 | Report the clock | `amd-smi metric -g <gpu> --clock --power` at a few points of a long run (per-XCD clocks and socket power; about 0.26 s per call), or `amd-smi monitor -p -u -w <seconds>`; never from inside a short timed region, because each call opens the driver and pauses every GPU of the node (E3: polling once a second stretched the longest replay from 353 to 585 us per dispatch, the mean by 0.04%) | the clock is reported with the time; two versions compared at clocks more than 1% apart are also compared in cycles |
| K5 | Tools don't change the run | Total wall time of the timed region with and without the tool | within 1% |
| K6 | Know the idle time | In a kernel-trace run of the same harness, compare the sum of kernel durations with the wall time of the region | the idle share is reported, and matches what you meant to measure (near 0 for back to back, or the workload's own pattern). E3: graph replays under 1%; a plain loop of a 1 MiB read 86% (T9) |
| K7 | Long enough | Two consecutive measurement windows | agree within the accuracy target (0.25% for a reference number) |
| K8 | Same GPU | Record the GPU's PCI address with every result | both versions on the same address |

## Still to run

Done since the outlines were first written (8 and 9 Dec): X1 on all 8 GPUs, Z3 reconciled, S6, G1
re-timed from the trace, H6 / H7 / F1a to F1c and I1b in full mode, D1 with realistic operands, R1 on the
power-bound GEMM, L1 and L1b repeated.

The boost-placement test is not missing: it exists on both GPUs (G7, G8).

### MI355X plan

| # | Run | Needed by | Priority | Est. GPU time |
|---|---|---|---|---|
| E1 | **The tools sweep:** graph replay, `do_bench`, `do_bench_cudagraph`, `do_bench_proton`, an event pair around every kernel, one pair around a plain loop, `rocprofv3 --kernel-trace`, on four kernels | Figure 1 and the Part 1 tools table in A, B and C | done, quick and full (H8 to H10, T8) | |
| E2 | **The boost on an isolated kernel, timed without the trace** (spin-kernel gaps) | the boost section | done (G9 by subtraction; re-timed by the GEMMs' own stamps, G11) | |
| E3 | **The public tools behind K1 to K8** | the checks | done (K1, K2, K4, K6, T9) | |
| E4 | **The cumulative ladder:** steps 0 to 5, each on top of the previous one, three kernels, one process per step from a cooled GPU, 3 repeats | B; a figure option for A and C | done (LD0 to LD5) | |
| E5 | The skinny GEMM's neighbour blocks without trace | only if quoted | nice to have | about 10 min |
| E6 | The 64 MiB read after 5 to 20 ms GPU-side gaps: real or the method? | the boost section; Part 1 | done (G10, T10): the method | |

### Deferred MI450 (placeholders in the outlines, tagged `[MI450: NEEDS UPDATE]`)

| # | Item | Placeholder until then |
|---|---|---|
| M450-1 | Copy the MI450 raw replays and firmware samples (`results/long/single/gemm_pb_r0`, `results/long/boost/`, `results/long/boost_short/`) for the warm-up and boost figures | the existing summary figure `g12:mres/results/report_figs/warmup.png` and the `boost_short` tables |
| M450-2 | Writing flush (F5) | dropped: MI355X only (F1a) |
| M450-3 | Instruction cache (F6) | the MI355X values |
| M450-4 | Translation cache (F4) | the allocation effect |
| M450-5 | Thread trace over a dispatch range (P2) | "within about 1%, as on MI355X" |
| M450-6 | Repeated 900 s cold runs (S5) | the one-run value |
| M450-7 | The rule's direction check (W3) | assumed to rank a small improvement correctly |

Not runs, but blocking: the MI450 product name, the upgraded gfx950 tutorial benchmarks (Try it and the
checks), and legal review of the performance claims.

## Figures that already exist

- **MI355X**
  - `progress_update_figures/`: 02 timing methods, 03 to 09 loop against graph and the floors, 10 warm
    cache, 11 rotating sets, 12 dirty writes, 13 set placement, 14 instruction cache.
  - `mre/results/blog/{dobench,fills,neighbours,ablation,warm,lock,parts}/`
  - `mre/results/blog/tools/fig_tools_full.png` (Figure 1, full mode; `fig_tools.png` is the superseded
    quick version), `mre/results/blog/ladder/fig_ladder.png`, `mre/results/blog/gapspin/fig_*.png`
  - `mres/results/quick_vs_repeatable/budget.png`, `mres/results/roofline_clock/roofline_clock.png`,
    `mres/results/start_state/ss_traces.png`
  - `mre/results/stop/power_limit/gap_*.png`, `fill_zoom.png`, `history.png` (the gap after idle)
- **MI450** (`g12:mres/results/`)
  - `report_figs/`: `gaps.png`, `warmup.png`, `input_data.png`, `ablation_split.png`, `cold_shift.png`,
    `rule_matrix.png`; `repeatability.png` would need redrawing with only the harnesses listed under "Conventions"
  - `l2_gap/fig1_l2_gap_cold.png`, `sessions/figs/parts.png`, `sessions_gpu2/figs/lockdemo_gemm_pb.png`

All are working figures: they use code names and hardware terms in labels and captions, and need
redrawing for the post (reader names, no hardware units).
