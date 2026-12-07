# Kernel timing study: where it stands and how to continue

## Goal and status

The goal, set by an internal issue: one standard way to measure kernel time on AMD GPUs. The way
to get there is to make each known timing mistake on purpose, measure how much it moves the
number, and explain why. The results go into a ROCm blog post, with the gfx950 tutorial
benchmarks as its worked example.

The issue text and its starting material (a pitfalls page, an MI355X graph-replay harness study
and notes on another GPU) contain internal information. They are kept outside git, in
`private/` (gitignored): `issue.md`, `kernel_timing_pitfalls.html`,
`graph_replay_harness_study.html`, `gemm1_optimization_notes.html`. Copy that folder by hand to a
new machine. Never commit it, and cite only public sources in anything committed or published.

| Mistake (numbering of `issue.md`) | State | Where |
|---|---|---|
| 1 No rotating buffer | Done: the sizing rule, measured and checked | [`cache_rotating_buffers.md`](cache_rotating_buffers.md) |
| 2 Eager launches instead of graph replay, 3 Profiling while timing | Done: the method, graph overhead, launcher overhead, the recipe as a helper | [`kernel_timing.md`](kernel_timing.md), [`timing_notes.md`](timing_notes.md), [`experiments_todo.md`](experiments_todo.md) |
| 4 Kernel taken out of a model without its clock | Measured on Qwen3 inference and training; the same kernel next to low-power, memory and power-bound neighbours and after host gaps (blog sweep, first pass) | [`llm_power/README.md`](llm_power/README.md), [`mre/results/blog/neighbours/`](mre/results/blog/neighbours/summary.md) |
| 6 Timing before steady state | The transition out of idle measured (warm-up 50 ms); when to stop timing answered (the window test); quick against repeatable recipes compared; the start-state experiment (cold, hot0, hot60) running | [`power_clock.md`](power_clock.md), [`stopping_method.md`](stopping_method.md), [`mres/results/quick_vs_repeatable/`](mres/results/quick_vs_repeatable/summary.md) |
| 3 Profiling while timing | Blog sweep, first pass: trace, `--pmc` with 1 and 8 counters, ATT over 10 dispatches, against the recipe | [`mre/results/blog/profiler/`](mre/results/blog/profiler/summary.md) |
| 5 Roofline at the boost clock | Percent of peak at the boost, mean and slowest-XCD clock, from the recorded 300 s runs | [`mres/results/roofline_clock/`](mres/results/roofline_clock/summary.md) |
| 7 Input data | Blog sweep, first pass: six fills and bf16 on four kernels | [`mre/results/blog/fills/`](mre/results/blog/fills/summary.md) |
| 8 Flushing caches the wrong way | do_bench as shipped (write flush), with a read flush, with none, and do_bench_cudagraph, against the recipe | [`mre/results/blog/dobench/`](mre/results/blog/dobench/summary.md) |
| 9 Locking the clock | MI350X: `pad_lock.py`. MI355X: free-running mode done; capped modes set by hand (`blog_lock.py --label`) | [`mre/results/blog/lock/`](mre/results/blog/lock/summary.md) |
| 10 Part-to-part spread | 4 of 8 GPUs (`stop_consistency.py`); `blog_parts.py` ready for all 8 when the node is free | [`mre/results/stop/consistency/`](mre/results/stop/consistency/summary.md) |
| 11 Deleting instructions | Blog sweep, first pass: v9 with the global loads, the LDS reads or both deleted from its AMDGCN; time, clock and cycles | [`mre/results/blog/ablation/`](mre/results/blog/ablation/summary.md) |

The blog sweep's index, with what each first-pass number needs before it is quoted: [`mre/results/blog/README.md`](mre/results/blog/README.md).

The investigation is split into three parts, one document each:
1. **How to time:** [`kernel_timing.md`](kernel_timing.md) (methods, launch overhead, graphs and
   their overhead, the trace floor, the method).
2. **Cache and memory:** [`cache_rotating_buffers.md`](cache_rotating_buffers.md) (rotating
   buffers, dirty lines from initialization, padding, memory initialization, TLB and
   instruction-cache effects).
3. **Power and clock:** [`power_clock.md`](power_clock.md) (the transition out of idle, warm-up,
   the long-run steady state).

[`timing.md`](timing.md) is the first, combined write-up; the documents above supersede it.

## Environment

- **Machine and GPU:** `smci355-ccs-aus-m01-29`, 8x MI355X (gfx950), 1,400 W socket limit, idle about
  290 W. HIP numbers devices differently from `rocm-smi`: HIP 4 is `0000:f5:00.0` (rocm-smi
  GPU 7). The scripts ask HIP for the PCI address (`pm_sampler.bdf_of_current_device`).
- **Software for `mre/`:**
  - ROCm 7.14 (HIP 7.14.60850), torch 2.13.0+rocm7.14.0
  - rocprofv3 1.3.2, from the ROCm SDK wheel in `/opt/venv`
  - Triton built from `~/repos/triton`, commit `bbe38e5742` (`gfx950-tutorial-v3.1-141`)
- **MI350X machine (the later checks, `mre/results/mi350x/`, `mre/results/pad_lock/`):** 8x MI350X,
  1,000 W limit, compute clock 500 to 2,200 MHz, memory clock 1,900 MHz. Physical GPUs 6 and 7
  were used: amd-smi 6 is HIP 6 (`0000:e6:00.0`), amd-smi 7 is HIP 4 (`0000:f6:00.0`).
  torch 2.14.0+rocm10.1.0, rocprofv3 1.4.1, Triton from `~/repos/triton` at `441eb1c63b`, AITER at
  `2273f00f72`. Only `python3` is on the path; `$HOME` is `/root`, so git needs
  `-c safe.directory='*'`. The disk is nearly full: avoid large traces.
- **Software for `llm_power/`:** a different stack: vLLM 0.32.1.dev0, ROCm 10.2, torch 2.14 (see
  its README).
- **AITER:** the skinny GEMM and the tile runs load AITER's
  `aiter/ops/triton/_gluon_kernels/gfx950/gemm/basic/gemm_a16w16.py` by path. The repo is at
  `$AITER_REPO`, default `~/repos/aiter`; it was at commit `2273f00f72`.
- **roctx:** `rocprofv3 --selected-regions` needs `librocprofiler-sdk-roctx.so`.
  `timing_common.rotating.roctx_path()` finds it: `$ROT_ROCTX`, then the SDK wheel, then
  `/opt/rocm/lib`.
- **How to run:** run everything from `mre/` with `HIP_VISIBLE_DEVICES=<gpu>`. Check that the GPU
  is idle first (`amd-smi process`): another user's job ruined one sweep.
- **Not committed:**
  - Raw data (`.npz`, `.csv`, `.jsonl`, logs, traces): the scripts write it again.
  - `mre/timing_common/_gen/`: regenerated on import.
  - `mre/timing_common/perfetto_proto/`, used only by `pftrace_gaps.py`. To regenerate it, take
    `protos/perfetto/trace/perfetto_trace.proto` from the Perfetto repository and run
    `protoc --python_out=. perfetto_trace.proto` in that directory (protobuf 7.35 was used).

## Results so far

- **Timing methods** ([`kernel_timing.md`](kernel_timing.md)):
  - Five methods give 150.6 to 155.3 us for one 1 GiB read; events around each kernel read high
    and add a 10 us gap after every kernel.
  - The method: a graph replay with one event pair around it. For the 1 GiB read it agrees with
    the plain loop within the spread between processes; it gives the real back-to-back time down
    to the 1.55 us dispatch.
  - The rocprofv3 trace reads max(real time, about 4.2 us) back to back, and is within 1.4%
    above that.
  - Each graph replay costs 2.4 us (1 MiB read) to 3.3 us (empty kernel) on the GPU: graphs of at
    least 4 ms of work (`mre/graph_size.py`).
- **Power and clock** ([`power_clock.md`](power_clock.md)):
  - After idle: a one-time cost around the first dispatch, growing with the idle gap (10 to
    20 us after 100 ms for the shorter reads, 23 to 48 us after 5 s); then, for any kernel that
    depends on the clock, a ramp while the clock dips: a 64 MiB read (not power-bound) runs 1 to 2%
    slow from 2 to 10 ms, the power-bound GEMM up to 35% slow for about 20 ms. The 1 GiB read (at
    89% of HBM peak) has no ramp. Warm up 50 ms, for every kernel (`mre/idle_ramp.py`).
  - The recipe, `timing_common.graph_time` (warm-up 50 ms, graphs of 4 ms, about 1 s in one event
    pair), is within 0.33% of the best values on four kernels (`mre/recipe_check.py`).
- **Steady state and methods over 5 minutes** ([`timing_notes.md`](timing_notes.md),
  `mre/results/long_run_repeats/`): 5 methods x 5 rounds on the 4096 x 4096 x 8192 GEMM.
  - No method differs significantly from another (graph with events, trace, eager loop with one
    pair or sparse events: within 0.6%, p >= 0.05; eager against graph +0.11% after 10 rounds).
  - Power reaches 1,400 W in about 50 ms; time rises 0.75% over the first 60 to 100 s, then is
    flat.
  - The 1.4% spread between runs follows the slowest compute die's clock (XCD 3, r = -0.99). It is
    fixed for the life of a process (`mre/results/rot_ab/`).
  - Repeated blocks behind the blocking kernel idle the GPU every block: not for sustained runs.
- **Rotating buffers** ([`cache_rotating_buffers.md`](cache_rotating_buffers.md)):
  - Rule: N = ceil(L/D) + 1 sets is what the worst order needs; use ceil(L/D) + 2 for D < L to
    cover the cases found once "cold" was judged against the plateau (small D, a few GEMM shapes,
    the 256 x 128 tile), and 2 sets for D >= L. Rotate every tensor (bias, scales, workspace);
    D counts outputs too; L = 256 MiB. The 2x-LLC rule is wrong at both ends.
  - `.cg` loads (`nt sc0`) are hit-evict in the Infinity Cache and hit-stream/miss-stream in L2.
    Their residue (about 21 MiB on MI355X) is L2 lines left by the default-hint initialization,
    which `.cg` misses never evict; the earlier `--pmc` check could not see it.
  - The padding cost scales with tile size: 128x128 makes twice the TCP accesses per FLOP of
    256x256, runs near the TCP's in-flight limit (TA stalled by TCP 7.6x as much), and a
    stride change pushes it over. A contiguous K = 8192 + pad costs the same per K as the padded
    stride (`pad_counters.py`, `pad_lock.py --contig`).
  - Writes: about half go to HBM promptly; the other half stay dirty, even through 1 s of idle,
    and the next 224 to 256 MiB of traffic pays for them (16 launches of a 16 MiB read on MI355X,
    14 on MI350X). A single 256 MiB read before timing removes them; 512 MiB adds nothing.
  - Padding the row stride (the 512-byte guidance) does not help AITER's kernel. 128 x 128 is 2.1%
    slower padded by 128 elements on MI350X (7.6% on MI355X, older method), 21% with a 64-byte
    pad; the L2 channels are balanced either way, so the cause is open (ATT next). The ratio is
    the same with clocks capped or in determinism mode, but capping makes everything 11 to 16%
    slower: do not lock clocks.
  - The hot v9 GEMM is 5.0% (MI355X) and 4.6% (MI350X) faster than cold, through power.

## How the measurement works

- `timing_common/rotating.py`, `measure()`:
  - The dispatch sequence (one period of sets) is captured as a graph of at least 128 dispatches.
  - It is warmed up untraced, then the measured replays are queued back to back with one event
    pair around all of them.
  - rocprofv3 traces the first replays of that window through roctx
    `roctxProfilerResume`/`Pause` and `--selected-regions`.
  - `launch_traced()` reruns the calling script under rocprofv3 and attaches per-dispatch
    statistics (median, p10, p90, median per position in the period) to each row.
- **Cold check:** `timing_common/pm_sampler.py` reads the firmware metrics table every 1 ms.
  - HBM bytes per dispatch / D (from `DramBandwidthAcc`, which counts reads and writes) is the
    test: about 1 means cold.
  - The firmware has no cache counters. To separate L2 from the Infinity Cache, use rocprofv3
    `--pmc`:
    - `TCC_HIT`/`TCC_MISS`
    - `TCC_EA0_RDREQ_*`: bytes leaving L2
    - `TCC_EA0_RDREQ_LEVEL / TCC_EA0_RDREQ`: read latency, about 1,850 cycles when the Infinity
      Cache serves and about 2,300 from HBM
- **Cache hints:** `timing_common/hinted.py` patches copies of the two GEMMs so that `LOAD_CACHE`
  and `STORE_CACHE` are parameters. `rot_isa.py` checks the bits in the ISA.

## How to rerun

From `mre/`:

| Experiment | Command | Time | Output |
|---|---|---|---|
| Opening figure, four methods | `python opening.py --n 1000` (also `--mib 1`, `--kernel empty\|gemm64\|gemm256`, `--launch blocked\|graph`) | about 1 min each | `results/opening/` |
| Power, L2 checks for it | `python open_checks.py` | about 1 min | `results/opening/checks/` |
| Read sweep over sizes | `python size_sweep.py --n 1000` | about 25 min | `results/opening/sweep_n1000/` |
| Experiment 1, stage 1 | see [`mre/README.md`](mre/README.md) (`e1_run.py`, `s1_gates.py`, `s1_run.py`) | 1 to 15 min | `results/e1/`, `results/s1/` |
| Rotating-buffer study, every job | `python rot_jobs.py --gpus 0,1,2,3,4,5,6,7` (`--only read,copy,gemm_k,gemm_mn,pmc,init`) | about 35 min on 8 GPUs | `results/rotating/<group>/` |
| Its figures and tables | `python rot_plot.py ring\|gemm\|pmc\|init results/rotating/<dir>` | seconds | `*.png`, `summary.md` |
| Hint bits in the ISA | `python rot_isa.py` | about 10 s | `results/rotating/isa.json` |
| Four tiles, 1,000 iterations | `python tiles_1000.py` (`--plot` redraws) | about 2 min | `results/tiles_1000/` |
| 5 minutes, three methods | `python long_run.py` (`--methods`, `--seconds`, `--plot`) | about 17 min | `results/long_run/` |
| 5 methods x 5 rounds x 5 min | `python long_run.py --out results/long_run_repeats --repeats 5` | about 2.5 h | `results/long_run_repeats/` |
| Same memory, 3 against 4 sets | `python long_run.py --out results/rot_ab --methods rot_ab --repeats 6` | about 1 h | `results/rot_ab/` |
| Tiles x sets x stride padding | `python tiles_pad.py` | about 15 min | `results/tiles_pad/` |
| `.cg` check | `python rot_cg_check.py` | about 15 min | `results/rotating/cg_check/` |
| Padding, graph timing, any clock mode | `python3 pad_lock.py --label <mode>` (`--tiles`, `--pads`, `--summary`) | about 10 min | `results/pad_lock/` |
| Per-channel L2 traffic | `python3 pad_channels.py` | about 2 min | `results/mi350x/pad_channels/` |
| `.cg` hit-evict probe | `python3 cg_probe.py` | about 2 min | `results/mi350x/cg_probe/` |
| Dirty fraction after writes | `python3 write_dirty.py` | about 3 min | `results/mi350x/write_dirty/` |
| Initialization and dirty lines | `python rot_init.py ...` (see `cache_rotating_buffers.md`, "Reproducing") | about 5 min each | `results/rotating/init`, `init2` |
| Trace accuracy, 36 to 60 MiB | see `kernel_timing.md`, step 9b | about 10 min | `results/opening/*mib_n1000_graph_gridfit/` |
| Graph-replay overhead | `python graph_size.py` (`--replot`) | about 15 min | `results/graph_size/` |
| Coming out of idle | `python idle_ramp.py` (`--replot`, `--kernels`) | about 35 min | `results/idle_ramp/` |
| The recipe against the best values | `python recipe_check.py --warmup-ms 50 --min-graph-ms 4` | about 1 min | `results/recipe/` |
| Instruction cache: flush against code copies | `python icache.py` (`--plot` redraws); see `icache.md` | about 25 min | `results/icache/` |
| Does `--pmc` reset the caches | `python pmc_reset_check.py` | about 1 min | `results/pmc_reset/` |
| TLB: 1 to 128 GiB of rotation | `python tlb.py`, then `python tlb.py --pmc --only 0,5`; see `tlb.md` | about 20 min, 136 GiB free | `results/tlb/` |
| LLM power by phase | see [`llm_power/README.md`](llm_power/README.md) | 1 to 7 min each | `llm_power/results/` |
| Blog sweep: input fills | `python3 blog_fills.py` (`--groups`, `--full`, `--summary`) | about 18 min | `results/blog/fills/` |
| Blog sweep: deleting instructions | `python3 blog_ablation.py` | about 5 min | `results/blog/ablation/` |
| Blog sweep: do_bench and flushes | `python3 blog_dobench.py` | about 15 min | `results/blog/dobench/` |
| Blog sweep: neighbours and host gaps | `python3 blog_neighbours.py` (under rocprofv3 itself) | about 30 min | `results/blog/neighbours/` |
| Blog sweep: profiler while timing | `python3 blog_profiler.py` (one process per method) | about 40 min | `results/blog/profiler/` |
| Blog sweep: clock caps, set by hand | `python3 blog_lock.py --label <mode>` | about 6 min per mode | `results/blog/lock/` |
| Blog sweep: all 8 GPUs | `python3 blog_parts.py --gpus 0,1,2,3,4,5,6,7` | about 20 min, whole node | `results/blog/parts/` |
| Blog sweep: roofline, quick against repeatable (CPU) | `python3 mres/roofline_clock.py`, `python3 mres/quick_vs_repeatable.py` | seconds | `mres/results/` |

## Gotchas met so far

- **The sampler under rocprofv3:** a process run under rocprofv3 passes `LD_PRELOAD` and the
  tool libraries to its children. The sampler would then start too slowly and miss its stop
  signal. `PmSampler` now starts it with those variables removed.
- **Stdlib shadowing:** a stray `/tmp/bisect.py` shadowed the standard library for anything run
  from `/tmp`.
- **`rocprofv3 --pmc`** serializes the dispatches: use it only for counts, never for time. It
  also resets the instruction cache and L2 before every counted dispatch, so its hit rates show
  each dispatch starting cold, whatever ran before (`mre/pmc_reset_check.py`). Translations are
  kept.
- **`--pmc` hides L2 residue between dispatches** for the same reason: a result like "every byte
  leaves L2" under `--pmc` says nothing about an uninstrumented run.
- **MI350X firmware metrics table is version 0x15;** its layout matches 0x14, and
  `pm_sampler.py` accepts both.
- **roctx on the MI350X stack** is `librocprofiler-sdk-roctx.so.1` in
  `/usr/local/lib/python3*/dist-packages/_rocm_sdk_devel/lib`; `roctx_path()` looks there.
- **Trace durations of queued dispatches** start at the previous dispatch's end, so they include
  the gap. Compare their mean (not the median) with event time / dispatches.
- **Graph capture runs nothing,** but `rotating.capture(prewarm=True)` runs each launcher once
  first. Use `prewarm=False` when the cache state matters (`rot_init.py`).
- **Different GPUs differ by up to 17%.** Compare points measured on the same GPU in one job.
- **The queue behind the blocking kernel holds about 16K packets,** and a replay of n kernels
  takes n + 1. A full queue blocks the host before it releases the blocker, which then times out.
- **rocprofv3 and the first dispatches after idle:** it inflates the delay after the first dispatch
  about tenfold (64 MiB read: 150 to 460 us against 10 to 48 us without it), even with the region
  started before the idle gap, and shows none of it for the 1 GiB read. Do not read the first
  dispatches after idle from a traced run; its ramp after the first ms agrees with event pairs.

## Open questions

- Why the rotation sweep showed the hot v9 square GEMM 1 to 2% slower, when 5-minute runs show
  it 5.0% faster (power moves from HBM to the compute dies; `mre/results/v9_hot/`).
- Why about half the written bytes reach HBM promptly and half stay dirty (the Infinity Cache's
  write policy?).
- Confirm directly that the `.cg` residue is L2 (an L2-clearing read between dispatches).
- Why the 128 x 128 tile depends on the row stride by 2 to 21%. Partly answered
  (`PADDING_TODO.md`, item 5): the cost is extra cycles of TCP back-pressure on TA. Only the 16 KiB
  stride spreads each load instruction evenly over the TCP tag RAMs (an external tag-RAM model), but
  the gather probe finds 3-4 of 8 lines on one tag RAM costs nothing, so this is not the cause. L2 channel concentration inside an instruction costs a load-bound read up to 32%. The
  ranking of the other strides is still open.
- Which limiter lowers the clock about 25 MHz for "slow" warm-C allocations (equal cycles, less PPT
  residency; the firmware's limiter-residency fields read 0). Rotation removes the effect.
- Why the MI350X hit curve is a sawtooth at large D with a fractional number of sets.
- Why the slowest compute die settles 1.4% differently from one process to the next.
- Why the first dispatch after a host copy is slow (1.2 to 1.6x): a memory read removes most of
  it, arithmetic only part. It is not a clock (compute, fabric and memory clocks are all steady;
  `results/rotating/init3`).
- Why 4 sets is 0.2% slower than 3 on the same memory, with the same HBM traffic.
- What the one-time 20 to 30 us after 100 ms or more of idle is: it falls between the first two
  dispatches, outside the kernel (`results/idle_ramp/summary.md`, stamps table).
- Why the clock overshoots to about 1,250 MHz about 5 ms into a power-bound run after idle, before
  settling at about 1,650 MHz.
- Why a replay boundary keeps a 32 MiB read in the Infinity Cache (`timing_notes.md`).

## Next steps

1. **When to stop timing:** the long-run power tests (the GEMM's 0.75% rise over 60 to 100 s).
2. **The remaining mistakes** from `issue.md` (5, 7 to 11), each as its own experiment with the
   same instruments, timed with `timing_common.graph_time`.
3. The slow first dispatch after a host copy and the one-time cost after idle: the tests listed
   in [`experiments_todo.md`](experiments_todo.md), "To investigate".
