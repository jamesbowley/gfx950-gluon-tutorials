# Kernel timing study: where it stands and how to continue

## Goal and status

[`issue.md`](issue.md) sets the goal: one standard way to measure kernel time on AMD GPUs. The way
to get there is to make each known timing mistake on purpose, measure how much it moves the
number, and explain why. The results go into a ROCm blog post, with the gfx950 tutorial
benchmarks as its worked example. The issue's starting material is in this directory:
[`kernel_timing_pitfalls.html`](kernel_timing_pitfalls.html) (prior art for every mistake),
[`graph_replay_harness_study.html`](graph_replay_harness_study.html) (MI355X harness study) and
[`gemm1_optimization_notes.html`](gemm1_optimization_notes.html) (MI450 notes).

| Mistake (numbering of `issue.md`) | State | Where |
|---|---|---|
| 1 No rotating buffer | Done: the sizing rule, measured | [`timing.md`](timing.md), "How big the rotating buffer has to be" |
| 2 Eager launches instead of graph replay, 3 Profiling while timing | Stage 1 done (five methods, floors, overheads) | [`timing.md`](timing.md) first half, [`mre/README.md`](mre/README.md) |
| 4 Kernel taken out of a model without its clock | Measured on Qwen3 inference and training | [`llm_power/README.md`](llm_power/README.md) |
| 6 Timing before steady state | First 5-minute run (below); a repeated run is planned | this file |
| 5, 7 to 11 | Not started | |

## Environment

- **Machine and GPU:** `smci355-ccs-aus-m01-29`, 8x MI355X (gfx950), 1,400 W socket limit, idle about
  290 W. HIP numbers devices differently from `rocm-smi`: HIP 4 is `0000:f5:00.0` (rocm-smi
  GPU 7). The scripts ask HIP for the PCI address (`pm_sampler.bdf_of_current_device`).
- **Software for `mre/`:**
  - ROCm 7.14 (HIP 7.14.60850), torch 2.13.0+rocm7.14.0
  - rocprofv3 1.3.2, from the ROCm SDK wheel in `/opt/venv`
  - Triton built from `~/repos/triton`, commit `bbe38e5742` (`gfx950-tutorial-v3.1-141`)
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

- **Timing methods** ([`timing.md`](timing.md)):
  - Five methods give 6.93 to 7.16 TB/s for one 1 GiB read.
  - Events add gaps between kernels, about 9.6 us per pair.
  - rocprofv3 alone adds no overhead to long kernels, but folds the inter-kernel gap into a queued
    kernel's duration.
  - Every method has a floor (1.7 us is a dispatch).
  - Default for kernel time: events around a graph of at least 64 to 128 dispatches.
- **Rotating buffers** ([`timing.md`](timing.md), [`mre/results/rotating/`](mre/results/rotating)):
  - Rule: N = ceil(L/D) + 1 sets, with L = 256 MiB (Infinity Cache) and D counting outputs too.
  - It is what the worst access order needs, and no kernel needed more. The 2x-LLC rule
    (512 MB) adds nothing.
  - The Infinity Cache thrashes like LRU (a sharp step).
  - `.cg`/`.cs` loads mostly bypass it, and writes reach HBM even when hot.
  - Initializing the sets on the GPU leaves residue for one period, which can make the first
    dispatches faster or slower. A 512 MiB read flush, or warming up for one period, removes it.
- **Tiles, 1,000 iterations** ([figure](mre/results/tiles_1000/tiles_1000.png),
  [summary](mre/results/tiles_1000/summary.json)): 4096x4096x8192 fp16, AITER kernel, same
  seeded inputs.
  - With 3 rotating sets: 256x256 at 185.7 us (1,480 TFLOPS), 256x128 at 220.0, 128x256 at
    226.1, 128x128 at 241.8.
  - With one set reused, each tile is 5 to 11% faster. The smaller the tile, the more it gains.
  - The first 20 to 50 ms of every run are 10 to 30% slow while the limiter brings the clock
    from 2.4 GHz to about 1.7 GHz.
- **5 minutes, 256x256** ([full run](mre/results/long_run/long_run.png),
  [first 10 s](mre/results/long_run/long_run_first10s.png),
  [summary](mre/results/long_run/summary.json)):
  - Power reaches 1,400 W in about 50 ms. Time then drifts up 0.5 to 1% over the first 1 to 2
    minutes (board warming) and is flat after that.
  - Repeated blocks behind the blocking kernel idle the GPU for about 60 ms every block (power
    drops to about 320 W), so that method does not measure the sustained state.
  - Graph with events read 188.4 us and the rocprofv3 trace 186.8 us. The trace number was a
    median, the events a mean, and there was one process per method, so this 0.85% is not yet
    separated from noise.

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
| LLM power by phase | see [`llm_power/README.md`](llm_power/README.md) | 1 to 7 min each | `llm_power/results/` |

## Gotchas met so far

- **The sampler under rocprofv3:** a process run under rocprofv3 passes `LD_PRELOAD` and the
  tool libraries to its children. The sampler would then start too slowly and miss its stop
  signal. `PmSampler` now starts it with those variables removed.
- **Stdlib shadowing:** a stray `/tmp/bisect.py` shadowed the standard library for anything run
  from `/tmp`.
- **`rocprofv3 --pmc`** serializes the dispatches: use it only for counts, never for time.
- **Trace durations of queued dispatches** start at the previous dispatch's end, so they include
  the gap. Compare their mean (not the median) with event time / dispatches.
- **Graph capture runs nothing,** but `rotating.capture(prewarm=True)` runs each launcher once
  first. Use `prewarm=False` when the cache state matters (`rot_init.py`).
- **Different GPUs differ by up to 17%.** Compare points measured on the same GPU in one job.

## Open questions

- Why the hot v9 square GEMM (4096x4096, K = 4096 to 8192) is 1 to 2% slower than cold at a
  higher clock. AITER's kernel was faster hot in the tile runs, but that was mostly the start-up
  window, so the two are not comparable yet.
- Why D = 32 MiB needed r = 10 rather than 9 in the worst order. L2 (4 MiB per XCD) may add
  capacity.
- Why 50 to 70% of the written bytes reach HBM in a hot run (the Infinity Cache's write policy?).
- Whether graph against rocprofv3 (0.85%) is a real difference.
- The first dispatch after a host-to-device copy is up to 1.6x slower.

## Next steps

1. **Planned rerun.** One GPU, 5 rounds, methods in shuffled order each round, 5 minutes each,
   30 s idle before each run, means everywhere:
   - graph with events (an event pair per replay plus one outer pair)
   - graph under the rocprofv3 trace
   - eager loop with one event pair after the first 500 launches
   - eager loop with an event every 1,000 launches
   - graph with events on 4 sets instead of 3

   Then compare each method difference with the run-to-run spread (Welch's t). About 2.5 hours.
2. **Rerun the tile runs at 1, 3 and 4 sets.** At 3 sets, 256x128 read HBM/D = 0.95, and 4
   sets should show whether it is fully cold. Also time them after a warm-up, not only the first
   1,000 dispatches.
3. **The remaining mistakes** from `issue.md` (5, 7 to 11), each as its own experiment with the
   same instruments.
