# Kernel timing MREs, Stage 1: how to measure kernel time

MI355X (gfx950), HIP device 4 = `0000:f5:00.0`, 1,400 W limit, torch 2.13 / ROCm 7.14,
Triton 3.9.0 from `~/repos/triton`, rocprofv3 1.3.2. All kernels are Triton/Gluon.

## Layout

| File | What it does |
|---|---|
| `timing_common/kernels.py` | Kernel set: `read` (streaming loads + sum), `read_st` (same + per-workgroup `s_memrealtime` stamps), skinny GEMM (AITER `_gemm_a16w16_compute_bound_kernel`, M=64, N=65536, tile 64x256, 256 workgroups, loaded from `~/repos/aiter` by path), square GEMM (tutorial v9, 4096x4096xK), `empty` (1 workgroup), `null`/`nullw` twins (same grid, warps and LDS as read/skinny/square, no work; `nullw` writes one line per workgroup) |
| `timing_common/blocker.py` | Blocking kernel: spins on a pinned host flag (volatile loads) with an iteration cap |
| `timing_common/pm_sampler.py` | 1 ms power/clock/busy/DRAM bandwidth from `pm_metrics` (MetricsTable_t v0x14), in its own process |
| `timing_common/trace.py` | rocprofv3 kernel-trace CSV reader |
| `e1_loop_timing.py`, `e1_run.py`, `e1_plot.py` | Experiment 1: N dispatches in a plain loop, inputs reused, events vs trace, over time |
| `e1_queue_depth.py` | How much work fits behind the blocking kernel |
| `s1_gates.py` | Power-cap / bandwidth / cold check per kernel and size (graph replay + 1 ms sampler) |
| `s1_methods.py`, `s1_run.py`, `s1_analyze.py` | Stage 1: all five methods + cross-checks on the same kernel, overhead analysis |
| `timing_common/rotating.py`, `timing_common/hinted.py` | Rotating-buffer study: graph timing under `rocprofv3 --kernel-trace` with one event pair around the measured replays and the PM sampler; GEMM copies with load/store cache hints as parameters |
| `rot_read.py`, `rot_gemm.py`, `rot_init.py`, `rot_pmc.py`, `rot_isa.py`, `rot_jobs.py`, `rot_plot.py` | Rotating-buffer study (`../timing.md`, "How big the rotating buffer has to be"): ring read/copy/write and GEMM sweeps, initialization residue, L2 counters, ISA check, multi-GPU job queue, figures |
| `icache.py` | Instruction cache (`../icache.md`): warm, dummy, `s_icache_inv` flush and rotating code copies (`kernels.copies`) for the straight-line kernel (`kernels.make_straight`) and the two GEMMs |
| `pmc_reset_check.py` | Whether `rocprofv3 --pmc` keeps instruction cache and L2 state between counted dispatches (it does not) |
| `tlb.py` | TLB (`../tlb.md`): the same kernel over 1 to 128 GiB of rotation, data cold, plus UTCL1 counters |

Run from this directory with `HIP_VISIBLE_DEVICES=<gpu>`:

```bash
python e1_run.py --out results/e1/run1 && python e1_plot.py results/e1/run1     # ~15 min
python s1_gates.py --out results/s1_gates                                       # ~1 min
python s1_run.py --out results/s1/run1 && python s1_analyze.py results/s1/run1  # ~10 min
```

## Opening figure: one 1 GiB read, four ways to time it (`results/opening/`)

`opening.py` is self-contained (kernel, the four timings, trace parsing, figure); its only
parameter is the number of iterations:

```bash
python opening.py --n 1000                                  # -> results/opening/n1000/opening.{png,csv}
python open_checks.py --out results/opening/checks          # separate runs: power, L2 counters
```

The kernel is a streaming read with non-temporal loads (`cache_modifier=".cg"`, `buffer_load_dwordx4
sc0 nt`), 16 programs per CU, 4 warps, 2 x 2048-element loads per step. `read_bw_sweep.py`
(`results/read_bw/`) found the load hint worth ~0.9 TB/s (6.2 -> 7.2 TB/s, 77 -> 90% of peak);
unrolling, block size, warps and occupancy changed little. `torch.sum` reaches 5.47 TB/s.

![opening](results/opening/n1000/opening.png)
![opening summary](results/opening/n1000/opening_summary.png)

`python opening.py --n 1000 --replot` redraws both figures from the saved runs.

| Method | Mean time | Bandwidth | GPU time of the 1000-iteration loop |
|---|---|---|---|
| events around each kernel | 152.6 us | 7.04 TB/s | 158.1 ms |
| events around each kernel, under rocprofv3 | 154.9 us | 6.93 TB/s | 160.2 ms |
| rocprofv3 kernel trace, with events | 150.1 us | 7.15 TB/s | 160.2 ms |
| rocprofv3 kernel trace, no events | 152.0 us | 7.07 TB/s | 152.0 ms |
| one event pair around the loop | 152.2 us | 7.06 TB/s | 152.2 ms |

Five numbers for the same kernel, 6.93 to 7.15 TB/s (3.2%). The loop times show the overhead
each method adds: per-iteration events lengthen the run by 6 ms (4%), events under the trace by
8 ms; the trace alone adds none. The trace with events reports the fastest kernel inside the
slowest run.

Why this kernel (checked in separate runs, `results/opening/checks/checks.json`):
- Cold, from HBM, without rotating buffers: L2 hit rate 0.08%, and L2 requests from memory
  exactly the kernel's bytes per dispatch (8,388,608 x 128 B = 1.00001 x 1 GiB, `--pmc`); the
  firmware's HBM bandwidth (7.06 TB/s) matches bytes / time. At 4x the MALL, reading it in
  order evicts each line before it is reused.
- Not power-bound: 1,152 W against the 1,400 W limit, power limiter active in 0% of the 1 ms
  windows, GFX clock 2.36 GHz (slowest XCD 2.33 GHz).
- The earlier default-load version (6.2 TB/s) is in `results/opening/run1` and
  `results/opening/checks_plain_read`.

## Experiment 1: events vs rocprofv3 in a plain loop (motivation)

N=1000 dispatches, inputs allocated once and reused (no rotation, no flush), 2 s idle first.
Configurations: A events per iteration, B events per iteration under `rocprofv3 --kernel-trace`,
C trace only, D one event pair around the whole loop (nothing per iteration, no trace); each
blocked and unblocked; 3 processes each. Results: `results/e1/run1/` (`summary.csv`, figures).

In the timelines, blocked and unblocked share axes per row; the y range comes from the last 90%
of each run (start-up points beyond it are triangles on the edge); lines are rolling medians.
The vertical lines are D's end of run (solid: same blocking setting, dashed: the other one) and
the dotted line is D's total / N.

![square GEMM over time](results/e1/run1/timeline_square.png)
![read over time](results/e1/run1/timeline_read.png)
![each method relative to D](results/e1/run1/blocking_compare.png)

- **D, the loop without per-iteration timers**, us per dispatch (total / N):

  | Kernel | D unblocked | D blocked | trace only, blocked (C) | events, blocked (A) |
  |---|---|---|---|---|
  | read 1 MiB | 9.58 | 2.01 | 4.28 | 6.08 |
  | read 16 MiB | 9.74 | 2.28 | 4.28 | 6.12 |
  | skinny K=256 | 13.54 | 7.04 | 7.08 | 8.84 |
  | read 1 GiB | 173.60 | 173.61 | 172.58 | 174.52 |
  | skinny K=16384 | 388.43 | 388.12 | 387.24 | 389.72 |
  | square K=8192 | 189.48 | 189.39 | 188.74 | 192.04 |

  Short kernels: unblocked, even a bare loop runs at the host's launch rate (about 9.6 us per
  dispatch); blocked, the GPU does a 1 MiB read every 2.0 us. Against that, the trace alone
  doubles the time per dispatch (4.3 us) and an event pair per iteration triples it (6.1 us).
  Long kernels: blocking makes no difference, events per iteration add 0.4-1.4%, and the trace
  duration is about 1 us below D / N because it leaves out the dispatch gap.

- The square GEMM (power-bound) shows the start-up transient in every method: a dip at 3 to
  5 ms after idle, settled by about 20 ms. The same kernel's time moves over the run before any
  measurement question arises.
- Short kernels: unblocked events read 3 to 6x the trace duration (1 MiB read: 12.0 us events
  vs 2.7 us trace). The host enqueues one iteration every 16 us (6.9 us for the launch, about
  3.9 us per event record), the GPU waits, and the start event runs before its kernel exists.
- Long kernels: events and trace agree within 1 to 2%.
- rocprofv3 slows the host loop (16 to 22 us per iteration under the trace vs 14 to 16 without).
- Blocking queue limit: about 16K packets; with an event pair per launch, about 5,400
  iterations (3 packets each), without events 8K to 16K launches.

### What an event costs, and Perfetto traces to look at

`e1_event_flags.py` records events through libamdhip64 with each HIP event flag, queued
behind the blocking kernel (no host in the measurement), and times the loop with one outer pair
(`results/e1/event_flags/`). GPU time per iteration (event, launch, event):

| Kernel | no events | default events | `hipEventDisableSystemFence` | `hipEventReleaseToDevice` | `hipEventDisableTiming` |
|---|---|---|---|---|---|
| empty | 1.70 | 11.26 | 8.26 | 11.25 | 11.25 |
| read 1 MiB | 2.01 | 11.41 | 8.40 | 11.40 | 11.40 |
| skinny K=256 | 7.05 | 14.25 | 11.40 | 14.24 | 14.24 |
| read 1 GiB | 173.72 | 180.59 | 177.64 | 180.58 | 180.53 |

Each event record is its own AQL packet (one extra doorbell ring per event in the HSA trace) and
costs about 4.7 us of GPU time whether or not it records a timestamp. About 1.5 us of that is
the system-scope release fence (`hipEventDisableSystemFence` removes it); the remaining ~3.2 us
is the command processor handling the packet. The event bracket (start to stop) holds one
event's cost plus the kernel's dispatch: 5.96 us for an empty kernel, 4.24 us without the fence.

`results/e1/pftrace/*_results.pftrace` (open in https://ui.perfetto.dev) are
`rocprofv3 --sys-trace` captures (HIP + HSA API on the host thread, kernel dispatches on the GPU
queue) of 200 iterations, with the same data as CSV next to them. The trace slows the host (the
launch period is ~15 us instead of ~7-9 us) and adds ~2 us to short kernels, so compare runs
with each other, not with the untraced tables.

| File | Loop | Kernel | Gap between kernels | GPU span of 200 | Host launch period |
|---|---|---|---|---|---|
| `read1_noevents_unblocked` | no events | 2.76 us | 12.60 us | 3.35 ms | 15.3 us |
| `read1_events_unblocked` | event pair per iteration | 2.76 us | 35.68 us | 8.74 ms | 39.3 us |
| `read1_noevents_blocked` | blocked, no events | 4.16 us | 0 | 0.83 ms | (queued) |
| `read1_onepair_blocked` | blocked, one pair around the loop | 4.24 us | 0 | 0.85 ms | (queued) |
| `read1_events_blocked` | blocked, torch events per iteration | 3.56 us | 9.56 us | 2.63 ms | (queued) |
| `read1_hipevents_default_blocked` | blocked, HIP events, default flags | 3.56 us | 9.56 us | 2.63 ms | (queued) |
| `read1_hipevents_no_system_fence_blocked` | blocked, HIP events, no system fence | 3.56 us | 7.36 us | 2.18 ms | (queued) |
| `read1024_noevents_unblocked` | 1 GiB, no events | 173.14 us | 0 | 34.7 ms | 15.2 us |
| `read1024_events_unblocked` | 1 GiB, event pair per iteration | 172.70 us | 9.92 us | 36.6 ms | 31.6 us |

`e1_trace_gantt.py results/e1/pftrace` draws the host calls and the GPU kernels of a few
steady-state iterations on one time axis (the HIP API trace and the kernel trace share a clock;
a kernel carries the `Correlation_Id` of its `hipModuleLaunchKernel`), and the delay from each
launch call returning to its kernel starting:

![host and GPU, 1 MiB read](results/e1/pftrace/gantt_read1.png)
![host and GPU, 1 GiB read](results/e1/pftrace/gantt_read1024.png)
![launch call to kernel start](results/e1/pftrace/launch_to_start.png)

What to look for: unblocked, each `hipModuleLaunchKernel` takes ~6 us on the host and its kernel
starts ~5 us after the call returns, so a 2.8 us kernel leaves the GPU idle most of the time;
with events, two `hipEventRecordWithFlags` calls sit around each launch. Blocked, the launches
are all queued first (the host track runs ahead of the GPU track by milliseconds) and the
kernels run back to back; with events the event packets appear as 9.6 us gaps between kernel
slices (they are not drawn as GPU slices themselves), 7.4 us without the system fence. For the
1 GiB read the host runs ahead and the only difference events make is the 9.9 us gap.

### The memory fence between consecutive kernels (`e1_fence.py`, `results/e1/fence/`)

HIP gives every kernel dispatch packet the barrier bit (wait for the previous packet) and
acquire and release fences. Their scope is set by `AMD_OPT_FLUSH` (CLR `rocvirtual.cpp` /
`flags.hpp`): default 1 = agent (device) scope, 0 = system scope. The CLR source notes that an
agent-scope acquire "invalidates I, K and L1"; on MI355X the agent has 8 L2s (one per XCD), for
which the LLVM memory model requires an L2 write-back of dirty lines at an agent-scope release.
The command processor performs these before the first wave and after the last, so they are not
inside the kernel's own run time.

A write kernel (leaves its output dirty) and a read kernel, both with per-workgroup timestamps,
same buffer every dispatch. "Idle" = graph time per dispatch minus the in-kernel span, i.e. the
time between kernels with no waves running:

| Size | read, idle (default) | write, idle (default) | read, idle (system scope) | write, idle (system scope) |
|---|---|---|---|---|
| 1 MiB | 1.34 us | 1.14 us | 2.16 us | 2.41 us |
| 4 MiB | 1.25 | 1.66 | 2.09 | 2.62 |
| 8 MiB | 1.21 | 2.02 | 2.06 | 3.00 |
| 16 MiB | 1.15 | 3.07 | 2.08 | 4.14 |
| 32 MiB | 1.13 | 3.38 | 2.07 | 4.43 |
| 256 MiB | 1.08 | 2.99 | 2.18 | 4.06 |

- The read kernel's idle time is constant (~1.1-1.3 us: dispatch plus fences with nothing to
  write back). The write kernel's grows with the dirty data it leaves, up to the 32 MB of L2,
  then levels off: the release writes back dirty L2 lines, about 2 us more here.
- System scope adds ~1 us more per kernel and also slows the kernels themselves (small read:
  0.6 -> 1.6 us back to back), consistent with the L2 being invalidated at each kernel start.
- An isolated dispatch's trace duration includes the release: trace - in-kernel span is 1.0 us
  for a long read and 3.0 us for a long write (default scope). The trace is not optimistic about
  the fence; the in-kernel span is.
- Validity of the in-kernel span: the write kernel's end stamp waits for its stores
  (`s_waitcnt vmcnt(0)`; without it the span misses 0.1-0.5 us of store drain), and the 100 MHz
  counter agrees across the 8 XCDs to ~0.08 us (each XCD's earliest workgroup starts within
  0.08 us of the dispatch's earliest start).

### Why the trace duration falls when events are recorded (`e1_event_fence.py`)

CLR records a default event as its own BARRIER_AND packet with system-scope acquire and release
fences (`submitMarker`: "Submit a barrier with a cache flushes"); with
`hipEventDisableSystemFence` the barrier has no fence. The kernel's own packet keeps its
agent-scope fences either way. 256 MiB stamped kernels, back to back behind the blocking kernel,
under the kernel trace (`results/e1/event_fence/`):

| Kernel, loop | in-kernel span | trace duration | trace - span | trace gap |
|---|---|---|---|---|
| read, no events | 37.00 us | 37.92 us | 0.96 us | 0 |
| read, default events | 36.78 | 37.04 | 0.21 | 9.68 |
| read, events without fence | 36.70 | 36.98 | 0.24 | 7.40 |
| write, no events | 35.24 | 38.20 | 2.97 | 0 |
| write, default events | 35.23 | 37.28 | 2.05 | 9.80 |
| write, events without fence | 35.23 | 37.36 | 2.13 | 7.52 |

The kernels run for the same time in every loop. Write minus read (the kernel's release writing
back its dirty L2 lines) stays at 1.8-2.0 us with or without events, so the kernel's own fence is
not removed. What moves is ~0.75 us at the start: without events, the trace's start timestamp
is the previous kernel's end and the next kernel's dispatch setup counts as its duration; behind
an event packet, that setup is not inside the interval. The HIP/HSA API traces cannot show fence
scopes (they are bits in the packet written to queue memory, not call arguments); they show the
extra packets (one doorbell ring per event) and the event's timing signal (`hsa_amd_signal_create`).

## Stage 1 gates (`results/s1_gates/`)

Back to back in a graph, inputs rotated over >= 1 GiB, 3 s after 1 s warm-up, 1 ms sampler:

| Kernel | Power | PPT active | Clock (mean / slowest XCD) | Bandwidth | DRAM / (bytes/time) |
|---|---|---|---|---|---|
| read 256 MiB to 4 GiB | 1,077-1,094 W | 0% | 2.35-2.38 / 2.32-2.36 GHz | 6.0-6.2 TB/s | 1.00 |
| read 1 MiB / 16 MiB | 419 / 799 W | 0% | 2.40 / 2.32 GHz | 0.43 / 3.7 TB/s | 1.03 / 0.98 |
| skinny K=256 / 1024 | 1,087 / 1,271 W | 3% / 13% | 2.35 / 2.30 GHz | 4.0 / 5.3 TB/s | 0.99 |
| skinny K=4096 / 16384 | 1,340 / 1,347 W | 38% / 36% | 2.37 / 2.38 GHz | 5.65 / 5.67 TB/s | 1.00 |
| square K=2048 / 8192 | 1,398 / 1,401 W | 94% / 100% | 1.77 / 1.66 GHz | 1,244 / 1,484 TFLOPS | 1.00 |

- The read kernel is the clean memory-bound control: well under the cap, clock at 2.35-2.4 GHz,
  and it sets the achievable HBM bandwidth (6.0-6.2 TB/s).
- The skinny GEMM only partly passes: at K >= 4096 it draws about 1,345 W and the power limiter
  is active in about a third of the ticks, yet the effective clock stays at 2.37 GHz and its
  bandwidth is 92% of the read kernel's. HBM traffic alone costs about 800 W above idle, so a
  memory-bound GEMM at full bandwidth sits close to the cap whatever its tile. Treat it as
  memory-bound with a mild power interaction; Stage 2 should check its clock sensitivity.
- The table's `DramBandwidthAcc` (rate / 1024 = GB/s) matches bytes / kernel time within 1%:
  it replaces AGT's HBM read bandwidth for the cold-cache check.
- Short/long sizes for Stage 1: read 1 MiB and skinny K=256 (launch-bound), read 1 GiB and
  skinny K=16384 (long).

## Stage 1: five methods on the same kernels (`results/s1/run1/`)

One process per point runs every method as a block (marker dispatch between blocks, so a
kernel trace can be split); each point runs plain and under `rocprofv3 --kernel-trace`, 3
repeats, inputs rotated over >= 1 GiB. Medians, us per dispatch:

| Kernel | 1 events eager | 3 events blocked | 2 events graph / N | 4 trace eager | 5 trace graph | wall clock | in-kernel span (graph) |
|---|---|---|---|---|---|---|---|
| empty (1 WG) | 9.08 | 6.00 | 1.55 | 1.84 | 3.92 | 23.7 | |
| null twin of skinny (256 WG, 82 KB LDS) | 9.16 | 6.00 | 1.57 | 2.00 | 3.92 | 23.7 | |
| null twin + 1 dirty line per WG | 9.48 | 6.16 | 1.75 | 2.28 | 4.12 | 24.2 | |
| read 1 MiB (stamped) | 14.56 | 6.20 | 2.50 | 3.40 | 4.28 | 25.0 | 1.17 |
| read 16 MiB (stamped) | 13.48 | 6.44 | 4.57 | 5.28 | 4.60 | 26.2 | 3.31 |
| read 1 GiB (stamped) | 175.92 | 175.96 | 174.13 | 173.98 | 173.80 | 195.8 | 172.96 |
| read 256 MiB | 45.48 | 45.48 | 43.67 | 43.68 | 43.36 | 63.2 | |
| skinny K=256 | 13.56 | 12.16 | 10.53 | 10.78 | 10.52 | 32.7 | |
| skinny K=16384 | 389.62 | 390.12 | 387.06 | 388.48 | 387.20 | 408.8 | |

![methods](results/s1/run1/methods.png)
![slope](results/s1/run1/slope.png)

### Overheads, measured without a ground truth

- **Floors (empty and null kernels).** What each method reports for no work:
  events eager 9.1 us (host launch pace), events blocked 6.0 us (the start/stop event packets
  around the kernel), graph 1.55 us per dispatch (the minimum dispatch cost), trace eager
  1.8-2.1 us, trace in a graph 3.9 us, wall clock 24 us. The null twins with the real grids
  and LDS read the same as a 1-workgroup kernel: launch shape does not matter at this level.
  A dirty line per workgroup adds about 0.2 us (the end-of-kernel write-back).
- **Graph size (slope).** T(n) = a + b n over graphs of n dispatches: a = 7.2-7.4 us fixed
  per replay (graph launch + event pair), b = the per-dispatch time. Per-dispatch time is
  within 1% of its asymptote from n of about 64 for short kernels and immediately for long ones.
- **Size fit (read kernel).** t = c + bytes / BW on the two largest sizes gives BW = 6.22 TB/s
  for every method and a fixed cost c of 0.2 us (trace, graph), 0.5 us (graph / N, trace
  eager), 2.3 us (events per launch, blocked or not), 20 us (wall clock). The fit only
  isolates method overhead for a kernel whose time is linear in size: the skinny GEMM's own
  bandwidth rises from 4.4 to 5.6 TB/s between K=4096 and 16384, so its 34 us intercept
  belongs to the kernel, not the timer.
- **Gaps, three ways.** Back-to-back dispatches (graph, or eager when the GPU is the
  bottleneck): the trace reports a gap of exactly 0, while the in-kernel stamps show 0.9-1.3 us
  with no waves running, matching the throughput gap (graph / N minus in-kernel span: 1.22-1.34
  us). So the trace's start timestamp of a queued dispatch is the end of the previous one, and
  the gap is folded into the reported duration. With an event pair between launches the
  trace gap is 9.6-9.9 us.
- **Trace perturbation.** Graph replay time per dispatch under the trace minus without it:
  +2.35 us for the empty kernel, +1.8 us for the 1 MiB read, about 0 from 16 MiB on. In an eager
  loop the trace adds 4-6 us per dispatch for short kernels (it slows the host).
- **Events inside a captured graph** cannot be timed on HIP (`hipErrorInvalidHandle` on
  `elapsed_time`): per-dispatch times inside a graph have to come from the trace or from
  in-kernel stamps.
- **The kernel's own time depends on its launch context.** The 1 MiB read's in-kernel span
  is 1.17 us inside a graph, 1.63 us blocked (event packets between kernels) and 2.3-2.4 us
  eager (idle between kernels). The cause (clock or wake-up after idle, per-dispatch cache
  invalidation) is not identified yet.
- **Run-to-run spread** (3 processes): graph / N and trace within 0.1-1%; events per launch
  up to 17% for short kernels; wall clock 2-15%.

### What each method is for

| Method | Short kernel (< ~20 us) | Long kernel | Use it for |
|---|---|---|---|
| Events per launch, eager | Measures host launch pace (3-6x too long) | +1-2 us (+0.5-1%) | Nothing below ~50 us; acceptable above |
| Events, blocking kernel | Removes the host, still +4-5 us of event packets per launch | Same as eager | Isolated-dispatch timing without the host; queue <= ~5,400 iterations |
| Events around a graph / N | Throughput per dispatch, includes the ~1.2 us hardware gap | Matches trace within 0.2% | **Default**: kernel time in a stream of dispatches; d >= 64 |
| Trace, eager | Duration includes ~2 us of dispatch overhead | Within 0.1% | Per-dispatch distribution and gaps for long kernels |
| Trace, graph | Inflated by the trace's own ~2 us per dispatch; gap folded in | Within 0.1% | Per-dispatch timeline (start-up, outliers) for kernels > ~16 us |
| Wall clock (launch + sync) | +20 us | +20 us | Never for kernel time |
| In-kernel stamps | True execution span and the no-waves gap | Matches | Ground-truth cross-check; needs a kernel change |

Recommendation for the next stages: time with events around a graph of at least 64
dispatches (128 as in the study), report time per dispatch, and use the kernel trace in a
separate run for per-dispatch timelines and gaps. For kernels under about 16 us, say that
graph / N includes the ~1.2 us dispatch gap, and don't use trace durations inside a graph.

## Open items

- Ask Lixun for `graph_bench.py`, `pmfw_sampler.py`/`pmfw.py` and the archived sections 3
  (dispatches per replay) and 8 (instruments) of the harness study, and for AGT access
  (over-current residency, per-limiter clocks, rail voltages are not in `pm_metrics`).
- The skinny GEMM touches the power limiter at K >= 4096; check its clock sensitivity in Stage 2.
- Why the kernel's own span grows after idle (short kernels).
