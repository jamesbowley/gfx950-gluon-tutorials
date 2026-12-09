---
name: MI355X blog experiments
overview: "Mark MI450 items that are still to come as placeholders flagged for update, record that the boost-placement experiment already exists on both GPUs, and run the remaining MI355X experiments for the kernel-timing post: the tools sweep for Figure 1, the boost on an isolated kernel timed without the trace, and a check of the public tools. The ladder run is conditional on choosing outline B."
todos:
  - id: mi450-placeholders
    content: "Tag deferred MI450 items as [MI450: NEEDS UPDATE] placeholders in the inventory and outlines A, B, C; split Still to run into MI355X plan and Deferred MI450"
    status: completed
  - id: placement-rows
    content: Add G7 (MI450 boost_filler) and G8 (MI355X light-load fills) to the inventory, mark item 7 done, update the boost section in A, B, C
    status: completed
  - id: e1-script
    content: Write mre/blog_tools.py (7 methods x 4 kernels, add the 1 MiB read kernel) and run the do_bench_proton smoke test
    status: completed
  - id: e1-quick
    content: Run E1 in quick mode and write results/blog/tools/summary.md and fig_tools.png
    status: completed
  - id: e2-gapspin
    content: Write and run mre/blog_gapspin.py (spin-kernel gaps of 10 us to 20 ms, gemm_pb, gemm_lp, read64)
    status: completed
  - id: e3-checks
    content: Check amd-smi metric flags and rate, the rocprofv3 memory-bytes counter, the empty-kernel floor and the trace idle share; write results/blog/checks/summary.md
    status: completed
  - id: e1-full
    content: Run E1 in full mode (one process per method, 3 repeats)
    status: completed
  - id: update-docs
    content: Update the inventory, outlines and comparison from E1 to E3, then run a fresh-context review of the changed rows
    status: completed
  - id: e4-ladder
    content: "Only if outline B is chosen: write and run mre/blog_ladder.py (steps 0 to 5, 3 kernels, 3 repeats)"
    status: completed
isProject: false
---

# Missing MI355X experiments for the kernel-timing post

## 1. MI450: placeholders marked for update (markdown only)

I'm reading "filler results" as placeholder values: MI450 results that don't exist yet get a stand-in, tagged so they can't be mistaken for measurements.

- **The tag:** `[MI450: NEEDS UPDATE]`, used in [claims_inventory.md](docs/blog/drafts/kernel-timing/outlines/claims_inventory.md) and in the outlines [A](docs/blog/drafts/kernel-timing/outlines/A_hidden_variables.md), [B](docs/blog/drafts/kernel-timing/outlines/B_ladder.md) and [C](docs/blog/drafts/kernel-timing/outlines/C_catalogue.md).
- **Items that get a placeholder:**
  - F5, the writing flush;
  - F6, the instruction cache;
  - F4, the translation cache;
  - the thread trace over a dispatch range (in P2);
  - the MI450 half of S5, the repeated cold runs;
  - the direction check of the MI450 rule (W3);
  - the MI450 curves in the warm-up and boost figures. These use the existing summary figures (`g12:mres/results/report_figs/warmup.png` and the `boost_short` tables) until the raw data is copied.
- **The inventory's "Still to run" splits in two:**
  - the MI355X plan below;
  - "Deferred MI450", every item above, with its placeholder.

## 2. The boost-placement test already exists on both GPUs

- **MI450, `g12:mres/boost_filler.py`** (summary in `g12:mres/results/long/boost_filler/summary.md`):
  - From a hot steady state, the run repeats a filler of D ms followed by a 1 s burst of the power-bound GEMM.
  - It reports how much of the cold-start boost (-20.2%) each burst gets back.
  - After 20 ms of idle the burst gets back 0.83 of it; after light work, 0.82; after a GEMM below the power limit, 0.77.
  - After only 1 to 2 ms of filler it gets back 0.04 to 0.17.
- **MI355X, the "gaps filled with a light load" table** in `mre/results/stop/power_limit/summary.md`:
  - 50 ms of a 600, 900 or 1,200 W load before the probe, for comparison with idle gaps of the same length.
  - The next 0 to 5 ms are 11.7%, 4.6% and 2.7% slower. There is no boost.
- **Inventory changes:**
  - new rows G7 (the MI450 fillers) and G8 (the MI355X fills);
  - "Still to run" item 7 marked done;
  - in the outlines' boost section, the open question becomes a measured contrast plus an open question about scheduling. On MI450, placing a power-bound kernel after a light phase gets back most of the boost; on MI355X it costs.
  - The MI450 limiter-onset column for the below-limit filler (1 to 2 ms) needs reading against its text before it is quoted.

## 3. MI355X experiments

Order of the runs, one GPU, idle checked with `amd-smi process` first:

```mermaid
flowchart LR
    smoke["E1 smoke: do_bench_proton on HIP"] --> e1q["E1 tools sweep, quick"]
    e1q --> e2["E2 boost without the trace"]
    e2 --> e3["E3 public-tool checks"]
    e3 --> e1f["E1 tools sweep, full"]
    e1f --> e4["E4 ladder, only if outline B"]
```

### E1: the tools sweep (Figure 1, the tools table, H7, H8, T3)

**The script:** new `mre/blog_tools.py`. It reuses `blog_common` (paired blocks, warm-up to the stopping test, firmware recording) and the do_bench plumbing of [mre/blog_dobench.py](projects/benchmarking/mre/blog_dobench.py) (`flush_as`, `kernel_cond`).

**Kernels:**
- `gemm_pb` (power-bound GEMM);
- `skinny64` (memory-bound GEMM);
- `read64` (memory-bound read);
- a new launch-bound 1 MiB read, added to `stop_common.KERNELS` through `timing_common.kernels.make_read(1 MiB)`.

**Methods, each used the way it ships.** Every method except `graph` uses one set of inputs.
- `graph`: our reference. A per-tensor rotating ring, graphs of at least 4 ms, one event per replay.
- `dobench`: `triton.testing.do_bench`, with its writing flush.
- `cudagraph`: `triton.testing.do_bench_cudagraph`.
- `dobench_proton`: `triton.testing.do_bench_proton`, with its writing flush, times taken from Proton.
- `events_each`: a plain loop with an event pair around every kernel.
- `events_loop`: a plain loop with one event pair around N kernels.
- `trace`: a plain loop, with times from `rocprofv3 --kernel-trace`. Its region is opened only for this method's blocks, as `blog_neighbours.py` does with `bc.Tracer`.

**What is recorded per method:**
- the time per kernel;
- the whole-run time;
- clock, power and temperature from the firmware sampler.

The gap between the per-kernel time and the whole-run time is what generalizes T3 to all four kernels.

**Processes:**
- `trace` needs its own process under rocprofv3.
- `dobench_proton` runs in a process without rocprofv3, so the two profilers can't conflict.
- In quick mode, the other methods share one process in paired blocks.

**Steps:**
- **Smoke test (about 2 min):** check that `do_bench_proton` returns a plausible value for `gemm_pb` and `read64` on HIP, next to `do_bench`. If it fails, the figure goes ahead with six methods and the failure is noted.
- **Quick mode:** about 40 min, 4 rounds of 5 s blocks.
- **Full mode:** about 2 h, one process per method, 3 repeats, each warmed up to the stopping test, compared with Welch's t.

**Outputs, in `mre/results/blog/tools/`:**
- `summary.md`;
- `fig_tools.png`: for each kernel, every method's time as a percentage of the median of all methods, with the spread on each panel;
- the raw data, kept as for the other sweeps.

**Updates:** inventory rows H7 and H8, new rows T8 (per-kernel against whole-run time, by kernel) and T9 (the spread by kernel), and the Figure 1 description in A and C.

### E2: the boost on an isolated kernel, timed without the trace (removes T7's caveat from G1)

**The script:** new `mre/blog_gapspin.py`. It uses the MI450 method (`U450:67`): GPU-side gaps instead of host gaps, so neither the host nor the trace is involved.
- One graph alternates the target with a spin kernel on one workgroup (`stop_floor`'s, which draws next to no power).
- The spin lasts 10 us, 100 us, 1 ms, 5 ms or 20 ms.
- One event pair goes around each replay.
- The target's time is the time per pair minus the spin's own time, measured alone in its own graph.

**Kernels:** `gemm_pb`, `gemm_lp` and `read64`, the targets of G1.

**Protocol:** quick mode, paired blocks against back to back, with firmware clocks per block. About 25 min.

**Reading the results:**
- If `gemm_pb` comes out 5 to 9% faster at short gaps, G1's trace numbers stand, and the caveat drops.
- If not, the boost section quotes E2 instead of G1.

**Updates:** G1, T7, and the boost section's "isolated kernel" bullet in A, B and C.

### E3: check the public tools behind K1 to K8 (about 20 min of GPU, mostly checks)

- **K4:** which `amd-smi metric` flags report the clock and power, and how fast they can sample, compared with our internal 1 ms sampler on one `gemm_pb` run.
- **K2:** which rocprofv3 counter gives bytes read from memory per kernel on gfx950. Check its ratio to the bytes the kernel must move on `read64` (expected about 0.99). The counter name goes in the inventory only, not the post.
- **K1:** time an empty kernel with the harness; it should come out at about 1.55 us.
- **K6:** compute the idle share of the region from a kernel-trace run.
- **Output:** a short `mre/results/blog/checks/summary.md`, and the K table updated with confirmed flags and thresholds.

### E4: the cumulative ladder, only if outline B is chosen (1 to 2 h)

**The script:** new `mre/blog_ladder.py`.
- **Steps:** 0 to 5 as in B, each built on the previous one.
- **Kernels:** `gemm_pb`, `read64` and the 1 MiB read.
- **Runs:** one process per step from a cooled GPU, 3 repeats.
- **Needs first:** the decision on step 0's input data, `torch.randn` or `torch.empty`.
- **If A or C is chosen,** E4 is skipped.

### Optional

- **E5:** re-run the skinny GEMM's neighbour blocks that had no trace (about 10 min), only if the closing section quotes them.

## 4. After the runs

- Update [claims_inventory.md](docs/blog/drafts/kernel-timing/outlines/claims_inventory.md) from each new `summary.md`: rows, status, the effect matrix and "Still to run".
- Update the affected bullets in A, B and C and the counts in [comparison.md](docs/blog/drafts/kernel-timing/outlines/comparison.md).
- Launch a fresh-context reviewer on the changed rows only.

**GPU time:**
- E1 quick, E2 and E3: about 1.5 h.
- E1 full: about 2 h more.
- E4: 1 to 2 h, only for B.