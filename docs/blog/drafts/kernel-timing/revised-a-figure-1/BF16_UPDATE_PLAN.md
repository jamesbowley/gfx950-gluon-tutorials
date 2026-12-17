# BF16 update for the kernel-timing post

**Status, December 15:** Figures 6–7, Table 6 and their supporting comparisons
now use BF16 on both GPUs. The [handoff](MI455X_BF16.md) identifies an optional
wider-shape control. The other migration items below are a plan.

Use BF16 inputs and output with FP32 accumulation for the GEMM
microbenchmarks. Keep the FP32 reads, empty kernel and other non-GEMM controls.
Do not rescale FP16 timings or relabel historical results. For each FP16 GEMM
result in the [draft](README.md), either obtain BF16 evidence or remove the claim.

## MI455X: what to run besides boost

Figures 1–5 and 8 are MI355X experiments. There is **no MI455X Figure 3 run**
to do. [The separate handoff](MI455X_BF16.md) covers cold starts, pauses and
recovery for Figures 6–7, their supporting plots and Table 6. The extra MI455X work below is for the
supporting comparisons in the text and tables.

**Recommended first booking:** one idle GPU for the preflight, profiling,
input data and neighbors (jobs 1–3). Budget 31 min 20 s of scheduled GPU work
(7 min 20 s preflight + 5 + 9 + 10 min), plus setup, cooling between processes
and trace processing. These cover Table 3 and the examples of how power
changes timing. To retain the other GEMM comparisons, add jobs 4–7 and book
all four GPUs together for job 8. If a comparison is cut, skip its job.
If MI455X is used only for the boost comparison, no extra runs are needed.

### Before booking: make the harness BF16-safe

Work in `gfx12-gluon-tutorials/projects/benchmarking/mres`. The script names
and options below describe existing experiments, **not commands ready to run
on the current FP16 defaults**.

- Reuse `gemm_pb_bf16` from the boost work (4096×4096×8192) and add
  `gemm_lp_bf16` (2048×2048×8192). Both use gfx1250 v8. Keep the old names
  available for reproducing FP16 results. In the list below, **large** and
  **small** refer to these two shapes, not the skinny AITER kernels.
- `common/study.py::build` honors `dtype`, but `session.py::gemm_ring`
  calls `gemm_tensors` without it. Pass the spec's dtype explicitly. Update
  the session lookup tables, overrides and the hard-coded heavy neighbor
  so the partner is BF16 too. Separately, `methods/gemm.py::make_set`
  hard-codes FP16 for A, B and C. Pass dtype through `methods/ours.py` and
  the direction and episode workers. A spec change alone misses both paths.
- Write to `results/blog_bf16/nonboost/<attempt>/<experiment>/`, including
  traces, generated variants and reports. Give smoke runs their own path.
  Redirect `session.py::GEN` even when passing `--out`. Also redirect the
  fixed paths in `check_kernels.py` (both `OUT` and the stage 0 report),
  `compare_run.py`, `parts_mi450.sh` and the analysis scripts. Old JSON can
  cause a job to be skipped.
- Under `gpu-lock`, verify the BDF, IFWI product, CPU, power limit and software
  versions. Check the actual A/B/C dtypes, BF16 instructions, FP32 accumulation
  and agreement with FP32 matmul before capture. Keep each protocol's seeds,
  allocations and buffer counts. For these two v8 shapes the reference uses
  eight whole sets, one initial 384 MiB read and events around graph replays.

### Preflight on the selected GPU

After the changes above, run `python check_kernels.py --power --ring --kernels gemm_pb_bf16,gemm_lp_bf16`
under the matching GPU lock and `MRES_GPU_BDF`. For each shape:

- Check firmware power-limit residency over a 120 s solo run, excluding the
  first 2 s. If the large kernel does not reach the limit or the small one
  does, revisit the labels before the sweep.
- After 20 s of warm-up, alternate 8 and 16 sets for four pairs of 10 s
  blocks. Compare time and estimated HBM bytes per launch against the
  block scatter. Investigate any timing change of 0.5% or more.
- Only if retaining the four-active-dies claim in [b], adapt `xcd_load.py`
  for BF16 and fresh outputs and verify per-die activity separately.
  This optional check is outside the time budget above.

### One GPU, sequential jobs

1. **Profiling, Table 3.** `session.py --exp profilers`, large only. Specify
   `--modes none,trace,pmc,pmc_range,att_range` explicitly: the default omits
   ATT. Require the same BDF for all five modes. The archived
   `results/sessions/profilers/gemm_pb_att_range.json` used `0001:01:00.0`,
   but `gemm_pb_none.json` used `0002:01:00.0`. Leave the ATT row out until
   a matched comparison is available. Use a separate cooled process per
   mode, 60 s each, score the last 30 s. Check the v8 name and `[1-3]` filter.
   Report the three traced launches separately from the late window. Compare
   both profiler-reported kernel duration and replay time per dispatch
   including gaps against the unprofiled event time. Save the traces.
2. **Input data, Part 3.** `session.py --exp data`, large. Keep the original
   fill sweep on the same allocations, especially zeros versus random normal.
   Warm up 180 s, then three rounds of 20 s blocks, skipping the first 5 s.
3. **Neighbors and flush, Part 3 and the text after Figure 8.** `session.py --exp neighbours`,
   both targets, with every condition traced, including solo. Compare small
   after large and large after `read64_wg128` against their own rotating
   solo runs. Keep the small target after the 384 MiB **read** flush, too.
   The historical flush test also switched to one set. Add a one-set solo
   control before attributing the difference to the flush. This is not
   Triton's writing flush. Use the target's trace duration, not the pair time.
   Warm up 60 s per target, then three rounds of 20 s blocks (skip 5 s).
4. **Fabric clock, Part 3.** For the 1,727 versus 1,389 MHz example use
   `session.py --exp strip`, large, not `--exp clock`. Compare full with
   no added cap to `noload_pro` at a 1,600 MHz cap (prologue loads retained).
   Verify the generated code and record achieved GFXCLK, FCLK and power.
   Only run with permission to change the cap; restore and verify defaults.
   Skip if the fabric-clock aside is removed.
5. **Repeatability and allocations, Table 7, first two rows.**
   `alloc_nested.py` on both shapes: three processes each, four independent
   rings at each of 8, 16, 32 and 64 sets. Preheat 120 s, then three rounds
   of 5 s blocks (skip 0.5 s). Adapt `alloc_results.py` paths, kernel order
   and labels. Separate same-ring block variation from between-ring variation with
   intervals. A fitted zero is not proof of no allocation effect.
6. **Known work reduction, “The reference repeats.”** `direction.py` with
   its seven M,N pairs, K = 8192 versus 7936, three alternating-order repeats
   per pair (42 runs, 21 pairs). Both tile counts are even. Report the
   win count, individual pair range and range of shape means separately.
7. **Window accuracy, Table 9 and “The reference repeats.”** Restrict
   `compare_run.py --episodes` in code (no CLI filter) to `fixed` and the first five v8 shapes in
   `EP_SHAPES`: 1024×8192×8192, 4096×4096×1024, 4096×4096×8192,
   4096×14336×4096 and 8192×8192×8192. Verify their BF16 power classification.
   Three fresh cooled processes per shape, each with one cold and three
   back-to-back hot measurements (15 episodes, 60 recordings). Score both
   10 s + 2 s and 20 s + 5 s from each recording. For each window compute
   `abs(100 × (cold / mean(hot) − 1))`, average over episodes per shape, then
   take the median across shapes as in `episodes_results.py`. The boost
   traces compare with a different reference and cannot replace this test.

### Four GPUs simultaneously

8. **Device spread, Table 7, last row only.** Adapt `parts_mi450.sh`
   (`session.py --exp parts`) to the actual four BDFs and environment.
   Run the large GEMM on all four together, then the small GEMM on all four.
   Keep four independently allocated rings per card. Warm up 180 s, then
   run three rounds of 20 s blocks (skip 3 s). Save per-device means
   and `100 × (max − min) / node mean`. If only one card is available,
   omit the MI455X spread.

Return raw replay spans, 1 ms firmware samples, applicable profiler CSVs,
per-run JSON, exact commands, code revisions and a summary keyed by shape,
dtype, device and condition. Include actual graph sizes, rotation, waits,
clocks, power, temperatures and outliers. Keep legacy MI450 series evidence
under its original scope. Reuse the empty-kernel and read-only controls
(cache, read allocations and driver interruptions). The 0.4 ms interruption
example is supported by `read64_wg128` alone; scope it to that read.
`results/sessions/report.md` also records one FP16 GEMM replay 5.1 ms
above its median during PyTorch initialization. Neither excess directly
measures how long the GPU paused.

## MI355X: migrate in publication order

Use [the current evidence ledger](claims.md) and [the MI355X harnesses](../../../../../projects/benchmarking/mre/).
Add explicit BF16 specs in `stop_common.py` and propagate dtype through
`timing_common/rotation.py`, direct allocations and workers. Audit hard-coded
FP16 in `blog_clock_accuracy.py` and `blog_gemmgap.py`. Keep separate result
roots and verify each path's actual tensors, output, ISA and power state.

1. **Pilot with Figure 3.** On `0000:95:00.0`, repeat the large row using
   `blog_warm.py`, one set versus 32 sets each of A, B and C, seed 0,
   adaptive warm-up, four shuffled pairs of 5 s blocks, first second excluded.
   Preserve the graph-sizing rule and record actual counts. Recompute the
   paired time change and absolute HBM estimates. Keep the two FP32 reads
   and BF16 GLM-5 if the environment matches. Check the direction on other
   cards before generalizing beyond this example.
2. **Figures 1–2 and Table 11.** Repeat the large column of `blog_naive.py`
   (seven methods × ten fresh processes, 60 s idle per process). Recalculate
   spread, CVs and opening comparisons. Recapture `blog_timeline.py` for
   panel C; keep a single internally consistent trace for the figure.
3. **Figures 4–5 and Tables 4–5.** `blog_strip.py`: random full, matched
   post-ReLU and hot-loop loads removed, uncapped and near the full kernel's
   achieved clock. Recheck `timing_common/ablate.py` against BF16 disassembly
   and an unchanged reassembled control. Retest the cap instead of assuming
   2,080 MHz still matches. Recompute scaling from the slowest die's clock.
4. **Figures 6–7 and Table 6 (updated).** The [December 15 runs](claims.md)
   use four launches per short cold graph and 64/96 per GLM-5 pause graph
   on MI355X/MI455X. Only Figure 6B uses the independent MI355X repeat for
   the anomalous long-graph phase. Keep the originals and controls.
5. **Figure 8 and supporting plots.** Repeat `blog_interleave.py` and
   `blog_interleave_report.py` with BF16 large GEMM, both partners, matched
   solo runs, grouping sweep and independent replication. Recompute traced
   time shares; the old counts may no longer give an even time split.
6. **Remaining text and tables.** Rerun or remove FP16-dependent results:
   the 2048×2048×8192 and 64×65536×8192 controls, cache-modifier reversal,
   fills, profilers, timers, caps, short bursts, start-state and stopping
   tests, allocation and eight-device spread. Refresh Table 8's isolated
   GEMM against the existing model telemetry; keep the model's actual
   precision explicit. Reconcile Tables 9–12 and the summary with the new data.

## Publication checks

Update `claims.md` with raw paths, formulas, uncertainty and environment
before updating the prose and figure inputs. Check every threshold and
superlative again. Regenerate only affected assets, inspect labels and alt
text, and verify draft, tables and endnotes agree. Search for stale FP16
labels and numbers, including the peak calculation. Run the ROCm post
checker and obtain an independent review before publication.
