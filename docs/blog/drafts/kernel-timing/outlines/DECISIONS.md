# The author's decisions, caveats and status (read first)

What the author decided in the planning sessions of 8 and 9 Dec 2026, which the outlines follow but do not
all state, plus the caveats found on the way and where everything is. Written for a reviewer starting
with no context.

## The files

- [`A_hidden_variables.md`](A_hidden_variables.md), [`B_ladder.md`](B_ladder.md),
  [`C_catalogue.md`](C_catalogue.md): three alternative outlines for one ROCm Blogs post.
- [`claims_inventory.md`](claims_inventory.md): every number the outlines may use, with its source, its
  status and the checks K1 to K8. The outlines cite its row IDs (for example [H7]).
- [`comparison.md`](comparison.md): the three outlines compared, and a recommendation.
- [`review.md`](review.md) and [`review-response.md`](review-response.md): the first fresh-context review,
  of the 8 Dec versions, and the response. **Out of date:** most of the outlines changed after it, so its
  line numbers and many of its items no longer apply.
- The brief: [triton-tickets#2215](https://github.com/AMD-Triton/triton-tickets/issues/2215).
- The plans: `/root/.cursor/plans/kernel_timing_blog_outlines_b42b7689.plan.md` and
  `/root/.cursor/plans/mi355x_blog_experiments_fdef7f8d.plan.md`.
- The house style: [`../../../STYLE_GUIDE.md`](../../../STYLE_GUIDE.md) and the skills
  `~/.cursor/skills/rocm-blog-writer` and `rocm-blog-reviewer`.

## Decisions

**The outline**
- Not chosen yet. The author likes A, asked for the ladder run behind B, and wants B's closing section
  ("The top step is a choice") in every version.
- One post, not a series.

**What the post says, and how**
- Readers want to know which mistakes not to make and why, with the performance impact explained. The
  "why" does not need the hardware reason: no named hardware units (Infinity Cache, L2 sizes, XCD, PPT,
  TCP/TA, WMMA/MFMA, TDM, cache-hint names, tag RAMs), and no experimental detail that is of no value to
  the reader.
- **The hook must not depend on a "correct" method** the reader hasn't seen: hence `do_bench` against
  `do_bench_cudagraph` (H7), two standard tools disagreeing with each other. The framing that there is no
  single true time is stated in the opening.
- **No `hipblaslt-bench` results** anywhere. The only harnesses compared are `do_bench`,
  `do_bench_cudagraph`, `do_bench_proton`, aiter's two harnesses, events and the rocprofv3 kernel trace.
- `do_bench` stays in: the Triton function people reach for, and the autotuner's default. Events and the
  rocprofv3 kernel trace cover readers from outside Triton.
- **"Another GPU" is about the mistake, not the statistics:** re-measured memory is consistent up to
  noise, a new allocation or another GPU is not, each with the period it was timed over. The statistical
  analysis (error bars that miss the spread) stays out of the main text.
- **Idle gaps are not a "keep the GPU busy" rule.** They get their own section on the boost after idle
  time: MI450 boosts for about 20 ms after a pause, MI355X for about one replay and then dips. Whether a
  schedule can exploit MI450's boost is an open question.
- **The closing ("The top step is a choice"):** our method repeats across times and new processes;
  caveat, other GPUs differ; the curve ball, neighbours change the power-bound GEMM completely, as a real
  workload does (Qwen3 runs at very different clocks); whether that changes the best tile size or which
  optimizations win is left to a future post.
- **Figures with both GPUs on one plot:** the warm-up from cold, and the boost after a pause.

**What the post links**
- The experiment scripts and results (`projects/benchmarking/mre/`, `mres/`, and the MI450 study) are
  internal and are not published or linked. The post links only the upgraded gfx950 tutorial benchmarks,
  every check (K1 to K8) has to run with public tools, figures are published as images, and the Endnotes
  describe the method in prose.

**MI450**
- Its conclusions come from the MI450 study's summaries (`gfx12-gluon-tutorials/projects/benchmarking/`).
- Results not measured yet carry `[MI450: NEEDS UPDATE]` with a placeholder value (inventory, "Deferred
  MI450"). The two-GPU figures wait for a small curve export run on the MI450 node
  (`projects/benchmarking/mi450/export_blog_curves.py`, which writes `blog_curves_mi450.json`).
- The product name is not settled: MI450, MI450X or MI455X. The outlines write "MI450".
- The contrast variant (MI450 only where the GPUs differ) is recommended; the parallel variant is kept as
  an option.

**Housekeeping**
- The work is backed up to a private repository (branch `benchmarking/kernel-timing-study`), so the drafts
  and run JSON are committed; raw `.npz` data and traces stay local.

## Caveats found on the way

- **Quick mode distorts comparisons across processes.** In quick mode every condition shares one process
  and its mix sets the GPU's state: the skinny GEMM's graph replay read 185.3 us there and 200.4 us alone.
  Quote full-mode numbers (one process per condition) for anything compared across processes.
- **`do_bench_proton` on AMD** needs `ROCR_VISIBLE_DEVICES` instead of `HIP_VISIBLE_DEVICES`, and a
  Proton session started before the first GPU call; once configured, it slows every other short dispatch
  in its process (H9).
- **The phantom faster read:** a 64 MiB read looked 11% faster after long gaps when inferred by
  subtracting a separately timed spin; timed by its own stamps it was unchanged (G10, T10). The gap
  experiment's 5 and 20 ms GEMM values are corrected for this (G9).
- **No public rocprofv3 counter tells a cold run from a warm one** on MI355X, so check K2 is a timing
  check (E3).
- **During the 9 Dec runs, something outside the container held about 7.4 GB on every GPU**, while the GPUs
  stayed idle at about 285 W. No effect was seen, but it is not recorded in the run files.

## Status, 9 Dec 2026

- **MI355X:** every planned experiment is done, including the tools sweep (quick and full), the ladder,
  the boost without the trace, the read check and the public-tool checks.
- **MI450:** waiting for the curve export and the runs listed under "Deferred MI450".
- **Not runs, still blocking:** the MI450 product name, the upgraded gfx950 tutorial benchmarks (Try it and
  the checks), public examples of harnesses that time `torch.empty` inputs (B's step 0), and legal review.
- **Next:** a fresh-context review of the three outlines and the inventory, then the author's choice of
  outline, then the claims ledger and the draft.
