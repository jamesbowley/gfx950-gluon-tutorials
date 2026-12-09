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
  "why" does not need the hardware reason (the author, 8 Dec: "We don't want to mention specific hardware
  features or give too much experimental detail which will not be of value to a reader"). So don't name
  hardware units or give hardware mechanisms (for example Infinity Cache, L2 sizes, XCD, PPT, TCP/TA,
  tag RAMs), and leave out experimental detail of no value to the reader. Options the reader sets in
  their own code, such as Triton's `cache_modifier` values (`.cg`, `.cv`), may be named where the advice
  needs them (relaxed 9 Dec; the original list, written by the agent, included cache-hint names).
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
- **Rotate, don't flush; on MI355X, flush once after writing the rotating buffers.** A flush inserts a
  kernel of its own, so the rule is to rotate. The correction: on MI350X, MI355X and other GPUs whose
  last-level cache writes back some changed data while the next kernel runs, a flush (a read) is needed
  once after writing the rotating buffers and before timing (R4). The same mechanism makes `do_bench`'s
  flush, which always writes, a severe problem on such GPUs (F1a: the skinny GEMM 21%), worth including.
  How this works differs between hardware versions, so the post gives no general recipe: MI355X's need
  is stated, and on another GPU the reader checks whether the first dispatches after filling are slow.
  `do_bench` does start every call with cold data. Twice the largest cache applies to a rotation, because
  it re-reads each copy; a flush has no re-read (R4: a 512 MiB read added nothing over 256 MiB). The
  MI450 writing-flush test (F5, M450-2) is dropped: the current MI450 implementation doesn't write full
  lines to L2, and the final behaviour is unknown.
- **`do_bench`'s flush can pick the wrong cache modifier: a mention, with one example (F7).** Loads that
  keep less in the last-level cache evict fewer of the flush's dirty lines, so the flush favours them.
  The example must be a shape AITER's compute-bound kernel is meant for, where the modifier is
  genuinely worse without the writing flush: the 512x32768x8192 GEMM (`.cg` slower with rotation and with
  a read flush, faster under `do_bench`). Not the skinny GEMM, where `.cg` is genuinely better, and not
  the 128 shape, which is memory-bound.
- **`do_bench`'s flush can pick the wrong cache modifier: a mention, with one example (F7).** Loads that
  keep less in the last-level cache evict fewer of the flush's dirty lines, so the flush favours them.
  The example must be a shape AITER's compute-bound kernel is meant for, where the modifier is
  genuinely worse without the writing flush: the 512x32768x8192 GEMM (`.cg` slower with rotation and with
  a read flush, faster under `do_bench`). Not the skinny GEMM, where `.cg` is genuinely better, and not
  the 128 shape, which is memory-bound.

- **Precise language (9 Dec).** Say what was measured, by what, against what:
  - a method *reports* or *measures* a time; a kernel *runs for* its own duration (its own timestamps);
    never "takes", "looks" or "reads" for a measured time;
  - every comparison names its direction and its baseline: "X% less time than Y", "X% faster than Y"
    (defined once as X% less time), "X% lower throughput"; no bare "fast" or "slow";
  - "increases the measured time by X%", not "costs X%"; "changes the measured time by X%", not
    "moves X%"; "differs by up to X% from", not "lands X% off";
  - no vague intensifiers (completely, barely, hardly, a little, far, really): give the number or drop it;
  - the boost is defined once (a temporary rise in clock after idle time) and throughput and time are
    never mixed in one comparison.

- **The "don't time by subtraction" box (T10) is dropped (9 Dec):** it is our own method's history, not
  a mistake readers make. The boost results still say each GEMM was timed by its own timestamps.
- **The loop-against-graph figure is drawn from the real system traces (9 Dec, author's choice):** two
  lanes (host calls, kernels) with an arrow from each launch call to its first kernel, both panels on one
  180 µs scale. The graph panel shows two consecutive launches of 16-kernel graphs from the same run
  (launch calls of 20 and 16 µs), so each launch has its own arrow; later launches are not drawn. Not the
  Perfetto screenshots, which are unreadable at blog width. The caption says tracing lengthens the host
  calls (a kernel every 14.3 µs in the traced loop, against 9.4 untraced) and floors back-to-back kernels,
  so the text keeps the untraced times. `make_figures.fig_timeline_schematic` keeps a schematic version.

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

## Handover (9 Dec, moving to another machine)

- **Drafts:** `../draft-a`, `../draft-b`, `../draft-c` (`README.md` is the source; `PREVIEW.md` is generated
  by `../make_preview.py` for an editor preview and not tracked). Figures: `../images/`, drawn by
  `../make_figures.py`; the three that need untracked raw data (warm-up, boost, trace) fall back to
  `../figure_data.json`, so every figure redraws without the raw results.
- **Plans:** copies in `../plans/` (the originals were in `/root/.cursor/plans/` on the old machine).
- **Pins the new experiment scripts need:** AITER `6350d6f0ca` (`blog_gemmgap.py`, `blog_cgflip.py` load its
  gfx950 a16w16 kernel), Triton `bbe38e5742` (3.9.0), PyTorch 2.13.0 on ROCm 7.14.
- **Not in git:** the raw run data (`.npz`, traces, CSVs under `projects/benchmarking/mre/results`, about 42 GB)
  and the MI450 raw replays (still on the MI450 node). Re-running an experiment needs an MI355X node.
- **The blog skills** (`rocm-blog-writer`, `rocm-blog-reviewer`) are copied into `docs/blog/skills/`; its
  `README.md` says how to install them into `~/.cursor/skills/` on a new machine. They read
  `docs/blog/STYLE_GUIDE.md`, `POST_TEMPLATE.md` and the reference posts' Markdown, all tracked; the posts'
  images are not needed.

## Caveats found on the way

- **Quick mode distorts comparisons across processes.** In quick mode every condition shares one process
  and its mix sets the GPU's state: the skinny GEMM's graph replay read 185.3 us there and 200.4 us alone.
  Quote full-mode numbers (one process per condition) for anything compared across processes.
- **`do_bench_proton` on AMD** needs `ROCR_VISIBLE_DEVICES` instead of `HIP_VISIBLE_DEVICES`, and a
  Proton session started before the first GPU call; once configured, it slows every other short dispatch
  in its process (H9).
- **The phantom faster read:** a 64 MiB read looked 11% faster after long gaps when inferred by
  subtracting a separately timed spin; timed by its own stamps it was unchanged (G10, T10). The gap
  experiment's GEMM values (G9) were themselves inferred by subtraction, so on 9 Dec the GEMMs were
  re-timed by their own stamps (G11, `blog_gemmgap.py`, two GPUs), which supersedes G9: 5.5 to 8% faster
  after 100 us to 1 ms, 3 to 4.5% after 5 to 20 ms. The subtraction had read the 1 ms boost low (6.0
  against 8.0% on the same GPU).
- **The same quantity has several numbers from different experiments:** the power-bound GEMM's
  repeatability (0.02% range in the ladder, SD 0.083% and range 0.19% in RP1) and a new allocation's
  error (1.4% on a read, R5; 1.65% on a GEMM, A2). The outlines now name the experiment or kernel each time.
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
