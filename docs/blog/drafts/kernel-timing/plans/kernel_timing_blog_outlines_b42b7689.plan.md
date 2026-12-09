---
name: Kernel timing blog outlines
overview: Write three alternative outlines (hidden variables, ladder, catalogue) for the single-post ROCm blog in triton-tickets#2215, each with MI450X-as-contrast and MI450X-in-parallel variants, plus a shared claims inventory and a comparison note, so the user can pick a framing before drafting.
todos:
  - id: inventory
    content: Build claims_inventory.md from both repos (MI355X in gfx950-gluon-tutorials, MI450X in gfx12-gluon-tutorials), one row per mistake per GPU, tagged by kernel type, status (quotable / re-run / open / check source) and whether the two GPUs agree in direction and size
    status: completed
  - id: outline-a
    content: "Write A_hidden_variables.md: titles, opening, four Parts, figure plan, ending, MI450X contrast and parallel variants"
    status: completed
  - id: outline-b
    content: "Write B_ladder.md: naive starting benchmark, one fix per step, waterfall figure, ending, MI450X variants"
    status: completed
  - id: outline-c
    content: "Write C_catalogue.md: summary matrix, 11 mistake blocks, shared clock section, ending, MI450X variants"
    status: completed
  - id: comparison
    content: Write comparison.md weighing the three outlines and the open runs each depends on
    status: completed
isProject: false
---

# Three outlines for the kernel-timing blog post

Source brief: [triton-tickets#2215](https://github.com/AMD-Triton/triton-tickets/issues/2215). It is one post, so if it runs past about 5,000 words it needs Parts with key takeaways at the end of each Part (see [docs/blog/STYLE_GUIDE.md](docs/blog/STYLE_GUIDE.md), sections 2 and 3).

## Ground rules shared by all three outlines

- **What the post tells the reader:** each mistake shows what you see (a number and a figure), why it happens in reader terms (host launches, cache, clock, power limit), the rule, and how to check the rule was followed.
- **Hardware units are never named:** no Infinity Cache, L2 sizes, XCD, PPT, TCP/TA, WMMA/MFMA, TDM, `.cg`/`.cs` or tag RAMs. The experiment details stay in the repositories and are linked, not ported.
- **No single true time:** each outline ends with a recipe for each goal: a quick A/B comparison, a tuning sweep, a repeatable reference, and a model-realistic number. That ending comes from the two framing points written down during the sweep planning.
- **Link the closest published post:** the opening links "Measuring Max-Achievable FLOPs – Part 2" and says how this post differs.

## Files to write

All files go in `docs/blog/drafts/kernel-timing/outlines/`.

- `claims_inventory.md`: every candidate number, its source (for example [projects/benchmarking/mre/results/blog/README.md](projects/benchmarking/mre/results/blog/README.md), [projects/benchmarking/kernel_timing.md](projects/benchmarking/kernel_timing.md), [projects/benchmarking/cache_rotating_buffers.md](projects/benchmarking/cache_rotating_buffers.md), [projects/benchmarking/power_clock.md](projects/benchmarking/power_clock.md), and the `mres/results/*/summary.md` files), its kernel type (launch-bound, memory-bound or power-bound), and its status:
  - **quotable:** ready to use as it stands;
  - **re-run:** needs a longer run first (clock capping, part-to-part, start state, the sub-1% fills);
  - **check source:** the 1,340 to 1,537 TFLOPS headline comes from a harness study whose scripts are not in this repository.

  MI450X rows come from `/home/jbowley/repos/gfx12-gluon-tutorials/projects/benchmarking/`, commit `816310e`:
  - `update_2215_mi450.md`: all 11 mistakes plus the preliminary rule (20 s discard, then 5 s measured);
  - `rule_mi450.md` and `mres/results/compare/`: our rule against `do_bench`, aiter's two harnesses and `hipblaslt-bench`, on 20 shapes;
  - `mres/results/long/boost*/summary.md`: the boost after a cold start or a gap;
  - `limits_of_statistics_mi450.md`: why a run's own error bars cannot show a change;
  - `long_runs_mi450.md`, `ablation_clock_mi450.md`, `l2_gap_mi450.md`, `kernel_timing_mi450.md` and `mres/results/sessions*/report.md` for the detail behind each number.

  Open MI450X items carry the "open" status: ATT over a dispatch range, the translation cache, repeated cold runs, and the rule's direction check.
- `A_hidden_variables.md`, `B_ladder.md`, `C_catalogue.md`. Each one contains:
  - two or three title options;
  - the opening paragraphs, doing the four jobs the style guide requires: the problem with a number, a roadmap, the audience, and the vocabulary;
  - the H2 and Part list, with one sentence per section stating what it proves and the claims it uses (by inventory row);
  - a figure plan, including the matrix of mistakes against kernel types;
  - the ending and a word estimate;
  - MI450X notes in two variants. **Contrast:** MI450X appears only where its behavior differs, such as after a short gap. **Parallel:** every result is shown on both GPUs.
- `comparison.md`: one page comparing the three outlines on narrative pull, length, repetition, how well a coding agent can use it, how it handles "no true answer", and which open runs each one depends on.

## How the three shapes differ

- **A, hidden variables:**
  - The opening shows one kernel measured by several common methods.
  - Four Parts: what you timed (mistakes 2 and 3), where the data came from (1 and 8), what clock it ran at (4, 5, 6, 7, 9 and 11), and how sure you can be (10, plus quick against repeatable).
  - Then the recipe for each goal and the checklist.
- **B, ladder:**
  - It starts from the naive benchmark (an eager loop, events around every kernel, the same buffers every time, zero-filled inputs) on two or three kernels.
  - One fix per step, with a waterfall chart up front.
  - It has to state openly that the effects don't add up in a fixed order and that the end point is a choice, not the truth.
- **C, catalogue:**
  - An opening, then a summary matrix.
  - Eleven sections of mistakes, all using the same block.
  - Ends with the recipe for each goal; the shared clock explanation lives in one short section near the start and is referenced from every mistake that needs it.

## What the MI450X data adds to the outlines

- **A stronger opening, measured against tools readers use.** On MI450X, each common harness was run cold and then hot on 20 shapes, and its cold result compared with its own hot result. The median gap is 3.6% for `do_bench` on power-bound shapes, against 0.17% for our rule. `hipblaslt-bench` in fixed mode reads 18 to 21% fast on power-bound GEMMs and 26% slow on a short one. All three outlines can open on this or on the MI355X spread of 1,340 to 1,537 TFLOPS. Each outline says which it uses.
- **The contrast variant uses five pairs that differ between the GPUs:**
  - **After a short gap:** on MI450X, a gap of a few ms or more leaves the next 20 ms up to about 20% fast. On MI355X, a gap of 2 ms or more leaves the next 20 ms slower, by up to 26% after a long idle.
  - **Settling time:** MI450X is within 0.25% after a 20 s discard plus 10 s measured; MI355X needed 90 s plus 20 s.
  - **Long-term behavior:** MI355X shows a slow clock wobble on a period of about 33 s; MI450X shows none.
  - **Rotating-buffer size:** the rule is the same on both GPUs (twice the last cache level), but the number of MiB differs.
  - **Similar but larger on MI450X:** zero-filled inputs (33% against 20% faster), the warm-cache read (30% against 10 to 11%), the error in `--pmc`'s reported time (16% against 9 to 10%), and the boost-clock roofline (1.9 times too high, against 58% of peak at the boost clock compared with 84% at the real clock).
- **The parallel variant** shows two columns per mistake, using the matching kernel on each GPU: the power-bound GEMM, the GEMM below the power limit, and the 64 MiB read.
- **The "how sure" material has two sources.** The MI450X statistics note shows the same kernel differing by more than its runs' error bars in 77% of 728 pairs. The MI355X A/A test calls 14 to 18% of identical memory-bound pairs "changed".
- **Naming:** the MI450X notes say "MI450". The inventory records the public product name used in published posts ("MI450 Series" or "MI455X"), and that is the name the outlines use.

## After the user picks an outline

That choice leads into the writer skill's steps 4 to 6: the claims ledger, the draft, and the validator. Any re-runs the chosen outline depends on are queued at that point.