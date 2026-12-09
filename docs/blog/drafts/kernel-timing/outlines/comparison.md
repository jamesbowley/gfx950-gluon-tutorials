# Comparing the three outlines

Updated 9 Dec 2026. All three outlines now share:
- the same claims ([`claims_inventory.md`](claims_inventory.md)) and checks (K1 to K8);
- the same reference-free hook (`do_bench` against `do_bench_cudagraph`, H7) and Figure 1 (the same
  kernel timed the ways people do it);
- the same section on the boost after idle time, which replaces the earlier advice to keep the GPU busy
  between runs;
- the same closing section, "The top step is a choice": our method is repeatable, another GPU differs,
  neighbours change the power-bound GEMM completely, and the effect on tile sizes and optimizations is
  left to a future post.

They differ in what holds the body together:
- [A](A_hidden_variables.md): the hidden variables a kernel time depends on (what you timed, where the
  data came from, what clock it ran at);
- [B](B_ladder.md): a harness fixed one step at a time;
- [C](C_catalogue.md): a list of mistakes, each in a fixed block.

## At a glance

| | A: hidden variables | B: ladder | C: catalogue |
|---|---|---|---|
| Words, contrast / parallel | about 6,250 / 7,000 | about 5,600 / 6,300 | about 5,950 / 6,600 |
| H2 headings | 9 | 13, or 8 with the steps folded | 9 |
| Figures | 7 plus the recap matrix | 6 | 5 plus the recap matrix |
| New GPU runs needed | none on MI355X; the MI450 curve export | none on MI355X (the ladder is done); the MI450 curve export | none on MI355X; the MI450 curve export |
| Repeated explanations | the clock explained once (Part 3) | the clock introduced at step 3 | the clock explained once, referenced by 6 blocks |
| Easy for a coding agent to use | good: the rules are grouped, each with a check | weaker: the rules are spread over steps and sections | best: one block per mistake, each with a check |
| Extending it with a new mistake | add it to a Part | hard: it changes the ladder's order | add a block |

## Strengths and weaknesses

**A, hidden variables**
- **Strength:** it explains why the effects differ by kernel type, which is the thesis. The clock-related
  mistakes share one explanation and one figure, and the closing section follows naturally from Part 3.
- **Weakness:** the longest, at about 6,250 words; Part 1's tools table and the capping section are the
  first candidates to shorten.

**B, ladder**
- **Strength:** the strongest narrative for readers who own a harness and want to upgrade it, and the
  closing section reads as the ladder's honest last step.
- **Weaknesses:**
  - The ladder run exists now (LD0 to LD5), but it shows the order problem plainly: the power-bound
    GEMM's ladder is not monotonic (steps 0 to 2 read 20 to 29% fast, step 3 reads 4% slow), which the
    text has to explain.
  - The effects depend on order, and three topics sit outside the ladder (the boost, the detours, the
    closing choice).
  - Step 0's input data has to be justified from public examples.

**C, catalogue**
- **Strength:** the most usable as a reference, and the best fit for the ticket's "the list is open".
  Neighbours and part-to-part spread now live in the closing section, so the blocks are all simple
  mistakes with a fix.
- **Weakness:** the least narrative between the opening and the closing section.

## MI450 variants

- **Contrast:** the same in all three. MI355X carries every section; MI450 appears where the GPUs differ:
  - the boost after idle time (the section itself);
  - the warm-up figure;
  - no slow cycle;
  - the rotation size;
  - which kernel spreads most between GPUs;
  - `do_bench` from a cold GPU against its own hot result.
- **Parallel:** adds about 10 to 15%. The warm-up and boost figures put both GPUs on one plot in either
  variant.

## Shared blockers

The inventory's "Still to run" lists every open run with its priority. Whichever outline is chosen:
- **MI355X:** nothing outstanding. Done: the tools sweep (E1, quick and full; Figure 1 from full mode),
  the cumulative ladder (E4), the read after long gaps (E6, an artifact of the subtraction, now box T10),
  the boost timed without the trace (E2, row G9, re-timed by the GEMMs' own stamps as G11), and the public-tool checks (E3). E3
  changed check K2: no public rocprofv3 counter tells a cold run from a warm one on MI355X, so the
  cold-data check is a timing check.
- **MI450, deferred:** placeholders tagged `[MI450: NEEDS UPDATE]` stand in for the raw-data figures, the
  instruction cache and the other open MI450 items (M450-1, M450-3 to M450-7). The MI450 writing flush
  (M450-2) is dropped: the post treats the writing flush's cost as an MI355X limitation.
- The boost-placement test exists on both GPUs (G7, G8), so it is no longer a blocker.
- **Not runs:** the MI450 product name, the upgraded gfx950 tutorial benchmarks, and legal review.

## Recommendation

**A, with C's blocks inside its Parts**, and the contrast variant for MI450. B's closing section and its
waterfall are worth keeping, but they don't need the ladder shape: the closing section is now in A, and
the ladder figure (`fig_ladder.png`) could open A instead of the tools figure. The author has not chosen
an outline yet (see `DECISIONS.md`).
