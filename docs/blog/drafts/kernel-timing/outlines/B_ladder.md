# Outline B: the ladder, from a naive benchmark to a recipe

**Shape:** a ladder, or worklog. The post starts from the benchmark most people write first and fixes one
mistake per step. After each step it shows how far the number moved on three kernels, and why. Model:
`hipkittens-gemm-ladder`:
- the summary chart of every step comes before the first step;
- every step repeats the same block.

Our step block is:

- **Moved:** how far the number moved, by kernel;
- **What changed:** one sentence;
- **Why it moved:** no hardware;
- **Rule:**
- **Check:**

Three things don't fit a ladder and get their own sections after it:
- the boost after idle time;
- the analysis mistakes (profilers, rooflines, clock caps, stripped kernels);
- the closing choice between a repeatable number and a realistic one.

Claim IDs refer to [`claims_inventory.md`](claims_inventory.md); checks K1 to K8 are in its last table.
The cumulative ladder has been run (rows LD0 to LD5, `mre/results/blog/ladder/`): each step's
**Moved (ladder)** line is that run, each step on top of the previous ones, against step 4. **On its own**
marks a single-mistake number from the other experiments, kept as context.

**What readers can see:** as in outline A, only the gfx950 tutorial benchmarks are linked; the
experiment scripts and results stay internal.

## Title options

1. *From a Naive Loop to a Repeatable Kernel Time: A Benchmarking Ladder for AMD Instinct GPUs* (90
   characters; avoids implying the end point is the truth)
2. *Five Steps to a Repeatable Kernel Time on AMD Instinct MI355X GPUs* (66)
3. *Fixing a Kernel Benchmark One Mistake at a Time* (47)

Description: "Learn how each fix to a naive GPU kernel benchmark moves the measured time on AMD Instinct GPUs,
and which rules make results repeatable." (137)

## Opening (untitled, about 300 words)

**Job 1, the problem.** The hook is outline A's, because it doesn't depend on a "correct" method the
reader hasn't seen yet: `do_bench` and `do_bench_cudagraph` disagree on the same kernels and data by 4%,
30%, 33% and 37% [H7]. Neither is wrong; there is no single true time.

Then the ladder's promise, stated through repeatability rather than against our reference: "The
benchmark many of us write first (a loop, an event pair around each kernel, the same buffers every time,
a hundred iterations) doesn't even agree with itself: three runs of it on an AMD Instinct MI355X GPU
spread 2 to 31% depending on the kernel [LD0]. Five changes later, the same kernels repeat to within 0.02
to 1.3% in fresh processes [LD5]. Each change moves the number for a different reason, and by a
different amount on each kind of kernel."
- How far step 0 sits from the final step (power-bound GEMM 27% fast, 64 MiB read 62% slow, 1 MiB read
  eight times slow) belongs in Figure 1 and step 0, after the vocabulary has defined "the reference".

**Job 2, the roadmap.** The five steps as anchor links, then the boost, the detours, and "the top step
is a choice".

**Job 3, the audience.** The same as outline A, with the same paragraph contrasting this post with
"Measuring Max-Achievable FLOPs – Part 2".

**Job 4, the vocabulary.** The same as outline A ("the reference", "X% faster" meaning less time), plus
*step* (one change to the harness).

**Honesty paragraph (required in this shape).**
- The effects don't add up in a fixed order: input data matters only once the kernel is power-bound, and
  the same buffers matter only once the host is out of the way.
- So the order of the steps is a choice, and we say why we chose it: the host first, because nothing
  else is visible until it is gone.
- The final step is a choice too, not the truth, and the post ends on it.

## Figure 1, before the first step: the waterfall

For each of three kernels (the power-bound GEMM, the 64 MiB read, and a launch-bound 1 MiB read), one bar
per step showing the measured time against the reference, with labels on the bars and a reference line
at 0. The bars go up and down: some fixes make the kernel look slower, some faster.
- **Data:** the ladder run (`mre/results/blog/ladder/fig_ladder.png`, a working version).
- **What it shows on the power-bound GEMM:** steps 0 to 2 read 20 to 29% fast, mostly because of the
  zero-filled inputs; step 3 (random data) reads 4% slow, from the clock's dip straight after idle; step 4
  is the settled time. The honesty paragraph can point at this.
- The 1 MiB read's step 0 (+699%) dwarfs the other bars, so its panel needs its own scale or a broken axis.
- *Contrast:* MI355X only. *Parallel:* two panels, which needs the ladder run on MI450 too.

## Step 0: the naive benchmark (about 300 words)

The harness in full, as about 12 lines of Python:
- a loop of 100 iterations after 10 warm-up iterations;
- an event pair around each kernel;
- one set of buffers;
- started from an idle GPU.

**The input data in step 0.** The ladder run uses zero-filled buffers as the stand-in for `torch.empty`,
and checked it: in a fresh process, new `torch.empty` memory was 100% zeros in every run [LD0]. That only
holds for memory the process hasn't used before: PyTorch's caching allocator hands back freed memory with
whatever it held, so a harness that never fills its inputs times zeros in a fresh process and leftover
data otherwise. The post should say "may be timing zeros", not "is". The draft still needs public
examples of harnesses that do this. If none can be cited, the alternative is step 0 with `torch.randn`,
and zeros as a separate "what if" (on its own, -20% [I1]).

**Moved (ladder), step 0 against step 4:** power-bound GEMM -27.5% (at 2,130 MHz), 64 MiB read +62%,
1 MiB read +699%; between three runs, a range of 2.3%, 23% and 31% [LD0].

A short box places the Triton functions on the ladder:
- `do_bench` is close to this harness, but adds a writing flush before every call (on MI355X it costs
  the skinny GEMM 21%, step 2), and warms up and measures for 25 ms and 100 ms;
- `do_bench_cudagraph` already takes step 1, but skips step 2;
- `do_bench_proton` removes the host from the number but keeps the flush and the gaps [H6, H7, H8].

## Step 1: time the GPU, not the host (mistake 2)

- **Moved (ladder):** the 1 MiB read from +699% to -14.9%, the 64 MiB read from +62% to -10.2%; the
  power-bound GEMM barely moves (-27.5% to -29.0%), because it was never launch-bound [LD1]. The remaining
  error is warm, zero-filled data.
- **Moved (on its own):**
  - The 1 MiB read goes from 9.4 to 2.72 us per kernel [T1], with one event pair around the whole loop.
  - Kernels of 12 us and longer move under 0.1% [T6], but timed one call at a time, the 64 MiB read is
    23 to 26% high [F1b].
- **What changed:** replay a graph of at least 4 ms, with one event pair around it [T5].
- **Why:** a short kernel ends before the host has launched the next one.
- **Check:** K1.
- **A short box: don't time a kernel by subtraction** [T10, G10]: an inferred read looked 11% faster after
  long gaps; timed directly, it was unchanged.
- *Parallel:* MI450 9.67 against 1.58 us [T6].
- **Figure 2:** the two timeline strips (loop against graph).

## Step 2: give every run cold data (mistakes 1 and 8)

- **Moved (ladder):** the 64 MiB read from -10.2% to -0.6% and the 1 MiB read from -14.9% to -0.1%, both
  now at their settled time; the power-bound GEMM from -29.0% to -19.8% [LD2].
- **Moved (on its own):** the same buffers make the read 9.9% fast, the GEMM below the limit 9.4% fast,
  and the power-bound GEMM 5.3% fast [R1].
- **What changed:** rotate copies of every tensor, enough to pass twice the largest cache, and at least
  8 [R3, R5]. On MI355X, flush once with a read after writing the buffers and before timing: otherwise
  the first 224 to 256 MiB of reads are slow [R4].
- **Why rotate, not flush:**
  - A flush inserts a kernel of its own. On GPUs whose largest cache writes some changed data back while
    the next kernel runs, as on MI355X and MI350X, a writing flush hands that work to the timed kernel.
    How other GPUs behave differs between hardware versions, so on another GPU check whether the first
    dispatches after filling the buffers are slow.
  - `do_bench` writes its flush before every call. On MI355X that costs the skinny GEMM 21%, against 0.9%
    for the same flush reading instead [F1a]; `do_bench_proton` has the same flush [H8], and the autotuner
    uses `do_bench` by default.
  - The flush also favours loads that keep less in the cache: on a compute-bound 512x32768x8192 GEMM,
    `.cg` loads are 3.2% slower with rotation, but `do_bench` reports them 6.4% faster [F7].
  - `do_bench_cudagraph` doesn't flush and reuses one set of inputs [F1c].
  - A short box on instruction-cache flushes [F3]; the MI450 instruction cache is a placeholder [F6]
    `[MI450: NEEDS UPDATE]`. The writing flush and the flush after filling are MI355X results (F5 dropped;
    see `DECISIONS.md`).
- **Check:** K2 and K3.
- *Contrast:* the same rule gives 512 MiB on MI355X and 384 MiB on MI450 [R3].

## Step 3: use realistic input data (mistake 7)

- **Moved (ladder):** the power-bound GEMM from -19.8% to +4.3%: random data takes its clock from about
  2,000 to 1,477 MHz, and it overshoots the settled time because the measurement is short and straight
  after idle (the next step's problem). The reads don't move [LD3].
- **Moved (on its own):** the power-bound GEMM by about 20% (zeros against random normal) [I1]; the
  memory-bound skinny GEMM under 0.41% [I1b].
- **What changed:** inputs with the statistics of the real workload.
- **Why:** less switching activity means less power, which on a power-bound kernel means a higher clock.
  This step introduces the power budget, heat and history (about 250 words, the same as outline A's
  clock section). The next step and the boost section reuse it.
- **Check:** K4.
- *Parallel:* MI450 33% [I2].
- **Figure 3:** time against clock for fills and caps (the same idea as outline A's Figure 4, smaller).

## Step 4: warm up long enough, from the same start (mistake 6)

- **Moved (ladder):** the power-bound GEMM from +4.3% to the settled 187.05 us; the reads by under 0.2%
  [LD4].
- **Moved (on its own):**
  - The power-bound GEMM by up to 1.4% from cold with 0.5 s plus 2 s [S1].
  - Its time rises 0.8 to 0.9% over the first 60 s [S2].
  - Queued straight behind other heavy work, a short measurement lands within 0.13%; after 60 s of idle
    it is as far off as from cold [S6].
- **What changed:** a warm-up long enough for your accuracy target, every measurement started from the
  same state, then a stop when two windows agree [W2].
- **Check:** K7.
- *Contrast:* on the runs we have, MI450 reaches 0.25% sooner and has no 33 s cycle, hedged as in outline
  A [S3, S5], with MI450's one cold run marked `[MI450: NEEDS UPDATE]`. Same rule, numbers measured per
  GPU.
- **Figure 4:** the warm-up from cold, both GPUs on one plot (outline A's Figure 5). The MI450 curve is
  a placeholder from its summary figure until its raw data is copied `[MI450: NEEDS UPDATE]`.

## Step 5: compare on one GPU, with many copies (mistake 10)

- **Moved (ladder):** not the mean, but how far you can trust it. In three fresh processes on one named
  GPU, step 4 repeats to within 0.02% (power-bound GEMM), 0.34% (64 MiB read) and 1.3% (1 MiB read),
  against step 0's 2.3%, 23% and 31% [LD5].
- **Moved (other experiments):** how far you can trust a comparison across allocations and GPUs.
  - The same data in a new allocation moves a GEMM by up to 1.65% for a single set, about 0.2% with 8
    sets [A2] (a read by up to 1.4%, and 0.3 to 0.5% with 8 sets [R5]).
  - The 8 GPUs of one node differ by 2.2% on the power-bound GEMM, and by 4.2% when timed with `do_bench`
    [X1, X1b].
- **What changed:** compare versions on one GPU, with many separately allocated copies, and name the GPU.
- **Check:** K3, K8.
- *Parallel:* MI450 [A3, X2].

## The boost after idle time (about 600 words)

The same section as outline A's: not a rule to keep the GPU busy, but what idle time does to the next
kernel.
- Both GPUs boost after a short pause; MI450 for about 20 ms, MI355X for about one replay and then a dip
  [G2, G4, G5, G6].
- An isolated burst of 4 power-bound GEMMs after a near-idle gap is 3 to 8% faster, each GEMM timed by
  its own timestamps [G11]; a memory-bound read doesn't gain [G10]. A per-call timer reports the gaps and the wake-up, not the kernel [G1].
- The timing rule: decide whether the measurement should include idle time, and say so (K6).
- Placement, measured on both GPUs: on MI450 a power-bound burst after 20 ms of idle or light work gets
  back about 80% of its cold-start boost [G7]; on MI355X the same placement costs, about 12% less
  throughput over the next 5 ms after a 600 W phase [G8].
- The open question: whether a schedule can plan for MI450's boost.
- **Figure 5:** both GPUs after a 5 ms pause, on one plot (outline A's Figure 6). The MI450 points come
  from its summary tables until its raw data is copied `[MI450: NEEDS UPDATE]`.

## Detours: explaining a number without changing it (about 900 words)

Four short boxes, each with the same block (you see, why, rule):

1. **Profilers that change the run:** counter collection reads the power-bound GEMM 9 to 10% below the
   uninstrumented time [P1] (*parallel:* MI450 15 to 16% [P2]).
2. **Capping the clock:** the cap is not a lock (18.6% slower at a 1,670 MHz cap). Under a cap, zeros
   against random data goes from 20% to anywhere between 0 and 12%, depending on which clock level the
   blocks hit, while the cycles barely change [L1, L1b] (*parallel:* [L2]).
3. **The roofline at the boost clock:** 58% against 84% of peak [Q1] (*parallel:* 1.9 times [Q2]).
4. **Deleting instructions:** with realistic operands, 12.8% less time, of which 2.3% is fewer cycles
   [D1]; MI450 13.5% and 4.1% [D2]; stale operands push the clock further [D1s].

## The top step is a choice (about 700 words)

The ladder ends at a repeatable number for a kernel alone. This section closes the post, in the same
four steps as outline A's:

1. **Our method is repeatable** across times and new processes [RP1, A1].
2. **Caveat:** another GPU differs by 2.2% (MI355X) and 1.5 to 3.6% (MI450) [X1, X2].
3. **The curve ball:**
   - with other kernels around it, the power-bound GEMM is up to 9% faster [N1, N2];
   - in a real model on MI355X the GPU runs at very different clocks and limiter states from the isolated
     benchmark [M1].
4. **The open question:** whether that changes the best tile size or which optimizations win, for a
   future post.

Then Figure 6 (outline A's Figure 7, one axis from repeats to neighbours), the recipe-by-goal table
(outline A's), and the checklist.

## Ending

- **Summary**, with **Try it** (the tutorial harness at each step, one flag per step) and **Limitations**
  as H3s under it, then Additional Resources, Endnotes and Disclaimers, as in outline A.
- The Limitations paragraph has to say that the order of the steps is one choice of several.

## Size

| Section | Words |
|---|---|
| Opening and honesty paragraph | 400 |
| Step 0 | 350 |
| Steps 1 to 5 | 5 x 400 = 2,000 |
| The boost after idle time | 600 |
| Detours | 900 |
| The top step is a choice, recipes and checklist | 1,000 |
| Ending | 350 |
| **Total, contrast variant** | **about 5,600** |
| **Total, parallel variant** | **about 6,300** |

- **H2 headings:** steps 0 to 5 (6), the boost, the detours, the top step, Summary, Additional
  Resources, Endnotes and Disclaimers: 13. That is above the corpus's middle half (7 to 11). Folding
  steps 0 to 5 under one H2, "The ladder", with each step as an H3, gives 8.
- **Figures:** 6.

## Open runs this outline depends on

From the inventory's "Still to run":
- **MI355X:** none. The ladder (E4), the tools sweep (E1, quick and full), E2, E3 and E6 are done.
- **Still to find:** public examples of harnesses that time `torch.empty` inputs (step 0).
- **MI450, deferred:** every `[MI450: NEEDS UPDATE]` placeholder, above all M450-1 for Figures 4 and 5.
- **Not runs:** the MI450 product name, the upgraded tutorial benchmarks, and legal review.
