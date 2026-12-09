# Outline C: a catalogue of mistakes

**Shape:** a reference catalogue. A short opening and one shared explanation, then every mistake in the
same fixed block, so the post can be scanned, linked mistake by mistake, and extended ("the list is
open", issue #2215). It ends with a section on the boost after idle time and the closing choice between
a repeatable number and a realistic one. Nearest models:
- `mi450-lds-optimization`, for the fixed structure inside each Part and the key takeaways;
- the checklist style of `flydsl-customized-attention`, though unlike that post every block here carries
  a measurement.

Claim IDs refer to [`claims_inventory.md`](claims_inventory.md); checks K1 to K8 are in its last table.

**What readers can see:** as in outline A, only the gfx950 tutorial benchmarks are linked; the
experiment scripts and results stay internal.

## The count: ten blocks, plus two sections

The ticket lists 11 mistakes. In this outline:
- **ten fixed blocks**, numbered in the post's own order (block numbers below are the post's, not the
  ticket's);
- **two sections that aren't blocks**, because they are not simple mistakes with a fix:
  - idle gaps, the other half of the ticket's mistake 2, move into "The boost after idle time";
  - neighbours (the ticket's mistake 4) and part-to-part spread (mistake 10) move into the closing
    section, "The top step is a choice", as its caveat and its curve ball.

The titles avoid a count, so the list can grow.

## Title options

1. *The Benchmarking Mistakes That Move GPU Kernel Times, and How to Avoid Them on AMD Instinct GPUs*
   (96 characters; long, at the corpus's 90th percentile)
2. *Kernel Benchmarking Pitfalls on AMD Instinct MI355X and MI450 GPUs* (66)
3. *Making Every Benchmarking Mistake on Purpose* (44, close to the ticket's title)

Description: "Learn the common GPU kernel benchmarking mistakes, how far each moves the measured time on AMD
Instinct GPUs, and a rule with a check for each." (143)

## Opening (untitled, about 300 words)

**Job 1, the problem with a number.** The same reference-free hook as outline A [H7]: `do_bench` and
`do_bench_cudagraph` disagree on the same kernels by 4%, 30%, 33% and 37% (a power-bound GEMM, a
skinny GEMM, a short GEMM and a 64 MiB read), so which is right?

Then the premise and the framing, stated here rather than only at the end: "There is no single true
kernel time: the right number depends on what you want to know. But every common mistake moves the
number in a way you can measure and explain. We made each one on purpose and measured it on four kinds of
kernel. Each block below ends in a rule and a check you can run."

**Job 2, the roadmap.** A table of contents with the ten blocks and two sections as anchor links.

**Job 3, the audience.** The same as outline A, with one sentence for coding agents: "each block ends in a
rule and a check, written so that a script or an agent can test for it." Plus the paragraph contrasting
this post with "Measuring Max-Achievable FLOPs – Part 2".

**Job 4, the vocabulary.** The same as outline A ("the reference", "X% faster" meaning less time).

## Figure 1: the same kernel, timed the ways people do it (the same as outline A)

From the tools sweep (Still to run, E1). The effect matrix moves to the Summary as the recap
figure; there, each row label links to its block.

## How to read each mistake (an H3 inside the opening section, about 150 words)

The fixed block, stated once:
- **The mistake:** one sentence.
- **What you see:** the numbers, by kernel type, each against a named reference.
- **Why:** one or two sentences, no hardware.
- **The rule.**
- **How to check:** one of K1 to K8, with its pass threshold.
- **On MI450:** *contrast:* only where the GPUs differ; *parallel:* always one line or a two-column table.

## Why so many mistakes come down to the clock (about 300 words)

The shared explanation, given once so the blocks can point to it; the same as outline A's clock section
(the power budget, heat, history). Figure 2 is time against clock for fills and caps on the power-bound
GEMM. Blocks 3, 5, 6 and 8 to 10 refer back here.

## Part 1: Mistakes in how you run the benchmark

1. **Timing on the same buffers** [R1, R1a, R2, R3, R4, R5]
   - **You see:** every kind of kernel is faster: the read 9.9%, the GEMM below the limit 9.4%, the
     power-bound GEMM 5.3%, a skinny GEMM 23 to 34%.
   - **Rule:** rotate enough copies to pass twice the largest cache, at least 8.
   - **Check:** K2, K3.
   - *Contrast:* 512 against 384 MiB.
2. **Timing on the host: a plain loop, or each call on its own** [T1 to T6, F1b]
   - **You see:**
     - a 1 MiB read reads 9.4 us in a loop, against 2.72 us as a graph;
     - per-kernel events make the whole run slower while each kernel looks fine;
     - timed one call at a time, the 64 MiB read is 23 to 26% high.
   - **Rule:** use graphs of at least 4 ms, with one event pair.
   - **Check:** K1.
   - *Parallel:* [T6].
   - Includes the tools table from outline A's Part 1, which rows of Figure 1 make this mistake, and the
     `do_bench_proton` box [H8, H9]; per-kernel times hide the gaps, by 3 to 43% [T8]; and timing a
     kernel by subtraction invented an 11% speed-up that direct timing removed [T10].
3. **Unrealistic input data** [I1, I1b, I2]
   - **You see:** zeros make the power-bound GEMM 20% faster than random normal; a memory-bound GEMM
     doesn't move; `trig_float` is within 0.83%.
   - **Rule:** use the workload's data statistics.
   - **Check:** K4.
   - *Parallel:* 33%.
4. **Flushing the caches with a kernel** [F1a, F1c, F2, F3, F7, R4]
   - **You see:**
     - on MI355X, `do_bench`'s writing flush costs the skinny GEMM 21%, against 0.9% for the same flush
       reading instead; `do_bench_proton` has the same flush, and the autotuner uses `do_bench` by default;
     - the flush also favours loads that keep less in the cache, so it can pick the wrong cache modifier:
       on a compute-bound 512x32768x8192 GEMM, `.cg` loads are 3.2% slower with rotation, but `do_bench`
       reports them 6.4% faster [F7];
     - the same effect once after filling the rotating buffers: the first 224 to 256 MiB of reads are slow
       until one 256 MiB read [R4];
     - `do_bench_cudagraph` doesn't flush and reuses one set of inputs, so a read looks 10% fast and a
       short GEMM 15% fast;
     - an instruction-cache flush misses most of the real cold-code cost.
   - **Why:** a flush inserts a kernel of its own. On GPUs whose largest cache writes some changed data
     back while the next kernel runs, as on MI355X and MI350X, a writing flush hands that work to the timed
     kernel.
   - **Rule:** rotate, don't flush before each call. On MI355X, flush once with a read after writing the
     rotating buffers. Other hardware versions differ, so there is no single recipe: on another GPU,
     check whether the first dispatches after filling the buffers are slow.
   - **Check:** K2.
   - *Parallel:* MI450 +3.6% and -0.4% from a flush read before each dispatch [F2]; the MI450 instruction
     cache is a placeholder [F6] `[MI450: NEEDS UPDATE]`. The writing flush and the flush after filling are
     MI355X results (F5 dropped; see `DECISIONS.md`).
5. **Timing before steady state, from an unknown start** [S1 to S6, H3, H5]
   - **You see:**
     - 0.5 s plus 2 s is up to 1.4% off from cold;
     - the time rises 0.8 to 0.9% over the first 60 s;
     - a 33 s cycle worth 0.06 to 0.21%;
     - queued behind heavy work a short measurement lands within 0.13%, after 60 s of idle as far off as
       from cold;
     - on MI450, `do_bench` from a cold GPU lands 3.6% from its own hot result.
   - **Rule:** discard a warm-up, start every measurement from the same state, then stop when two
     windows agree.
   - **Check:** K7.
   - *Contrast:* on the runs we have, MI450 reaches 0.25% sooner and has no cycle (hedged as in outline
     A; MI450's one cold run is `[MI450: NEEDS UPDATE]`).
   - **Figure 3:** the warm-up from cold, both GPUs on one plot (outline A's Figure 5); the MI450 curve is
     a placeholder from its summary figure `[MI450: NEEDS UPDATE]`.

**Key takeaways (Part 1).**

## Part 2: Mistakes in how you explain the result

6. **Profiling while timing** [P1, P1b, P2]
   - **You see:** counter collection reads the power-bound GEMM 9 to 10% below the uninstrumented time,
     while the run takes 14 to 29% longer.
   - **Rule:** take times from uninstrumented runs, and use the trace only above about 5 us.
   - **Check:** K5.
   - *Parallel:* MI450 15 to 16%.
7. **Comparing on different GPUs or allocations** [A1, A2, A3, X1, X1b, X2]
   - **You see:** re-measured, the same memory agrees to 0.08%; a new allocation of the same data moves
     a GEMM up to 1.65% (about 0.2% with 8 sets) and a read up to 1.4% [R5]; another GPU 2.2% (4.2% with
     `do_bench`).
   - **Rule:** compare on one GPU, with many separately allocated copies, and name the GPU.
   - **Check:** K3, K8.
   - *Contrast:* on MI450, the GEMM below the limit spreads most between GPUs.
8. **Capping or locking the clock** [L1, L1b, L2]
   - **You see:**
     - the cap is not a lock: at a 1,670 MHz cap the GEMM runs at about 1,390 MHz and 18.6% slower;
     - under a cap a comparison depends on which of two clock levels each block lands at: zeros against
       random data is 20% free, 12% at 1,670 MHz, 0 to 4% at 1,700 MHz; the cycles barely change.
   - **Rule:** time at the default clock, report the measured clock, and compare work in cycles.
   - **Check:** K4.
9. **Drawing the roofline at the boost clock** [Q1, Q2]
   - **You see:** 58% of peak at the boost clock, against 84% at the measured clock.
   - **Rule:** use the measured clock.
   - *Parallel:* MI450's boost-clock roofline is 1.9 times the reachable one.
10. **Deleting instructions to find the bottleneck** [D1, D1s, D2]
    - **You see:** with realistic operands, removing the loop's loads gives 12.8% less time, of which
      2.3% is fewer cycles; MI450 13.5% and 4.1%; stale operands push the clock further.
    - **Rule:** compare in cycles at the real kernel's clock, with realistic operands.

**Key takeaways (Part 2).**

## The boost after idle time (about 600 words)

The same section as outline A's: not a rule to keep the GPU busy, but what idle time does to the next
kernel.
- Both GPUs boost after a short pause; MI450 for about 20 ms, MI355X for about one replay and then a dip
  [G2, G4, G5, G6].
- An isolated burst of 4 power-bound GEMMs after a near-idle gap is 3 to 8% faster, each GEMM timed by
  its own timestamps [G11]; a memory-bound read doesn't gain [G10]. A per-call timer reports the gaps and the wake-up, not the kernel [G1].
- The timing rule: decide whether the measurement should include idle time, and say so (K6).
- Placement, measured on both GPUs: on MI450 a power-bound burst after 20 ms of idle or light work gets
  back about 80% of its cold-start boost [G7]; on MI355X the same placement costs [G8].
- The open question: whether a schedule can plan for MI450's boost.
- **Figure 4:** both GPUs after a 5 ms pause, on one plot; the MI450 points come from its summary tables
  `[MI450: NEEDS UPDATE]`.

## The top step is a choice (about 700 words)

The same closing section as outline A's, in four steps:
1. our method is repeatable [RP1];
2. another GPU differs (block 7);
3. the curve ball: neighbours change the power-bound GEMM by up to 9%, and a real model runs at very
   different clocks [N1, N2, M1];
4. the open question of tile sizes and optimizations, for a future post.

Then Figure 5 (one axis from repeats to neighbours), the recipe-by-goal table and the checklist, numbered
to match the blocks.

## Ending

**Summary** (with **Try it** and **Limitations** as H3s under it, and the effect matrix as the recap
figure), Additional Resources, Endnotes and Disclaimers, as in outline A. The Summary can be short here:
the checklist already restates every rule.

## Size

| Section | Words |
|---|---|
| Opening, how to read, the clock section | 800 |
| 10 blocks at about 300 words | 3,000 |
| Key takeaways | 200 |
| The boost after idle time | 600 |
| The top step is a choice, recipes and checklist | 1,000 |
| Ending | 350 |
| **Total, contrast variant** | **about 5,950** |
| **Total, parallel variant** | **about 6,600** |

- **H2 headings:** 9: the clock section, Parts 1 and 2, the boost, the top step, Summary, Additional
  Resources, Endnotes, Disclaimers. "How to read each mistake" is an H3 in the untitled opening.
- **H3 blocks:** 10, one per mistake.
- **Figures:** 5 plus the recap matrix.

## Open runs this outline depends on

From the inventory's "Still to run":
- **MI355X:** none outstanding. E1 (quick and full), E2, E3, E4 (the ladder) and E6 are done. Figure 1's
  working version is `mre/results/blog/tools/fig_tools_full.png`.
- **MI450, deferred:** every `[MI450: NEEDS UPDATE]` placeholder, above all M450-1 for Figures 3 and 4.
- **Not runs:** the MI450 product name, the upgraded tutorial benchmarks, and legal review.
