# Review: kernel-timing post (claims inventory and outlines A, B, C)

I did not draft any part of this material; this is an independent review.

Scope, as requested: the claims inventory, the three outlines and `comparison.md`. Metadata linting,
the full Disclaimers, figure files and "Try it" commands are out of scope because there is no draft yet.
Source paths are written as `g950:` (`gfx950-gluon-tutorials/projects/benchmarking/`) and `g12:`
(`gfx12-gluon-tutorials/projects/benchmarking/`, at `816310e`, which is still HEAD). `U450:n` is
`g12:update_2215_mi450.md` line n. Outline line numbers are as of 8 Dec 2026, 15:40.

**Verdict:** Ready after fixes. The inventory is accurate for most of its rows and the recommended
shape (A with C's blocks) is sound. But four problems are shared by all three outlines and have to be
fixed in the inventory before drafting:

- the post's "strongest contrast" compares mismatched conditions;
- the clock-cap claim is cherry-picked;
- the do_bench error is attributed to the flush for a kernel where the flush is not the cause;
- the thesis figure mixes baselines and has wrong cells.

**Strengths to keep:**
- The inventory gives every claim its source, kernel type, status and cross-GPU agreement. 59 of 62
  rows match their cited source, and the status column is honest about quick-mode and open runs.
- Outlines A and C do all four of the opening's jobs, including how the post differs from "Measuring
  Max-Achievable FLOPs – Part 2". Reader-facing text in all three outlines contains none of the
  forbidden hardware unit names.
- A's recipe-by-goal table (with the "not comparable with the others" row) and B's honesty paragraph
  are the right instinct for "no single true time"; keep them.

## Blocking

1. **The "strongest contrast" compares a 60 s idle on MI355X with a cold start or a 20 ms pause on
   MI450, and calls both "a gap of a few ms".**
   - **Where:**
     - `A_hidden_variables.md:162-164`: "After a gap of a few ms, MI450 runs the next 20 ms about 20%
       fast, while MI355X runs them up to 26% slow."
     - `B_ladder.md:128-129` and `C_catalogue.md:81` say the same.
     - `comparison.md:58` calls it "the strongest pair".
     - Inventory rows G2 and G4.
   - **Problem, on MI355X:** the 26% is the first 5 ms after a 60 s idle (or a cold start), not "the
     next 20 ms". From 5 to 20 ms the same run is 11.2% slow (`g950:mre/results/stop/power_limit/summary.md:34`;
     cold starts at `:9`). After gaps of 3 to 10 ms it is 3.3 to 13.9% slow over 0 to 5 ms and 4.0 to
     8.6% over 5 to 20 ms (`:24-29`). These figures are throughput, while the post signs effects in
     time. In time, 26% lower throughput is about 35% longer, which is the figure `g950:HANDOVER.md:91`
     gives.
   - **Problem, on MI450:** "about 20%" is the cold start (`g12:mres/results/long/boost/summary.md:7`,
     time -20.2%). A pause needs 15 to 20 ms to come close: +18 to +19% speed-up, about -16% in time
     (`g12:mres/results/long/boost_short/summary.md:18-20`, which uses speed-up). After pauses of
     3 to 5 ms the speed-up is only +3.5 to +6.6% (`:15-16`). G4 itself mixes the time and speed-up
     conventions in one row.
   - **The fair pair already exists.** After a 5 ms pause, MI450's next 20 ms run 6.1 to 6.6% faster
     (`boost_short/summary.md:16`). After a 5 ms gap, MI355X runs 7.4% (0 to 5 ms) and 5.7% (5 to
     20 ms) slower (`power_limit/summary.md:26`), in the same throughput units.
   - **Fix:** quote matched gaps in one unit, for example "after a 5 ms pause, about 6% faster on
     MI450 and about 6% slower on MI355X". Rewrite G2 and G4 to give the gap length, the window and
     the unit.

2. **"Capped, zeros and random data tie" holds at one cap out of four.**
   - **Where:**
     - `A_hidden_variables.md:178-179`: "Capped, zeros and random data tie, while uncapped zeros are
       20% faster [L1b]."
     - `C_catalogue.md:122-123` makes the same claim.
     - `B_ladder.md:151`: "it hides the input-data effect".
     - Inventory L1b: "So a capped clock hides the effect … Same conclusion as L2."
   - **Problem:** compared with random data, zeros run 14.0% faster at a 1,400 MHz cap, 11.7% faster
     at 1,670 MHz (95% interval ±13.3), 10.1% faster at 2,000 MHz, and tie (+0.03%) only at 1,700 MHz
     (`g950:mre/results/blog/lock/summary.md:57-60`). What ties at every cap is cycles (-0.6 to -1.5%).
     The MI450 row L2 says the opposite of "same conclusion": "Even capped, randn and zeros differ by
     9 to 16%" (U450:173).
   - **Fix:** "In cycles, zeros and random data tie within 1.5%. In time they still differ by 10 to
     14% under most caps, because a cap does not lock the clock." Mark L1b's 1,700 MHz tie as a
     single point.

3. **do_bench's 21.6% on the 64 MiB read is not caused by its flush.**
   - **Where:**
     - Inventory F1: "`do_bench`'s write flush makes memory-bound kernels read slow (skinny GEMM
       +22.8%, read +21.6%)".
     - Effect matrix, row 8.
     - `A_hidden_variables.md:121-122`: "`do_bench`'s flush makes memory-bound kernels read 22 to 23%
       slow".
     - `C_catalogue.md:90`.
   - **Problem:** for the read, removing the flush makes the error larger: +28.8% with no flush and
     +25.7% with a read flush, against +21.6% as shipped (`g950:mre/results/blog/dobench/summary.md:63-65`).
     For an 11.8 us kernel the error comes from timing each call separately, which is a Part 1
     problem. The short GEMM behaves the same way: +49.7% with no flush (`:90`). The flush is the
     cause only for the skinny GEMM, which drops to +0.6% with a read flush and +0.3% with none
     (`:41-42`).
   - **The "why" is also wrong for the skinny GEMM.** A's explanation ("it changes the power state …
     doesn't empty the caches the way a real workload does", `:124-125`) does not explain it. A flush
     that writes leaves data the timed kernel has to write back, which is the mechanism of R4 and
     can be said without naming hardware.
   - **Fix:** split F1. The skinny GEMM is the write-flush lesson, with its own "why". The read and
     the short GEMM belong to "what you timed".

4. **The effect matrix, the thesis figure, has wrong cells and five different baselines under one
   heading.**
   - **Where:** `claims_inventory.md:140-160`, used as Figure 1 in A (`:52-59`) and C (`:42-46`), and
     as B's fallback "tornado" (`:65-67`). The heading says "Signed as the measured time against the
     recipe".
   - **Wrong cells:**
     - **Row 4, GEMM below the limit, "~0 (+2.8%)":** on MI355X, host gaps make it 4.4 to 7.4% slower,
       and 54% slower with 20 ms gaps (`g950:mre/results/blog/neighbours/summary.md:44-47`).
     - **Row 7, "-3.1% (about a third of the power-bound effect)":** on MI355X it is 3.1 / 20.3, about
       a sixth. "A third" is the MI450 ratio (U450:134).
     - **Row 5:** it holds percent-of-peak points, not signed time errors. Its MI450 pair, "50% against
       96%", is measured against a stripped-kernel ceiling (U450:110-114), not peak. The MI355X pair
       uses FLOP per clock times clock (`g950:mres/results/roofline_clock/summary.md:3`).
     - **Row 8:** the attribution in Blocking 3.
   - **Mixed baselines:** each row is measured against a different reference:
     - the recipe (rows 1, 2, 3 and 8);
     - random-normal data (row 7);
     - the kernel alone and back to back (row 4);
     - the run's own late level (row 6);
     - the uncapped run (row 9);
     - no reference at all, because it is an unsigned spread (row 10).

     Row 9's +6%, +33% and +18.6% hold only at a 1,670 MHz cap: at 2,000 MHz the power-bound GEMM is
     -0.4% (`lock/summary.md:27`).
   - **Fix:** correct the three cells. Put each row's reference in its label, state the cap, and move
     rows 5 and 10 out of a heat map of signed time errors (or draw them as a separate strip).

5. **An unsourced number in outline B.**
   - **Where:** `B_ladder.md:102`, Step 3: "the read not at all [I1b]".
   - **Problem:** the fills experiment ran no read kernel. It covers the power-bound GEMM, the short
     power-bound GEMM, the GEMM below the limit and the skinny GEMM
     (`g950:mre/results/blog/fills/summary.md`).
   - **Fix:** "the memory-bound skinny GEMM moves under 0.41%", or add the read to the fills run.

## Should fix

1. **The hooks and rules call the recipe "real", which contradicts "no single true time".**
   - **Where:**
     - `A_hidden_variables.md:26-29`: "compare the result with a careful measurement … is wrong by
       different amounts".
     - `A_hidden_variables.md:81`: "faster than its real time".
     - `C_catalogue.md:25-26`: "reports two power-bound GEMMs 18 to 21% faster than they run".
     - B's title options "a Number You Can Trust" and "an Honest Kernel Time" (`B_ladder.md:25-28`).
   - **Problem with H4 in particular:** the source presents it "for information only". It notes that
     `hipblaslt-bench` times with the CPU clock, "so a difference here is not only warm-up" (U450:375-377).
     The setup was also `--rotating 512`, not the tool's default.
   - **`comparison.md:52-53` is wrong about C.** It says C "states it in the opening". C's opening
     (`:23-32`) does not; only the shared recipe section does.
   - **Fix:** define "the reference" once in the vocabulary paragraph as a chosen condition. Then write
     "X% below the reference" instead of "wrong" or "real", and carry H4's caveat wherever it is used.

2. **The single clock explanation is contradicted by the post's own data.**
   - **Where:** `A_hidden_variables.md:140-143`: "anything that lowers its power raises its clock:
     lighter neighbours, idle gaps … Below the budget the clock stays near its maximum, and none of
     this matters much." C's clock section (`:60-63`) and B's step 3 reuse it.
   - **Idle gaps:** on MI355X they make the next 20 ms slower (G2), and 20 ms gaps make the GEMM 15.6%
     slower (G1).
   - **Kernels below the budget do move:**
     - MI450 below-limit GEMM: +2.8% after a heavy GEMM (U450:96), and +3.6% with a flush because the
       chip heats (U450:152).
     - It also has the largest spread between GPUs, 3.6% (X2).
     - On MI355X the same kind of GEMM is +4 to +7% with gaps (`neighbours/summary.md:44-46`) and +33%
       under a cap (L1).
   - **Fix:** add the second half of the mechanism in plain words: the limiter overreacts after idle
     on MI355X, and heat lowers the clock even below the budget. Or hedge the paragraph to the cases
     it covers.

3. **The host-gap conditions are timed differently from their baseline.**
   - **Problem:** in the neighbour run, the gap conditions are timed with "an event pair around every
     dispatch", while the baseline uses the kernel trace (`g950:mre/blog_neighbours.py:13-16`;
     `neighbours/summary.md:3`). Per-kernel events cost GPU time (T3), so part of G1's +30 to +80% on
     the 11.7 us read, and of the below-limit GEMM's +4 to +7%, may be the timing method, not the gap.
   - **Fix:** say what G1 isolates, or re-time the gap conditions with the trace. The MI450 run
     subtracts a spin kernel instead (U450:67).

4. **"MI450 settles faster" compares one run with a worst case over many.**
   - **Where:**
     - `A_hidden_variables.md:173-174`: "MI450 settles faster and has no slow cycle".
     - `B_ladder.md:117-118`.
     - Inventory S5.
   - **S5 can now be traced:** the MI355X "90 s + 20 s" is `g950:mres/results/existing/summary.md:322-325`,
     the worst error over every cold run. MI450's 20 s + 10 s comes from one 900 s run per kernel
     (U450:130, "each 'worst case' is one run").
   - **The verdict depends on the threshold:** within 0.05%, MI450 needs 136 s (S4), while MI355X is
     flat after 60 to 100 s (S2).
   - **Fix:** update S5's status and source. Then either hedge to "within 0.25% on one run" or wait for
     MI450's repeated cold runs, which are open.

5. **MI450's start-of-run boost is described three ways.**
   - **The three versions:**
     - S4: "up to 14% fast for about 50 ms" (U450:117).
     - G4: "about 20% fast for its first 20 ms (the limiter acts at about 24 ms)" (`boost/summary.md:7`).
     - U450:387: "the limiter reacts in 50 to 100 ms".
   - **Fix:** pick one definition of onset and of window and use it in every row. The explanation of
     `hipblaslt-bench`'s 18 to 21% depends on it.

6. **The "one curve" figure cannot be drawn from the MI355X data.**
   - **Where:** `A_hidden_variables.md:144-147` (Figure 4), also C's Figure 2 and B's Figure 3. The
     claim is "time against measured clock for every condition … on one curve. Most conditions take
     about the same number of cycles."
   - **Problem, neighbours and gaps:** in the MI355X neighbour and gap runs, the clock is the mean
     over the whole block, target and neighbour together (`neighbours/summary.md:3`). N1's "clock
     1,694 to 2,163 MHz" is therefore not the GEMM's own clock, and those points have no target clock
     to plot.
   - **Problem, zeros:** zeros need 6.5% more cycles than random data (`fills/summary.md:16`), so they
     sit off the random-data curve.
   - **Fix:** build the figure from MI450's lock demo (`g12:mres/results/sessions_gpu2/figs/lockdemo_gemm_pb.png`)
     and the MI355X fill and cap runs, or measure target-only clocks first.

7. **The instruction-deletion result: stale operands, and wrong arithmetic.**
   - **The arithmetic:** `A_hidden_variables.md:184-185` says "Deleting its loads makes it 27% faster,
     but only 6.5% of that is fewer cycles". 6.5% fewer cycles combines with a 28.8% higher clock as
     factors (0.935 / 1.288 = 0.726); it is not 6.5% of 27%.
   - **The operands:** the MI355X variants read stale registers and stale shared memory
     (`g950:mre/results/blog/ablation/summary.md:3`; README:26). On MI450, stale operands double the
     clock effect (U450:201), so D1 overstates the clock share.
   - **Fix:** lead with D2, which used realistic operands, or label D1 as stale. Phrase the result as
     "6.5% fewer cycles and a 29% higher clock".

8. **The hook's numbers are quick-mode, including the sign flip it depends on.**
   - **Where:** H6, used in A's opening and C's opening.
   - **Problem:** quick mode runs every condition at the mix's temperature, and the source treats it
     as safe only for effects "well above 0.5%" (`dobench/summary.md:5`; `mre/results/blog/README.md:21`).
     The -1.4% power-bound result is the sign flip the opening rests on. Its interval is tight
     (±0.10), but its temperature is not that condition's own: 58.8 C against 61.8 C
     (`dobench/summary.md:15-16`).
   - **Fix:** list H6 under "Must have: `--full`" in every outline.

9. **The spread between GPUs and processes has conflicting numbers.**
   - **Where:** `A_hidden_variables.md:200` ("across the GPUs of one node [X1]"), `B_ladder.md:133-134`
     and `C_catalogue.md:141`.
   - **Problem:** X1 covers 4 of the node's 8 GPUs (status re-run). The inventory also holds
     conflicting MI355X numbers for nearby quantities:
     - Z3's "1.4%" between runs is the range of 5 runs with 3 buffer sets (`g950:timing_notes.md:100-104`),
       while X1 gives 0.34% between processes on one GPU (`mre/results/stop/consistency/summary.md`,
       first row).
     - `g950:HANDOVER.md:210` says "Different GPUs differ by up to 17%".
     - H2 says 7.7%.
   - **Fix:** say "four GPUs of one node" until all 8 GPUs are run, and reconcile Z3, X1 and the 17% in
     the inventory before Part 4 is drafted.

10. **The checks cannot be run as written.**
    - **Where:**
      - `A_hidden_variables.md:104-105`: "memory traffic per launch, as measured by the GPU".
      - "Report the clock alongside the time" (`:153`, `:180`; C blocks 4 and 9).
    - **Problem:** the brief asks for rules that "say how to check that it was followed, so people and
      coding agents can apply it". These checks name no tool.
    - **Fix:** name one per check without naming units: an `amd-smi` metric, a `rocprofv3` counter, or
      `HIPBLASLT_BENCH_FREQ=1`, as the Max-FLOPs Part 2 post does. Give each check a pass threshold;
      "should not change when you double the number of copies" (`:115`) needs one, given R5's 0.3 to
      0.5% placement spread.

11. **B's H2 count is wrong.**
    - **Where:** `B_ladder.md:182-183` says "12" and "Folding steps 0 to 6 under one H2 … gives 7";
      `comparison.md:14` repeats it.
    - **Problem:** Steps 0 to 6 (7), the top step, the detours, the harnesses, Summary, Additional
      Resources, Endnotes and Disclaimers make 14, or 15 with "Try it". Folded, the count is 8. Even
      folded, B sits at the top of the corpus's middle half of 7 to 11 H2 sections
      (`STYLE_GUIDE.md:57`).

12. **C's numbering is inconsistent.**
    - **Eleven against twelve:** the title and description say "Eleven" (`C_catalogue.md:14`, `:18`),
      but the body has 12 blocks.
    - **Mixed numbering:** "Mistakes 3 to 9 and 11 refer back here" (`:62-63`) uses the ticket's
      numbers, although `:179` says the post uses its own. In C's own numbering it leaves out block 10,
      the roofline, which is the most clock-dependent block of all.
    - **Fix:** settle the count before the title is fixed.

13. **B's opening and first step have no numbers from B's own harness yet.**
    - **No opening number:** `B_ladder.md:36-40` has only **New**%.
    - **Step 1 uses another harness:** Step 1's "from 9.4 to 2.72 us" (`:81`) is a loop with one event
      pair around the whole loop (`g950:updates/progress_update.md:38`). Step 0's harness puts an event
      pair around each kernel, which per §1 of that update adds about 9.4 us more per iteration
      (`:32`).
    - **Step 0's zeros look like a strawman:** most naive benchmarks use `torch.randn`. Putting zeros
      in step 0 makes step 3 worth 20%.
    - **Fix:** justify the naive harness from public examples, and label every step's "Moved" as "on
      its own" until the ladder run exists.

14. **R4 attributes MI350X data to MI355X.**
    - **Where:** inventory R4: "one 256 MiB read before timing removes it, and 512 MiB adds nothing"
      (MI355X).
    - **Problem:** the read-size table that shows "512 MiB adds nothing" is from MI350X
      (`g950:updates/progress_update.md:108-115`).
    - **Fix:** mark that half of the row as MI350X or drop it.

15. **H3d's "21 times" should not be quotable.**
    - **Problem:** 3.59 / 0.17 is a ratio of two medians over 5 shapes × 3 episodes. The suggested
      replacement, "3.4 times (p 0.005)" (U450:351), is paired over all 11 v8 shapes, including the 6
      that use part of the GPU (U450:289-290), not the power-bound shapes the row describes.
    - **Fix:** mark H3d as "do not quote" and give the 3.4× its real scope.

16. **A recipe-table cell combines two different metrics.**
    - **Where:** `A_hidden_variables.md:233`: "0.15 to 0.34% (S1); 0.17 to 0.24% (H3)".
    - **Problem:** S1 is MI355X's worst offset from the run's own late level. H3 is MI450's median
      shift from cold to the same rule's own hot result.
    - **Fix:** use one metric per column, or split by GPU.

## Consider

1. **Titles and descriptions:** A1 (96 characters) and B1 (95) sit at the corpus's 90th percentile
   (95, from `reference_posts/manifest.json`), and A3 needs a subtitle. All descriptions are within 150
   characters, but the stated counts are slightly off: A's is 140 (stated 143) and B's is 137 (stated
   138).
2. **H2 counts:** A's 9 assumes "Try it" and "Limitations" are not H2s; if they are, A has 11. C also
   writes "How to read each mistake" as an H2, which makes 10. State the levels in the outline.
3. **Mermaid:** U450 contains two Mermaid flowcharts, the rule-selection chart (U450:216-222) and the
   cold-shift chart (U450:280-286). If the rule section is ported, render them as images; no published
   post uses Mermaid (`STYLE_GUIDE.md:75`, `:330`).
4. **Tool modes need plain-word introductions:** "PMC", "ATT" and `--pmc` (`A_hidden_variables.md:81`,
   `:251`; `B_ladder.md:149`; `C_catalogue.md:111`). They are tool modes rather than hardware units,
   so this is not a ground-rule breach.
5. **Overlap with published posts:** besides Max-FLOPs Part 2, `jax-profiler` (2024, statistical
   comparison of runs) and `agent-kernel-arena` (coding agents benchmarking kernels) touch Part 4 and
   the agent audience. Max-FLOPs Part 2 recommends `trig_float` inputs; I1b shows trig within 0.87% of
   random data on MI355X, which is worth one sentence.
6. **Units:** "X% faster" means X% less time throughout. Say so once: zeros at "20% faster" are 25%
   more throughput.
7. **Small number fixes:**
   - S1's "about 30 times the GPU time" is 37× per run (74 s against 2 s,
     `mres/results/quick_vs_repeatable/summary.md:13-15`).
   - T4's "within 1.4% above that" is within 1.4% in either direction (`g950:kernel_timing.md:166`,
     `timing_notes.md:91`).
   - `A_hidden_variables.md:66-67`, "the GPU spends 2.72 us on it": in the loop the kernel takes
     2.95 us, and 2.72 us is the graph time.
   - P2's "2 to 4 times longer" is 1.9 to 3.0× for the power-bound GEMM; only the below-limit GEMM
     reaches 4.4× (`g12:mres/results/sessions/report.md:194-200`).
   - S2's 0.75% drift is 0.8 to 0.9% in `power_clock.md:255-256`.
8. **R1's "power-bound GEMM 5% faster"** comes from one 5-minute experiment. The rotation sweep
   disagreed ("1 to 2% slower", `HANDOVER.md:220`; `cache_rotating_buffers.md:504-507`), and
   do_bench_cudagraph's -5.1% (F1) supports the 5%. Cite both.
9. **Reader names:** A Part 4 calls the same kernel "the kernel that uses part of the GPU"
   (`:202-203`), while the inventory's name for it is "GEMM below the power limit". Pick one.
10. **The 33 s cycle:** if S3's "57 to 72% of the variance" is quoted, give the cycle's size too (0.06
    to 0.21% of a power-bound GEMM's time, `power_clock.md:253`). Otherwise it reads as large.
11. **Unlisted dependency:** "Try it" depends on the upgraded gfx950 tutorial benchmarks (the other
    deliverable in the ticket). Add it to each outline's "Open runs".
12. **MI450 in the contrast variant:** `comparison.md:56-62` lists five places, but A's contrast variant
    also uses X2 (`A_hidden_variables.md:202-203`), which makes six. The product-name decision is still
    open; note that `power_clock.md:219` writes "MI450X".

## Checked

- **Numbers verified:**
  - 59 of 62 inventory rows match their cited source in value and configuration. The other three:
    H1 and H2 exist only in the ticket body, as the inventory says, and S6 is open with no data.
    Nine of the 59 rows have findings above: F1, G2, G4, L1b, R4, H3d, Z3, S5 and T4.
  - Effect matrix: 44 cells checked, 3 wrong and 1 misattributed (Blocking 4).
  - Every number in the three outlines traces to an inventory row except B's "the read not at all"
    (Blocking 5) and B's **New** placeholders.
  - Recomputed: 9.4 / 2.72 = 3.46; 3.59 / 0.17 = 21.1; P2d -15.2% and -15.9%; 1,537 / 1,340 = 1.147;
    2,400 / 1,244 = 1.93; and the title and description lengths.
- **The ground rule on hardware units:** no Infinity Cache, L2 size, XCD, PPT, TCP/TA, WMMA/MFMA, TDM,
  `.cg`/`.cs` or tag-RAM term appears in the reader-facing text of A, B, C or `comparison.md`. The
  inventory uses them only in source notes and in the list of working figures, which it already flags
  for redrawing.
- **Mermaid and GitHub alerts:** none in the outlines.
- **Commands executed:** none (no "Try it" yet). **Validator:** not run (no `README.md` draft).
- **Private material:** nothing from `private/` was read or quoted.
