# Review: From a Naive Loop to a Repeatable Kernel Time: A Benchmarking Ladder for AMD Instinct GPUs

Independent review of `redesign-b/README.md` as it stood on 10 Dec 2026 (file time 15:28), against the claims
ledger of 16:52 the same day and the source trees as they are now. I did not write any part of the draft. No GPU
commands were run and no file other than this one was changed.

**Verdict:** Needs another draft — almost every number traces to its source and the validator is clean, but the
clock and cycle material is stale against the current ledger (C1 to C9, K4, O1), endnote [a] does not describe the
tests behind about a dozen claims that cite it, a newcomer would lose the thread in several places (no code after
step 0, terms used before they are defined, three sign conventions), and the figures need one more design pass.

**Strengths to keep:**

- **The framing.** The hook compares two standard tools with each other and needs no "correct" method; "There is
  no single true kernel time" and "Step 4 is a reference condition, not a claim about the true time" hold
  throughout, as DECISIONS.md asks.
- **The per-step template** (Ladder result, Method, Why, Separate experiment, Rule, Check). Each step has its own
  one-variable evidence beside the cumulative ladder, the two are labelled apart ("its own baseline"), and the
  draft says the effects are not additive. `hipkittens-gemm-ladder` is the published model for this shape.
- **Plain reporting of awkward results.** The power-bound GEMM's ladder is not monotonic and step 3 is reported as
  +4.3%; "We did not time the same GEMM inside the model"; Table 2 warns "don't compare them with each other";
  Figure 2 is drawn from real traces and its caption says what the trace distorts.

## Blocking

1. **Cycle counts and clocks use the mean clock; the ledger now defines cycles with the slowest XCD's clock, and
   one range is superseded** — `README.md:286`: "even though it needs 6.5% more cycles: its clock rises from 1,666
   to 2,227 MHz"; `:298`: "about 560 MHz higher"; `:489-490`: "the difference in cycles stays between 0.6 and
   1.5%"; `:496-497`: "58% of peak throughput ... versus 84% when you use its measured clock"; `:505-506`: "cycles
   fall by 2.3% and clock rises by 12.1%"; `:296-297` and `:583` (check K4); Figure 3's axis "Measured mean clock
   (MHz)".
   Problem: every one of these matches its original source, where cycles are time x the mean clock of the eight
   compute dies. The ledger has since measured that this overstates cycles by 1.3 to 8.3% and that the slowest
   die's clock is right within -0.3 to +0.5% (C6, `mre/results/blog/checks/clock/summary.md`), and says so in K4.
   Both values, from `mre/results/blog/cycles_clock/summary.md`, `fills/summary.md`, `ablation/summary.md` and
   `mres/results/roofline_clock/summary.md`:

   | Draft (mean clock) | Current ledger (slowest clock) | Row |
   |---|---|---|
   | zeros need 6.5% more cycles | 9.5% more (325,638 against 297,519; 9.38% in the cap run) | C3, C7 |
   | clock 1,666 to 2,227 MHz, "about 560 MHz higher" | 1,589 to 2,182 MHz, about 590 MHz higher | I1, K4 |
   | capped cycle difference "between 0.6 and 1.5%" | -0.6 to +1.6%; +0.7 to +0.9% in the two runs whose clocks are within 30 MHz. C2 says it "supersedes the L1b cycle range", and that the sign depends on the clock used | C2 |
   | 84% of peak at the measured clock | 87.9% (88.1% in C7) | Q1, C7 |
   | loop loads removed: cycles -2.3%, clock +12.1% | cycles -1.3%, clock +13.2% (296,918 against 300,764; 1,845 against 1,629 MHz) | D1 |

   K4 as written ("Sample `amd-smi metric` at a few points in a separate long run, away from a short timed
   region") is the 9 Dec wording. The current K4 reads `amd-smi metric -g <gpu> --clock` while the kernel runs back
   to back, with AMD SMI 26.5.0 or later, uses the slowest die's clock, and gives its accuracy: within 0.3% below
   the power limit, 1.5 to 2% high at it, 33 to 44% off with gaps or a neighbour in the window (C5).
   Fix: recompute the five rows with the slowest clock, say once which clock the post reports, replace K4 in step 3
   and in the checklist with the current row, redraw Figure 3 on that clock, and add the endnote [c] that
   redesign-a carries for C5 and C6.

2. **"224 to 256 MiB" is two GPUs' numbers given to one** — `README.md:230-231`: "On MI355X, make one read pass
   ... Without it, the first 224 to 256 MiB of reads measure longer than later ones."
   Problem: `cache_rotating_buffers.md:823-827` gives 256 MiB on MI355X ("exactly its first 16 dispatches (256 MiB /
   16 MiB); the 17th is normal") and 224 MiB on MI350X ("On MI350X it is 14 dispatches (224 MiB ..."). The ledger
   row R4 merged the two; MI350X is not in the post.
   Fix: write "the first 256 MiB of reads".

3. **Endnote [a] does not describe the tests behind the claims that cite it** — `README.md:643`: "Testing
   conducted by AMD from December 7 to 9, 2026. Kernels: a 1 MiB and a 64 MiB read; a skinny GEMM ...".
   Problem, each checked against the source file and its git dates:
   - **Dates.** At least these cited numbers were measured before 7 Dec: 9.4, 2.95, 2.72 and 1.55 µs (T1,
     `kernel_timing.md`, 23 to 24 Nov); 2.5 and 7.2 µs, the 1.4% read, the 4 to 5% and 6 to 23% instruction-cache
     numbers (T2, R5, F3, `updates/progress_update.md` and `icache.md`, 24 Nov to 1 Dec); 2.4 to 3.3 µs (T5);
     1.65%, 0.2% and 0.08 to 0.09% (A1, A2, `cache_rotating_buffers.md`, 23 to 30 Nov); 512 MiB (R3, 2 Dec); the
     33 s cycle and the 0.8 to 0.9% drift (S2, S3, from 24 Nov); the Qwen3 clocks (M1, `llm_power/README.md`,
     20 to 22 Nov). The software pins did not change (`environment.txt`, captured 24 Nov), so only the dates are
     wrong.
   - **Kernels not listed.** The short GEMM of the hook and of line 257 (2048×2048×1024); the 128×128-tile
     4096×4096×7168 GEMM behind "1.65%"; the tiled read behind "1.4% for a read"; the empty kernel (K1); the
     16 MiB read (R4); the synthetic straight-line code (F3); and the tutorial's v9 kernel itself, which the
     instruction-deletion test uses (`ablation/summary.md`: "v9, 4096 x 4096 x 8192"), not the AITER port.
   - **Tools and spread.** No rocprofv3 version (1.3.2 in `environment.txt`), no AMD SMI version (26.2.0 at the
     time, `checks/clock/disruption.md`; O1 says the version matters), and no run-to-run spread, which
     STYLE_GUIDE.md §7 lists as part of the record.
   - **Copies.** The endnote says "at least 32" copies; the rule at line 228 says "at least eight"; step 5 quotes an
     "eight-set rotation". Z3 gives 0.34% between processes with 8 or more sets and 0.19% with at least 32.
   - **The current state of the node.** On the driver and firmware installed on 10 Dec (amdgpu 6.19.14, power
     firmware 04.86.18.00) the same power-bound GEMM measures 221.45 µs at 1,348 MHz
     (`mre/results/blog/strip/summary.md`), against the draft's 187.05 µs reference (`ladder/summary.md`,
     amdgpu 6.16.6; 1,591 MHz on the slowest die in the uncapped run of `lock/summary.md`). The draft's numbers
     match their snapshot; the source has moved on by 18%. Redesign-a says this in its endnote [c] ("its times are not comparable with [a]").
   - **Uncited numbers.** The Limitations paragraph (`:621-624`: "0.4 to 0.7% longer (up to 3.4% ...)", "less than
     2%") cites no endnote.
   Fix: give the true date range, list every kernel, add the tool versions and a spread sentence, settle 8 against
   32 copies, state that [a] is the older driver, and cite [b] in Limitations.

4. **Open placeholders the authors already track** — `README.md:3-4, 25, 150, 606-614, 684-685`: author names,
   the date and the 2027 copyright year, `[STEP 0: NEEDS PUBLIC EXAMPLES ...]`, `[TRY-IT: NEEDS THE UPGRADED gfx950
   TUTORIAL BENCHMARKS]` with a comment in place of commands and no pinned tag on the repository link, the MI450
   product name and CPU, and legal review of every performance claim.
   Problem: each blocks publication (a "Try it" that cannot run; unpublished product name; legal clearance per the
   rocm-blogs PR template). Also to rename before submission: the folder (`redesign-b` is not a slug), the
   `redesign-b-` anchor prefix and `kernel-timing-b-thumbnail.png`.
   Fix: resolve them in the tracked list; nothing further here.

## Should fix

### Facts and argument

5. **The clock-cap and stripped-kernel detours give advice the current ledger no longer supports** —
   `README.md:492`: "**Rule.** Time at the default clock, report the measured clock, and compare work in cycles.";
   `:510-511`: "Compare stripped kernels in cycles at the real kernel's clock, with realistic operands."
   Problem: C1 shows cycles are constant only below about 1.9 GHz: the same instructions need 5.0% more cycles at
   2,238 MHz and 8.7% more at 2,183 MHz with zeros. So "compare work in cycles" between two default-clock runs
   reports a difference in work where there is none; the draft's own step 3 does this ("it needs 6.5% more
   cycles") without saying that the instructions are identical. C9 replaces both rules with one question, "will
   this kernel run for real?": if yes, leave the clock alone (post-ReLU inputs: 21.2% less time at the default
   clock, the same within 1.3% at a matched clock); if no, bring the stripped kernel to the real kernel's clock
   with a cap, read the clock it reached and scale (18.8% less time at its own clock, 3.3% at the real kernel's;
   stale operands 14 to 37% against 3.4%). C9 also weakens "with realistic operands": at the matched clock stale
   and random operands agree. Redesign-a carries this treatment (its "A kernel you will run" and "A kernel you
   won't run" sections, endnote [c]).
   Fix: replace the two detours with the C9 treatment, and keep "a cap is not a lock" as the reason the clock
   reached has to be read.

6. **The 1 MiB read's graph-replay time has three values** — `README.md:186-187`: "The kernel runs for 2.95 µs by
   its own timestamps, and graph replay reports 2.72 µs per dispatch"; `:174`: "−14.9% relative to step 4";
   `:321-322`: "settle at 11.78 and 2.25 µs".
   Problem: step 1's ladder result puts graph replay on one set of buffers at 1.91 µs (`ladder/summary.md`), and
   step 4 at 2.25 µs. The 2.72 µs is a 23 Nov run of a differently configured read (`kernel_timing.md:124`). A
   reader who does the arithmetic finds the same quantity 42% apart inside one section. The 2.95 µs is also a
   kernel-trace reading of a kernel shorter than the "about 5 µs" below which line 471 says not to use the trace.
   Fix: take the three numbers from the 9 Dec tools sweep on the ladder's own kernel (`tools/summary.md`, full
   mode: one pair around a plain loop 8.93 µs, graph replay 2.23 µs, kernel trace 2.65 µs), or say that this is
   another read.

7. **Heat is given as the cause of an effect the source attributes to the power limit** — `README.md:303-305`:
   "Heat can lower the clock even below the power limit: on MI450, a flush or a power-bound neighbor increases the
   measured time of a GEMM below the limit by 3.6% and 2.8%".
   Problem: `update_2215_mi450.md:166-169` attributes the 3.6% to heat ("the flush heats the whole chip (socket
   105 C against 99 C)"). For the 2.8%, its table (`:96-100`) says the mixed block is at the power limit ("yes
   (alone: no)") and "the kernel before sets the clock the next one starts at"; it does not mention temperature.
   Fix: give heat as the cause of the 3.6% only, and describe the 2.8% as a block that reaches the power limit.

8. **"Unchanged within 0.1%" claims more than the interval allows** — `README.md:546-547`: "next to another
   power-bound GEMM it is unchanged within 0.1%".
   Problem: `neighbours/summary.md` gives +0.10% with a 95% interval of ±1.12 points (quick mode, four rounds,
   timed from the kernel trace). The 9.0% and 6.5% carry ±1.11 and ±0.95.
   Fix: write "unchanged within the run's ±1.1%", and give the intervals once.

9. **"Re-measured minutes apart" is not what the source measured** — `README.md:535`: "Same GPU, same memory,
   re-measured minutes apart | within 0.08 to 0.09% | within 0.03 to 0.05%".
   Problem: the MI355X numbers are the standard deviation of the difference between two passes of one 8 s script
   under the kernel trace (`cache_rotating_buffers.md:97-105`: "(`python mre_alloc.py`, 8 s) ... in two passes").
   The MI450 numbers are the "block SD (same allocation)" of 20 to 30 s blocks (`long_runs_mi450.md:380-385`).
   Neither is a bound ("within"), and neither source shows minutes between the measurements.
   Fix: write "re-measured in the same run (standard deviation)" unless a source for minutes exists.

10. **The hook is never resolved, and one of its kernels is not in the post** — `README.md:55-59`: "4% more time
    ... for a power-bound GEMM, 30% more for a skinny, memory-bound GEMM, 33% more for a short GEMM, and 37% more
    for a 64 MiB read ... Neither tool is wrong: each measures a different set of conditions."
    Problem: the numbers are right (`dobench/summary.md`, full mode: 184.20/177.60, 242.02/185.76, 14.51/10.91,
    14.45/10.56). But the draft does not say which conditions differ (redesign-a does, in one sentence: one times
    each call alone after flushing the cache, the other times many calls back to back on inputs already in cache).
    The body then gives each tool against step 4 in three places (lines 160-165, 189-190, 246-257) and never puts
    the pair side by side, so a reader cannot see where 37% comes from (+23.0% and -10.2%), or why `do_bench`
    reports *more* than `do_bench_cudagraph` for the power-bound GEMM (-1.6% against -5.2%). The short GEMM is not
    one of the ladder's kernels and is not in endnote [a]. The ledger's H10 row has the same comparison on the
    ladder's launch-bound kernel (1 MiB read: 6.60 against 1.92 µs, +244%), which redesign-a now uses.
    Fix: build the hook from the ladder's three kernels (4%, 37%, 244%), say in one sentence what each function
    does, and add a four-row table of both tools against step 4 where the ladder places them.

11. **The repeatability claim hides where the spread fell, and step 4 changes two things** — `README.md:75-76`:
    "For the 1 MiB read, the spread across three processes dropped from 31% at step 0 to 1.3% at step 4."
    Problem: `ladder/summary.md` has the range at every step. The 1 MiB read's fell at step 1 (31.2% to 2.9%), the
    64 MiB read's at step 1 (22.7% to 0.18%, then 1.69% at step 3), and the power-bound GEMM's only at step 4
    (1.64% to 0.02%). Step 4 adds a warm-up to the stopping test *and* replaces about 100 launches with eight 5 s
    blocks; the draft names both (lines 325-327) but credits "settling" (line 594). The comparison does not
    separate a settled GPU from a measurement about 2,000 times longer (40 s against about 19 ms for the GEMM).
    Fix: add the range per step to the ladder table (item 17), and say that step 4's gain in repeatability comes
    from both changes.

12. **Five of six figures are never referred to in the text** — the only reference is `README.md:486`: "(see
    [Figure 3](#redesign-b-step-3-use-realistic-input-data))", which links to a section, and sends the reader of
    the cap detour back 170 lines to a figure placed before caps are introduced.
    Problem: Figures 1, 2, 4, 5 and 6 are never named in prose, so the reader is not told when to look or what to
    see. Figure 4's main feature (+40% and -21% in the first 50 ms) belongs to the boost section, which does not
    mention it; step 4's text is about panel B only.
    Fix: introduce each figure by number in the sentence before it, and give Figure 3 a target of its own.

### Structure and reader test (owner's priority 1)

13. **The walkthrough shows code for the naive loop only** — `README.md:178`: "**Method.** Capture at least 4 ms
    of launches in a graph."; `:216`: "Rotate through copies of every tensor"; `:325-326`: "use a stopping test
    based on consecutive measurement windows".
    Problem: this version's promise is "build a harness one change at a time", and steps 1 to 4 are prose. A
    developer new to this does not know how to capture a graph from Python, how to index a rotation inside it, how
    long a window is (W2: 10 s, or 33 s at the power limit), or how to read the clock. "Try it" is a placeholder,
    so the body has to carry it.
    Fix: add five to ten lines of Python per step that extend the step 0 listing, and say what was omitted.

14. **Terms are used before they are defined, or never defined** — quoted with the line of first use:
    - `:55-57` "power-bound GEMM", "skinny, memory-bound GEMM", "short GEMM": the first two are defined at
      line 100, after the hook, Figure 1 and the roadmap; "skinny", "short" and "GEMM" are never glossed, and the
      shapes are only in the endnote.
    - `:61-64` "event-timed loop", "The settled protocol at step 4", "that reference": the ladder has not been
      introduced.
    - `:161` "a writing flush": a flush is first explained at line 242; "read flush" and "write flush" follow
      without a definition of either.
    - `:178` "graph", "replay": never explained. Line 183 says what a replay achieves, not what a graph is.
    - `:186` "per dispatch": "dispatch", "launch", "call" and "kernel" alternate for one thing ("100 launches",
      "before every call", "per dispatch").
    - `:196` "the back-to-back floor": not defined, and given for MI355X only (the ledger has 1.24 µs for MI450).
      The reader is not told how to find it on another GPU.
    - `:224` "a GEMM below the power limit": first use; its shape and that it is a smaller GEMM are in the endnote.
    - `:249` "`.cg` loads", "default loads", "compute-bound": none explained.
    - `:282-286` "cycles": see item 15.
    - `:404` "one replay of four dispatches"; `:443` "a 600 W load".
    - `:460-464` "`rocprofv3 --pmc`", "thread trace", "kernel trace", "Counter collection": redesign-a defines the
      three in two sentences; this draft does not.
    - `:494-500` "roofline", "the boost clock": the first is never defined; the second uses "boost" for the
      GPU's maximum clock, six sections after "boost" was defined as the temporary rise after idle time.
    - `:504-507` "main-loop loads", "stale operands"; `:526` "two fewer K tiles".
    - `:196` "(K1)": the K numbers appear from step 1; the checklist that explains them is at line 578.
    Fix: move the vocabulary paragraph above the first use and add graph, replay, dispatch, flush and cycles to
    it; give each kernel one plain description with its shape in a five-row table.

15. **"Cycles" carries three rules and is never defined** — `README.md:282-283`: "A higher clock can reduce time
    even when the kernel uses more cycles."; `:492`; `:510`; `:583`: "also compared in cycles".
    Problem: nowhere does the draft say that time is cycles divided by clock, or that cycles here are computed as
    measured time times measured clock, not counted. A newcomer cannot follow step 3's "Why", Figure 3, either
    detour or K4. Redesign-a opens its clock part with exactly these two sentences.
    Fix: add them at step 3 before the first use, with the one worked example the figure shows.

16. **Sign and unit conventions switch** — the same kind of change is written four ways:
    - the hook, `:55`: "reports 4% more time than";
    - ladder results, `:117`: "the loop reports −27.5%" (signed, against step 4);
    - separate experiments, `:223`: "reports 9.9% less time";
    - the boost, `:401-405`: "throughput over the next 20 ms is 18 to 19% higher ... about 6% lower", then `:406`:
      "349 versus about 188 µs per dispatch" in the same paragraph;
    - `:440-445`: "about 17% less time ... recovers 4 to 17%" (two meanings of 17% two lines apart), then "8.5%
      less time ... yet throughput over the next 5 ms is 11.7% lower";
    - Figure 5: panel A plots time (up is slower), panel B dispatch rate (up is faster);
    - Table 2: "Worst offset" and "Median shift", unsigned;
    - `:462`: "1.9 to 3.0 times as long" beside percentages; `:594`: "24 percentage points".
    Problem: DECISIONS.md says "throughput and time are never mixed in one comparison"; lines 401-408 and 440-445
    and Figure 5 do. The reader has to re-derive the direction of "good" at each change.
    Fix: one convention for the whole post, change in reported time with minus meaning less time, and convert the
    throughput results (the ledger notes -26% throughput is about +35% time).

17. **Several passages carry more numbers than a reader can hold, and the ladder itself has no table** —
    - `:185-191` (step 1, separate experiment): 9.4, 2.95, 2.72, 2.5, 7.2 µs, 0.1%, 12 µs, 64 MiB, 23 to 26%,
      across two GPUs and three tools, in five sentences.
    - `:258-264` ("Cold instructions"): 4 to 5%, 6 to 23%, 10 to 13%, 1 to 3%, "8 or more", "5 to 8 programs",
      with one sentence of 60 words.
    - `:285-291` (step 3): 20%, 6.5%, 1,666, 2,227, 0.41%, 3.1%, 0.83%, 33%.
    - `:333-338` (step 4): 2 s, 0.5 s, 1.4%, 0.8 to 0.9%, 60 s, 33 s, 0.06 to 0.21%, 0.13%, 60 s, 0.6 to 0.9%.
    - `:401-408` (boost): fourteen numbers, two GPUs, two units.
    - `:460-467` (profilers) and `:484-490` (caps).
    - `:550-555` (Qwen3): six ranges in two sentences.
    Problem: STYLE_GUIDE.md §6 says "Put the headline in a table, not only a chart". The ladder's results exist
    only as Figure 1 and as sentences spread over five steps.
    Fix: one ladder table (step by kernel: µs, change against step 4, range, clock), then small tables for the
    pause results (pause length by GPU, one unit), the profilers (tool, reported time, wall time, by GPU) and the
    model's clocks (phase, clock, share of time at the limit).

18. **Mechanisms are asserted without an explanation a newcomer could follow** —
    - `:101-102` "*power-bound* when the GPU lowers its clock to stay within its power budget": the draft never
      says that the clock is variable, that there is a power cap (1,400 W here) or who lowers the clock.
    - `:281` "Data with less switching activity draws less power": say that fewer bits change value.
    - `:275-276` "the short measurement starts straight after idle and includes a period of lower clock": the
      reason is in the boost section 120 lines later; link forward.
    - `:228-229` "pass twice the size of the GPU's largest cache": why twice, how large that cache is (not given
      for either GPU), and how many copies that means for a tensor of a given size. The ledger has the formula
      (W3: max(8, ceil(384 MiB / D) + 1)); the draft has no worked example.
    - `:250-252` "The writing flush favors loads that keep less data in cache": DECISIONS.md has the reason in
      one sentence; the draft has the conclusion only.
    - `:335` "The clock also oscillates with a period of about 33 s": no consequence is drawn. Redesign-a's rule
      says to measure over a whole cycle; this rule does not.
    - `:396-408` the boost: no reason is given on either GPU. `power_clock.md` has one that needs no hardware
      names (the limit acts on power averaged over the last tens of milliseconds, so after a pause the kernel
      starts with headroom until the average catches up; on MI355X the limit then overshoots).
    Fix: one sentence of cause at each place, in the plain terms above.

19. **Several sections do not state their point first** —
    - `:98-105`: "## The ladder" opens with a glossary.
    - `:174`: each step opens with numbers for a change not yet described ("The 1 MiB read goes from +699% to
      −14.9%"); the Method follows. One sentence of what changed should come first.
    - `:396-397`: "The useful question is how long it lasts, and what happens after it." The answer (about 20 ms
      on MI450; one replay, then about 20 ms below steady on MI355X, so the same pause helps one and hurts the
      other) is in the middle of the next paragraph.
    - `:420`: "In a separate MI355X test, we timed each GEMM in a four-dispatch burst by its own timestamps."
      The point arrives in the Rule, ten lines on.
    - `:460, 484, 496, 504`: each detour gives Evidence, then the Rule.
    Fix: lead each with the conclusion in one sentence.

20. **The boost section reads as if it contradicts itself** — `README.md:404-405`: "After the same 5 ms pause,
    throughput over the next 20 ms is about 6% lower"; `:421-422`: "the burst measures ... 3 to 4.5% less [time]
    after 5 to 20 ms".
    Problem: both are right (`mre/results/stop/power_limit/summary.md`: -7.4% and -5.7%;
    `gemmgap/summary.md`: -3.4 to -4.4%), because a burst of four GEMMs is exactly the one boosted replay. The
    draft never says so, and the units differ.
    Fix: say that the four-GEMM burst is the first replay, in the same unit as the paragraph above.

21. **Length, repetition and material to cut or move** — the validator reports about 6,044 words against a
    corpus median of 2,870.
    - Said three to five times: step 0's ranges 2.3%, 23%, 31% and step 4's 0.02%, 0.34%, 1.3% (`:61-63`, `:75`,
      `:118-119`, `:369-371`, `:595`); 1.65% against 0.2%, 2.2% against 4.2%, and 0.19% (`:380-383`, Table 1,
      Figure 6 panel A, `:521-522`).
    - `:258-264` "Cold instructions": a different subject from data flushes; one sentence and the rule would do.
    - `:253-255` MI450 flush: one sentence without "L2".
    - `:476-480` `do_bench_proton`'s environment variable: move to the note box at line 159.
    - `:494-500` the roofline detour: two sentences cannot teach a roofline; fold into the clock material or cut.
    - `:440-449` scheduling: the open question needs two sentences.
    - `:622-625` translation cache: detail of no use to the reader (DECISIONS.md); keep "we have not found why".
    Fix: cut or move as listed; the tables in item 17 remove most of the repetition.

22. **Check K1 cannot be run as written on another GPU; the rule and the endnote disagree on copies** —
    `README.md:196-197`: "It should report within 10% of the back-to-back floor: 1.55 µs on MI355X."
    Problem: the check compares the reader's harness with a number only we have, for one GPU. See also Blocking
    item 3 on 8 against 32 copies, which leaves the reader without a number to use.
    Fix: give MI450's 1.24 µs, and say how to find the floor (the smallest time per kernel as the graph grows).

### Figures (owner's priority 2)

I opened all six PNG renders and the thumbnail, and read `make_redesign_figures.py`. The plotted values match the
text and the source JSON wherever I could check them (listed under Checked).

23. **Across the figures: colours change meaning, minus signs are hyphens, and the chrome outweighs the
    takeaway** —
    - **Colour.** Blue and rust mean less and more time in Figure 1, random and zero inputs in Figure 3, and
      MI355X and MI450 in Figures 4 and 5. Teal is the kicker in Figures 1 and 6, the step numbers and the
      neighbour markers; Figure 6 panel A is blue for no stated reason. STYLE_GUIDE.md §8 asks for "one colour
      per meaning held across every figure" (`mi450-lds-optimization` is the model). Fix: keep blue for MI355X
      and rust for MI450 everywhere, and use a separate pair for sign.
    - **Minus signs.** Every tick and value label uses an ASCII hyphen ("-27.5%", "-30%", "-20%", "-10%",
      "-9.0%"), because `percent()` and the f-strings bypass Matplotlib's minus handling; the text uses "−". The
      script already has the fix in `zeros_estimates()` (`.replace("-", "−")`).
    - **Number format.** Axes print "1000" where labels and text print "1,670 MHz". "≈0%" hides values under
      0.5 points in Figure 1 and under 0.15 in Figure 6. Figure 1 prints "+698.9%" and "+61.6%" where the prose
      says 699% and 62%.
    - **Header and footer.** Kicker, 23 pt title and deck take 25 to 30% of each image. The style guide's model is
      a title, a one-line subtitle and a one-line takeaway; here the kicker ("GPU STATE / IDLE GAPS") adds a line
      that carries nothing, and the footers hold method notes where the takeaway should be.
    - **Typeface and background.** DejaVu Sans is Matplotlib's default and reads as such; text is exported as
      paths, so it cannot be selected. The tinted page colour (#f4f7fb) will show as a card on a white page and as
      a bright block on a dark theme; check it on the site.
    - **Size.** Drawn 9 in wide (864 px), the smallest text is 10 to 10.5 pt, so about 9 pt in a 760 px column:
      legible. Figures 4 and 5 are 6.9 and 7.3 in tall with five-line captions, and will not fit one laptop
      screen.

24. **Figure 1 (ladder)** — `README.md:67-72`.
    - **Chart type.** Three bar panels with separate scales draw -29.0% as long as +698.9%. The eye compares
      lengths across panels and reads the GEMM as the largest change; the caption has to warn against the
      figure. Fix: one shared log axis of the ratio to step 4 (0.7 to 8 times, a reference line at 1), steps
      along x and one line per kernel. That also shows the "three trajectories" of the in-image title, which bars
      do not.
    - **What it omits.** The paragraph around it is about spread (2 to 31% down to 0.02 to 1.3%), and the caption
      says "Step 5 summarizes the spread of the Step 4 trials". The figure draws no spread. `range_pct` is in
      `ladder/summary.json` for every step.
    - **Invisible bars.** On a 0 to 700% scale the 1 MiB read's -14.9% is a one-pixel sliver, though it is the
      warm-cache effect that step 2 goes on to remove.
    - **Labels.** Values sit in a column right of each panel, away from the ends of the negative bars. The step
      names ("Rotate + read once", "Settle + measure") are not the names in the headings and the roadmap. The
      colour of the bars is not keyed. Each panel has two ticks.
    - **Space.** The left rail takes a quarter of the width and each data panel an eighth.
    - Values match `ladder/summary.json`.

25. **Figure 2 (loop against graph)** — `README.md:201-206`. The right chart type, and the strongest figure.
    - **Caption against image.** The caption leads with "The host queues a second graph while the first is
      running", a secondary detail. What the eye sees is idle GPU time after every kernel in A and none inside a
      graph in B; say that first.
    - **Annotate on the chart.** Label one gap in A "GPU idle" and bracket B's "16 kernels, no gaps", rather than
      leaving both to the footer.
    - **Two things a newcomer will misread.** B's kernels are drawn wider than A's (3.4 to 4.4 µs against 2.4 to
      2.7 µs in `figure_data.json`), because the trace floors back-to-back kernels; the picture says kernels run
      longer in a graph, the opposite of the text. And B shows about 13 µs of idle between the two 16-kernel
      graphs (88.0 to 100.9 µs), with graphs of 67 µs where the rule asks for 4 ms. Say that the excerpt uses
      short graphs so that both fit, and that this gap is why the rule asks for long ones.
    - The second graph's kernels are a lighter blue with no stated meaning.
    - DECISIONS.md asks the caption to give the traced period against the untraced one (14.3 against 9.4 µs); the
      caption says only that tracing lengthens the calls.

26. **Figure 3 (time against clock)** — `README.md:309-314`.
    - **Too much for where it sits.** It is at step 3, where the reader has just met the clock and has met
      neither caps nor cycles, and it carries 21 markers in three shapes and two colours plus two curves. The
      caption's claim ("zeros ... report less time despite using more cycles") rests on the zeros marker sitting
      about 9 µs above the blue curve, which is barely visible. Fix: at step 3, show the two uncapped points
      only, with the changes written on the chart (clock, time, cycles); move the capped runs to the clock
      detour, or replace them with redesign-a's paired bars for the C9 treatment.
    - **Three places to decode.** Marker shapes are in an in-plot legend (in grey), colours in the footer, and two
      points are labelled directly. The legend shows "Constant-cycle guides" as a dashed grey line; one guide is
      solid blue. Label the two curves directly.
    - **A label that reads as an error.** "1,670 MHz cap" points at a marker at 1,395 MHz. That is the point (a
      cap is not a lock), but the figure does not say it; write "capped at 1,670 MHz, runs at 1,395 MHz". The
      "Other caps" are not identified, and the 1,700 MHz cap has its own marker for no stated reason.
    - **The guides do not fit the points.** With the mean clock, the capped random-normal squares fall below the
      blue guide at low clocks (268 µs at 1,125 MHz against about 277 µs on the guide), which contradicts "what
      time would be at the same cycle count". With the slowest clock they would lie on it (C1: 295k to 299k
      cycles from 1,102 to 1,597 MHz). See Blocking item 1.
    - **Axes.** Ticks at 1000, 1300, 1600, 1900, 2200, 2400: the last step is 200. The lower 40% of the plot is
      empty and holds the legend. Markers overlap between 1,550 and 1,700 MHz.
    - The two labelled values (187 and 149 µs) and the capped point match `fills/summary.md` and
      `lock/summary.md`.

27. **Figure 4 (warm-up)** — `README.md:354-359`.
    - **The eye and the text disagree.** Panel A's +40% and -21% in the first 50 ms dominate, and step 4's text
      does not mention them; the text is about the 0.8 to 0.9% drift, which is panel B. The caption says the two
      "are different effects", but nothing on the chart marks where one ends. Fix: mark the two regimes on the
      time axis, and shade the windows the text discusses (0.5 s + 2 s, 20 s + 5 s) in panel B.
    - **Three values for the same start.** The text gives the first MI355X replay as "349 versus about 188 µs"
      (+86%), the figure peaks at +40% and the alt text says "about 40%". The curve is a mean over time bins and
      starts at 4 ms; say so.
    - **Panel B.** The title "Detail · magnified time differences" does not say what is magnified. Nothing in A
      shows which part B enlarges. The lines in B are not labelled. MI450's swing at 0.11 to 0.2 s (0 to -5%) is
      the most visible feature of the panel and is not explained.
    - **Unlike things compared.** A mean of three runs with a band against one run chosen as the slowest of four.
      The footer says so; plotting the four MI450 starts as thin lines would be fairer.
    - **Axes.** Panel A's axis starts at 0.001 s and the data at 0.004 s; A has no axis title; neither y axis
      has one.
    - The cached MI355X series could not be checked against raw data (see Checked).

28. **Figure 5 (boost after a pause)** — `README.md:411-416`.
    - **Opposite sign conventions in one figure.** Panel A is time per dispatch (up is slower), panel B dispatch
      rate (up is faster), so MI450 is below zero in A and above zero in B for one effect. The y labels ("Time per
      dispatch", "Dispatch rate") do not say "change against before the pause". Fix: time in both panels.
    - **Unlike treatment of the two GPUs.** A draws three raw MI355X runs against a four-run MI450 mean in 1 ms
      bins, which makes MI355X look noisier than it may be. B uses two different estimators (the caption says so)
      and draws MI450's range over four conditions as what looks like error bars, with nothing for MI355X.
    - **Collisions.** "First replay" and its leader lie along the rust curve at the left of A.
    - **The headline is not marked.** The post's contrast is the 5 ms pause (about -6% and +6%). Nothing in B
      marks 5 ms or links it to A, which is the 5 ms case.
    - **Empty half.** B's axis runs to 1,000 ms; MI450 stops at 20 ms, so the right half is one flat line.
    - "On MI450, the boost lasts about 20 ms" (line 401) against a rust curve still 2 to 3% below zero at 30 to
      50 ms in A.
    - B's values match `power_limit/summary.md` (5 ms: -6.1%; 20 ms: -12.4%) and `boost_short/summary.md`.

29. **Figure 6 (repeatable against realistic)** — `README.md:557-562`.
    - **Panel A is two bars.** 0.19% and 2.2% are already in the text and in Table 1. A strip of the eight
      per-GPU means with their two processes each (`parts/summary.md`) would show both spreads as data; otherwise
      drop the panel.
    - **Panel B.** The rows follow no stated order; the names are inconsistent ("Light kernel, ~50% of time",
      "Light neighbor, 10% of time"); the 10% row (-4.8%) is not in the text. The 95% intervals (±1.0 to ±1.3
      points) are not drawn, though they are as large as the gap between two of the rows. The clock that
      explains the panel (1,694 to 2,163 MHz) is not on it.
    - The in-image title says "realistic", the Summary says "representative" (line 598): choose one word.
    - The deck says "three ways to change the comparison"; the panels show two spreads and four neighbours.
    - Values match `parts/summary.md` and `neighbours/summary.md`.

30. **Thumbnail** — `images/kernel-timing-b-thumbnail.png`.
    Problem: a dark card with the words "The benchmark ladder" repeats the title that the portal prints beside
    it, and five bars that lengthen downwards read as a bar chart, not a ladder. It is small (33 KB) and the name
    passes the linter.
    Fix: a mark that carries the idea without words, for example the three trajectories of Figure 1 converging on
    the reference line; drop the "-b-" from the name.

### The author's decisions (DECISIONS.md)

31. **Departures from the precise-language and hardware rules** —
    - **"takes", "reads" for a measured time:** `:351` "read 0.17 to 0.27% less time"; `:527` "took 2.8 to 3.3%
      less time"; `:622` "reads take 0.4 to 0.7% longer".
    - **"moves":** `:175` "moves from −27.5% to −29.0%".
    - **Direction or baseline missing:** `:287-288` "zeros change the time of the GEMM below the power limit by
      3.1%" (a reduction, against random normal); `:489-490` "the difference in cycles stays between 0.6 and
      1.5%".
    - **The boost defined once:** `:494-497` "the boost clock" is a second meaning (item 14).
    - **Throughput and time in one comparison:** item 16.
    - **Hardware units and mechanisms:** `:254-255` "L2" (twice); `:262-263` "launch-time code prefetch";
      `:623` "Translation-cache misses". The "XCDs" of endnote [b] will be needed in the body once K4 names the
      slowest one; define it once there, as redesign-a does.
    - **Defined and never used:** `:103-104` "“X% faster” means X% less time".
    - A note for the authors: DECISIONS.md still says the MI450 writing-flush test "is dropped", while the ledger
      (F5) says it was added to the redesigns on request on 10 Dec. The draft follows the ledger.
    Fix: reword as listed.

## Polish

32. **Trademark marks repeat** — `README.md:658, 684` "AMD Instinct™" after the first use at line 55; `:688`
    "ROCm™" after line 662. Mark the first use only.
33. **Step 5 is a level-2 heading; steps 0 to 4 are level 3** — `README.md:363`. The roadmap lists it as part of
    the sequence. "step 4" and "Step 4" also alternate (lines 62, 71, 147).
34. **Names for the same thing vary** — "the reference", "our protocol", "the settled protocol", "the isolated
    timing recipe", "the cold-start protocol"; "skinny GEMM" and "The memory-bound GEMM" (line 287); "writing
    flush" and "write flush"; "eight copies", "eight-set rotation", "8-copy rotation".
35. **Range style** — `README.md:485` "18.6–18.7%"; everywhere else "X to Y%".
36. **"4 to 17%"** — `README.md:442`. `boost_filler/summary.md` gives 3 to 17% over all six fillers and 4 to 14%
    for the three the sentence names. The same sentence rounds 0.83 and 0.82 to "about 80%" beside an exact 77%.
37. **"varies by less than 0.41%"** — `README.md:287`. The largest change is exactly -0.41% (`fills/summary.md`,
    ones); write "at most".
38. **"1,660 to 1,750 MHz"** — `README.md:553`. `parts/summary.md` gives 1,621 to 1,751 MHz over the eight GPUs.
39. **`do_bench_proton`** — `README.md:476-480` gives one of the two conditions in H9; the other is a Proton
    session started before the first GPU call.
40. **Title length** — 90 characters against a corpus median of 68.
41. **The call to action** — `README.md:601-602` is one clause. `pc-sampling-rocprofiler` is the model for a
    closing that sends the reader to try something specific.
42. **A pitfall the ledger has and the draft omits** — O1: any process that opens the GPU driver and exits (a
    second PyTorch process on another GPU) pauses running work on every busy GPU of the node. It is a mistake a
    reader running several benchmarks at once will make; one sentence in step 5 would cover it.

## Checked

**Validator:** 0 errors, 0 warnings (info: about 6,044 words of prose, 9 level-2 sections, 6 figures; corpus
medians 2,870 words and 4 figures).

**Commands executed:** no. The Step 0 listing was read, not run; "Try it" holds a placeholder. Links to
rocm.blogs.amd.com were matched to slugs in `reference_posts/`; the documentation links and the public repository
link were not fetched.

**Numbers verified:** about 124 of about 140 numeric expressions in the text, tables, captions and endnotes
(ranges counted once; alt text and code excluded). Every number has a ledger row. Of the rest:

- **Match their source but are superseded by the current ledger (6):** the five rows of Blocking item 1 and the
  K4 wording.
- **Do not match the source (1):** "224 to 256 MiB" (Blocking item 2).
- **Match the source, description not supported (3):** "re-measured minutes apart" (item 9, both GPUs); heat as
  the cause of the 2.8% (item 7).
- **Not verified, with the reason:**
  1. Figure 2's trace excerpts, Figure 4's MI355X curve and band (including the "about 40%" peak of the alt text)
     and Figure 5 panel A's three MI355X runs: drawn from `figure_data.json`; the raw traces and replays are not
     tracked. The peak is consistent with the -26% throughput over 0 to 5 ms in `power_limit/summary.md`.
  2. "288 GB HBM3E each" (endnote [a]): not in any source I opened. The CPU matches `lscpu` on this host, and the
     1,400 W cap matches `parts/summary.md`.
  3. "from December 2 to 10, 2026" (endnote [b]): the sources show runs on 3, 4, 8, 9 and 10 Dec; I did not
     establish the first day.
  4. "a 64 MiB read with non-temporal loads" (endnote [b]): `update_2215_mi450.md` describes the read by its
     128 workgroups only.
  5. 2.5 and 7.2 µs launch times and 2.4 to 3.3 µs per replay: matched to `updates/progress_update.md:49` and
     `HANDOVER.md:85-86`; the run files under `mre/results/launcher/` and `mre/results/graph_size/` were not
     opened.
  6. The MI450 whole-line-store and instruction-cache results (F5, F6): matched to the text of
     `update_2215_mi450.md:173-198`; `mre/results/write_dirty/summary.md` and `icache_mi450.md` were not opened.

**Sources opened:** every `mre/results/blog/<experiment>/summary.md` named in the brief (ladder, tools, warm,
fills, lock, strip, parts, neighbours, cycles_clock, checks, checks/clock with `disruption.md`, dobench, cgflip,
profiler, ablation, gemmgap, gemmgap_gpu95, readgap), `claims_updates.md`, the blog `README.md`,
`kernel_timing.md`, `power_clock.md`, `stopping_method.md`, `cache_rotating_buffers.md`,
`updates/progress_update.md`, `llm_power/README.md`, `mres/results/{quick_vs_repeatable,start_state,
roofline_clock}/summary.md`, `mre/results/stop/power_limit/summary.md`, `environment.txt`; for MI450
`update_2215_mi450.md`, `long_runs_mi450.md`, and `mres/results/long/{boost_short,boost,boost_filler}/summary.md`
and `repeat_summary.md`; Triton at `bbe38e5742` (`python/triton/testing.py`, `runtime/autotuner.py`,
`third_party/proton/proton/profile.py`) for the `do_bench` defaults, the autotuner's default and the Proton
message; `make_redesign_figures.py`, `figure_data.json`, `mi450_curves.json`.
