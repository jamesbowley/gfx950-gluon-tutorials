# Review: Kernel Benchmarking Pitfalls on AMD Instinct MI355X and MI450 GPUs (redesign C)

Independent review, 10 Dec 2026. I did not write any part of this draft. No GPU commands or
benchmarks were run. Line numbers are those of `redesign-c/README.md` as it was at review time.
"Ledger" is `outlines/claims_inventory.md`; "355:" paths are under
`gfx950-gluon-tutorials/projects/benchmarking/`, "g12:" under `gfx12-gluon-tutorials/projects/benchmarking/`.

**Verdict:** Needs another draft — five factual errors (items 1 to 5), a central check ("compare
in cycles") that the ledger has since overturned, and a first screen and figures that do not yet
meet the owner's two goals.

**Strengths to keep:**

- The fixed block for every pitfall (Mistake, Do this, Check, Why, Evidence, On MI450), the anchor
  links from symptoms to pitfalls, and the eight-line checklist with pass thresholds. This is the
  right shape for a field guide.
- The hook compares two standard tools with each other, the reference is called "a comparison
  condition, not the true time" every time, and parity is reported plainly ("changes by less than
  0.41%", "We did not time the same GEMM inside the model").
- The numbers are traceable. Of about 240 numeric statements, all but the ones listed below match
  their source at the stated rounding. All 28 cells of Figure 2 match `tools/summary.md` (full
  mode), and all 20 MI450 interval bounds in Figure 5 match `g12:mres/results/long/boost_short/summary.md`.

## Blocking

1. **The "compare in cycles" rule gives a wrong answer in the post's own headline example** —
   `README.md:282`: "compare the work in cycles when clocks differ"; `:283` and `:421`: "If the
   measured clocks differ by more than 1%, compare the versions in cycles as well"; `:304`:
   "compare in cycles, and use the real kernel's clock to express the cycle difference as time";
   `:311` (Key takeaways, Part 2).
   Problem: the rule treats cycles as a measure of work that does not depend on the clock. The
   draft's own evidence says otherwise (`:199`: zeros run the same instructions "despite needing
   6.5% more cycles"). The current ledger explains why and withdraws the method: cycles are constant
   only below about 1.9 GHz (C1); at matched clocks zeros and random normal need the same cycles,
   −0.6 to +1.6% (C2); and scaling the zeros run to random normal's clock predicts 204.9 µs against
   187.2 µs measured, a 9.5% error (C3, `355:mre/results/blog/cycles_clock/summary.md`). A reader
   who follows K4 on a kernel below the power limit (2,238 MHz) against a capped or power-bound
   variant would see a 5 to 9% "work" difference that is only the clock. The MI450 source states
   the missing condition: "only for kernels whose cycles don't change with the clock"
   (`g12:update_2215_mi450.md:219`). Redesign A already replaced this rule.
   Fix: adopt the ledger's C9 treatment: a kernel you will run is timed at its default clock; a
   kernel you won't run (stripped, stand-in data) is capped to the real kernel's clock and compared
   there. Keep a cycles comparison only for two runs whose clocks are both below about 1.9 GHz, and
   say so.

2. **Pitfall 2 and Table 3 give different values from Figure 2 for the same measurements** —
   `README.md:167`: "one event pair around a plain loop reports 9.4 µs per kernel; the kernel runs
   for 2.95 µs by its own timestamps, and graph replay reports 2.72 µs"; `:445`: "+246% (1 MiB read)".
   Problem: Figure 2, on the same GPU and kernel, shows 8.93 µs for the event pair around a loop,
   2.65 µs for the kernel trace, 2.23 µs for graph replay over rotating buffers and 1.92 µs for
   graph replay on one set (`do_bench_cudagraph`). The figure implies +300% for the Table 3 row
   (8.93 / 2.23; the ledger's H10 note says "+300%"), not +246%. The text numbers are from the
   23 to 24 November runs (`355:kernel_timing.md:94`, `:124`), the figure from the 9 December full
   sweep (`355:mre/results/blog/tools/summary.md`). The draft does not say they are different runs.
   Fix: take pitfall 2's three times and the Table 3 cell from the full tools sweep, or state the
   earlier run and why its graph replay reports 2.72 µs where the figure shows 1.92 to 2.23 µs.

3. **Wrong range for the per-call timer under host gaps** — `README.md:348`: "a per-call event
   timer reports from 1.8% less to 15.6% more time for the power-bound GEMM than back to back".
   Problem: the four values are −1.82%, −5.57%, −3.72% and +15.55% at 10 µs, 100 µs, 1 ms and
   20 ms gaps (`355:mre/results/blog/neighbours/summary.md`, `gemm_pb`, column "gap: event pair").
   The ledger (G1) lists the first and last gap, not the minimum and maximum.
   Fix: "from 5.6% less to 15.6% more time, depending on the gap".

4. **The read flush was not the same size as the writing flush** — `README.md:212`: "versus 0.9%
   for a read flush of the same size".
   Problem: `do_bench` writes 256 MiB (`triton/third_party/amd/backend/driver.py:376`); the
   comparison condition replaced it with a 512 MiB read (`355:mre/blog_dobench.py:9`: "the flush
   replaced by a 512 MiB read"). The comparison therefore changes two things, read against write
   and 512 against 256 MiB.
   Fix: "versus 0.9% with the flush replaced by a 512 MiB read", and one clause on why the larger
   size does not explain the difference (no flush at all gives 0.5%).

5. **Endnote [a] does not describe the runs behind about a third of the MI355X numbers** —
   `README.md:500`: "Testing conducted by AMD from December 7 to 9, 2026"; `:508`: "three processes
   each"; `:214`: "the first 224 to 256 MiB of reads run longer".
   Problem, with the source checked for each:
   - **Dates.** These numbers were measured before 7 December: 9.4, 2.95, 2.72, 1.55, 2.4 to 3.3 µs,
     2.5 and 7.2 µs (`355:kernel_timing.md` and `mre/results/launcher`, committed 23 to 24 Nov); the Qwen3 clocks
     (`355:llm_power/README.md`, 22 Nov); 1.65%, 0.08%, 1.4%, 23 to 34%, the instruction-cache 4 to 5%
     and 6 to 23% (`355:cache_rotating_buffers.md`, `updates/progress_update.md`, `icache.md`, by 1 Dec);
     the 33 s cycle and, as far as I can tell, the 0.8 to 0.9% drift (`355:stopping_method.md:3`:
     stages 1 and 2 use "the runs recorded up to 2026-11-28");
     58% and 84% (`355:mres/results/roofline_clock/summary.md`: runs "before 29 Nov").
   - **Hardware.** 224 MiB is the MI350X result; on MI355X the source says exactly the first
     16 dispatches, 256 MiB (`355:cache_rotating_buffers.md:823-826`). MI350X is not in the endnote.
   - **Kernels.** The short GEMM of the opening claim ("33% for a short GEMM", 2048×2048×1024) is
     missing from the kernel list, as are the 4096×4096×7168 GEMM behind 1.65% and the tiled read
     behind 1.4%.
   - **Protocol.** "three processes each" holds for the full-mode runs only. The profiler results
     are one run per method; zeros, clock caps, neighbors, instruction removal and the burst gaps are
     one process with 4 rounds ("quick mode" in each summary).
   - **Pins.** No rocprofv3 or AMD SMI version (`355:environment.txt`: rocprofv3 1.3.2), and no AITER
     commit (`2273f00f72` in November, `6350d6f0ca` for the December scripts per DECISIONS.md).
   Fix: widen the date range, add the missing kernels and versions, describe the two protocols
   separately, and either drop 224 MiB or attribute it to MI350X outside this endnote.

6. **Known open placeholders (already tracked; listed once)** — `README.md:4-5`, `:462`, `:470`,
   `:541-542`: author names, the date, the MI450 product name and CPU, the Try-it commands and
   expected outputs, and legal review of the performance claims. The Try-it block cannot run as
   written, so pass 7 could not be completed.

## Should fix

### Stale against the current ledger

7. **K4 as written is the 9 December version** — `README.md:197`: "Sample with `amd-smi metric` at
   a few points of a long run, outside the timed region."; `:421`.
   Problem: the ledger's K4 now gives the command (`amd-smi metric -g <gpu> --clock`), the minimum
   version (AMD SMI 26.5.0; older versions pause work on every GPU, O1), which of the eight clocks
   to use (the slowest XCD's, C6), when it is valid (kernel running back to back) and how accurate
   it is: within 0.3% below the power limit, 1.5 to 2% high at it, 33 to 44% off with gaps or a
   neighbor in the window (C5, `355:mre/results/blog/checks/clock/summary.md`). "Outside the timed
   region" also reads as "while the kernel is not running", which would return an idle clock.
   Fix: port redesign A's "Measure the clock" paragraph, define XCD once (DECISIONS allows a unit
   name where the advice needs it), and add an endnote [c] for the 10 December driver and firmware.

8. **Numbers computed with the mean clock, where the ledger now uses the slowest XCD's** — give
   both or switch:

   | Location | Draft | Current ledger | Source |
   |---|---|---|---|
   | `:197` | "about 560 MHz higher" | about 590 MHz (2,182 against 1,589) | `fills/summary.md` |
   | `:199` | "6.5% more cycles", "1,666 to 2,227 MHz" | 9.4 to 9.5% more cycles, 1,589 to 2,182 MHz | `cycles_clock/summary.md` |
   | `:285` | "the difference in cycles stays between 0.6 and 1.5%" | −0.6 to +1.6% (C2, "supersedes the L1b cycle range") | same |
   | `:285` | "runs at about 1,390 MHz" | 1,345 MHz slowest XCD | `lock/summary.md` |
   | `:296` | "84% of peak at its measured clock" | 87.9% at the slowest XCD's clock (Q1) | `roofline_clock/summary.md` |
   | `:307`, `:452` | "cycles fall by 2.3% and the clock rises by 12.1%"; "−12.8% / −2.3%" | −1.3% and +13.2% (D1) | `ablation/summary.md` |
   | `:452` | "−8.3% / −6.5%" | −8.3% / −6.9% | same |

   Figure 3's x-axis ("Measured mean clock") and its two "constant-cycle guides" have the same
   problem: with the mean clock the power-bound GEMM's cycles drift from 301k to 312k; with the
   slowest XCD's they are flat at 295k to 299k (C1).

9. **Pitfalls 8 and 10 predate the "kernel you will run / won't run" treatment** — `README.md:279-286`,
   `:301-307`.
   Problem: the ledger's C9 gives the two worked examples the reader needs. Post-ReLU against
   random normal: 21.2% less time at default clocks, within 1.3% at the same clock. Stripped
   kernel: 18.8% less time at its own clock, 3.3% at the real kernel's clock; with stale operands
   14 to 37% becomes 3.4% (`355:mre/results/blog/strip/summary.md`). The draft's pitfall 10 still
   says "compare in cycles".
   Fix: rewrite both pitfalls around that question; item 1 gives the rule.

10. **The MI355X results are on a driver and firmware the node no longer runs** — `README.md:518`:
    "GPU driver: amdgpu 6.16.6".
    Problem: after the update (amdgpu 6.19.14) the same power-bound GEMM reports 221.5 µs at
    1,348 MHz, against 187.2 µs at 1,589 MHz in this draft (`strip/summary.md`, `fills/summary.md`).
    Fix: one sentence in Limitations. Also consider one line on O1: a process that opens the GPU
    driver and exits pauses work on every busy GPU of the node.

### Argument

11. **Table 3's `do_bench` row is not the flush's effect** — `README.md:447`: "`do_bench`'s
    writing flush (against our reference) | … | −1.6%".
    Problem: −1.64% is `do_bench` as shipped (flush, per-call timing and one set of inputs). With
    no flush it reports −5.36% and with a read flush −4.77% (`dobench/summary.md`, full mode), so
    the writing flush itself adds about 4% for this kernel. The cell has the opposite sign from
    what the row label claims.
    Fix: label the row "`do_bench` as shipped", or give the flush-only difference.

12. **The "Heat" example is a power-limit example** — `README.md:127-129`: "A hotter chip can run
    at a lower clock even below the power limit … a power-bound neighbor increases it by 2.8%".
    Problem: in the source the block with the neighbor is at the power limit ("block at the power
    limit: yes (alone: no)", clock 1,623 against 2,002 MHz, `g12:update_2215_mi450.md:98`). Only
    the flush example is attributed to heat there (socket 105 °C against 99 °C).
    Fix: move the neighbor to the power-budget bullet.

13. **Intervals wider than the precision quoted** — `README.md:383-385`: "9.0% less time … 6.5%
    less time … unchanged within 0.1%"; `:453`: "up to −9.0%".
    Problem: the 95% intervals are ±1.1%, ±0.95% and ±1.12% (`neighbours/summary.md`). The largest
    change in that table is −9.27% (light kernel a quarter of the time), not −9.0%. Similarly
    `:307` "cycles fall by 2.3%" has an interval of ±1.56%.
    Fix: "about 9%", "about 6.5%", "no measurable change (+0.1 ± 1.1%)".

14. **Figure 6, panel A compares a range of two with a range of eight** — `README.md:369`, caption
    `:398`.
    Problem: a range grows with the sample size (about 2.5 times from n = 2 to n = 8 for the same
    spread), so the 0.19% and 2.2% bars overstate the contrast by that factor. The conclusion
    survives, the bar ratio does not.
    Fix: plot standard deviations, or state the sample sizes on the bars.

15. **Two sweeps for one hook** — `README.md:55-57` and `:431`: "disagree by 4 to 37%".
    Problem: Figure 2, directly below the hook, shows the same two timers 244% apart on the 1 MiB
    read (6.60 against 1.92 µs) and 29% apart on the skinny GEMM where the hook says 30%. The
    sentence at `:108` asks the reader to reconcile two sweeps before the post has begun.
    Fix: take the hook from the tools sweep, as redesign A does ("4%, 29%, 37% and 244%").

16. **Mechanisms stated without the evidence the sources have** —
    - `:260`: "Counter collection inserts idle time". Add the measured gap (41 to 78 µs) and clock
      (1,681 to 1,949 or 2,047 MHz, `profiler/summary.md`).
    - `:168`: per-call `do_bench` "reports 23 to 26% more time" for a 12 µs kernel. The draft does
      not say why a per-call timer adds time to a kernel longer than a launch.
    - `:219`: "The GPU skips its launch-time code prefetch for a kernel among the last 5 to 8
      programs it ran". The source says "roughly" and "what keeps that record is not known"
      (`g12:update_2215_mi450.md:193`). Hedge it, or cut it (item 23).

17. **Limitations omits the quick-mode caveat and the MI450 numbers Table 3 relies on** —
    `README.md:475-482`, `:445`.
    Problem: the summaries warn that quick-mode effects under 0.5% "need --full". Table 3 also
    carries about eight numbers that appear nowhere in the body (1.15%, 0.23%, +6%, +15 to +60%,
    −8.3% / −6.5%, within 0.84%, within 0.6%, and the MI450 "within 0.1%"). Pitfall 2 has no
    "On MI450" bullet although its Table 3 row uses MI450 data; the MI450 floor for K1 (1.24 µs)
    is missing. `:451` mixes "A 1,670 MHz clock cap" with "+15 to +60% across all tested caps"
    (+33 to +35% at 1,670).

18. **`do_bench_proton` has a second precondition** — `README.md:186-189`.
    Problem: it also fails with `rocprofiler_force_configure` error 16 unless a Proton session is
    started before the first GPU call (ledger H9, `tools/summary.md` header).

### Structure and reader test (owner's priority 1)

19. **The first screen asks a question and does not answer it** — `README.md:57-60`: "Which time
    should you use? … There is no single true kernel time".
    Problem: a newcomer is not told why the two timers differ until Table 1 at `:174`. Redesign A
    answers in two lines (one times each call alone after a flush; the other times many calls back
    to back on cached inputs).
    The order then works against the reader: hook, six symptoms with twelve links, Figure 1,
    terms (`:94`), related posts, Figure 2 (`:111`), and only at `:174` the table that defines
    Figure 2's seven rows. Fix: hook, the two-line answer, terms, Figure 2 with Table 1 beside it,
    then the symptom list.

20. **Terms used before they are defined, or never defined** —
    - Before definition: "power-bound GEMM", "skinny, memory-bound GEMM", "short GEMM" (`:56-57`;
      defined at `:94`, "short" and "skinny" never). The symptom list (`:69-81`) uses "per-call
      timer", "flush the cache", "clock caps", "the roofline", "instruction removal".
    - Never defined: "event pair" (`:162`), "graph" and "graph replay" (`:99`), "cycles" (`:138`,
      and no formula anywhere, so K4 cannot be run), "roofline" and "peak" (`:292-296`),
      "switching activity" (`:124`), "`.cg` loads" (`:213`), "block" (`:285`), "late level" (`:233`),
      "counter collection", "kernel trace", "thread trace" (`:257-262`), "K tiles" (`:373`).
    - One thing, several words: "dispatch", "launch", "call" and "replay" appear on about
      40 lines, often for the same thing. Pick "kernel" for the code and one word for one execution.
    - K-numbers appear at `:152` ("Check (K2, K3)"); the checklist that explains them is at `:416`.

21. **Three words carry two meanings each** —
    - *Cold, warm, hot*: `:96` says they "describe the GPU's temperature and power state, not just
      its caches", then `:152` uses them for caches ("a deliberately warm run should report less
      time than your cold run"), as do `:209`, `:216` ("warm code") and K2 ("cold data"). Use
      "cached / uncached" for data.
    - *Boost*: `:292` "advertised boost clock" (the maximum clock) against `:320` "a temporary rise
      in clock after idle time". The second sense is used at `:76`, `:131` and `:260` before `:320`
      defines it.
    - *Flush*: on MI450 alone, `:127` (a read before every dispatch, +3.6%), `:218` (`do_bench`'s
      write, no effect) and `:219` (instruction cache, +10 to 13%). Name each.
    - *Reference* is also "our graph replay" (`:164`), "our method" (`:370`), "the isolated timing
      recipe" (`:398`) and "a recipe" (`:411`).

22. **Units and signs switch** —
    - `:98` defines "X% faster"; the body uses "faster" once, in a question in Table 2. Cut the
      definition.
    - The boost section moves from throughput (`:328`: "throughput is 18 to 19% higher") to time
      (`:345`: "5.5 to 8% less time") to a fraction of an unstated quantity (`:353`: "recovers about
      80% of the cold-start boost"; the 20.2% is never given) and mixes both in one sentence
      (`:356-358`: "8.5% less time … but throughput over the next 5 ms is 11.7% lower"). DECISIONS:
      "throughput and time are never mixed in one comparison". Figure 5 does the same between its
      panels, and the Summary's one throughput number (`:435`) sits among time numbers.
    - Table 3 mixes signed changes, "within x%", an unsigned "largest error" row and a
      "time / cycles" pair. Table 2 sets "Worst offset" beside "Median shift" and tells the reader
      not to compare them. Pitfall 9 uses percent of peak, where higher is better.
    Fix: time everywhere, signed, "less time / more time"; convert the six throughput numbers.

23. **Sentences carrying too many numbers; move to tables or cut** —
    - `:285` (pitfall 8 Evidence): a dozen numbers, and "its uncapped clock" as an aside. A four-row
      table (cap, clock reached, time against uncapped, zeros against random normal) says it better.
    - `:154` (pitfall 1): ten numbers in three sentences. `:234` (pitfall 5, MI450): eleven.
    - `:327-335` ("Over a burst"): about twenty numbers, two GPUs, two units. One table: pause
      length by GPU, change over the next 20 ms.
    - Candidates to cut: the two instruction-cache bullets (`:216`, `:219`; not a mistake a reader
      makes, and a hardware mechanism DECISIONS asks to leave out); the host-gap sentence at
      `:347-349`; "After a light phase" down to two sentences; Table 2's two GPU columns; the
      translation-cache sentences in Limitations; Figure 1 (item 27).
    The draft is about 5,900 words against a corpus median of 2,870.

24. **Sections whose point is not stated first** —
    - `:121` "Why so many mistakes come down to the clock" opens on a bullet list. It never says
      what the clock is or that time is work divided by clock. "History" (`:131`) says only "See…".
      Figure 3, the hardest figure, sits here before inputs, caps and cycles are introduced.
    - `:317` "The boost after idle time" opens with a decision and a check; the result (about 6%
      in opposite directions) is mid-paragraph at `:333`.
    - `:365` "The top step is a choice": the heading comes from the ladder outline. DECISIONS
      requires the section, but in a field guide with no steps the title means nothing; add a
      lead sentence that states the choice.
    - `:251` "Part 2: Mistakes in how you interpret the result" contains profiling while timing,
      choosing a GPU and capping the clock, which are choices in how you run. Pitfall 7 (`:266`)
      joins two unrelated mistakes, and its second half repeats pitfall 1's check.

25. **Checks a newcomer cannot run** — K1 (`:164`) gives no way to make an empty kernel and no
    MI450 floor. K2 for pitfall 4 (`:209`): "compare the first dispatches after filling the buffers
    with later ones before adopting the one-time read" needs a threshold (the source: 1.5 to
    1.9 times as long). Pitfall 1 (`:151`) needs one worked example: a 64 MiB tensor on MI355X needs
    9 copies. `:214` says a 256 MiB read is enough; the endnote (`:506`) says the reference used 512.

26. **The largest effect has no picture** — pitfall 2 (`:160-170`).
    Problem: DECISIONS specifies the loop-against-graph trace figure, the script still has it
    (`timeline()`), and redesigns A and B use it. It is the one mechanism here that a picture
    explains at a glance.

### Figures (owner's priority 2)

27. **Figure 1 (triage)** — Carries no data and repeats the list above it with different groups:
    the list has six symptoms, the figure four. It routes "06 · Profiling" under "Short-kernel
    times seem high", but pitfall 6's main result is *less* reported time for a long kernel. It has
    no card for the idle section. Two unrelated cards share blue. Text in an image cannot be
    clicked, the list can. Fix: cut it, or make it the only version and link each card.

28. **Figure 2 (methods)** — The right idea, and the eye lands where the caption points (the dark
    1 MiB column and "564%"). To fix:
    - Four of seven cells in the first column share the "50% or more" shade although they span
      +78% to +564%; the two palest steps are hard to tell apart at blog width. Use a continuous
      scale, or print the ratio in each cell.
    - The hook's comparison (rows 1 and 2) is not marked, and our reference row is not
      distinguished. Row labels differ from Table 1 ("Event pair per loop" against "One event pair
      around a plain loop"; "Graph + rotating buffers" against "Graph replay over rotating copies").
      The title says "protocols", the post says "methods".
    - Two decimals on 180 µs values imply precision the run-to-run SD (0.1 to 0.4%) does not
      support. "564%" needs "6.6×" beside it.
    - The caption (`:115`) compares a range in µs with a spread in percent.

29. **Figure 3 (time against clock)** — Wrong chart for its claim.
    - The eye sees two nearly parallel curves. The caption's point (zeros: less time, more cycles)
      is a 9 µs gap between two small dots and a curve at the far right, unlabeled.
    - The legend shows one dashed grey guide; the plot has one solid blue and one dashed orange.
      Marker shape means cap, color means input, and the key is split between legend and footer.
      "1,670 MHz cap" is annotated but belongs to the legend's "Other caps".
    - Markers overlap between 1,550 and 1,680 MHz. One blue dot at 1,771 MHz (BF16 inputs) is
      unlabeled. Tick spacing is uneven (…, 2200, 2400). The lower third of the plot is empty.
    - The capped zeros points sit on or just below the *blue* guide, not the orange one. That is
      the actual finding (about the same cycles at the same clock), and nothing says so.
    Fix: replace it with redesign A's paired bars (same clock against default clocks), or a slope
    chart of two inputs at two clocks. See also item 8.

30. **Figure 4 (warm-up)** —
    - A quarter of panel A is empty (axis from 1 ms, first data near 4 ms). MI355X's first replay
      is in `figure_data.json` (−0.8% at 1.9 ms) but isolated bins are not drawn.
    - Neither panel has a y-axis label, and nothing on the figure says that up means more time.
      The two series labels sit at the right, where the curves coincide; put them at the +40% peak
      and the −21% plateau.
    - Panels A and B have different x-ranges with no bracket linking them. "Detail · magnified
      time differences" does not say what is magnified.
    - MI355X is a mean with a band; MI450 is one run, the slowest of four. Draw all four.
    - The figure shows MI450 about 21% below its late level until about 40 ms; `:327` says it
      "boosts for about 20 ms". State both starts or reconcile.

31. **Figure 5 (pause)** — The key result is not what the eye finds.
    - Panel A plots time (up is worse) and panel B rate (up is better), so the two GPUs swap sides
      between panels. Use time in both.
    - The headline (+6% against −6% at a 5 ms pause) is one unmarked x position in panel B. Add a
      guide at 5 ms and label both values.
    - "First replay" is a blue label lying on the orange MI450 line. The pale blue shading is the
      color that means MI355X elsewhere; use grey.
    - Panel A draws three raw MI355X lines where Figure 4 draws a mean and band. Panel B mixes a
      legend with panel A's direct labels; the MI450 interval caps are a few pixels wide.
    - Y labels "Time per dispatch" and "Dispatch rate" are changes in percent. Both x-axes are in
      ms with different meanings and scales.
    - Half the caption (`:341`) is method. The MI450 bounds are typed into the script rather than
      read from a file.

32. **Figure 6 (repeatable against realistic)** —
    - Panel A is bars on 0 to 2.65%; panel B is lollipops on −10 to 0%. The 2.2% bar is drawn
      longer than the −9.0% line, the reverse of the argument. Put 0.19%, 2.2% and 9% on one axis.
    - About a third of the figure's width is label gutter.
    - "Light kernel, ~50% of time" and "Light neighbor, 10% of time" are the same kernel; "of
      time" does not say whose. −4.8% appears in no text or alt text.
    - The caption (`:398`) describes the panels and states no point.

33. **Across the figures** —
    - *Color.* Rust is MI450 in Figures 4 and 5, zeros in Figure 3, "longer" in Figure 2 and one
      symptom in Figure 1. Blue is MI355X, random inputs, "shortest", and plain bars. The style
      guide asks for one color per meaning (§8).
    - *Minus signs.* Every tick and value label uses an ASCII hyphen ("-9.0%", "-20%"); the post's
      tables use "−". The script's `percent()` needs the same replacement `zeros_estimates()` has.
    - *References.* Figures 1, 4, 5 and 6 are never mentioned in the prose.
    - *Text as outlines.* The SVGs contain no `<text>` elements, so labels cannot be selected,
      searched or read by a screen reader.
    - *Thumbnail.* Clean and small (37 KB). It says "Kernel timing field guide"; the post title
      does not.

### Departures from DECISIONS.md

34. **Precise-language rules** — "never 'takes', 'looks' or 'reads' for a measured time":
    `:167` "Launching from C++ took 2.5 µs"; `:234` "a 5 s measurement read 0.17 to 0.27% less
    time"; `:374` "took 2.8 to 3.3% less time"; `:478` "reads take 0.4 to 0.7% longer". Time and
    throughput mixed: item 22. Hardware names: "L2" (`:218`, twice, where the rest of the post
    says "the GPU's largest cache"), "XCDs" (`:528`), "launch-time code prefetch" (`:219`).
    DECISIONS also still says the MI450 writing-flush result "is dropped" while the ledger (F5)
    says it was added on request; update DECISIONS.

## Polish

35. `README.md:273`: "agrees within 0.08%". The source gives a standard deviation of 0.08 to 0.09%.
36. `:345`: "5.5 to 8%". The values are 5.6 to 8.2% (`gemmgap*/summary.md`). `:355`: "4 to 17%";
    the table's minimum is 3%. `:339` alt text: "18 to 19% after 15 to 20 milliseconds"; at 15 ms
    the range is 17.5 to 18.4%.
37. `:356`: "50 ms of a 600 W load". The measured fill was 647 W for 70 ms.
38. `:390`: "1,660 to 1,750 MHz". The ledger says "about"; the per-GPU means go down to 1,621 MHz.
39. `:176`: "256 MB". It is 256 MiB; the rest of the post uses MiB.
40. ™ appears on AMD Instinct at `:55`, `:515` and `:541`, and on ROCm at `:519` and `:545`. First
    use only.
41. The HTML comments (`:53`, and the ledger IDs after each block) reach the published page
    source. Remove them, the `redesign-c-` anchor prefix and the `-c-` in the thumbnail name
    before the PR.
42. `REDESIGNS.md:28-29` says Figure 2's colors "encode change from each kernel's median"; the
    script shades against the shortest.
43. `:214`: "run longer than later reads" gives no size. The source has 1.45 to 1.86 times.
44. Two numbering systems (pitfalls 1 to 10, checks K1 to K8) plus Figure 1's "02 ·" codes. Consider
    naming the checks instead of numbering them.

## Checked

**Validator:** 0 errors, 0 warnings (INFO: about 5,894 words, 9 H2 sections, 6 figures).

**Commands executed:** no. The Try-it block is a placeholder. No GPU commands were run.

**Links:** all 7 external links return HTTP 200. All internal anchors have targets.

**Numbers verified:** about 215 of about 240 numeric statements in the text, tables, captions,
alt text and endnotes match the cited source as written (a number is counted each time it
appears; the counts are approximate). In addition, the 28 cells of Figure 2 and the 20 MI450
interval bounds of Figure 5 match. Table 1's descriptions of `do_bench`, `do_bench_cudagraph` and
`do_bench_proton`, and the autotuner default, were checked against Triton `bbe38e5742`
(`python/triton/testing.py`, `third_party/amd/backend/driver.py`).

About 17 are wrong, imprecise, or match only a superseded value: items 3, 4, 5 (224 MiB), 8, 13,
36 and 39. Items 2 and 11 match their source but are presented inconsistently or under the wrong
label. About 8 could not be verified.

Not verified, with the reason:

- "288 GB HBM3E each" and "2× AMD EPYC 9575F" (`:515-516`): not in `environment.txt` or any result
  file I searched.
- "December 2 to 10, 2026" for MI450 (`:526`): the summary is dated 4 December and the commits
  8 and 10 December; I found no per-run dates for the start.
- The MI355X curves in Figures 4 and 5 (the +40% peak, the three post-pause runs, the 12-point
  rate series): drawn from cached series in `figure_data.json`; the raw replays are not in git.
  The 5 ms point (−6.1%) agrees with `355:mre/results/stop/power_limit/summary.md` (−7.4% and −5.7%,
  time-weighted); the others I could not trace.
- "about 0.75 ms" and "about 20 ms" for the MI355X boost and dip (`:331`): consistent with four
  dispatches of 172 to 188 µs and with `power_clock.md:182-186`, but not stated as such in a table.
- "23 to 34% less time for a skinny GEMM" (`:154`): confirmed only in the secondary note
  (`updates/progress_update.md:82`); I did not find the run that produced it.
- "Host OS: Ubuntu 24.04 (container)" (`:517`): `environment.txt` confirms Ubuntu 24.04.4 and
  kernel 5.15, not that it is a container.
