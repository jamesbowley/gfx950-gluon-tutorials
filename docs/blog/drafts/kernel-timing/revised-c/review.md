# Review: Ten Kernel Benchmarking Pitfalls on AMD Instinct GPUs: A Field Guide (revised C)

Independent review, 10 Dec 2026. I did not write any part of this draft. No GPU commands or
benchmarks were run, and no file other than this one was changed. Line numbers are those of
`revised-c/README.md` at review time. "Ledger" is `outlines/claims_inventory.md`; "355:" paths are
under `gfx950-gluon-tutorials/projects/benchmarking/`, "g12:" under
`gfx12-gluon-tutorials/projects/benchmarking/`. "Earlier item N" is finding N of
`redesign-c/review.md`.

**Verdict:** Ready after fixes — the structure is right and the numbers trace to their sources, but
one table cell is in the wrong column, one claim about clock caps is contradicted by the runs behind
it, and the placeholders are still open.

**Strengths to keep:**

- The first two paragraphs. The hook compares two standard tools with each other, and the answer
  follows at once: "A benchmark does not measure "the" time of a kernel. It measures the kernel
  under the conditions the benchmark creates." These are the clearest lines in the post.
- The fixed block for every pitfall (Symptom, Do this, Check, Why, What we measured, On MI450), the
  named checks, and Table 9 with a pass mark for each. Three explanations are worth protecting as
  written: pitfall 3's "A flush is a kernel too … charged for work the flush started"; the Part 2
  question "will this kernel, with this data, ever run for real?"; and the boost section's "An
  isolated burst gains, and a sustained run pays" beside Table 5.
- Traceability. All 28 values of Figure 2, all 24 filled cells of Figure 1, every value drawn in
  Figures 4, 5, 7 and 9, and the 20 MI450 interval bounds of Figure 8 match their sources. Figures
  2, 3, 4 and 7 are the strongest: the eye lands on what the title says.

## Blocking

1. **Table 3: the thread-trace result is in the wrong column** — `README.md:489`: "Thread trace of
   three launches, with the kernel trace | MI450 | power-bound GEMM | 0.9% more | not measured".
   Problem: the 0.9% is the whole run, not the tool's time. In
   `g12:mres/results/sessions/report.md:258-267` the run with the thread trace reports 119.622 µs
   per launch against 118.529 µs with no tool (+0.92%), and the trace's own kernel duration is
   116.718 µs (1.5% less, by the definition the row above uses: 99.7 to 100.5 against 118.5 µs). The
   +0.91% that would fit the "tool's time" column is the MI355X thread trace
   (`355:mre/results/blog/profiler/summary.md`: 186.44 against 185.25 µs, with the whole run
   unchanged at −0.04%).
   Fix: write the MI450 row as "1.5% less | 0.9% longer", or replace it with the MI355X row
   ("0.9% more | within 0.1%").

2. **A clock cap does not make two inputs report the same time** — `README.md:548-549` (pitfall 8,
   Symptom): "With the clock capped "for repeatability", two inputs or two versions report the same
   time, and in use they don't."; `:395` (Figure 5 caption): "Under a clock cap, where both inputs
   reach the same clock, they report the same time".
   Problem: under the same cap the inputs reach different clocks and still report different times.
   In `355:mre/results/blog/lock/summary.md`, zeros against random normal under the same cap report
   14.0% less time at 1,400 MHz, 11.6 to 11.7% less at 1,670 MHz (three runs), 10.1% less at
   2,000 MHz, and 0.0, 3.8 and 4.0% less at 1,700 MHz: 10 to 14% apart in five of eight capped runs.
   On the newer software (`strip/summary.md`), post-ReLU and 0-or-1 inputs report 5.9% and 12.4%
   less than random normal under the 1,680 MHz cap. The MI450 source says the same ("Even capped,
   randn and zeros differ by 9 to 16%", `g12:update_2215_mi450.md:218`). What the runs support is
   narrower: at the same *reached* clock the inputs report the same time (all 16 capped points lie
   within −0.8 to +1.6% of the curve), and a cap shrinks the difference without removing it. A
   reader who capped the clock and still sees two inputs 12% apart would decide that pitfall 8 does
   not apply. Pitfall 8's second bullet (`:572-573`) is correct as worded, because it compares a
   capped run with an uncapped one at the same clock.
   Fix: Symptom: "the difference between two inputs or versions shrinks, or changes from run to
   run"; caption: "At the same clock both inputs report the same time. A cap does not bring them to
   the same clock"; add one bullet with the under-cap differences.

3. **Known open placeholders (tracked by the authors; listed once)** — `README.md:4-5`, `:13`,
   `:25`, `:812-822`, `:944-945`: author names, the date, the MI450 product name and CPU, the Try-it
   commands and their expected outputs, and legal review of every performance claim. The Try-it
   block cannot run as written, so pass 7 could not be completed.

## Should fix

### Facts and argument

4. **Pitfall 8's last bullet reads against the wrong table, and its reason is not supported** —
   `README.md:577-579`: "Capped at 1,670 MHz, the power-bound GEMM runs at 1,345 MHz and reports
   18.6 to 18.7% more time than with no cap"; `:557-558`: "A cap also only limits the clock: power
   and heat can hold the kernel below it."
   Problem: the bullet is from the older software [a], where this GEMM's default clock is about
   1,590 MHz, but it sits directly under Table 4 (newer software), where the default clock is
   1,348 MHz. A reader sees a kernel "capped" to the clock it already runs at and 18.6% more time.
   The reason is also not what the run shows: under that cap the GEMM draws 1,068 W of 1,400 W and
   is at the power limit 2% of the time (`lock/summary.md`, `sclk1670`), so neither power nor heat
   is holding it at 1,345 MHz. The MI450 source reports the same behavior without a cause ("the
   clock settles 12 to 20% under the cap, by an amount that depends on the kernel").
   Fix: start the bullet "On the older software [a], where this GEMM's default clock is about
   1,590 MHz", and replace the reason with "the clock settles below the cap by an amount that
   depends on the kernel; we have not found why".

5. **Cycles are introduced as fixed "work", then Figure 5 shows 9.5% more of them with no
   explanation** — `README.md:201-202`: "A kernel's time is the work it does, counted in clock
   cycles, divided by that clock"; Figure 5's title "Zero-filled inputs don't shrink the work" beside
   its label "20% less time, 9.5% more cycles".
   Problem: "9.5%" appears nowhere in the prose, alt text or caption. A newcomer who has just
   learned that cycles are the work reads the figure as "zeros make the work 9.5% larger". The
   explanation (cycles include time spent waiting for memory, which does not speed up with the
   clock) appears 180 lines later, in pitfall 8's third bullet, and only as "a likely reason". This
   is what is left of earlier item 1: the "compare in cycles" rule is gone, but the formula still
   reads as if cycles were constant.
   Fix: add one sentence after the formula ("the cycle count includes time waiting for memory, so
   it rises at high clocks; a time can be scaled only between clocks a few percent apart"), and one
   clause to pitfall 4 for the 9.5% (source: `fills/summary.json`, 325,600 against 297,500 cycles).

6. **The 349 µs first replay contradicts Figure 6 and the definition of the boost** —
   `README.md:688-689`: "After 60 s of idle, the first MI355X replay runs for 349 µs per kernel
   against about 188 µs at its steady level".
   Problem: the number is right (`355:mre/results/stop/power_limit/summary.md`, 60 s row: 349.4 µs),
   but it is 86% above the steady level, where Figure 6 draws a cold MI355X's first replay at the
   settled level (−0.8% in `figure_data.json`) and a peak of +40%, and where the bullet at
   `:670-671` says MI355X's first replay after a pause is boosted. The same source shows why: after
   60 s the GPU is in its lowest idle state (idle clock 503 MHz), and starts from that state report
   349 to 397 µs for the first replay, against 193 to 194 µs from an idle GPU still at 2,400 MHz.
   Fix: say that the first replay includes the GPU waking from its lowest idle state, or quote the
   first 5 ms instead (26% lower throughput, about 35% more time per kernel), which agrees with
   Figure 6.

7. **Table 10 leaves one cell unexplained, and it is in the Summary** — `README.md:855`: "Skinny
   GEMM | 21% more | 7% less | 3: the writing flush".
   Problem: `do_bench_cudagraph` has no flush, so pitfall 3 does not explain its 7% less, and
   pitfall 2 says this kernel "reports the same time either way, within 0.3%" on one set of buffers
   (`:329-330`). Both statements match their sources (`tools/summary.md`: 187.06 against 200.37 µs;
   one event pair around a loop on one set, 199.88 µs), so the 7% has another cause that the post
   does not name. The power-bound row's "gaps between calls raise the clock" has no link. The table
   also introduces numbers (14% less, 7% less) that appear nowhere else, in the section a skimming
   reader lands on.
   Fix: say that the 7% is not explained, or name the cause; link the power-bound row to
   [the boost section](#kt-c-boost); move the table to the end of "Seven ways" or of Part 1 and keep
   the Summary to the headline numbers and the lesson.

8. **Endnote [a] describes clocks and protocols the text does not use** — `README.md:904-905`:
   "Clocks are the mean over the eight compute dies, except where the text says the slowest die."
   Problem, with the source for each:
   - **Clocks.** The text's [a] clocks are the slowest die's without saying so: 1,589 and
     2,182 MHz (`:402`, `fills/summary.md`, "slowest XCD MHz"), 1,345 MHz (`:577`), and the 88% of
     peak (`:596`, `roofline_clock/summary.md`: 87.9% at the slowest die's clock, 83.7% at the
     mean). Only Table 7 uses the mean, and it says so. The default is the wrong way round.
   - **Protocols.** The cap comparisons are listed with the conditions that alternate in one
     process (`:898-900`), but each cap is its own run and "more time than with no cap" compares
     two runs (`lock/summary.md`: "Each mode set by hand before its run"). The runs behind pitfall 5
     (cold, hot and hot-then-idle starts), Table 5 (three runs per pause length) and the eight-GPU
     comparison (two processes per kernel and GPU, all GPUs at once) are not described.
   - **The reference.** The text recommends at least 8 copies, a 256 MiB read and one event pair
     (`:294`, `:300`, `:126`); the endnote says the reference used at least 32 copies, a 512 MiB
     read and an event after every replay. Earlier item 25 raised the 256 against 512 MiB; it is
     still open. One sentence ("the text gives the minimum; the reference used more") closes it.
   - **Spread.** Endnotes [b] and [c] give no run-to-run spread; [a] does.

9. **The MI450 "second clock" compares two different kernels** — `README.md:639-640`: "a second
   clock, which memory access depends on, was higher under a cap (1,727 against 1,389 MHz)".
   Problem: 1,727 MHz is the stripped kernel under a 1,600 MHz cap and 1,389 MHz is the real kernel
   with no cap (`g12:ablation_clock_mi450.md:137-142`). The real kernel under the same cap is at
   1,540 MHz, and the stripped kernel with no cap at 1,492 MHz.
   Fix: "for the capped stripped kernel than for the real kernel at its default clock (1,727
   against 1,389 MHz)".

### Structure and reader test (owner's priority 1)

10. **Figure 1 and the symptom table come before the words they use** — `README.md:66-89`.
    Problem: the roadmap says "a power-bound kernel responds to nearly all of them", and Figure 1's
    columns are "Launch-bound", "Memory-bound", "Below the power limit" and "Power-bound"; all four
    are defined in Table 1 at `:101-112`. Its row labels use "our reference", "rotating copies",
    "Counter collection" and "A 1,670 MHz clock cap", defined at `:114-127`, `:476` and never. The
    earlier draft had the same order problem (earlier item 19); the answer to the hook is now given,
    but the map still precedes its legend. Figure 1's rows also carry no pitfall numbers and are in
    a different order from the guide, so "the map" cannot route a reader: pitfalls 7 and 9 have no
    row, and the last row is not a pitfall.
    Fix: move "The kernels" (Table 1) above Figure 1, and put the pitfall number in each row label.

11. **Reference test: one of three symptoms gets the reader to an instruction and a check within
    one screen** — I followed three rows of "Start with your symptom".
    - *"A short kernel reports several times its expected time"* → pitfall 1 (`:246-257`). Passes:
      Symptom, Do this and Check fit in twelve lines, with both floors. Two gaps: "Replay the
      kernels as a graph" does not link the listing at `:166-188`, and "Time a kernel that does
      nothing" does not say how to make one (earlier item 25, still open).
    - *"The same benchmark gives another number on another GPU, or after a restart"* → pitfall 7
      (`:507-524`). Fails: "**Check.** [The same GPU](#kt-c-check-same-gpu), and
      [twice the copies](#kt-c-check-copies)" sends the reader to two other sections for a check
      that is one line ("Record the GPU's PCI address with every result"). Inline it.
    - *"Spacing out the launches changes the time"* → the boost section (`:647`). Fails: the
      **Rule** is at `:692` and the **Check** at `:699`, about 45 lines and one figure below the
      anchor. Put a "Do this" and the check directly under the opening paragraph, as the pitfalls
      do.

12. **Pitfalls 9 and 10 give instructions a newcomer cannot carry out** — `README.md:588`:
    "Compute the peak at the clock the kernel ran at."; `:605-606`: "Run the stripped kernel under
    a clock cap, read the clock it reached, scale its time to the real kernel's clock, and compare
    there."
    Problem: neither says how. The peak is never defined (earlier item 20), and the post does not
    say that it scales with the clock. The cap command appears only in endnote [c]
    (`amd-smi set -L sclk max`), the scaling formula only in Figure 7's footnote, and nothing says
    how to choose the cap.
    Fix: pitfall 9: "peak at a clock = peak at the maximum clock × clock ÷ maximum clock" (58% ×
    2,400 ÷ 1,583 = 88%, `roofline_clock/summary.md`). Pitfall 10: the command, "choose a cap at
    which the stripped kernel reaches within a few percent of the real kernel's clock", and
    "scaled time = time × clock reached ÷ real kernel's clock".

13. **Pitfall 5 drops the sign convention the post sets for itself** — `README.md:442-448`:
    "differ from the run's own settled level … by up to 1.4%", "is within 0.13%", "0.6 to 0.9%
    away"; Table 8's column "Distance from the settled level"; Figure 1's grey row "A short run from
    a cold GPU".
    Problem: `:129-130` says comparisons are written "X% less time than Y" or "X% more", and the
    MI450 paragraph does so ("0.17 to 0.27% less time"). The MI355X direction is known and is the
    useful part: a short run from cold reports *less* time (mean −1.15% for the power-bound GEMM,
    `quick_vs_repeatable/summary.md`; −0.62 to −0.92% in `start_state/summary.md`; Figure 6 panel
    B). Figure 1's footnote calls it "an error without a sign".
    Fix: "reports up to 1.4% less time than", and make the Figure 1 row teal.

14. **Sentences that carry too many numbers, or can be read two ways** —
    - `README.md:228-230`: "the lowest reading is within 0.3% below the power limit and 1.5 to 2%
      high at it." "Within 0.3% below the power limit" reads as a distance from the limit. Write
      "within 0.3% of the kernel's own clock when the kernel is below the power limit, and 1.5 to 2%
      above it at the limit".
    - `:449-452`: "MI355X's clock has a slow cycle of about 33 s, worth 0.06 to 0.21% … windows of
      10 s, or 33 s … within 0.25%: within 0.34% … for 74 s of GPU time instead of 2 s" (nine
      numbers, two ideas). Split into the cycle and the stopping rule.
    - `:681-683`: "After a near-idle gap of 100 µs to 1 ms, each GEMM of the burst runs for 5.6 to
      8.2% less time than back to back, and for 3.1 to 4.4% less after a gap of 5 to 20 ms" (eight
      numbers). Two rows added to Table 5 would carry them.
    - `:520-523` (pitfall 7, "What we measured"): eight numbers, all repeated in Table 6.

15. **Terms still used without a definition** — "a light kernel" (`:752`) and "light work"
    (`:705`): never said to be a kernel that keeps the GPU busy and draws little power; "a near-idle
    gap" (`:681`); "Thread trace" (`:489`); "peak" (`:586`); "skinny GEMM" in the hook (`:57`),
    45 lines before Table 1; "one replay of four launches, about 0.75 ms" (`:670`), where the
    reader has been told a replay is at least 4 ms of launches. "Cold code" (`:349`) is the one
    remaining use of "cold" for cache state (earlier item 21).

16. **Passages that could be cut without losing an argument** —
    - Pitfall 7's "What we measured" (`:520-524`) and the Rule at `:739-742`, which repeats pitfall
      7's "Do this" word for word. Move Table 6 and the same-GPU check into pitfall 7 and drop the
      subsection "A new allocation or another GPU changes it more". Pitfall 7 still joins two
      unrelated causes (earlier item 24).
    - "**Could a schedule use the boost?**" (`:704-708`): an open question with three numbers.
    - "It also ranks a known change the right way" (`:724-727`): MI450 only, our rule only.
    - `:494-495` ("With an event pair around every kernel in a plain loop, the whole loop runs for
      3 to 43% longer…"): it is about event pairs and sits in the profiler pitfall.

### Figures (owner's priority 2)

17. **Figure 1 (grid of effects)** — The eye lands on the two red cells at the top left, as the
    caption wants, and equally on the red clock-cap row, which the caption does not mention.
    - Type size changes between cells for no visible reason: "−9.4%" is larger than "−3.1%" and
      "+3.7 to +4.0%" (the script uses a larger size only from 5%). Use one size; the shade already
      carries the magnitude.
    - "+18.6 to +18.7%" nearly touches both edges of its cell. Print "+18.7%".
    - The Launch-bound column is two values and seven dashes, which reads as missing data. The
      first row's three dashes are cells that were measured and are in Figure 2 (a plain loop: 64 MiB
      read −10%, skinny GEMM −0.2%, power-bound GEMM −5.2%); say in the footnote that they are left
      out because they are the effect of one set of buffers, not of the loop.
    - Two greys are drawn (errors of 1% or more are darker) and the key explains one.
    - "within 0.41%" in the zero-filled row is the bound over every fill; with zeros the skinny
      GEMM changes by +0.09% (`fills/summary.md`).
    - See item 10 for the pitfall numbers and item 13 for the unsigned row.

18. **Figure 2 (seven methods)** — Clean, and the spread numbers lead the eye from left to right.
    - Dark bars mark the shortest and longest time, so the dark pair is a different pair of methods
      in each panel, and the two things the text talks about (the opening's pair and our reference)
      have no mark of their own. Mark the reference row (an outline or a tick), and consider dark
      for the opening's two rows.
    - The gaps between row groups are unlabeled; "Triton", "Event pairs", "Trace" and "Reference"
      would cost four words.
    - `README.md:136`: "adds five more common methods to Triton's two": three of the seven are
      Triton's, and one is ours.

19. **Figure 5 (time against clock)** — The single curve with direct labels is a large improvement
    on the earlier figure (earlier item 29). What still looks unfinished:
    - Ten hollow markers and the filled random-normal dot sit between 1,500 and 1,600 MHz and merge
      into one blob. Circle against square is the only cue for the
      input, and it cannot be read at blog width. Drop the repeat runs, or label each capped pair
      with its cap.
    - The value axis starts at zero, so the lower 40% of the plot is empty. For a scatter, 100 to
      300 µs is enough.
    - The figure has no key; the marker meanings are in the footnote.
    - "9.5% more cycles" is not explained (item 5), and the caption claims more than the points
      show (item 2).

20. **Figure 6 (warm-up)** — Labels now sit on the peak and the plateau, and the direction is
    stated (earlier item 30).
    - About 30% of panel B is a grey block that says "The first 0.1 s is off this scale". Aligning
      the two time axes fixed the earlier complaint and created this one. Start panel B at 0.1 s and
      mark that span on panel A.
    - The "20 s warm-up, 5 s measured" window is a sliver under 2% of the axis; its label is
      several times as wide as the thing it names.
    - MI355X is a mean and range of three runs; MI450 is one run, the slowest of four to settle.
      Draw the four, or their range.
    - The figure says MI450 is "about 21% below its settled level for the first 40 ms"; the text
      says the boost holds "for about 20 ms" (`:669`) and quotes the first 20 ms (`:689`). Say that
      a cold start holds it for longer than a pause does.
    - The y-axes read "Time per kernel" with ticks in percent: "Time per kernel, against settled".

21. **Figure 8 (boost after a pause)** — Both panels are now in time, and the MI450 bounds match
    `g12:mres/results/long/boost_short/summary.md` (earlier item 31).
    - The headline values are still not printed. Panel B has the dashed line at 5 ms but no
      "+6.5%" and "−6%" on it, so the reader has to read them off the axis.
    - The MI450 ranges are drawn as short thick strokes that look like dots; nothing shows they are
      ranges until the reader finds the orange note. Use caps, or a band.
    - MI355X's "one shorter replay" is the first point of panel A (about −9%), with no callout,
      although the text builds on it.
    - The title says "runs faster … runs slower"; the post's convention is "less time" and "more
      time".
    - The footnote "MI355X from two time bins, MI450 from ratios of replay medians, both converted
      from kernels per second" is repository shorthand. The MI450 bounds are still typed into the
      script, not read from a file.

22. **Figures 3, 4, 7 and 9: small things** —
    - *Figure 3.* Kernels are drawn about 3.4 µs wide in the graph panel and 2.6 µs in the loop
      panel, so the graph's kernels seem to run for longer. The footnote says tracing "spaces
      back-to-back kernels further apart"; add that it also lengthens them here. The note "this gap
      is 2.4 to 3.3 µs when not traced" sits on a 12.8 µs gap and is the authors' open item 7.
    - *Figure 4.* No issues beyond the label gutter (item 23).
    - *Figure 7.* The bar reads "155.3 to 190.5 µs" and the column beside it "−14 to −30%", in the
      opposite order. The axis line runs to 300 with ticks to 200. The darker teal marks the
      *smaller* effect (item 23).
    - *Figure 9.* Sample sizes and intervals are on the bars (earlier items 14 and 32). Three grey
      bars are ranges and three colored bars are mean changes, on one unsigned axis; the footnote
      says so, the subtitle should.

23. **Across the figures** —
    - *Shade.* In Figure 1 a darker teal means a larger effect; in Figure 7 the darker teal is the
      −3.4% bar and the paler one −18.8%. Use the hatch or an outline for "at its own clock".
    - *Wasted width.* Figures 4, 7 and 9 give 3.0 to 3.2 of 9 inches to a label gutter (earlier
      item 32, unchanged).
    - *Text as outlines.* The nine SVGs still contain no `<text>` element (earlier item 33), so
      labels cannot be selected, searched or read by a screen reader. `svg.fonttype: none` fixes it
      if Inter can be served; otherwise the alt texts have to carry every number, and Figure 5's
      does not carry the 9.5%.
    - The colors themselves now hold: blue and orange for the two GPUs in Figures 6 and 8, teal and
      rose for less and more time in Figures 1, 4, 7 and 9.

### Departures from DECISIONS.md

24. **Precise-language residues** — "moves", "costs" and "off" for a measured change:
    `README.md:75` "is moved by almost everything"; `:737` "How far the same kernel's measured time
    moves"; Figure 9's title "moves the result by 0.2% … moves it by up to 9%"; `:275` "Timing each
    call costs more"; `:230` "was 33 to 44% off". Bare "faster" and "slower": `:653` "makes the next
    20 ms faster on MI450 and slower on MI355X" and Figure 8's title. Vague intensifiers: `:602`
    "much less time", `:574` "a much different one", `:75` "almost everything". No "takes" for a
    measured time and no hardware-unit names in the body: both rules hold. `DECISIONS.md` still
    says the MI450 writing-flush result is dropped (the authors' open item 4).

## Polish

25. `README.md:230`: "33 to 44% off". For the lowest of the eight clocks, which the sentence is
    about, `checks/clock/summary.md` gives +34.8% and +43.5%; 33% is the mean over the dies.
26. `:630`: "2 to 3% apart". The two differences are 1.7% and 2.5% (`strip/summary.md`).
27. `:468-469`: "Use the kernel trace for per-kernel times only when the kernels run for longer than
    about 5 µs", after pitfall 1 quoted the trace's 2.65 µs as what the kernel runs for. The floor
    applies to kernels back to back (`355:updates/progress_update.md:68`); add those words.
28. `:734`: "eight rotating copies: about 0.2%" follows two examples; 0.2% is the GEMM
    (`cache_rotating_buffers.md:97-110`). The read with eight sets is 0.3 to 0.5%
    (`updates/progress_update.md`, section 6).
29. `:634-635`: the 8.3% for the GEMM below the power limit is mostly less work (6.9% fewer cycles,
    1.6% higher clock, ledger D1), unlike the power-bound 12.8%. One clause would stop a reader
    assuming both are the clock.
30. `:972-973`: no blank line before "## Disclaimers".
31. Endnote [c] names `s_memtime`, `s_memrealtime` and `gpu_metrics`; "counters the kernel reads"
    and "the driver's metrics file" are enough for a reader.
32. The HTML comments with ledger IDs and the `kt-c-` anchor prefix reach the published page
    source; remove both before the PR (earlier item 41). Four anchors are never linked
    (`kt-c-run`, `kt-c-interpret`, `kt-c-clock`, `kt-c-methods`).
33. `:136`: "Figure 2 adds…" opens a section whose heading is "Seven ways to time a kernel"; Table 2,
    which defines the seven, comes after the figure. Table first would let the figure be read.

## Checked

**Validator:** 0 errors, 0 warnings (INFO: about 8,564 words by its count, which includes tables;
12 H2 sections, 9 figures). Description 134 characters, title 68.

**Commands executed:** no. The Try-it block is a placeholder. No GPU commands were run.

**Links:** all 7 external links return HTTP 200. Every internal anchor has a target.

**Numbers verified:** the draft has about 425 numbers with units (about 380 in the text, tables,
captions and alt texts, 48 in the endnotes, counted each time they appear). All but about 15 match
the cited source as written. Wrong or imprecise: items 1, 25, 26 and 28. Right but presented in a
way that misleads: items 2, 4, 6, 8 and 9.

- **Figure 1, every cell.** +300% and +196% (`tools/summary.md`, full mode); +21 to +23% and −1.3
  to −1.6% (`tools` and `dobench`, full mode); −9.9, −9.4, −5.3% (`warm`); within 0.41%, −3.1%,
  −20% (`fills`); 1.15, 0.23, 1.4% (`quick_vs_repeatable`); +3.7 to +4.0%, within 0.4%, −8.6 to
  −10.3% (`profiler`); +6%, +33 to +35%, +18.6 to +18.7% (`lock`); −8.3%, −12.8% (`ablation`);
  within 0.84%, within 0.6%, up to −9% (`neighbours`). All match; see item 17 for the 0.41%.
- **"Numbers that differ" in `REVISED.md`.** Every row checked; all hold. Two that have no summary
  table I recomputed from raw data: the stale-operand times (per-block means of
  `strip/strip_free_replays.npz`: 190.5, 181.0, 190.5 and 155.3 µs in the measured rounds; 155.3 µs
  rests on one 5 s block) and the `.cg` range (per-process values in `cgflip/m512_dobench_*.json`:
  4.9, 5.5 and 8.8% less). The throughput-to-time conversions of Table 5 are right (MI355X from
  the 0 to 5 ms and 5 to 20 ms columns of `stop/power_limit/summary.md`, weighted by time).
- **Other figures.** Figure 2: 28 of 28. Figure 4: 8 of 8. Figure 5: both labeled points, the
  curve constant and the 16 capped points. Figure 7: all bars, clocks and percentages. Figure 8:
  panel B's MI355X series (recomputed from the summary) and MI450 bounds; `mi450_curves.json` is
  byte-identical to `g12:mres/results/blog_curves_mi450.json`. Figure 9: 6 of 6, with intervals.
- **Code.** The listing matches `355:mre/timing_common/graph_time.py` (`_graph`, `_time`). Table
  2's descriptions and the autotuner default match Triton's `python/triton/testing.py`,
  `runtime/autotuner.py` and `backends/amd/driver.py` (256 MiB, `zero_()`).

Not verified, with the reason:

- "288 GB HBM3E each", "2× AMD EPYC 9575F", "Ubuntu 24.04 (container)" (`:912-914`):
  `environment.txt` has the OS and kernel only.
- "power management firmware 04.86.18.00" (`:955`): not in any summary I searched.
- "432 GiB HBM4" (`:944`): the source says 432 GiB, not the memory type.
- "November 20" as the first test date (`:881`): the earliest commit of a cited source is
  22 November. "December 2 to 10" for MI450 (`:923`): the summary is dated 4 December and the
  commits 8 and 10 December.
- The MI355X curves of Figure 6 and panel A of Figure 8: drawn from `figure_data.json`; the raw
  replays are not in git. Their sizes agree with `stop/power_limit/summary.md` (0 to 5 ms after a
  cold start: 17 to 28% lower throughput; after a 5 ms pause: 7.4%).
- Figure 3's "this gap is 2.4 to 3.3 µs when not traced": the source gives 2.4 to 3.3 µs as the
  GPU cost of a replay (`355:HANDOVER.md:85-86`), not as this gap.
- Legal clearance of the performance claims: not in scope here.

**Earlier review (`redesign-c/review.md`), item by item:**

| Earlier item | Status in this draft |
|---|---|
| 1 "compare in cycles" rule | Fixed. Residue: item 5 |
| 2 pitfall text against Figure 2 | Fixed (8.93, 2.65, 2.23 µs; +300%) |
| 3 per-call timer range | Fixed (5.6% less to 15.6% more) |
| 4 read flush size | Fixed (512 MiB read, and no flush) |
| 5 endnote [a] | Mostly fixed (dates, kernels, pins, 224 MiB removed). Open: item 8 |
| 6 placeholders | Open: item 3 |
| 7 clock check | Fixed, with endnote [c] |
| 8 mean against slowest-die clocks | Fixed in the text; the endnote's default is now wrong: item 8 |
| 9 pitfalls 8 and 10 | Rewritten. New problems: items 2 and 4 |
| 10 driver and firmware note | Fixed |
| 11 `do_bench` row label | Fixed ("do_bench, as shipped") |
| 12 heat example | Fixed |
| 13 intervals | Fixed |
| 14 range of two against eight | Fixed by stating the sample sizes |
| 15 one sweep for the hook | Fixed |
| 16 mechanisms without evidence | Fixed |
| 17 Limitations and table-only numbers | Fixed |
| 18 `do_bench_proton` precondition | Fixed |
| 19 first screen | Partly: the answer is given; the order is item 10 |
| 20 undefined terms | Mostly fixed. Left: item 15 |
| 21 words with two meanings | Fixed, except "cold code" |
| 22 units and signs | Fixed in the boost section. Left: item 13 |
| 23 too many numbers | Tables 3, 4 and 5 added. Left: item 14 |
| 24 point not stated first | Fixed, except pitfall 7 (item 16) and the boost rule (item 11) |
| 25 checks a newcomer cannot run | Partly: copies example and MI450 floor added. Left: items 8, 11, 12 |
| 26 loop-against-graph figure | Fixed (Figure 3) |
| 27 triage figure | Replaced by the grid: items 10 and 17 |
| 28 to 32 the other figures | Redrawn; what is left is in items 18 to 22 |
| 33 across figures | Colors, minus signs, references and thumbnail fixed. Text as outlines: open (item 23) |
| 34 DECISIONS language | Mostly fixed. Left: item 24 |
| 35 to 44 polish | Fixed, except 41 (item 32) |
