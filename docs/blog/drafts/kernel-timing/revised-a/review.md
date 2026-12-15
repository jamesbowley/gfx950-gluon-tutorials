# Review: What Your Kernel Time Depends On: Benchmarking GPU Kernels on AMD Instinct GPUs (revised A)

Independent review, 10 Dec 2026. I did not write any part of this draft. Line numbers are those of
`revised-a/README.md` at review time; every finding quotes its text. Sources are named by their path
under `projects/benchmarking/` (MI355X) or `g12:` (MI450,
`gfx12-gluon-tutorials/projects/benchmarking/`). "The earlier review" is `redesign-a/review.md`; its
items are cited as B1 to B6 (Blocking) and S1 to S31 (Should fix).

**Verdict:** Ready after fixes — all six Blocking findings of the earlier review are fixed and
every number but one matches its source, but one table row puts a number in the wrong column, the
first figure's title is contradicted by its own panels, and about a dozen places would still lose a
reader who is new to GPU power management.

**Strengths to keep:**
- The first screen. The hook needs no "correct" method (4%, 29%, 37%, 244% recompute from
  `mre/results/blog/tools/summary.md`, full mode), "Neither, and both" answers it in two sentences,
  and Table 1 (five kernels named by what limits them) plus "The words" give a newcomer the whole
  vocabulary before Part 1.
- The fixed pattern of *What we saw*, *Why*, *Rule*, *Check*, and the three-step explanation of the
  writing flush (`README.md:351-353`). It is the clearest mechanism in the post.
- "Before you hold the clock, ask whether the kernel will run for real", with Tables 4 and 5 and
  Figures 5 and 6. The 21% that is real against the 18.8% that is mostly clock is the post's most
  transferable idea, and the like-for-like 2.6% is given beside the scaled 3.4%.
- Table 11 ("Back to the two Triton timers"). It closes the opening's question with one cause per
  kernel. Keep it in the Summary.
- Stated unknowns: "we do not know why", "We have not confirmed this with a trace", "we have not
  identified its cause", "We did not time the same GEMM inside the model".

## Blocking

1. **Table 3's thread-trace row has its number in the wrong column** — `README.md:247`: "Thread
   trace of three launches, with the kernel trace | MI450 | power-bound GEMM | 0.9% more | not
   measured".
   Problem: the columns are "The tool's time, against no tool" and "The whole run". In
   `g12:mres/results/sessions/report.md` ("Mistake 3: profiling while timing", row `gemm_pb`
   `att_range`), 119.622 µs is "us per dispatch, last 30 s" from the per-replay events, "kernel and
   gap": that is the whole run, +0.92% against 118.529 µs untraced. The tool's own duration is the
   "trace us" column, 116.718 µs, which is 1.5% *less* than untraced. So the whole run was measured
   (0.9% longer), and the tool's time is not 0.9% more. `g12:update_2215_mi450.md:88` says the same
   ("runs 119.62 us per dispatch … against … 118.53 untraced").
   Fix: write "1.5% less | 0.9% longer", or drop the row and say in one sentence that a thread trace
   of three launches lengthened the run by 0.9%.

2. **Figure 1's title states a rule that two of its four panels break** — Figure 1 title: "The
   shorter the kernel, the more the timing methods disagree" (`make_revised_figures.py:185`).
   Problem: the figure's own values are 564% for the 2 µs read, 37% for the 12 µs read, **6% for the
   185 µs GEMM and 29% for the 200 µs skinny GEMM**. The longest kernel disagrees five times more
   than the next longest. The text gives the reason (`README.md:346-348`: the skinny GEMM's 21% is
   `do_bench`'s writing flush, "not the per-call timer"), so the title also contradicts Part 2. The
   caption ("agree within 6% on the 185 µs GEMM and differ by a factor of 6.6 on the 2 µs read") is
   correct.
   Fix: title the figure with the caption's claim, for example "Seven timing methods: within 6% on
   one kernel, 6.6 times apart on another".

3. **Tracked placeholders (listed once)** — `README.md:4-5`, `:767`, `:772-776`, `:919-920`.
   Author names, the date ("DD Mon 2027"), the MI450 product name and CPU, and the Try-it block,
   which is a comment and cannot be run or checked against the claims. The repository links are to
   the default branch; pin a tag when the commands are written. Every performance claim needs legal
   review, in particular the pre-release MI450 numbers, the 18% difference between the two MI355X
   software sets, and the statements about a third-party tool ("An autotuner that tries cache
   modifiers under `do_bench` would pick `.cg` for the wrong reason").

## Should fix

### Facts and argument

4. **A cold start has two values for its first replay** — `README.md:567`: "In the first 0.1 s on a
   cold MI355X, the kernels run for up to 40% longer than they will once settled"; `README.md:642`:
   "After 60 s of idle, the first MI355X replay runs for 349 µs per kernel against about 188 µs"
   (86% longer).
   Problem: carried over from S28 and not resolved. Figure 7's MI355X curve starts at −0.8% (first
   bin, 1.9 ms) and peaks at +40.2% at 4.7 ms (`figure_data.json`, `warmup.mean`), so the figure
   shows a cold start whose first replay is at the settled level, and the text two sections later
   says a cold start's first replay is 86% above it. Both are sourced
   (`mre/results/stop/power_limit/summary.md`: first replay 193 to 194 µs when the idle clock was
   2,400 MHz, 349 to 398 µs when it had dropped to 503 MHz), but the post never says the two starts
   differ.
   Fix: one clause at `:642`, for example "after 60 s of idle the GPU has also lowered its idle clock,
   and the first replay then runs for 349 µs", or quote the same runs as Figure 7.

5. **The clock cap is used before it is explained, and its one worked example comes from the other
   software set** — `README.md:475`: "Under a clock cap, the post-ReLU run reached 1,355 MHz";
   `README.md:507-510`: "A cap limits the clock; it does not set it. Capped at 1,670 MHz, the
   unmodified power-bound GEMM runs at 1,345 MHz and reports 18.6 to 18.7% more time than with no
   cap … [a]".
   Problem: (a) at `:475` the reader is not told what cap was set (1,680 MHz, only in Table 5's
   caption and Figure 6's footnote) or that a cap yields a lower clock; that sentence comes 32 lines
   later. (b) `:452-454` tells the reader to compare the numbers of these two sections only with
   each other, and `:508` then quotes [a]. Its "1,345 MHz" under a cap is within 1% of the real
   kernel's *default* clock on [c] (1,352 and 1,355 MHz in Table 5), so a reader takes the real
   kernel of Table 5 to be capped. (c) By endnote [a]'s rule ("mean over the eight compute dies,
   except where the text says the slowest die") 1,345 MHz is a mean; it is the slowest die's (mean
   1,388 to 1,395, `lock/summary.md`).
   Fix: use [c]'s own run: "under the 1,680 MHz cap the real kernel reached 1,274 MHz and reported
   233.2 µs, 5.3% more than at its default clock" (`strip/summary.md`, `v9_full`), state it where the
   cap first appears, and move the [a] numbers to Table 12, where they already are.

6. **"Change the clock, not the work" leaves out a 9.5% change in the work** — `README.md:427`:
   "### Unrealistic inputs change the clock, not the work"; `README.md:434-436`: "The instructions
   are identical. … 2,182 MHz against 1,589 MHz on the slowest die".
   Problem: the post defines work as cycles (`:388-389`). With its own numbers, 20.3% less time at a
   37.3% higher clock is 9.5% *more* cycles (325,638 against 297,519, `cycles_clock/summary.md`,
   "Uncapped fills"). A reader who multiplies finds the heading wrong; the explanation ("The curve
   bends at high clocks") is 50 lines later and about another input. REVISED.md lists the 9.5% as a
   number of the drafts; this draft does not state it.
   Fix: "change the clock, not the instructions", and add "at that clock the kernel needs 9.5% more
   cycles; the next section says why".

7. **The skinny GEMM "reports the same time either way", and `do_bench_cudagraph` reports 7% less**
   — `README.md:303-304`: "The skinny GEMM of this post … reports the same time either way, within
   0.3%"; `README.md:812`: "Skinny GEMM | 21% more | 7% less | the writing flush".
   Problem: the fix of B1 is correct for a plain loop on one set (199.88 and 199.94 against
   200.37 µs, `tools/summary.md`). But graph replay of one set, which is what `do_bench_cudagraph`
   does, reports 187.06 µs (−6.6%, 95% interval −7.3 to −6.0; −6.9% in `dobench/summary.md`). Table
   11's cause explains only the `do_bench` half, and the 7% contradicts "the same time either way" a
   reader met in Part 2. The quick-mode runs gave −0.6% and −0.1%, so the source does not say why.
   Fix: write "within 0.3% in a plain loop", and in Table 11 "the writing flush; the 7% is not
   explained".

8. **The kernel trace supplies the 2.65 µs, and the Rule then says not to use it below 5 µs** —
   `README.md:200`: "By its own start and end timestamps the kernel runs for 2.65 µs";
   `README.md:258`: "Use the kernel trace for per-kernel times only when the kernels run for longer
   than about 5 µs".
   Problem: the 2.65 µs is the `rocprofv3` kernel trace of a plain loop (`tools/summary.md`, 19%
   above the reference). The Rule gives no reason for 5 µs. The reason is in
   `updates/progress_update.md:68` and `kernel_timing.md:165`: back to back, the trace reports the
   larger of the kernel's time and about 4.2 µs. The idle-share check (`:653-656`) also uses the
   trace on this 2 µs kernel.
   Fix: "back to back, the kernel trace reports at least about 4.2 µs per kernel, so in a graph use
   it only for kernels longer than about 5 µs".

9. **"About the same time at any clock" is 6 to 13%** — `README.md:489`: "a 64 MiB read reports
   about the same time at any clock [a]".
   Problem: `lock/summary.md` (read64) gives 11.83 µs at 2,266 MHz, 12.54 µs at 1,569 MHz (+6%) and
   13.33 µs at 1,293 MHz (+13%). The post quotes the 6% itself 20 lines later (`:510`). In a post
   whose headline effects are 3 to 20%, 6% is not "about the same".
   Fix: "a 64 MiB read reports 6% more time when the clock falls by 31%".

10. **The boost's explanation covers MI450's direction only** — `README.md:610-613`: "A pause
    lowers that mean, so the next kernels start with room to spare."
    Problem: that explains a boost. On MI355X the same pause gives 6.5 to 14% *more* time (Table 6),
    and the only reason offered is that the earlier power "predicts how far the clock falls". Why a
    GPU with room to spare ends below its steady clock is not said
    (`power_clock.md`: the limiter cuts its clock limit for about 4 ms after the first replay, then
    the clock climbs back about 25 MHz per ms).
    Fix: two sentences for MI355X: the first replay uses the room, the limiter then cuts the clock
    below the steady level, and the clock recovers over about 20 ms.

11. **Endnote [a] and the body describe the reference differently, and four things cited to [a]
    are not in it** — `README.md:135`: "inside one event pair"; `README.md:328`: "read 256 MiB once";
    `README.md:868-869`: "after one 512 MiB read, with an event after every replay".
    Problem: (a) the two descriptions differ on the read (256 against 512 MiB) and the events.
    (b) "58% of the peak" (`:549`) has no definition of the peak
    (`mres/results/roofline_clock/summary.md`: 1,048,576 FP16 FLOP per clock cycle, 2,517 TFLOPS at
    2,400 MHz). (c) The "light kernel" of `:706` and Figure 9, the "light load of about 650 W" of
    `:660` and the "near-idle gap" of `:635` are not described (a spin on one workgroup; the same
    GEMM on fewer tiles). (d) One AITER commit is given (`6350d6f0ca`); `environment.txt` and
    `mre/results/stop/logs/environment.txt` record `2273f00f72` for the November runs, and no run
    file records the commit. (e) [c] names its power-management firmware; [a] does not, and the
    firmware is what differs.
    Fix: make the body and the endnote agree, and add one line each for (b) to (e).

12. **Departures from DECISIONS.md that remain** (S14 is otherwise fixed: no "takes", no XCD, LDS or
    L2, the boost section is in time).
    - Bare "faster" and "slower": `README.md:607` "makes the next 20 ms faster on MI450 and slower on
      MI355X", and Figure 8's title.
    - "moves" for "changes": `:396` "Three things move the clock", `:691` Table 7's caption, Figure
      9's title (twice), Figure 2's third card.
    - "cost" for "increases the measured time": `:530` (Figure 6's caption), `:533` "The loads cost
      about 3%", `:660`.
    - "lands", "off", "error": `:569` "lands somewhere on that drift", `:417` "was 33 to 44% off",
      `:828` "(largest error, no sign)" against "Distance from the settled level" in Table 9.
    - A correct value implied: Figure 4's subtitle, "Reusing buffers under-reports; a writing flush
      over-reports."
    Fix: reword; for Figure 8, "After a 5 ms pause, MI450's kernels run for less time for 20 ms.
    MI355X's run for more."

### Structure and reader test (owner's priority 1)

Read as a developer new to GPU power management. These are the places I would still get lost.

13. **Terms used before they are defined, or never defined.**
    - `README.md:57` "a skinny GEMM" and `:68` "the power-bound GEMM": both precede Table 1
      (`:117-119`). The same kernel is "a large matrix multiply" at `:56`, "the power-bound GEMM" at
      `:68` and "the 185 µs GEMM" in Figure 1's caption.
    - Figure 1's row labels ("Event pair per loop", "Graph replay over rotating copies") appear 50
      lines before "The words" defines an event pair and graph replay.
    - `:309` "on the slowest die": dies are introduced at `:413-415`.
    - "Counter collection", "thread trace" and "kernel trace" (Table 3, `:241-247`): three
      `rocprofv3` modes, none said in a sentence. "Thread trace" is never explained.
    - "cold" and "hot": `:383` "the data is cold", `:372` "cold code", `:567` "a cold MI355X",
      `:674` "from cold, hot, and hot-then-idle starts", `:743` "the hot result". None is defined;
      the words list says "in cache".
    - `:635` "a near-idle gap", `:706` "a light kernel", `:659-660` "light work", "a light load of
      about 650 W".
    - `:624` "one replay of four launches, about 0.75 ms": the reference's replay is "at least 4 ms"
      everywhere else.
    Fix: move "The words" above Figure 1 or cut Figure 1's rows to the two Triton functions plus the
    reference at that point; add "die", "cold" and "kernel trace" to the list; say "0.75 ms (four
    launches)".

14. **Three words for one limit, and "cap" for two things.** "power budget" (`:119`, `:387`,
    `:398`), "power limit" (the kernel name, `:401`, Table 8), "power cap" (`:887`, `:919`), and
    "clock cap" (`:475` on). `:401-403`: "A kernel *below the power limit* … The budget is shared,
    too: … because together they reach the limit" uses two of them in two sentences.
    Fix: one word, defined once in "The words" ("Power limit: the most power the GPU may draw, 1,400 W
    here"), and "clock cap" always in full.

15. **Sentences and paragraphs that carry too many numbers.** S17 moved most into tables. These
    remain:
    - `README.md:673-676`, unchanged from the earlier draft: "a standard deviation of 0.083% over
      nine runs …, and a mean range of 0.19% between two processes … a median 0.17%". Three
      statistics on two GPUs after "repeats within about 0.2%".
    - `:567-572`: 0.1 s, 40%, 0.8 to 0.9%, 60 s, 0.5 s, 2 s, 1.4%, 1.15%, 0.23% in one paragraph.
    - `:323-325`: "up to 1.4% apart for a read and 1.65% apart for a GEMM, and averaging over 8
      copies reduces that to 0.3 to 0.5% and about 0.2%", a "respectively" sentence, then "at least
      32" for the reference with no reason given beside "at least 8".
    - `:415-417`: "the lowest reading is within 0.3% below the power limit and 1.5 to 2% high at
      it". "Within 0.3% below" parses as "0.3% below".
    - `:508-510`: 1,670, 1,345, 18.6 to 18.7%, then "(… 33 to 35% more, and the 64 MiB read 6%
      more)".
    - `:634-640` and `:705-711`: six and seven numbers each.
    Fix: one number per sentence where it is the point; `:567-577` as a four-row table (window,
    start, kernel, distance from the settled level), which is Table 9's last column.

16. **Mechanisms asserted without a reason.**
    - `README.md:315-316`: "512 MiB … twice the size of the largest cache". Why twice, when the
      cache holds 256 MiB? (`cache_rotating_buffers.md:31-35`: data that was read more than once
      survives up to about 512 MiB of other traffic.) One clause.
    - `:369-372`: "Don't flush the instruction cache either. On MI450 a flush before every launch
      made the GEMM … report 10 to 13% more time, against 1 to 3% more with eight or more other
      kernels in between." "Instruction cache", "cold code" and why eight kernels matter are not
      explained, and "a flush" now means a different flush from the rest of the section. This is
      what replaced the paragraph of S8.
    - `:404`: "A hotter chip runs at a lower clock, even below the power budget." Stated only.
    - Items 8 (the 5 µs) and 10 (the dip) above.

17. **Order.**
    - `README.md:236-237`: the first bullet under "A profiler changes the run it measures" is about
      an event pair around every kernel, which is not a profiler. It belongs under "A timer around a
      host loop".
    - `:589-592`: the MI450 settling paragraph still follows the Rule and the Check it supports
      (S21, not fixed).
    - `:496-512`: "A kernel you won't run" takes four paragraphs to reach its result; "The loads
      cost about 3%. The rest was the clock." (`:533`) should be its second sentence.
    - `:79-94`: the numbered list of three questions and Figure 2 say the same thing on the same
      screen (see item 21).

18. **Passages that can go without losing an argument.**
    - `README.md:658-662`, "Could a schedule use the boost?": an open question with three numbers;
      one sentence is enough.
    - `:677-681`, the K = 7,936 check: MI450 only, and it tests ranking, not repeatability.
    - `:369-372`, the instruction-cache Rule (item 16): cut, or one sentence in a note.
    - `:791-793`: the Limitations bullet introduces a new MI450 result (0.4 to 0.7%, 3.4%).
    - `:487-491`: "The curve bends at high clocks" can be two sentences once item 6 is fixed.
    - Table 12's "Launch-bound" column is "n/m" in seven of nine rows; fold its two values into the
      row labels.

### Figures (owner's priority 2)

All nine PNG renders and the thumbnail were opened. Every drawn value matches the text and its
source JSON (see Checked). The system is now coherent: one type scale, U+2212 minus signs, values
on the marks, sequential numbers. What still falls short of expert work:

19. **Across the figures.**
    - Footnotes and the "idle" labels are `#7b8696` on white, a contrast ratio of about 3.7:1 at 9.3
      pt (7.6 pt for "idle"); text of that size needs 4.5:1. The `TEXT2` gray (`#4a5667`) gives 7.5:1.
    - Figures 7 and 8 label the y axis "Time per kernel" over ticks in percent. Write "Time per
      kernel, against the settled level" and "… against the level before the pause".
    - Text is still exported as outlines (no `<text>` element in any SVG), so it cannot be selected
      or searched (S23).
    - Title, subtitle, footnote, alt text and caption give five statements of each figure's point,
      and they do not always agree: Figure 6's title says 19% and its caption "14 to 30%"; Figure
      7's title says "minutes" and its caption "tens of seconds".

20. **Figure 1 (methods).** Beyond Blocking 2: the eye lands on the "Spread" row and the dark bars,
    which is right. But the dark bars mark "shortest and longest", so the pair the opening is about
    (`do_bench` against `do_bench_cudagraph`) is dark in the two middle panels and half-dark in the
    outer two, where `do_bench` (6.60 and 182.6) is light. The three Triton rows are grouped by spacing only; a small
    "Triton" bracket would tie the figure to the hook. The reference row is dark only where it
    happens to be the longest, which reads as emphasis.

21. **Figure 2 (three questions).** It is a text slide of more than 100 words, not a figure, and repeats
    the list directly above it. It also breaks the color system on first use: rose, teal and blue
    are category colors here, so "+21%" is drawn in teal ("reports less") and "−20%" in blue
    ("MI355X"). The second card files "where the data came from" under *cycles*, but Part 2's own
    power-bound example gains through the *clock* (`README.md:306-309`). The footnote's "Cycles are
    the work: the instructions a kernel runs plus the time they wait for data" defines a count as a
    time.
    Fix: keep the formula row and one line per term in neutral colors, with the number in teal or
    rose by its sign; or cut the numbered list.

22. **Figure 3 (loop against graph).** The eye lands on the idle gaps in panel A, as the title
    claims. Remaining: the second graph's lighter blue is unexplained (S25); its host call ends at
    60 µs and its kernels start at 101 µs, a 40 µs diagonal arrow that reads as launch latency (it
    is queued behind the first graph; say so on the arrow); "this gap is 2.4 to 3.3 µs when not
    traced" should be "about 2.4 µs" for this kernel (3.3 µs is the empty kernel,
    `HANDOVER.md:85`); panel A has no count to set against "16 kernels" (12 kernels in 180 µs). The
    same kernel is drawn 2.6 µs wide in A and on a 4.2 µs pitch in B; the footnote covers it, but a
    reader will still measure it.

23. **Figure 4 (cache state).** The cleanest figure. Remaining: "No flush" is a row under the
    heading "A flush before every call"; the skinny GEMM is missing from the one-set group, where
    its "no change" is the instructive case (S26); the subtitle's "under-reports" and
    "over-reports" (item 12). "+21.2%" is 21.25% in `dobench/summary.md`; "+21%" would match the
    text.

24. **Figure 5 (clock and inputs).** The right chart type: the identity is visible. But the one
    comparison the text rests on, post-ReLU capped (1,355 MHz, 218.5 µs) against random normal at
    its default clock (1,348 MHz, 221.5 µs), is a hollow square drawn under a filled circle, and two
    leader lines from opposite sides end on the same spot. Six hollow markers in three shapes and
    one color cannot be told apart at column width, and the shape key is in the footnote. The lower
    40% of the plot is empty apart from one label.
    Fix: start the y axis at 100 µs (this is not a bar chart) or add a small inset of 1,330 to
    1,370 MHz; label the capped post-ReLU point directly; put the shape key beside the curve.

25. **Figure 6 (stripped kernel).** The title's claim is what the eye sees. Remaining: both groups
    have a row "Real kernel" with different values (223.0 and 221.6 µs); the first is "with the
    fill" in Table 5. Light teal against dark teal (own clock, real kernel's clock) has no key
    beyond the row labels.

26. **Figure 7 (warm-up).** Aligning the two time axes fixed S28's misalignment at a cost: about
    68% of panel A's width is a flat line at zero (everything after 0.1 s), and 32% of panel B is
    a gray block reading "off this scale". Half of the plotting area carries nothing. MI355X is a
    mean with a band and MI450 is one run, the slowest of four. The 20 s to 25 s window is a
    hairline on a log axis, with two labels stacked beside it. MI450's dip to −5% at 0.2 s, after
    touching zero at 0.11 s, is the largest feature of panel B and is not mentioned in the text.
    Fix: two panels side by side sharing the zero line, the first 0.1 s on the left at ±45% and 0.1
    to 900 s on the right at ±5%; all four MI450 starts as thin lines, or a mean with a band.

27. **Figure 8 (boost).** Both panels in time, direct labels, the 5 ms mark: S29 is fixed. Remaining:
    the title's "faster" and "slower" (item 12); the footnote's "MI355X from two time bins, MI450
    from ratios of replay medians, both converted from kernels per second" is repository shorthand,
    and "four test conditions" is not explained (a host or a GPU pause, after 1 s or 30 s).

28. **Figure 9 (repeatable against representative).** One axis and intervals: S30 is fixed.
    Remaining: each 95% interval is a black line drawn through the bar's end to the value label
    (`make_revised_figures.py:686-687`), so it reads as a leader line; use a capped, lighter mark
    and put the label above it. Three kinds of quantity share the axis (a range of two processes, a
    range over eight GPUs, a signed change); the units are in small gray text after each value. The
    "0.1% more time" bar is a sliver of rose. "Next to a light kernel" is undefined (item 13).

29. **Thumbnail.** Title and file name are fixed. The four bars at the right mean nothing; drawing
    the hook's four values (4%, 29%, 37%, 244%) in the same space would make it a figure. 45 KB,
    1280×720: fine.

## Polish

1. `README.md:212`: "a kernel every 14.3 µs here". The excerpt drawn gives 14.7 µs (kernel starts
   11.846 to 173.087 µs over 11 intervals, `figure_data.json`); write "about 14 µs" or say the 14.3
   is the whole trace's.
2. `README.md:484`: "21% and 31% apart". 153.918 ÷ 221.452 is 30.5% less (Table 4 gives 30.5% from
   its own columns, the ledger "-30.5%"); write "30%" or "30.5%".
3. `README.md:543-544`: "a second clock … was higher under a cap (1,727 against 1,389 MHz)". The
   1,727 is the stripped kernel under a 1,600 MHz cap and the 1,389 the real kernel with no cap; for
   the real kernel under that cap it is 1,540 (`g12:ablation_clock_mi450.md`, "No loads, and the
   realistic control"). Earlier Polish 6, not changed.
4. `README.md:659` "about 17% less time" and Table 6's "15 to 16% less time" describe the same case
   (MI450, 20 ms of idle, first 20 ms) from two experiments. Use one, or say "16 to 17%".
5. `README.md:710`: "change by less than 0.84% and 0.6%"; 0.84% is the largest value
   (`neighbours/summary.md`, read64 `v9_50`): "at most".
6. `README.md:695-696`: "up to 0.4 ms on MI450". The source adds "(once 5 ms)"
   (`g12:update_2215_mi450.md:454`), and says "every busy GPU of the node" of MI355X only.
7. Table 3's last column mixes "% longer" and "times as long". Table 7 mixes a standard deviation,
   a largest difference and a range, and its GPU row compares eight GPUs (MI355X) with four
   (MI450); say so in the caption.
8. `README.md:471-478` and `:533-538`: the numbers in these paragraphs carry no `[c]`; Table 4's
   and Table 5's captions do. `:252`: "41 to 78 µs" carries no `[a]`.
9. `README.md:194`: one line showing how a launcher is built (a lambda that calls the kernel on
   copy *i*) would make the listing runnable.
10. `README.md:887`, `:919`: "288 GB" and "432 GiB". `:923`: PyTorch 2.15.0 on MI450 is the ROCm
    10.2 wheel (`g12:kernel_timing_mi450.md:304`); earlier Polish 7.
11. `README.md:947-948`: "## Disclaimers" follows the endnote with no blank line (markdownlint
    MD022).
12. The `<!-- H10 -->` comments and the `kt-a-` anchor prefix are internal; strip them before the
    PR. DECISIONS.md still says the MI450 writing-flush result is dropped (REVISED.md, open item 4).
13. Table 1 and `README.md:430`: the skinny GEMM is "not power-bound", but it is at the power limit
    12 to 66% of the time, depending on the run (`profiler/`, `fills/` and `tools/summary.md`, PPT). Its time does not follow
    its clock, which is the point; "memory-bound, so its time does not follow the clock" is safer.

## Checked

**Earlier review, item by item.**

| Earlier item | Status in this draft |
|---|---|
| B1 skinny GEMM 23 to 34% | Fixed (`:302-304`, K2 scoped at `:335`). New gap: item 7 |
| B2 neighbor clocks | Fixed: no clock quoted for the neighbor runs |
| B3 "224 to 256 MiB" | Fixed (`:329`) |
| B4 stale-operand range | Fixed. I recomputed 190.5, 181.0, 190.5 and 155.3 µs from the four measured rounds of `strip/strip_free_replays.npz`, and 139.3 µs from a warm-up block. `strip/summary.md` still has no per-predecessor table (tracked) |
| B5 Summary's "4 to 37%" | Fixed: the Summary no longer restates the range; Table 11 |
| B6 untracked markers | Fixed; the tracked ones are Blocking 3 |
| S1 two software sets | Fixed (`:452-454`, Limitations, Figure 5). New problem: item 5 |
| S2 AMD SMI version | Fixed in the text (`:421-423`); which AMD SMI ran on 9 Dec is still open (tracked) |
| S3 scaling contradiction | Fixed (`:540-543`) |
| S4 which clock | Fixed; one unlabeled slowest-die clock remains (item 5c) |
| S5 recap table | Fixed (Table 12) |
| S6 two values for one quantity | Fixed (8.93, 2.65, 2.23 throughout) |
| S7 heat bullet | Fixed |
| S8 "eviction by a real workload" | Removed; its replacement is item 16 |
| S9 "minutes apart … within" | Fixed |
| S10 endnote [a] | Mostly fixed; item 11 |
| S11 Limitations | Fixed |
| S12 Triton details | Fixed; checked against Triton `bbe38e5742` (`autotuner.py:119-144`, `backends/amd/driver.py:376`, `profiler/profile.py:29-33`) |
| S13 "error", causes per kernel | Fixed (Table 11); one "error" in Table 12 (item 12) |
| S14 DECISIONS.md | Mostly fixed; item 12 |
| S15 vocabulary | Fixed in the main; item 13 |
| S16 no code | Fixed; the listing matches `mre/timing_common/graph_time.py` (`_graph`, `_time`) |
| S17 number-dense sentences | Partly; item 15 |
| S18 mechanisms | Mostly fixed; items 10 and 16 |
| S19 sign and unit conventions | Fixed (time throughout; signs defined where used); Polish 7 |
| S20 point first | Fixed; item 17 |
| S21 order and naming | Checks named, title changed; the MI450 paragraph is not moved (item 17) |
| S22 length | Known; item 18 |
| S23 to S31 figures | Redrawn. Fixed: numbering, minus signs, kickers, units of Figure 8, one axis in Figure 9, thumbnail title. Not fixed or new: Blocking 2 and items 19 to 29 |

**Numbers.** About 345 claims checked (Figure 1's 28 values, the 12 tables, the body, the endnote
pins); all but those listed below match their sources. Recomputed: the hook's four ratios and the
564%; Table 11; cycles in Table 4; both scaled rows of Table 5 (215.54 and 214.00 µs); 1,518, 1,275
and 1,232 TFLOPS from 2·4096·4096·8192 FLOP and 97%; the 0.2% cycle change on one set of buffers
(296,834 against 297,480); 4.6 and 7.6 times; the per-process 4.9 to 8.8% of the `.cg` runs (from
the raw replays: −5.5, −4.9, −8.8%).

Every row of REVISED.md's "Numbers that differ" matches its stated source, with two notes: the
zeros row's 9.5% is not in this draft (item 6), and the endnote row cites `environment.txt` for the
AITER commit, which records another one (item 11d). The throughput-to-time conversions are right:
MI355X +0.8%, −6.1%, −12.4% (time-weighted from the 0 to 5 ms and 5 to 20 ms columns of
`mre/results/stop/power_limit/summary.md`) give 0.8% less, 6.5% more, 14.2% more; MI450 +0.5 to
+2.7%, +6.1 to +6.6%, +18.1 to +19.2% give 0.5 to 2.6%, 5.7 to 6.2% and 15.3 to 16.1% less (the
source's speed-up is reference time ÷ time − 1, `g12:mres/boost_results.py:1182`); −11.7% gives
13.3% more.

Wrong or mislabeled: the thread-trace row of Table 3 (Blocking 1).

Not verified, and why:
- "14.3 µs" (Figure 3's caption): the raw trace is not tracked; the cached excerpt gives 14.7 µs.
- Figure 7's MI355X curve (the +40% peak and its band), Figure 8A's three MI355X runs and Figure
  3's excerpt: only in the cached `figure_data.json`. They agree with the summaries where those
  overlap (Figure 8A's first 20 ms average 5.6 to 7.1% more time, against Table 6's 6.5%).
- "288 GB HBM3E each" (endnote [a]): not in the sources; it matches the public specification.
- "power management firmware 04.86.18.00" (endnote [c]): found only as a plot label in
  `mre/power_limit.py:1017`, in no result file.
- AMD SMI 26.5.0 with amdgpu 6.16.6 (endnote [a]): `checks/summary.md` captured 26.5.0;
  `checks/clock/disruption.md` says 26.2.0 (tracked).
- AITER `6350d6f0ca` for every GEMM of [a]: item 11d. The local AITER checkout is at that commit.
- The start dates "November 20" ([a]) and "December 2" ([b]): the earliest git dates are 22
  November and 8 December; `g12:update_2215_mi450.md` is dated 4 December.

**Figures against data.** Figures 1, 2, 4, 5, 6 and 9 read `summary.json` of `tools`, `warm`,
`dobench`, `cgflip`, `strip`, `parts` and `neighbours` directly; I compared each drawn value with
the summaries. Figure 6's 155.3 and 190.5 are constants in the script and match the raw replays.
Figure 8B's MI450 ranges match `g12:mres/results/long/boost_short/summary.md` cell for cell, and its
MI355X points match the power-limit summary. `mi450_curves.json` is byte-identical to
`g12:mres/results/blog_curves_mi450.json`; Figure 7's MI450 annotations (−21% for 40 ms; −0.29 and
−0.24% at 20 and 25 s) follow from it.

**Mechanical.** Validator: 0 errors, 0 warnings (it reports about 8,823 words with tables and
captions, 11 H2 sections, 9 figures). Description 142 characters. All 7 URLs return 200; all
internal anchors resolve; figures and tables are numbered in order and every figure is referred to
in the text. ™ is on the first use of each mark, and the trademark sentence lists them. The three
parts of Disclaimers are present. Spelling is US.

**Commands executed:** no. The Try-it block is a placeholder; no GPU command or benchmark was run,
and nothing that opens a GPU was started. `amd-smi metric -g <gpu> --clock`, `rocprofv3 --pmc`,
`--kernel-trace`, `--sys-trace` and `amd-smi set -L sclk max` match the forms used in
`mre/results/blog/checks/` and `mre/blog_strip.py`.
