# Review: From a Naive Loop to a Repeatable Kernel Time on AMD Instinct GPUs

Independent review of `revised-b/README.md` as it stood on 10 Dec 2026 (file time 20:29), against the earlier
review (`../redesign-b/review.md`), the claims ledger, `REVISED.md`, `DECISIONS.md` and the source trees as they
are now. I did not write any part of the draft. No GPU command was run, nothing that opens a GPU was started,
and no file other than this one was changed. Line numbers are those of `README.md`.

**Verdict:** Ready after fixes — every number of the ladder matches `ladder/summary.json`, all three earlier
Blocking findings on numbers are fixed and the validator is clean, but one caption quotes a different number from
the sentence above it, the count of fixes disagrees between the metadata and the post, a few attributions say
more than their experiment isolates, and a newcomer would still lose the thread in about a dozen places.

**Strengths to keep:**

- **The hook and its resolution.** Two Triton functions disagree with each other (4%, 37%, 244%), the second
  sentence says what each one does, and Table 9 returns to the same three kernels with both functions against
  the reference. It needs no "correct" method, as `DECISIONS.md` asks, and "Step 4 is a reference, not the true
  time" is held throughout.
- **Table 1 and the per-step template.** The "What changes" column glosses each fix in four words, the range is
  given at every step, and each step separates the cumulative "Ladder result" from the one-variable "On its
  own". The non-monotonic GEMM (+4.3% at step 3) is reported, not smoothed.
- **The clearest explanations**, which a revision should not touch: "A GPU does not run at one speed" with
  `time = cycles / clock` and its three bullets (lines 366-388); "Why not flush before every call? Because a
  flush is a kernel too." (317); "An isolated burst gains, and a sustained run pays" (535); Table 3 (pause by
  GPU, one unit); Table 5's first column, "What differs between two measurements"; and "A cap also limits the
  clock without setting it" (625).

## Blocking

1. **Figure 7's caption gives a different number from the sentence above it, and the second stripped kernel is
   never introduced** — `README.md:641`: "At its own clock the stripped kernel reports 18.8% less time than the
   real kernel."; `:648`: "At its own clock the stripped kernel says the loads cost 14 to 30% of the time. At
   the real kernel's clock both versions say about 3%"; `:646` (alt): "two versions with every load deleted".
   Problem: both numbers are right, for different kernels. 18.8% is the stripped kernel whose arithmetic is fed
   random values (181.14 against 223.03 µs); 14 to 30% is the one fed whatever the previous kernel left behind
   (155.3 to 190.5 against 221.55 µs; I recomputed the four measured blocks from
   `strip/strip_free_replays.npz`: 190.4, 181.0, 190.4 and 155.3 µs). The body describes one stripped kernel
   ("We deleted every load from memory", 639), so a reader meets "18.8%", then a caption that says "14 to 30%"
   for what reads as the same quantity, then "both versions" with no antecedent. The image's own title says
   19%. Source: `strip/summary.md`, `strip/summary.json` (`matched[].at_ref_clock_us` 215.543 and 214.003).
   Fix: add one sentence before the figure ("with the loads gone, the arithmetic runs on whatever is in the
   kernel's scratch memory; we ran one version that fills it with random values and one that leaves the
   previous kernel's data"), and make the caption lead with 19%, giving 14 to 30% as the second version.

2. **Open placeholders the authors already track** — `README.md:3-4, 14, 25, 188, 762-771, 897-898`: author
   names, the date, the Step 0 public-examples placeholder, the Try-it commands (a comment in a `bash` fence,
   and no pinned tag on the repository link), the MI450 product name and CPU, and legal review of every
   performance claim. Also still to do before submission: the folder name (`revised-b` is not a slug).
   Problem: each blocks publication. Fix: resolve them in the tracked list; nothing further here.

## Should fix

### Facts and argument

3. **Five fixes or four?** — `README.md:10`: "Follow five fixes"; `:15`: "Learn how five fixes turn a naive
   GPU timing loop"; the thumbnail: "Five fixes, measured one at a time"; against `:77`: "the power-bound GEMM
   needs all four fixes"; `:485`: "**What changes.** Nothing in the harness."; `:794-797`: "after those two
   steps ... The GEMM needed two more".
   Problem: Table 1 has four fixes (steps 1 to 4). Step 5 changes nothing, by its own first sentence. The
   description, the key value proposition and the thumbnail promise five; the caption and the Summary count
   four. Figure 1's caption also says "Five steps" for rows 0 to 4 while the post has headings for steps 0 to 5.
   Fix: write "four fixes" in the three places (or "five steps" if step 0 is counted), and see item 16 on
   folding step 5 into step 4.

4. **Step 0's result for the reads is attributed to launch gaps alone; part of it (for the 64 MiB read, most
   of it) is the start from idle, and step 1 changes that too** — `README.md:179-180`: "The timer around each call counts the host's launch gaps,
   which lengthens the reads."; `:236-237`: "The 1 MiB read goes from 699% more time than step 4 to 14.9%
   less, and the 64 MiB read from 61.6% more to 10.2% less."
   Problem: the draft's own "On its own" numbers say a timer around each call, in a warmed-up process, reports
   12.52 µs for the 64 MiB read (6.6% more than the reference's 11.75 µs) and 12.76 µs for the 1 MiB read
   (`tools/summary.md`, full mode). Step 0 reports 19.04 and 17.94 µs. `ladder/summary.md` shows why: "first
   timed kernel 46.667 us" and "39.973 us", and a mean clock of 1,157 and 1,492 MHz during step 0 against
   2,212 and 1,819 MHz at step 1. One hundred launches of a 64 MiB read are 1.9 ms after 0.2 ms of warm-up, on
   a GPU that was idle. Step 1 then changes three things for the reads, not one: the timer, the warm-up (10
   launches become one replay of at least 4 ms; 2,065 launches for the 1 MiB read in `read1m_graph_r0.json`)
   and the measured length. The 23% and 31% ranges of the opening (64) belong to the same 2 ms measurement.
   Fix: add the idle start to the list of mixed effects for the reads in step 0's "Why", and say in step 1
   that the graph also brings a 4 ms warm-up and a longer measurement.

5. **"The same time either way, within 0.3%" leaves out the like-for-like row of the same table** —
   `README.md:300-301`: "the skinny GEMM of this post, whose inputs are larger than the cache, reports the
   same time either way, within 0.3%."
   Problem: the 0.3% compares a plain loop and the kernel trace on one set of buffers (199.88 and 199.94 µs)
   with graph replay over rotating copies (200.37 µs). The sentence is about "Replaying one set of buffers",
   and the row that does exactly that, `do_bench_cudagraph`, reports 187.06 µs, 6.6% less, in the same table
   (`tools/summary.md`, skinny64 full mode), and 6.9% less in `dobench/summary.md` (full mode; -0.1% and -0.6%
   in the two quick-mode runs). `cache_rotating_buffers.md:484-488` supports the draft (1.00 for K = 3,072 to
   8,192). So the sources disagree by more than six points, the draft quotes the side that fits, and the
   skinny GEMM, present in the sweep, is absent from Table 9. `REVISED.md` records the -6.6% and does not
   resolve it.
   Fix: either explain the -6.6% (the same sweep shows this kernel reporting 185.3 µs in a shared process and
   200.4 µs alone, so its state matters), or write "within 0.3% in a plain loop; `do_bench_cudagraph` reported
   6.6% less, which we have not explained".

6. **A number from [a] sits inside the paragraph that says the section is [c]** — `README.md:623-627`: "These
   runs, and those of the next section, used newer driver and firmware ... compare the numbers of these two
   sections only with each other. A cap also limits the clock without setting it: capped at 1,670 MHz, the
   power-bound GEMM runs at 1,345 MHz and reports 18.6 to 18.7% more time than with no cap [[a]]".
   Problem: the reader has just been given this GEMM's default clock on the new software, 1,348 MHz (619). The
   next clock is 1,345 MHz under a 1,670 MHz cap, which reads as "the cap changed nothing", yet the same
   sentence says 18.6% more time. The missing fact is that under [a] the uncapped GEMM ran at 1,591 MHz
   (`lock/summary.md`, slowest die). The two clocks are 3 MHz apart by coincidence.
   Fix: give both ("at 1,345 MHz instead of 1,591 MHz"), and move the sentence above the paragraph about [c].

7. **Three descriptions of the reference do not agree** —
   - The read after filling: `README.md:274`: "read 256 MiB once"; `:280`: `read_once(256 * 2**20)`; against
     `:846-847`: "after one 512 MiB read". The ladder and every blog run used 512 MiB (`stop_common.py`:
     `FLUSH_BYTES = 512 * MIB`; `ladder/summary.md`, step 2). The ledger (R4) says 256 MiB is enough.
   - The timer: `:131-132`: "**Our reference.** Graph replay of at least 4 ms of launches over rotating
     copies, inside one event pair."; against `:847`: "with an event after every replay". The glossary entry
     also omits random normal inputs and the warm-up, so it describes step 2, while lines 148 and 442 call
     step 4 the reference.
   - The copies: `:309-310`: "Our reference uses at least 32 [[a]], [[b]]"; endnote [b] (884) says at least 8.
   Fix: one sentence each: "256 MiB is enough; our runs read 512 MiB"; make the glossary entry the step 4
   harness; write "Our MI355X reference".

8. **Figure 4 says more than the text explains, in the caption and on the chart** — `README.md:401`: "Under a
   clock cap, where both inputs reach the same clock, they report the same time"; the label on the chart:
   "20% less time, 9.5% more cycles"; `:399` (alt): "Under clock caps both inputs lie on one curve".
   Problem: (a) under one cap the two inputs mostly do not reach the same clock: at the 1,670 MHz cap random
   normal runs at 1,345 MHz and zeros at 1,531 MHz, and zeros report 11.7% less time (`lock/summary.md`). The
   chart's own note has it right ("at the same clock they report the same time"); the caption reads as if a
   cap equalizes the clocks, which line 625 later denies. (b) The post defines cycles as the work (368-373),
   the title on the image says zeros "don't shrink the work", and the label then says zeros need 9.5% more
   cycles. Nothing in the text says why the uncapped zeros point sits above the curve (the ledger, C1: the
   same instructions need more cycles above about 1.9 GHz). (c) Caps are drawn and named here, about 210 lines
   before "Holding or capping the clock" introduces them (the earlier review's item 26; half fixed).
   Fix: caption "At the same clock, reached under caps, they report the same time"; one sentence for the 9.5%
   or drop it from the label; one clause at step 3 saying what a cap is.

9. **A cold start on MI355X is described two ways** — `README.md:543-544`: "After 60 s of idle, the first
   MI355X replay runs for 349 µs per kernel against about 188 µs"; Figure 5 (454, and the label on the chart):
   "up to 40% above its settled level in the first milliseconds".
   Problem: 349 µs is 86% above the settled level. Figure 5's first plotted point, at 1.9 ms, is 0.8% below it
   (range -1.5 to -0.2% in `figure_data.json`), and its peak is +40% at 4.7 ms. A reader who looks for the
   first replay in the figure will not find it. `power_limit/summary.md` explains the gap: the first replay is
   349 to 397 µs only when the GPU idled long enough to drop its clock to about 500 MHz, and 193 µs when it
   had not. This was item 27 of the earlier review ("Three values for the same start"); `REVISED.md` says the
   first replays are now drawn, and they are not.
   Fix: say that the 349 µs includes the GPU waking from deep idle, and that Figure 5 starts after it (or draw
   it).

10. **Endnote [a] carries leftovers from another version and one pin that the sources do not support** —
    `README.md:849-850`: "the seven timing methods"; `:838-840`: "a 16 MiB read ... and skinny GEMMs with K
    from 256 to 2,048"; `:840`: "AITER's gfx950 Gluon kernel (commit `6350d6f0ca`)"; `:869`: "AMD SMI 26.5.0".
    Problem: this draft never mentions seven methods, and the two kernels are listed under "Others, where the
    text names them" though the text names neither. The November runs behind the warm-up, start-state and
    pause numbers record AITER `2273f00f72` (`environment.txt`, `mre/results/stop/report.md`,
    `power_clock.md:289`); `6350d6f0ca` is the pin of the 9 December scripts (`DECISIONS.md`). For AMD SMI,
    `checks/clock/disruption.md` says the old-driver tests used 26.2.0 and the help text captured in
    `checks/summary.md` says 26.5.0 (`REVISED.md`, open item 2).
    Fix: trim the list to what this draft uses, give both AITER commits, and settle the AMD SMI version.

### Structure and reader test (owner's priority 1)

Read as a developer who is new to GPU power management. Items 11 to 16 are where I would still get lost.

11. **Terms used before they are defined, or never defined** —
    - `:69-71` "Graph replay fixes the 1 MiB read. Rotating copies fix the 64 MiB read." and Table 1's
      "Power-bound GEMM": all three are defined at lines 114-127, after Figure 1, Table 1, the roadmap and the
      audience. Table 1's glosses help; paragraph three needs five words each.
    - `:59` "after flushing the cache": "Flush" is defined at 128.
    - `:182` "(2,130 MHz, mean over the dies)" and `:303` "on the slowest die": "compute dies" are introduced
      at 411-412.
    - "the host" (`:83`, `:179`, `:204`, `:241`): never glossed. One clause would do ("the CPU program that
      launches the kernels").
    - `:575` "counter collection (`rocprofv3 --pmc`)", `:584` "Thread trace of three launches, with the kernel
      trace", `:554` "a kernel trace", `:250` "`rocprofv3 --sys-trace`": three kinds of trace and counters,
      none explained. Step 1's "By its own start and end timestamps" (254) does not say that these come from
      the kernel trace.
    - `:653` "the peak computed at the GPU's maximum clock": "the peak" is never defined (the earlier review's
      "roofline", shortened to one sentence without its definition).
    - `:651` "1,518 TFLOPS": first use of TFLOPS in the body; the formula is in the endnote.
    - `:429` "until two consecutive windows agree": a window gets its length at 468.
    - `:525` "about one replay of four launches": steps 1 to 4 taught graphs of at least 4 ms (about 21 of
      these GEMMs). That the pause experiments used short graphs of four launches is not said.
    - `:536` "a near-idle gap": not explained (the GPU runs a kernel that does almost nothing).
    - "power budget" (114, 367, 377), "power limit" (113, 414, 718) and "power cap" (865) name one thing; say
      so once. "Cold" means not in cache at 271 and not warmed up at 459.
    - `:661` "The top step is a choice": the section never says which step is the top one.

12. **Mechanisms or steps of logic that are asserted, or that contradict a nearby sentence** —
    - `:364` "This is the first step where the clock matters." Step 0 has already used the clock to explain
      the GEMM (181-182: "give the GEMM a high clock (2,130 MHz ...)"), and step 2 says "The power-bound GEMM
      gains through its clock" (301-302). Write "the first step that changes the clock on purpose", or move
      the "A GPU does not run at one speed" passage up to step 0, where the clock is first needed.
    - `:511-514` the boost: the paragraph explains why a pause gives room to spare. It does not explain the
      result the section leads with, that MI355X then reports *more* time. "the mean power over the 10 ms
      before a restart predicts how far the clock falls" is a correlation, and to a newcomer low power before
      the restart should help. If the cause is not known, say so, as lines 308 and 788 do.
    - `:254` "By its own start and end timestamps the kernel runs for 2.65 µs, and our reference reports
      2.23 µs." How can back-to-back kernels take less time each than one kernel runs for? The draft does not
      say (and line 594 tells the reader not to use the kernel trace below about 5 µs, which is where 2.65 µs
      comes from).
    - `:413-414` "the lowest reading is within 0.3% below the power limit and 1.5 to 2% high at it": this
      reads as "0.3% below". Write "is within 0.3% of the kernel's own clock for a kernel below the power
      limit, and 1.5 to 2% too high for a kernel at it".
    - `:195` "`do_bench` is close to step 0": Table 9 then gives +196%, +23% and -1.3% for `do_bench` where
      step 0 has +699%, +61.6% and -27.5%. One clause on why (a 25 ms warm-up, filled inputs, a settled
      process) would stop the reader from comparing them.
    - `:306-307` "(twice the size of its largest cache)": why twice is still not said (the earlier item 18).

13. **Two clock conventions alternate** — `README.md:182` "2,130 MHz, mean over the dies"; `:359` "from about
    2,000 to 1,477 MHz (mean over the dies)"; `:393` "2,182 MHz instead of 1,589 MHz on the slowest die";
    `:718` "Clock (mean over the dies)"; `:412` "Use the lowest".
    Problem: each value is labelled, and each matches its source (`ladder/summary.json` records the mean
    only). But the post tells the reader to report the lowest clock and itself reports the mean in the ladder
    and in Table 6, and in step 3 the mean (1,477 MHz) is lower than the slowest die's value a paragraph later
    (1,589 MHz), which only makes sense once the reader has worked out that they are different runs.
    Fix: say once, where the dies are introduced, that the ladder and the model table give the mean because
    that is what those runs recorded.

14. **Passages that carry more numbers than a reader can hold** —
    - `:253-257` (step 1, "On its own"): 8.93, 2.65, 2.23, 12.52, 10.57 and 2 µs, for two kernels and four
      ways of timing, in four sentences. A four-row table (method, 1 MiB read, 64 MiB read) would carry it.
    - `:459-464` (step 4, "On its own"): 0.5 s, 2 s, 1.4%, 0.8 to 0.9%, 60 s, 2 s, 10 s, 0.13%, 60 s, 0.6 to
      0.9%, 33 s, 0.06 to 0.21%, in three sentences. This is the passage the earlier review quoted (its item
      17), unchanged in density. Table 7 repeats four of these numbers; point to it and cut them here.
    - `:668-671` ("The reference repeats"): 0.2%, 0.083%, nine runs, 0.19%, two processes, 20 s, 5 s, 0.17%.

15. **The listings of steps 2 to 4 would not run in sequence** — the listings of steps 0 and 1 are faithful to
    `mre/blog_ladder.py` and `mre/timing_common/graph_time.py` (`_graph`, `_time`), and `converged` is
    identical to the source. The gaps:
    - `:278` `tensor_bytes`: the list on the next line builds whole sets, so this has to be the bytes of one
      set, not of one tensor. `math` is not imported.
    - `:353` `for a, b, _ in tensor_sets:`: step 2's listing never keeps the sets under that name, and nothing
      says that the fill has to come before `read_once` and before the graph is used.
    - `:433-439` `converged(us, rel_tol, window)`: the listing does not say what `us` holds or that `window`
      counts values, not seconds, so the rule's "windows of 10 s, or 33 s" (468) cannot be applied to it.
      `np` is not imported. The step's "What changes" (429) warms up until the test passes and then measures
      eight blocks; its "Rule" (467-468) discards a warm-up and then "measure[s] until two consecutive windows
      agree". Say which.
    Fix: name the sets once and reuse the name, and add the four-line loop that calls `converged`.

16. **Passages that could go without losing an argument** — the validator counts about 8,145 words, against
    6,044 for `redesign-b` with the same counter (it includes tables and endnotes).
    - `:482-494` step 5: its "Ladder result" repeats Table 1's first and last rows and the opening's second
      paragraph, and its "Why" points to another section. Two sentences at the end of step 4 would do, and
      would settle item 3.
    - `:602-607` the second `do_bench_proton` note repeats lines 197-198 almost word for word. Keep one.
    - `:558-563` "Could a schedule use the boost?": the open question needs its last sentence and one number
      per GPU.
    - Table 7's last column and lines 459-464 give the same four numbers; keep the table.

### Figures (owner's priority 2)

I opened all eight PNG renders and the thumbnail, and read `make_revised_figures.py`. Figures 1, 3, 4, 7 and 8
load their values from the result JSON, and every drawn value matches the text. Figures 2, 5 and 6 are drawn
from `figure_data.json` and `mi450_curves.json`.

17. **Across the figures** — the redesign pass worked: one typeface, white background, true minus signs,
    thousands separators, titles that state the finding, and blue for MI355X and orange for MI450 in both
    two-GPU figures. What still departs from the intended system:
    - **Blue has a second and a third meaning.** Figure 1's step numerals are blue, and Figure 7 draws "Real
      kernel" in blue, where Figure 8 uses slate for a neutral bar. Use slate or ink for both.
    - **Figure 4 does not use the system where it would help.** Zeros "report less time than the baseline",
      which is teal everywhere else; here both inputs are blue and differ only in marker shape.
    - **Words that imply a true time.** Figure 3's subtitle: "Reusing buffers under-reports; a writing flush
      over-reports." The post's position is that the reference is one condition, not the truth; write "reports
      less" and "reports more", as its legend does.
    - **Footers hold method shorthand.** Figure 6: "MI355X from two time bins, MI450 from ratios of replay
      medians, both converted from kernels per second." A reader needs "two estimates, so compare shapes, not
      decimals".

18. **Figure 1 (ladder)** — the eye lands on the two rose bars at the top right, which shows that the naive
    loop reports far more time for the reads. The title's claim, "each fix moves a different one", has to be
    read from three columns of numbers.
    - The shared scale is set by +61.6%, so the GEMM's four bars (-27.5, -29.0, -19.8, +4.3%), which are the
      figure's third story, are each under 35 px long.
    - The broken bar for +699% is drawn about a quarter longer than the +61.6% bar next to it, though it is 11
      times larger, and the break is two thin white slashes. Print "8 times" at the break, or use a log axis
      of the ratio to step 4 as the earlier review suggested.
    - Each panel labels two ticks, "0%" and "+50%". The negative side, where five of the bars are, has a grid
      line and no label.
    - The label rail takes a third of the width. The ranges of Table 1 are not drawn; with the table directly
      below, that is acceptable.

19. **Figure 2 (loop against graph)** — still the strongest figure: the idle gaps are labelled, the 16 kernels
    are bracketed, and the eye lands on the idle lane.
    - The second graph's kernels are a lighter blue with no stated meaning (the earlier item 25, not fixed).
    - "this gap is 2.4 to 3.3 µs when not traced": the 2.4 to 3.3 µs is the GPU time one replay adds
      (`HANDOVER.md:85`). That it is the size of this gap is the authors' own open item 7; I could not check it.
    - Eleven "idle" labels in panel A are more than the point needs; two and a bracket would be calmer.

20. **Figure 3 (cache state)** — clean, and the eye lands on +21.2%, which fits "either way" once the teal
    group is seen.
    - "No flush" is a row under the heading "A flush before every call". Rename the group "do_bench's flush,
      skinny GEMM" or the row "The same loop with no flush".
    - The figure is placed in step 2's "Why" (289), and the two lower groups are explained 25 lines later, in
      bullets that do not refer back to it. Add "(Figure 3)" at lines 319 and 324.

21. **Figure 4 (clock and zeros)** — see item 8 for what it claims. As a drawing:
    - About ten hollow circles and squares pile up between 1,500 and 1,600 MHz in the same color. The claim
      "both inputs stay on the curve" depends on telling them apart, and they cannot be told apart there (the
      earlier item 26, not fixed).
    - The lower third of the plot (0 to 130 µs) is empty. A scatter does not need a zero baseline; starting
      the axis at 100 µs would double the visible distance between the curve and the zeros point.
    - The "Zeros" label is far from its marker, at the end of a long leader.

22. **Figure 5 (warm-up)** — the eye lands on the +40% peak, and the title's two time scales are visible.
    - In panel B both curves enter from off the scale at 0.1 s as near-vertical strokes, which look like a
      plotting artifact. Start each line at its first point inside the scale.
    - The grey block "The first 0.1 s is off this scale" takes 30% of panel B's width. Start B at 0.1 s and
      give the width to the data.
    - MI450's dip to -5% at 0.2 s is the most visible feature of panel B, and the text does not mention it.
    - A mean of three runs with a band is drawn against one run chosen as the slowest of four (footnoted; the
      earlier item 27, not fixed). The four MI450 starts as thin lines would be fairer.
    - The two window labels sit on the top edge of the plot, against the ±0.25% band.

23. **Figure 6 (boost after a pause)** — panel A is clear, and both panels are now in time.
    - The title, "MI450 runs faster for 20 ms. MI355X runs slower.", uses the bare "faster" and "slower" that
      `DECISIONS.md` rules out; line 508 has the same wording.
    - Panel B marks the 5 ms pause and does not print the two values that are the post's headline (+6.5% and
      about -6%).
    - MI450 has range bars and MI355X has none, so the eye reads MI355X as exact.

24. **Figure 7 (stripped kernel)** — the most finished of the bar charts: bars from zero, values on the bars,
    the reference line, the hatched range. Apart from item 1 and the blue bar (item 17), the two group
    headings ("fed random values", "fed whatever the last kernel left behind") need the sentence that item 1
    asks for, because the figure is the only place they appear.

25. **Figure 8 (repeatable against representative)** — the eye lands on 9.0%, as the title says.
    - The axis is unsigned, so the interval of the +0.1% row is clipped at zero and shows 0 to 1.2 where the
      data say -1.0 to +1.2. A short note, or a signed axis for the lower group, would be exact.
    - The title uses "moves" twice (item 27).

26. **Thumbnail** — `images/kernel-timing-thumbnail.png`. The file name is fixed and the file is small
    (49 KB). The earlier finding stands: it is a dark card that repeats the title the portal prints beside it,
    with four lines of text, two of which will not be legible at thumbnail size, and five bars that shorten
    downwards and read as a funnel. It also says "Five fixes" (item 3). A mark without words would serve
    better, for example the three kernels' paths converging on the reference line.

### The author's decisions (DECISIONS.md)

27. **Remaining departures from the precise-language rules** — the hook, the "reports / runs for" rule and the
    single sign convention are followed. What is left:
    - **"moves"** (the rule: "changes the measured time by X%"): `:69` "Each fix moves a different kernel";
      `:376` "Three things move the clock"; `:686` "How far the same kernel's measured time moves"; `:797`
      "which moved it from 19.8% below"; the titles on Figures 1 and 8.
    - **"costs"** (the rule: "increases the measured time by X%"): `:642` "The loads cost about 3%"; `:648`
      "says the loads cost 14 to 30% of the time"; `:255` "Timing each call costs more"; `:561` "the same
      placement costs time".
    - **Bare "faster" and "slower":** `:508` "makes the next 20 ms faster on MI450 and slower on MI355X".
    - **Vague quantifiers:** `:381` "has little to gain"; `:540` "show little of this"; `:724` "nearly all the
      time; the model's phases rarely or partly do" (the table beside it has the numbers: 96 to 100%, 0 to
      1.6%, 14 to 76%).

## Polish

28. **"less than 0.84%"** — `README.md:705`. The largest change is exactly +0.84% (`neighbours/summary.md`,
    read64 next to the GEMM); write "at most".
29. **"33 to 44% off"** — `README.md:415`. The sentence is about the lowest reading, for which
    `checks/clock/summary.md` gives +34.5 to +43.5%; 33% is the mean over the dies.
30. **"about 2,000 times longer"** — `README.md:445`. Step 3 timed 128 launches in about 25 ms
    (`gemm_pb_data_r0.json`), so eight 5 s blocks are about 1,600 times longer. "More than 1,000 times" is safe.
31. **"enough replays for 100 launches"** — `README.md:207`. For the 1 MiB read one replay is 2,065 launches.
32. **Table 4 mixes units in one column** — `README.md:580-583`: "14 to 29% longer" above "4.6 to 7.6 times as
    long".
33. **"Every result comes from one of five kernels"** — `README.md:106`. Limitations (778) says "plus the few
    others named in the text"; write "Most results".
34. **Numbers without an endnote** — `README.md:182` (2,130 MHz), `:367-368` (2,400 MHz, 1,400 W), `:498`
    (20% in the takeaways box).
35. **Table 1's ranges for the reads are not explained** — the 64 MiB read's range is 0.2% at steps 1 and 2,
    1.7% at step 3 and 0.34% at step 4. One sentence saying that a range over three processes is itself
    noisy would stop a reader from reading a regression into it.
36. **The check at step 0 is a ninth check** — `README.md:190-191`. It has no name and is not in Table 8.
37. **"every busy GPU of the node"** — `README.md:689-691`. The MI450 source gives the pause (up to 0.4 ms)
    and says "every busy GPU" of MI355X only (`update_2215_mi450.md`, "Other findings").
38. **A heading without a blank line before it** — `README.md:925-926`: "...optimizations.\n## Disclaimers".
39. **"the mean power ... predicts how far the clock falls"** — `README.md:512-513`. The source fits the
    slowdown, not the clock (`power_limit/summary.md`, "What predicts the slowdown").

## Checked

**Validator:** 0 errors, 0 warnings (info: about 8,145 words by its counter, 10 level-2 sections, 8 figures;
corpus medians 2,870 words and 4 figures). All `#kt-b-` anchors that are used are defined.

**Commands executed:** no. The five listings were read against `mre/blog_ladder.py` and
`mre/timing_common/graph_time.py`, not run; "Try it" holds a placeholder. Links to rocm.blogs.amd.com were
matched to slugs in `reference_posts/`; the documentation links and the public repository link were not fetched.

**The ladder, verified in full.** Every cell of Table 1 (15 values, 15 ranges), each step's "Ladder result",
the clocks at steps 0 and 3 (2,130; about 2,000; 1,477 MHz), "8 times as long", the opening's two sets of
ranges, the Summary's ladder numbers and the values `ladder()` draws in Figure 1 match
`ladder/summary.json` and `summary.md`. Eight blocks of 5 s and the two-window warm-up match `blog_ladder.py`
and `blog_common.py`.

**Numbers verified:** about 200 of about 210 distinct numeric expressions in the text, tables, captions, alt
text and endnotes (ranges counted once; listings excluded). None is wrong against its source. Three are right
but placed or described so that they mislead (items 1, 5 and 6). Not verified, with the reason:

1. Figure 2's trace excerpts, and its annotation "this gap is 2.4 to 3.3 µs when not traced": drawn from
   `figure_data.json`; the raw traces are not tracked. The excerpt's median period (14.36 µs) matches the
   caption's 14.3 µs.
2. Figure 5's MI355X curve and band, including "up to 40%", and its MI450 curve ("about 21% below ... for the
   first 40 ms"); Figure 6 panel A's curves: cached data, raw replays not tracked. They are consistent with
   `power_limit/summary.md` and the MI450 `boost` summaries. "MI450 ... fades over the next 30 ms" (524) rests
   on that curve.
3. "AMD SMI 26.5.0" in endnote [a], and which AMD SMI ran with the older driver: the sources disagree
   (item 10).
4. "commit `6350d6f0ca`" as the AITER pin of every [a] run (item 10).
5. "from December 2 to 10, 2026" (endnote [b]): the MI450 update is dated 4 December and the commits 8 and
   10 December; I did not establish the first day.
6. "288 GB HBM3E each" (endnote [a]): not in any source I opened. The CPU matches `lscpu` on this host.
7. 2.5 and 7.2 µs per launch, and 2.4 to 3.3 µs per replay: matched to `updates/progress_update.md` and
   `HANDOVER.md:85`; the run files under `mre/results/launcher/` and `mre/results/graph_size/` were not opened.
8. "about 0.75 ms on MI355X" for the pause when a process exits: matched to the ledger (O1) and to
   `checks/clock/disruption.md`; `amd_smi_l2_clear_issue.md` was not opened.

**`REVISED.md`, "Numbers that differ":** all 21 rows were checked against the sources they cite, and the
three conversions from throughput to time were recomputed. The values hold. Three notes: the "within 0.3%"
row is item 5; the `amd-smi` row and the AITER pin of the endnote row cannot be settled from the sources
(item 10); and the stale-operand range (155.3 to 190.5 µs), which the figure script hard-codes, was confirmed
from the raw replay file.

**The earlier review, item by item** (Blocking 1 to 4, Should fix 5 to 31):

| Earlier item | Status | See |
|---|---|---|
| 1 Slowest-die clock, cycles, K4 | Fixed | residue in items 8, 13 |
| 2 "224 to 256 MiB" | Fixed | |
| 3 Endnote [a] | Fixed | new: items 7, 10 |
| 4 Placeholders | Open, tracked | item 2 |
| 5 Clock-cap and stripped-kernel detours | Fixed | new problems: items 1, 6 |
| 6 The 1 MiB read's three values | Fixed | one puzzle left: item 12 |
| 7 Heat against the power limit | Fixed | |
| 8 "Unchanged within 0.1%" | Fixed | |
| 9 "Re-measured minutes apart" | Fixed | |
| 10 The hook is never resolved | Fixed | |
| 11 Where the spread fell; step 4's two changes | Fixed | |
| 12 Figures never referred to | Fixed | |
| 13 Code for the naive loop only | Fixed | gaps: item 15 |
| 14 Terms before their definitions | Partly | item 11 |
| 15 "Cycles" never defined | Fixed | |
| 16 Sign and unit conventions | Fixed | item 32 |
| 17 Too many numbers; no ladder table | Partly | item 14 |
| 18 Mechanisms asserted | Mostly fixed | item 12 |
| 19 Sections that do not state their point first | Fixed | |
| 20 The boost section contradicts itself | Fixed | |
| 21 Length and repetition | Partly; longer by the validator's count | item 16 |
| 22 The empty-kernel check; copies | Fixed | |
| 23 Figures: colors, minus signs, chrome | Mostly fixed | item 17 |
| 24 Figure 1 | Mostly fixed | item 18 |
| 25 Figure 2 | Mostly fixed | item 19 |
| 26 Time against clock | Partly | items 8, 21 |
| 27 Warm-up figure | Partly | items 9, 22 |
| 28 Boost figure | Mostly fixed | item 23 |
| 29 Repeatable against realistic | Fixed | item 25 |
| 30 Thumbnail | Not fixed (the name is) | item 26 |
| 31 DECISIONS.md language | Partly | item 27 |

**Sources opened:** `mre/results/blog/{ladder,tools,warm,fills,lock,strip,parts,neighbours,cycles_clock,checks,
dobench,cgflip,profiler,gemmgap,gemmgap_gpu95,readgap}/summary.md`, `checks/clock/summary.md` and
`disruption.md`; `ladder/summary.json`, four ladder run files, `strip/summary.json`, `strip_free.json` and
`strip_free_replays.npz`; `mre/blog_ladder.py`, `blog_common.py`, `blog_dobench.py`, `stop_common.py`,
`timing_common/graph_time.py` and `rotation.py`; `cache_rotating_buffers.md`, `power_clock.md`,
`stopping_method.md`, `updates/progress_update.md`, `HANDOVER.md`, `environment.txt`, `llm_power/README.md`,
`mre/results/stop/power_limit/summary.md`, `mres/results/{quick_vs_repeatable,start_state,roofline_clock}/
summary.md`; for MI450 `update_2215_mi450.md`, `long_runs_mi450.md`, `kernel_timing_mi450.md`,
`blog_sweep_mi450.md` and `mres/results/long/{boost_short,boost,boost_filler}/summary.md` and
`repeat_summary.md`; Triton at `bbe38e5742` (`python/triton/testing.py`, `third_party/amd/backend/driver.py`)
for the `do_bench` defaults; `make_revised_figures.py`, `figure_data.json`; `STYLE_GUIDE.md` §4 to §12 and
`reference_posts/software-tools-optimization/hipkittens-gemm-ladder`. `ablation/summary.md` and
`claims_updates.md` were not needed: no number in this draft cites them.
