# Response to review.md (revised B)

Every item of [`review.md`](review.md), and what was done. Items the three reviews share were fixed
once, in the text that all three versions carry. The validator still reports 0 errors and 0 warnings.

## Blocking

| # | Item | Response |
|---|---|---|
| 1 | Figure 7's caption against the sentence above it | **Fixed.** The text introduces both stripped kernels (fed random values, fed stale values) and gives 18.8% and 14 to 30%; the caption leads with 19% |
| 2 | Tracked placeholders | **Open, for the authors.** Listed in `../REVISED.md` |

## Should fix

| # | Item | Response |
|---|---|---|
| 3 | Five fixes or four | **Fixed.** "Four fixes" in the description, the key value proposition, the thumbnail, the opening and the Figure 1 caption. Step 5 is folded into the end of step 4 |
| 4 | Step 0's reads: launch gaps and the idle start | **Fixed.** Step 0's "Why" names the 2 ms measurement after idle; step 1 says the graph also brings a 4 ms warm-up and a longer measurement |
| 5 | Skinny GEMM, 0.3% against 6.6% | **Fixed.** "In a plain loop … within 0.3%". The version has no skinny row in its Triton table; `../REVISED.md` lists the unexplained 7% |
| 6 | A number from [a] in the [c] paragraph | **Fixed.** The cap example is from [c] (1,274 MHz, 5.3% more time), and the note about the two software sets comes first |
| 7 | Three descriptions of the reference | **Fixed.** "256 MiB is enough; our runs read 512 MiB"; the glossary entry is the step 4 harness; the endnote says the text gives the minimum |
| 8 | Figure 4's caption and label | **Fixed.** Caption: "Where the two inputs reach the same clock, under clock caps"; the 9.5% is explained in the clock primer; a cap is defined at step 3 |
| 9 | Cold start described two ways | **Fixed** in the boost section (the 349 µs replay follows 60 s of idle and a wake from the lowest idle clock). The figure's first points are drawn |
| 10 | Endnote [a] leftovers | **Fixed.** The kernel list and protocol list are per version; both AITER commits are given. **Open:** which AMD SMI ran on 9 December |
| 11 | Terms | **Fixed.** Graph replay and rotating copies are glossed in the third paragraph; host, compute die, power limit, cold and hot are in "The words"; the `rocprofv3` modes, TFLOPS and the peak are defined where used; the last section says what the top step is |
| 12 | Asserted or contradictory steps | **Fixed:** "the first step that changes the clock on purpose"; the dip is explained; the clock-accuracy sentence is reworded; the note on `do_bench` says how it differs from step 0; "why twice" has its reason |
| 13 | Two clock conventions | **Fixed.** "The words" and the endnote say that clocks are the slowest die's unless marked "mean", and that the ladder recorded only the mean |
| 14 | Number-dense passages | **Fixed.** Step 1's numbers are a table; step 4 points to the goals table; the repeatability sentence is split |
| 15 | Listings would not run in sequence | **Fixed.** `tensor_sets` is named once and reused, `bytes_per_set` replaces `tensor_bytes`, imports are shown, and the loop that calls `converged` is added. The rule and "What changes" now say the same thing |
| 16 | Passages that could go | **Fixed:** step 5, the second Proton note, the scheduling numbers; step 4 points to the table |
| 17 | Across the figures | **Fixed:** neutral numerals and "real kernel" bars; teal for zeros; "reports less"; plainer footnotes |
| 18 | Figure 1 | **Partly.** The negative tick is labelled and the title no longer says "moves". **Declined:** a log axis; the shared linear scale with a marked break keeps the three kernels comparable, and the table below has every value |
| 19 | Figure 2 | **Fixed:** one blue; the unchecked note on the gap is removed. The "idle" labels stay |
| 20 | Figure 3 | **Fixed.** Group renamed "do_bench's flush before every call"; the bullets refer to the figure |
| 21 | Figure 4 | **Fixed.** One run per cap, axis from 100 µs, the label next to its marker |
| 22 | Figure 5 | **Fixed.** Side-by-side panels, no grey block. **Declined:** four MI450 starts (not in the exported data) |
| 23 | Figure 6 | **Fixed.** Title, the two values at 5 ms. **Declined:** range bars for MI355X; the source has one estimate per pause length |
| 24 | Figure 7 | **Fixed** with item 1 |
| 25 | Figure 8 | **Fixed.** The footnote says the whiskers are drawn on the size of the change |
| 26 | Thumbnail | **Partly.** "Four fixes"; the bars are now a ladder with five rungs. It keeps its title |
| 27 | Precise-language residues | **Fixed:** "moves", "costs", bare "faster" and "slower", "little", "rarely or partly" |

## Polish

Fixed: 28 ("at most"), 29 ("35 to 44% too high"), 30 ("more than 1,000 times"), 31 ("at least 100
launches"), 32 (one unit in the profiler table), 33 ("Most results"), 34 (endnotes on the clock
numbers), 35 (a sentence on the noise of a range), 36 (the step 0 note is no longer a "Check"),
37 (the MI450 pause), 38 (blank line), 39 ("the larger that slowdown").
