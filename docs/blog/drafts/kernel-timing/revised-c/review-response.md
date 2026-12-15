# Response to review.md (revised C)

Every item of [`review.md`](review.md), and what was done. Items the three reviews share were fixed
once, in the text that all three versions carry. The validator still reports 0 errors and 0 warnings.

## Blocking

| # | Item | Response |
|---|---|---|
| 1 | Thread-trace row in the wrong column | **Fixed.** "1.5% less" for the tool's time, "1.01 times as long" for the whole run |
| 2 | A clock cap does not make two inputs report the same time | **Fixed.** Pitfall 8's symptom is "the difference … shrinks, or changes from run to run"; a new bullet gives the differences under one cap (10 to 14% less, 0 to 4% under the 1,700 MHz cap); Figure 5's caption says one cap does not bring the inputs to the same clock |
| 3 | Tracked placeholders | **Open, for the authors.** Listed in `../REVISED.md` |

## Should fix

| # | Item | Response |
|---|---|---|
| 4 | Pitfall 8's cap bullet and its reason | **Fixed.** The bullet names the older software and its default clock (1,591 MHz); the reason is now "the kernel settles somewhere below it … we have not found why" |
| 5 | Cycles as fixed work, then 9.5% more | **Fixed.** The clock primer says the count rises at high clocks and gives the 9.5%; pitfall 4 repeats it |
| 6 | The 349 µs first replay | **Fixed.** The boost section says it follows 60 s of idle and includes waking from the lowest idle clock, and that MI450's cold-start boost lasts longer than after a pause |
| 7 | Summary table: the skinny GEMM cell | **Fixed.** "We have not explained the 7%"; the power-bound row links the boost section. **Declined:** moving the table; it closes the opening's question |
| 8 | Endnote [a] | **Fixed.** Clocks default to the slowest die's; each cap is described as its own run; the long runs and the eight-GPU run are described; the reference is "the minimum against what was used". **Declined:** a spread for [b] and [c]; the sources give none |
| 9 | The MI450 second clock | **Fixed.** "For the capped stripped kernel than for the real kernel at its default clock" |
| 10 | Figure 1 before the words it uses | **Fixed.** The kernels and words come before Figure 1, and each row of the figure names its pitfall |
| 11 | Reference test | **Fixed.** Pitfall 1 links the listing and says "a kernel whose body is empty"; pitfall 7 has its check inline; the boost section gives its rule and check directly under its opening |
| 12 | Pitfalls 9 and 10 cannot be carried out | **Fixed.** Pitfall 9 has the formula and the worked 58% × 2,400 ÷ 1,583; pitfall 10 has the command, how to choose the cap, and the scaling formula |
| 13 | Pitfall 5's sign | **Fixed.** "Reports less time": 1.15% less on average, up to 1.4% different; 0.6 to 0.9% less after idle. The figure row stays grey, because the source gives the largest difference without a sign |
| 14 | Number-dense or ambiguous sentences | **Fixed:** the clock-accuracy sentence, the slow cycle and the stopping rule are separate bullets, pitfall 7 points to the table. The burst numbers stay in prose |
| 15 | Terms | **Fixed:** light kernel, the idle gap, thread trace, peak, the four launches of the boost; "cold code" is gone |
| 16 | Passages to cut | **Fixed:** pitfall 7's measurements, the scheduling numbers, the ranking check (now two sentences), the event-pair result moved to pitfall 1, the code-flush sentence |
| 17 | Figure 1 | **Fixed:** one type size, "+18.7%", one grey, pitfall numbers, the first row's dashes explained in the footnote |
| 18 | Figure 2 | **Fixed:** dark bars are the opening's pair, the reference is outlined, the text says "five other common methods". Table 2 now precedes the figure |
| 19 | Figure 5 | **Fixed:** one run per cap, axis from 100 µs, inputs in two colors |
| 20 | Figure 6 | **Fixed:** side-by-side panels; "against settled" on the axis; the text says a cold start holds MI450's boost for longer. **Declined:** four MI450 starts (not in the exported data) |
| 21 | Figure 8 | **Fixed:** the two values at 5 ms, capped range bars, a callout on the boost, the title, the footnote. The MI450 bounds stay in the script, with their source in a comment |
| 22 | Figures 3, 4, 7, 9 | **Fixed:** the footnote of Figure 3 says tracing lengthens back-to-back kernels; the unchecked gap note is removed; Figure 7's ranges are in the same order and hatching marks "own clock"; Figure 9's subtitle says what grey and color mean |
| 23 | Across the figures | **Fixed:** shade. **Declined:** the label gutters (the row names need the width) and text as outlines (Inter cannot be assumed on readers' machines) |
| 24 | Precise-language residues | **Fixed:** "moves", "costs", "off", bare "faster" and "slower", "much", "almost everything" |

## Polish

Fixed: 25 ("35 to 44% too high"), 26 ("about 2% apart"), 27 (the trace floor applies back to back),
28 ("about 0.2% (the GEMM)"), 29 (the 8.3% is mostly fewer cycles), 30 (blank line), 32 (unused
anchors removed), 33 (table before figure). Item 31 (the counter names in endnote [c]) is kept for
readers who want to repeat the check.
