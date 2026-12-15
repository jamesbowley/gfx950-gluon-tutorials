# Response to review.md (revised A)

Every item of [`review.md`](review.md), and what was done. Items the three reviews share were fixed
once, in the text that all three versions carry. The validator still reports 0 errors and 0 warnings.

## Blocking

| # | Item | Response |
|---|---|---|
| 1 | Thread-trace row in the wrong column | **Fixed.** The MI450 row now reads "1.5% less" for the tool's time and "1.01 times as long" for the whole run, and the column is in one unit |
| 2 | Figure 1's title contradicted by two panels | **Fixed.** Title: "Seven timing methods: within 6% on one kernel, 6.6 times apart on another" |
| 3 | Tracked placeholders | **Open, for the authors.** Listed in `../REVISED.md` |

## Should fix

| # | Item | Response |
|---|---|---|
| 4 | Two values for a cold start's first replay | **Fixed.** The boost section says the 349 µs replay follows 60 s of idle, when the GPU has dropped to its lowest idle clock and has to wake from it |
| 5 | Clock cap used before it is explained; example from the other software | **Fixed.** A cap is defined where it first appears, with its setting (1,680 MHz). The worked example is now from [c]: the real kernel reached 1,274 MHz and reported 5.3% more time. The [a] cap numbers are only in the effects table |
| 6 | "Not the work" hides 9.5% more cycles | **Fixed.** Heading: "the clock, not the instructions". The 9.5% is stated there and in the clock primer |
| 7 | Skinny GEMM: "same time" against 7% less | **Fixed.** "In a plain loop … within 0.3%"; the Triton table says the 7% is not explained |
| 8 | Kernel trace used below its own 5 µs rule | **Fixed.** The 2.65 µs is attributed to a trace of the loop; the rule says the 4.2 µs floor applies back to back |
| 9 | "About the same time at any clock" | **Fixed.** "6% more time when the clock falls by 31%" |
| 10 | The boost's explanation covers MI450 only | **Fixed.** Two sentences on MI355X: the first launches use the room, the GPU then cuts the clock below its steady level and lets it climb back |
| 11 | Endnote [a] against the body | **Fixed** for the reference (minimum against what was used), the peak, the light kernel, both AITER commits and the protocols. **Open:** [a]'s firmware version is not in the sources |
| 12 | Precise-language residues | **Fixed:** "moves", "cost", "lands", "off", "error", bare "faster" and "slower", "under-reports" (text and figures) |
| 13 | Terms before or without a definition | **Fixed.** Host, compute die, power limit, cold and hot are in "The words"; the three `rocprofv3` modes are defined in one sentence; "light kernel" and the idle gap are described; the hook says "a GEMM with one short side". **Declined:** moving "The words" above Figure 1; the paragraph before it now uses only plain words |
| 14 | Three words for one limit | **Fixed.** "Power limit" throughout; "clock cap" in full |
| 15 | Number-dense passages | **Fixed.** The repeatability sentence is split; the warm-up paragraph is four bullets; the copies sentence carries one pair of numbers; the clock-accuracy sentence is reworded |
| 16 | Mechanisms without a reason | **Fixed** for "why twice the cache" and the dip. The instruction-cache numbers are cut. **Not known:** why a hotter chip runs at a lower clock is stated as an observation |
| 17 | Order | **Fixed.** The event-pair result moved to the timer section; the MI450 paragraph precedes the rule; the stripped-kernel section gives its result in its second sentence; the numbered list above Figure 2 is one sentence |
| 18 | Passages that can go | **Partly.** The scheduling paragraph lost its numbers, the ranking check is two sentences, the instruction-cache rule is one. **Declined:** the Limitations bullet on MI450 allocations (it is a limitation), and folding the table's first column |
| 19 | Across the figures | **Fixed:** footnote contrast, percent axes labelled "against settled" and "against before", titles and captions agree. **Declined:** text as outlines; Inter cannot be assumed on readers' machines, and the alt texts carry the numbers |
| 20 | Figure 1 | **Fixed.** Dark bars are the opening's two functions; the reference is outlined |
| 21 | Figure 2 | **Fixed.** Neutral cards; the number is rose or teal by its sign; the footnote defines cycles as a count |
| 22 | Figure 3 | **Fixed:** one blue, kernels counted, "queued behind the first graph". The note on the gap between graphs is removed, because it could not be checked |
| 23 | Figure 4 | **Fixed:** subtitle and row names. **Declined:** adding the skinny GEMM, whose two measurements disagree (item 7) |
| 24 | Figure 5 | **Fixed.** Axis from 100 µs, the capped post-ReLU point labelled directly, inputs distinguished by color and shape |
| 25 | Figure 6 | **Fixed.** "Real kernel, with the same fill"; hatched for the stripped kernel's own clock, solid for the real kernel's; neutral bars for the real kernel |
| 26 | Figure 7 | **Fixed.** Two panels side by side. **Declined:** four MI450 starts; only one run's curve is in the exported data |
| 27 | Figure 8 | **Fixed.** Title, footnote, the two values at 5 ms, capped range bars |
| 28 | Figure 9 | **Fixed.** Capped whiskers; the subtitle says what grey and color mean |
| 29 | Thumbnail | **Fixed.** It draws the opening's four values |

## Polish

Fixed: 1 ("about every 14 µs"), 2 (30%), 3 (the MI450 second clock), 5 ("at most"), 6 (MI450 pause),
7 (units of the profiler table; the caption of the differences table), 8 (endnote citations), 9 (a
launcher example), 10 (the PyTorch wheel), 11 (blank line), 13 ("memory-bound"). Item 4: the 17% is
gone with the scheduling numbers. Item 12 (comments and anchor prefixes) is for the PR.
