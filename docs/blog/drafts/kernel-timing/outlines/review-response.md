# Response to review.md

Every item from [`review.md`](review.md), and what was done. All five Blocking items were checked against
their sources before fixing, and all held. The clock-cap file had gained two modes (`sclk1400`,
`det1700`) since the inventory was first written.

## Blocking

| # | Item | Response |
|---|---|---|
| 1 | The gap contrast compares mismatched conditions | **Fixed.** G2 and G4 rewritten with the pause length, the window and the unit (throughput). New row G5, the matched pair: after a 5 ms pause, about 6% faster on MI450 and about 6% slower on MI355X. A, B, C and `comparison.md` use G5. The cold-start numbers stay, labelled as cold starts |
| 2 | "Capped, zeros and random data tie" at one cap of four | **Fixed.** L1 now lists every cap with its clock. L1b says the two tie in cycles at every cap but still differ by 10 to 14% in time at most caps, tying only at 1,700 MHz. A, B and C say the same |
| 3 | `do_bench`'s read error is not the flush | **Fixed.** F1 split into F1a (the skinny GEMM; the cause is a writing flush, with the write-back "why"), F1b (per-call timing of short kernels, moved to "what you timed") and F1c (`do_bench_cudagraph`) |
| 4 | Effect matrix: wrong cells and mixed baselines | **Fixed.** Corrected cells: the GEMM below the limit with host gaps (+4.4 to +7.4%), zeros below the limit ("about a sixth" on MI355X), and the roofline. Each row names its reference. Neighbours and gaps are split. Every cap is named. The roofline and the spread between GPUs moved to a separate strip |
| 5 | B: "the read not at all" is unsourced | **Fixed.** Step 3 now cites the skinny GEMM (under 0.41%); I1b notes that the fills run has no read |

## Should fix

| # | Item | Response |
|---|---|---|
| 1 | "Real" contradicts "no single true time" | **Fixed.** The inventory has a conventions block defining "the reference"; the outlines say "below the reference" or "below the uninstrumented time". H4 carries its CPU-clock caveat and its `--rotating 512` setting. C's opening now states the framing, so `comparison.md` is accurate |
| 2 | The clock explanation is contradicted by the data | **Fixed.** A's clock section (reused by B and C) now covers the power budget, heat below the budget, and history after idle, and says that kernels below the budget still move |
| 3 | Host gaps timed differently from their baseline | **Fixed in the text, run open.** G1 marked re-run, with the caveat; the outlines mention it once; "re-time the G1 gaps" added to every outline's open runs |
| 4 | "MI450 settles faster" compares one run with a worst case | **Fixed.** S5 is now traced to `mres/results/existing/summary.md:322-325` and hedged as "on the runs we have", noting that the order flips at 0.05% |
| 5 | The boost is described three ways | **Fixed.** G4's definition (-20.2% over the first 20 ms, limit at about 24 ms) is the one used; S4 says not to quote the other two |
| 6 | The "one curve" figure can't be drawn from MI355X neighbours | **Fixed.** The figure now uses fills and caps only (MI450 lock demo plus the MI355X fill and cap runs), and says why the neighbour and gap points are left out and that zeros sit about 6% off |
| 7 | Ablation: stale operands, and arithmetic | **Fixed.** A, B and C lead with D2 (realistic operands). D1 is labelled stale and phrased as "6.5% fewer cycles and a 29% higher clock" |
| 8 | The hook is quick-mode | **Fixed.** H6 and F1a to F1c are marked re-run (`--full`) and listed as must-haves in every outline |
| 9 | Conflicting spread numbers | **Fixed in the text, reconciliation open.** X1 says four of eight GPUs. Z3 is quoted without a number until the 1.4%, the 0.34% and the unsourced 17% are reconciled; that is listed as a must-have |
| 10 | The checks name no tool | **Fixed.** New table K1 to K8 in the inventory, each with a tool and a pass threshold; the `amd-smi` flags are marked "confirm". The outlines cite K1 to K8 |
| 11 | B's H2 count | **Fixed.** 14 as listed, 8 folded; `comparison.md` updated |
| 12 | C's numbering | **Fixed.** C settles on twelve blocks in the post's own order; titles and description say twelve; the clock section names blocks 3, 4 and 6 to 11, including block 10 |
| 13 | B has no harness numbers; Step 1 is another harness; zeros look staged | **Fixed in the text, run open.** Every "Moved" line is labelled "on its own". Step 1 explains that its 9.4 us is a loop with one event pair. Step 0's input data must be justified from public examples (`torch.randn`, or `torch.empty` if citable) |
| 14 | R4 attributes MI350X data to MI355X | **Fixed.** R4 marks the read-size half as MI350X |
| 15 | H3d's "21 times" | **Fixed.** Marked "do not quote", with the real scope of the 3.4 times |
| 16 | The recipe table mixes metrics | **Fixed.** A's table has one metric per column, split by GPU (MI355X worst offset from cold; MI450 median cold-to-hot shift) |

## Consider

| # | Item | Response |
|---|---|---|
| 1 | Titles and description counts | **Fixed** the counts (recomputed). B's first title shortened to 90 characters. A's first title (96) is kept, with a note that it may need shortening |
| 2 | H2 levels | **Fixed.** Each outline states which sections are H2 and H3 |
| 3 | Mermaid in the MI450 source | **Accepted.** Noted on W3: redraw as images if ported |
| 4 | Tool modes need plain words | **Fixed** in A (kernel trace, counter collection, thread trace); B and C say "counter collection" |
| 5 | Overlap with more published posts | **Fixed.** `jax-profiler` and `agent-kernel-arena` added to the inventory and to A's Additional Resources; the `trig_float` sentence added to the input-data sections |
| 6 | Units | **Fixed.** "X% faster means X% less time" is in the conventions and the vocabulary |
| 7 | Small number fixes | **Fixed:** S1 37 times; T4 either way; A's 2.72 us wording; P2 1.9 to 3.0 times; S2 0.8 to 0.9% |
| 8 | R1's 5% on the power-bound GEMM | **Fixed.** Split into R1b, marked check source, citing both experiments |
| 9 | Reader names | **Fixed.** "The GEMM below the power limit" everywhere, with a note that on MI450 it uses part of the GPU |
| 10 | The 33 s cycle's size | **Fixed.** S3 and the outlines quote 0.06 to 0.21% with the share |
| 11 | The tutorial benchmarks dependency | **Fixed.** Added to every outline's must-haves |
| 12 | Six MI450 places, and "MI450X" in `power_clock.md` | **Fixed.** `comparison.md` lists six; the naming note cites `power_clock.md:219` |
