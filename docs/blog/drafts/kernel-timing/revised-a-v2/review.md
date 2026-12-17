# Review: What Your Kernel Time Depends On: Benchmarking GPU Kernels on AMD Instinct GPUs

Reviewer: independent; I did not draft any part of this post.

**Verdict:** Ready after fixes. Almost every number matches the BF16 result summaries and the
redrawn figures. One argument needs fixing first: Figure 9 shows the two ends of a launch-ratio
sweep whose middle points contradict the clock explanation the text offers. The rest is
labeling, naming and length.

**Strengths to keep:**
- The first screen does all four jobs: a measured hook (10% against 3.4 times, both verified), the
  bold main message, the three questions as a linked roadmap, and the audience. The "Rule" and
  "Check" pattern plus Table 5 gives the reader something to run.
- The figures are generated from the result files, and the prose quotes them faithfully. The
  Figure 2 known-change test and the Figure 6 matched-clock ablation are the most persuasive
  evidence in the post. Keep their careful hedges ("a point of comparison, not a prediction";
  "doesn't predict a speedup for a correct GEMM").
- The body is honest about limits: the Figure 3 caption warns about trace overhead, the Qwen3
  paragraph says the GEMM was not timed in the model, and Limitations matches what was run.

Known open items, noted once and not itemized: several supporting MI355X results cited to [a] are
FP16 runs on the older driver (reruns planned in `BF16_RUN_PLAN.md`). Limitations, Table 1 and
endnote [a] label them honestly. Two body sentences still don't; see Should fix 2. The Try-it
section, date and author fields are placeholders.

## Blocking

1. **Figure 9's clock explanation is contradicted by the ratios the figure leaves out** —
   `README.md:660-672`: "These readings average the whole schedule, so they are consistent with the
   mix setting the clock…" and "switching kernels every four launches instead of every launch made
   the read take about 12% longer than alone"; `README.md:763-765` (Summary): "yet it took 20% longer
   when it shared the GPU with a power-bound neighbor".
   Problem: Figure 9 shows only 1:1 and 1:26 (1:16 for the read), so the partner's penalty reads
   as a smooth function of the mix. The full sweep in `interleave_bf16_dec15/summary.md` is not
   monotonic, and the middle points rule out the schedule-average clock as the cause:
   - **Skinny GEMM, ratio sweep.** +15.3% at 3:1, +7.4% at 2:1, +20.2% at 1:1 and +2.6% at 1:2. The
     mean clock is 1,742, 1,744 and 1,763 MHz at the first three: the same clock, a threefold range
     in penalty. The repeat agrees (+16.5%, +8.0%, +19.0%).
   - **Read, ratio sweep.** +23.9% at 3:1, +0.7% at 1:1 and +10.7% at 1:2. Figure 9's read rows
     (+0.7% and +1.3%) are the two smallest effects in the sweep.
   - **Equal-count sweep** (`interleave_groups_bf16_dec15`). At an almost identical 1,764 to 1,766
     MHz, the skinny GEMM's penalty falls from +16.6% (+21.2% in the repeat) at 1:1 to +4.4% at
     4:4, the opposite direction to the read's +0.6% to +12.4% that the text quotes.

   The power-bound GEMM's side (−1.0% to −5.7%) is monotonic and does fit the clock story; the
   partner's side does not. The Summary's "20% longer" is the largest penalty in the sweep, not a
   typical one.
   Fix: limit the clock explanation to the power-bound GEMM's side. Say in one sentence that the
   partner's change depends on the launch pattern in ways the schedule-average clock doesn't
   explain (for example 2:1 gives +7.4% and 1:1 gives +20.2% at the same clock), and give the
   skinny GEMM's 4:4 result next to the read's. Write "up to 20%" in the Summary, and put the full
   ratio table in endnote [d].

## Should fix

1. **`claims.md` is a stale copy of the previous ledger** — `revised-a-v2/claims.md`, "Figure 9 and
   supporting plot" (lines 536-572) and the Figure 1 and Figure 3 sections.
   Problem: it still holds the FP16 values (for example 1:1 at −1.95% / +24.07%, 1,305 W / 2,076
   MHz, and the 467 µs and 132 µs brackets) and the December 12 sources. The draft and figures now
   use the December 15 BF16 reruns. I checked the draft against the result summaries instead. It
   also has no rows for the [a] FP16 results; those are traced through
   `outlines/claims_inventory.md` and `REVISED.md`.
   Fix: regenerate the ledger from `interleave_bf16_dec15*`, `naive10_bf16` and
   `timeline_bf16.csv` before submission, and add the [a] rows (or point to `REVISED.md`).

2. **Two FP16 results carry the BF16 kernel's name, one of them next to a BF16 figure** —
   `README.md:550-554`: "from cold, that came within 0.34% of the settled level… 25 s of warm-up and
   5 s of measurement (the strip in Figure 7B) stayed within 0.87% of settled [a]";
   `README.md:631-633`: "across eight MI355X GPUs, the power-bound GEMM's time differed by 2.2%, or by
   4.2% with `do_bench`".
   Problem: by the post's own convention "the power-bound GEMM" is the BF16 kernel, but both results
   are from FP16 runs (claims inventory S1, X1 and X1b). The 0.87% has a second problem. The
   previous version called it a "modeled worst-case error" (2 SD plus the largest bias, as endnote
   [a] says), but "stayed within" reads as an observation, and the parenthesis ties it to the BF16
   strip in Figure 7B. The BF16 data behind that strip give different values: the 25–30 s window
   is 0.11 to 0.57% from settled on MI355X and 0.07 to 0.27% on MI455X
   (`bf16_timing/summary.json`, `pct_25_30s`).
   Fix: write "the FP16 power-bound GEMM" in both places and "a modeled worst case of 0.87%".
   Alternatively, quote the BF16 25–30 s values for the strip and keep 0.87% as the FP16 bound.

3. **The two GPUs did not run "the same two BF16 GEMMs"** — `README.md:528-530`: "Figure 7 starts
   the same two BF16 GEMMs from cold on both GPUs"; `README.md:582` (Figure 8 caption): "Whether a
   pause helps or hurts depends on the GPU".
   Problem: endnote [b] says the MI455X runs used a different implementation of each kernel. The
   power-bound GEMM there is "our v8 Gluon GEMM for gfx1250", not AITER's gfx950 kernel. The GLM-5
   GEMM there is AITER's gfx1250 Gluon `gemm_a16w16` with a default tile, not the tuned FlyDSL
   kernel. So Figures 7 and 8 compare GPU and implementation together. Limitations mentions only
   the untuned tile.
   Fix: write "the same two BF16 GEMM shapes, each with an implementation for that GPU", and add
   "and kernel implementation" to the Limitations bullet on the MI450 series.

4. **Figure 4's power-bound row: the leftover traffic doesn't match the output, and the saving
   came through the clock** — `README.md:316` (alt), the figure footer and `README.md:324-328`: "For
   both GEMMs, the remaining traffic matches writing the output" and "its time by only 3.3%, because
   it still has to do the same multiply under the same power limit."
   Problem:
   - **Traffic.** With one buffer set the power-bound GEMM moved 25.7 MiB per launch, 80% of its
     32 MiB output (`traffic_split_dec16`; the ledger says the same). Only the rotate-only-C run
     matched the output exactly. For GLM-5 the claim holds (0.49 of 0.5 MiB).
   - **Clock.** In `figure3_bf16_dec15/gpu5` the slowest die rose from 1,719 to 1,762 MHz (+2.5%)
     while estimated cycles fell only about 0.7%. HBM power fell from 117 to 58 W, which left more
     of the 1,400 W budget for compute. Most of the 3.3% is the clock.

   This is the post's main message appearing inside Part 2, and the current "Why" misses it.
   Fix: write "no more than the output's size (all of it for GLM-5, 80% for the power-bound GEMM)".
   Replace the "Why" clause with something like: "its time fell by only 3.3%, and mostly because
   less HBM power let the clock rise."

5. **The GLM-5 known change is not only less work** — `README.md:133-135`: "from 1.7% to 7.6% for the
   GLM-5 GEMM".
   Problem: `glm5_pow2_dec17` shows that with cached inputs K = 2048 has a penalty (+6.9% against
   the line through K ± 64) that K = 1984 avoids. So `do_bench_cudagraph`'s −7.6% (one reused
   buffer set) includes a cache effect specific to K = 2048 as well as the 1/32 cut in work.
   Readers comparing the columns will attribute the whole −7.6% to the timing method. The ledger
   records this (`claims.md:330-334`), but the post doesn't.
   Fix: add one clause to the Figure 2 paragraph or to endnote [c]: with cached inputs, K = 2048 is
   slow for its size, so the methods that reuse inputs also measure that penalty. This supports the
   post's message.

6. **The cap setting and the achieved clock differ, and the post doesn't say why** —
   `README.md:470-476`: "With a 1,750 MHz cap… Under the cap both tiles ran near 1,400 MHz."
   Problem: a reader will ask why a 1,750 MHz cap gives about 1,400 MHz. In Figure 6, a 1,800 MHz
   cap leaves the full kernel at 1,659 MHz, close to its uncapped 1,682. In `pad_tiles_dec16/m384`,
   the 1,750 MHz cap also takes the kernels off the power limit (time at the limit 0.00 to 0.10,
   socket power 1,084 to 1,176 W). So "capped" in Figure 5 means "below the power limit at about
   1,400 MHz". An earlier inventory line made the general point ("A clock cap is not a lock",
   L1). The current draft has no such sentence.
   Fix: add one sentence before Figure 5: a cap sets a ceiling, not the clock. Under the 1,750 MHz
   cap both tiles ran at about 1,400 MHz and below the power limit. Label panel A's cap marker with
   the achieved clock, as it already does.

7. **The trace floor seems to contradict Figure 1** — `README.md:284-286`: "Back to back, the kernel
   trace reports at least about 4.2 µs per kernel".
   Problem: Figure 1 shows the kernel trace reporting 2.12 µs for the 1 MiB read. That run is a
   plain loop with gaps; the 4.2 µs floor applies to kernels in a graph. Figure 3B's "32 reads: 130
   µs" (4.1 µs per read, against 2.26 µs untraced) is the same effect, but the post doesn't connect
   them.
   Fix: write "In a graph, where kernels run back to back, the kernel trace reports at least about
   4.2 µs per kernel (Figure 3B shows 4.1 µs per read); in a plain loop with gaps it can report
   less".

8. **Table 6: one rounding error, and one row that conflicts with Part 2** — `README.md:773,775`.
   - "64% more": 12.157 / 7.390 = 1.6451 (64.5%) rounds to 65%. The ledger has +64.50.
   - The large-input row says `do_bench_cudagraph` reports 7% less and "we have not explained the
     7%". Part 2 (`README.md:329-331`) says the same kernel on one buffer set "reports the same time
     as our reference, within 0.3%". Readers will notice that the cached-input explanation used in
     the other rows can't apply here. The source behind 0.3% is a plain loop (`REVISED.md:90`).
   Fix: write "65% more". In that row's last cell, add: "not cached inputs: one buffer set matches
   our reference within 0.3%".

9. **Names: the GLM-5 GEMM, "skinny", "below-limit" and "our reference"** — several places.
   - **GLM-5 skinny GEMM.** The convention says "the GLM-5 skinny GEMM", but the text uses "the
     GLM-5 GEMM" 12 times (`README.md:97, 103, 135, 249, 323, 669, 755, 764` and endnotes), and
     Figures 1 and 2 label the column "GLM-5 GEMM".
   - **Bare "the skinny GEMM".** Three different kernels are called skinny (GLM-5, the large-input
     one and the "wider skinny GEMM" on MI455X), so bare "the skinny GEMM" (`README.md:539, 574,
     592-594, 649-650`) is ambiguous outside Figures 7 and 8.
   - **Below-limit.** The Summary's "the below-limit GLM-5 GEMM" (`README.md:763-764`) collides with
     the Table 1 kernel named "Below-limit GEMM".
   - **Our reference.** The text says "We call this **our reference** throughout the post"
     (`README.md:120`), but Figures 1 and 2 call it "Our recommended method".
   - **Repository shorthand.** "v8" and "v9" (`README.md:807, 855, 864`) are tutorial version
     numbers the reader doesn't know, and AITER and FlyDSL (`README.md:158`) are never introduced.

   Fix: relabel the Figure 1 and 2 columns "GLM-5 skinny GEMM" and use the full name on first use
   in each section. Use "the large-input skinny GEMM" for the FP16 kernel. Write "the GLM-5 skinny
   GEMM, which stays below the limit" in the Summary. Pick "our reference" or "our recommended
   method" for both the figures and the text. Introduce AITER and FlyDSL in Table 1 in a few words,
   and replace v8 and v9 with a description.

10. **The body is still about 2.8 times the corpus median, and several passages repeat a figure or
    carry endnote detail** — validator: about 7,900 words before the endnotes, including tables
    (corpus median 2,870). The candidates, in order of the author's priorities:
    - **Figure 9 numbers repeated in prose.** "Why the mix matters" (`README.md:660-667`) restates
      Figure 9's watts and MHz. One sentence pointing at the figure is enough once Blocking 1 is
      fixed.
    - **Table 6 in the Summary.** Four of its five rows re-express Figure 1 as percentages, and the
      fifth adds a new FP16 result. Reduce it to two sentences that close the hook (`do_bench`
      198% more for the 1 MiB read, 9% for the power-bound GEMM; `do_bench_cudagraph` 13% and 1%
      less), or move it next to Figure 1.
    - **Off-topic sentence in the ablation Rule.** "When you quote a fraction of peak… 58%… 88%"
      (`README.md:520-522`) is a different point. Move it to the clock introduction
      (`README.md:402-406`) or cut it.
    - **Driver history in the body.** The `{note}` on amdgpu 6.16.6 against 6.19.14
      (`README.md:425-427`) belongs in endnote [c]. The clock check needs only "with current
      drivers, `amd-smi metric` doesn't disturb running work".
    - **Table 3.** Its elapsed-time column and the 64 MiB read row don't carry the point. One
      sentence works: "the power-bound GEMM read 8.6 to 10.3% fast; the below-limit GEMM within
      0.4%".
    - **Protocol detail in the settle Rule.** "10 s windows (33 s for a power-bound kernel…)"
      (`README.md:550-554`) belongs in endnote [a]. Keep the rule and one accuracy number.
    - **A third skinny GEMM.** "Measure the power limit in the window you time" (`README.md:600-602`)
      introduces a new kernel for one sentence. Cut it, or move it to the Figure 8 endnote.
    - **Endnote [b]'s clock-cap paragraph** (`README.md:855-862`) describes fabric-clock readings
      that the body never quotes. Trim it to the one fact the body uses.

## Polish

1. **Section headings don't repeat the roadmap's questions.** "Part 1: What did you time?"
   (`README.md:188`) and "Part 3: What clock did it run at?" (`README.md:397`) differ from "What did
   the timer count?" and "What clock did the GPU run at?" in the roadmap and Summary. Use one
   wording for each question.
2. **The recommendation's third bullet contradicts itself.** "a warm-up from a known state… or a
   fixed 25 s… if you don't know the GPU's starting state" (`README.md:116-118`). Try "Start from a
   known state and warm up until two windows agree; if you can't control the starting state, use
   25 s of warm-up and 5 s of measurement."
3. **Table 1's introduction and caption are inaccurate.** "The figures use the first four kernels
   of Table 1" (`README.md:151`) is not quite true: Figure 5 uses a 384×64640×4096 GEMM, and Figures
   7 and 8 use MI455X implementations. The Table 1 caption cites [a] and [d], but the BF16 175 µs
   comes from [c] and [d].
4. **Figure 5 doesn't follow the post's own copy rule.** It rotated four weight copies (endnote
   [c], `README.md:959`), while the post says "Use at least 8 copies". Each copy is 505 MiB, so the
   512 MiB rule holds, but add a clause saying why four was enough.
5. **Colors and labels vary between figures.** In Figures 7 and 8 solid blue is the power-bound
   GEMM; in Figure 9 the power-bound GEMM is gray and the partner is blue. Figure 6's subtitle says
   "Gluon BF16 GEMM… 4,096 × 4,096 × 8,192", while the text calls it "the power-bound GEMM".
6. **The linked recovery plot has no caption or alt text.** "[clock and power traces]
   (./images/bf16-recovery.svg)" (`README.md:595`) is an inline link to a bare SVG. Make it a
   numbered figure, or point to the purple lines in Figure 8A, which already show the MI355X clocks.
7. **"After a short gap" is too broad for the burst result.** In "a burst of four FP16 power-bound
   GEMMs after a short gap… each takes 3 to 8% less" (`README.md:604-606`), the 3 to 8% holds for
   gaps of 0.1 to 20 ms. At 10 µs the gain was about 1% (inventory G11). Write "after a gap of 0.1
   to 20 ms".
8. **Endnote housekeeping:**
   - "288 GB HBM3E" ([a]) and "432 GiB HBM4" ([b]) mix units.
   - "Host OS: Ubuntu 24.04 (container)" names a container OS as the host OS.
   - The MI355X cooling protocol sits in [b], the MI450 endnote (`README.md:871-879`).
   - [c] quotes MI355X's +7.6% over the first 40 ms (`README.md:983`), a number the body never uses.
   - [d]'s "at least 99.9% in the two-GEMM pairs" (`README.md:1049`) holds only at 1:1; 1:26 was
     47%.
9. **Front matter.** The description says "3.4x" while the body says "3.4 times"; use one style.
   The keywords list "MI450" but not "MI455X", the GPU named in Figures 7 and 8.

## Checked

**Numbers verified:** about 200 of about 210. These were checked against the raw summaries:
- every number in the body, captions and alt text for Figures 1–9 and Table 6, from `naive10`,
  `naive10_bf16`, `known_change_dec16`, `timeline_bf16.csv`, `figure3_repeat_dec15/gpu5`,
  `figure3_bf16_dec15/gpu5`, `traffic_split_dec16`, `pad_tiles_dec16/m384`, `lds_operands_dec16`
  and its `_sclk1800` run, `bf16_timing` with `timing_mi455x_bf16.json`, `interleave_bf16_dec15`
  and its repeat, `interleave_groups_bf16_dec15` and its repeat, and `interleave_below_limit_dec14`
  and its repeat;
- the derived numbers (spreads, ratios, percentages, the 2,517 TFLOPS peak, the copy formula and
  the 4 ms overhead bound);
- the 98% time at the power limit, recomputed from the Figure 1 reference runs' firmware windows
  (97.8 to 98.4%).

The [a] FP16 values were checked against `outlines/claims_inventory.md` and the source table in
`REVISED.md`, not against raw files. Not verified:
- the 0.87% (a modeled bound; I could not find its source file);
- the MI455X wider-skinny 100% and 3% (ledger only);
- the Figure 5 and 6 confidence intervals (ledger only);
- the software pins in the endnotes;
- the external links (the AITER commit, Hugging Face and the docs). The four rocm.blogs slugs
  exist in `reference_posts/`.

**Commands executed:** no. "Try it" is a placeholder, and no GPU commands were run.
**Validator:** 0 errors, 0 warnings (about 10,600 words of prose including the endnotes; 9 figures).
