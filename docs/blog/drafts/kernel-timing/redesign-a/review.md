# Review: What Your Kernel Time Depends On: Benchmarking GPU Kernels on AMD Instinct GPUs (redesign A)

Independent review, 10 Dec 2026. I did not write any part of this draft. Line numbers are those of
`redesign-a/README.md` as it stood at review time; every finding quotes its text so it can be found
after edits. Sources are named by their path under `projects/benchmarking/` (MI355X) or `g12:`
(MI450, `gfx12-gluon-tutorials/projects/benchmarking/`).

**Verdict:** Needs another draft — the measurements are mostly sound (about 300 of about 325 numbers
match their sources), but six numbers or labels are wrong or unsupported, the body mixes two
driver and firmware sets for "the power-bound GEMM" without saying so, and the owner's two priorities
(a newcomer can follow it; figures at expert level) need structural work, not line edits.

**Strengths to keep:**
- The hook. Two standard Triton functions disagreeing on the same kernel and data (4%, 29%, 37%, 244%)
  needs no "correct" method, and "Neither, and both" sets up the whole post. All four numbers recompute
  from `mre/results/blog/tools/summary.md` (full mode).
- The three questions with anchor links, and the fixed per-section pattern of evidence, **Why**, **Rule**,
  **Check**. It makes the post usable as a reference, and the checks name public tools and thresholds.
- "Will the kernel you are timing ever run for real?" as the test for holding the clock. It is the most
  transferable idea in the post, and Tables 2 to 4 show their arithmetic.
- Honest scoping: "It is a comparison condition, not the true time", "We did not time the same GEMM
  inside the model", the MI450 pre-release hedges, and open questions stated as open.

## Blocking

1. **The skinny GEMM's "−23 to −34%" is for other shapes, and Figure 1 contradicts it** —
   `README.md:677`: "−9.9% (read); −23 to −34% (skinny GEMM)", and `README.md:212`: "Earlier runs
   measured a 23 to 34% reduction for a skinny GEMM".
   Problem: the source table (`cache_rotating_buffers.md:484-488`, "time with 1 set / cold") gives
   0.67, 0.74, 0.77 and 0.66 for the M = 64, N = 65536 GEMM at K = 256 to 2048, and **1.00 at K = 3072
   to 8192**. The post's skinny GEMM is 64×65536×8192 (endnote [a]), so its value is "no change". The
   post's own Figure 1 agrees: the one-set, no-flush methods report 199.88 and 199.94 µs against
   200.37 µs with rotation (−0.2%), and `do_bench_cudagraph` 187.06 µs (−6.6%); `dobench/summary.md`
   gives +0.54% with no flush. Table 7 names the same kernel in the next rows ("+21% (skinny GEMM)"),
   so a reader takes it as the same shape. Check K2 (`README.md:242`, "a deliberately warm run should
   measure less time than your cold one") also fails for this kernel.
   Fix: in Table 7 write "−0.2 to −7% (skinny GEMM, inputs larger than the cache)"; in the text say the
   23 to 34% is for shorter skinny GEMMs (K = 256 to 2,048) whose inputs fit in the cache; scope K2 to
   kernels whose data fits in the cache.

2. **The neighbor experiment's clock is the block's, not the GEMM's** — `README.md:614-616`: "the
   measured time is 9.0% shorter, because its clock rises from 1,694 to 2,163 MHz".
   Problem: `mre/results/blog/neighbours/summary.md` says "Clock, power and PPT: the whole block (the
   mix of target and neighbour)". 2,163 MHz is the average over the GEMM and the light kernel. A 28%
   higher clock with 9% less time contradicts the post's own identity (time = cycles ÷ clock); the
   source's "+16.18% cycles" column is that artifact. `checks/clock/summary.md` (`pb_neighbour`)
   measures this error directly: with a neighbor in the window the reported clock is 33 to 35% above
   the kernel's own, and the ledger's K4 row warns about it.
   Fix: drop the two clock values, or write "the block's average clock, GEMM and neighbor together,
   rises from 1,694 to 2,163 MHz" and say the GEMM's own clock was not measured in that run.

3. **"224 to 256 MiB … on MI355X" mixes two GPUs** — `README.md:253-254`: "the first 224 to 256 MiB
   of reads run slower than the rest on MI355X".
   Problem: `cache_rotating_buffers.md:824-826` gives 16 slow dispatches of a 16 MiB read (256 MiB) on
   MI355X and "On MI350X it is 14 dispatches (224 MiB)"; `updates/progress_update.md:102` says 256 MiB.
   The 224 is an MI350X number, a GPU the post does not cover.
   Fix: "the first 256 MiB of reads".

4. **The stale-operand range (139.4 to 191.0 µs, 1,526 to 2,103 MHz, "14% to 37%") is not in the cited
   source, and its extreme comes from a warm-up block** — `README.md:471`: "Stripped, stale operands,
   default clock | 1,526 to 2,103 MHz | 139.4 to 191.0 µs"; `README.md:482`, `:484` ("anything from 14%
   to 37%") and `:488-489` ("139.4 µs after a GEMM on 0-or-1 data").
   Problem: `mre/results/blog/strip/summary.md` and `summary.json` list only the mean, 179.281 µs at
   1,637 MHz (−19.08 ± 11.91%). I recomputed the per-block times from `strip/strip_free_replays.npz`:
   the four measured rounds give 190.4, 181.0, 190.4 and 155.3 µs (after the random-normal GEMM, the
   random-operand kernel, the random-normal GEMM, and post-ReLU). 139.3 µs (after 0-or-1) and 191.2 to
   191.3 µs occur only in warm-up blocks (round −1), which the experiment's protocol discards. On the
   measured rounds the range is 155 to 190 µs, which is 14% to 30%, not 37%. The per-block clocks are
   only in the raw firmware file; I could not verify 1,526 to 2,103 MHz. Each value is one 5 s block.
   Fix: add a per-predecessor table to `strip/summary.md` from the measured rounds and quote it (or
   re-run with the predecessor as a controlled condition); if warm-up blocks are kept, say so.
   Also `README.md:472`: 219.549 µs rounds to 219.5, not "219.6", and the scaled value is 214.0
   (source), not "214.1"; the 3.4% is unchanged.

5. **The Summary restates the headline as a different range** — `README.md:666`: "For the same
   kernels, `do_bench` reports 4 to 37% more time than `do_bench_cudagraph`".
   Problem: the opening gives 4%, 29%, 37% and 244% for the same four kernels (ledger H10: write "4%,
   29%, 37% and 244% (3.4 times)"). A reader who skips to the Summary gets a headline 6.5 times smaller.
   Fix: "4 to 244% more time (3.4 times as long for a 1 MiB read)".

6. **Unresolved markers in the body, and the tracked placeholders** — `README.md:437`: "`[TO CONFIRM
   WITH A THREAD TRACE]`"; `README.md:505`: "`[NOT MEASURED]`".
   Problem: these two are not on the authors' tracked list and would render in the post; the first
   sits under an explanation ("The likely reason is memory") that Table 2's caption states as fact.
   The tracked ones also block submission and are listed here once: author names, the date ("DD Mon
   2027"), the MI450 product name and CPU, the Try-it commands (the block at `README.md:701-705` is a
   comment, so nothing can be run or checked against the claims), and legal review of every
   performance claim.
   Fix: confirm or cut the memory explanation and the "can also move the other way" paragraph; keep the
   hedge "likely" in both the text and the caption until a trace confirms it.

## Should fix

### Facts and argument

1. **A driver and firmware update changes the power-bound GEMM's time by 18%, and only an endnote says
   so** — `README.md:789-792`: "On this firmware the power-bound GEMM runs at a lower clock than in [a]
   … so its times are not comparable with [a]".
   Problem: in the body "the power-bound GEMM" is 175 to 185 µs at 1,660 to 1,750 MHz (Figure 1,
   `:622-623`), "about 188 µs" (`:534`), and 221.5 µs at 1,348 MHz (`:406-407`, Figure 4, Tables 2 to
   4), with no sentence telling the reader these are two software sets. `strip/summary.md` (221.45 µs)
   against `fills/summary.md` (187.21 µs) is +18.3%, with the limiter active 53% of the time instead of
   100%. In a post about what a kernel time depends on, this is the largest single effect on that
   kernel after zeros, and it is the one a reader would ask about first.
   Fix: say it where [c] first appears ("these runs follow a driver and firmware update; on it the same
   GEMM reports 221 µs, not 187 µs, so compare only within this section"), and decide with legal whether
   it becomes a row in Table 5 ("same GPU, new driver and firmware").

2. **The AMD SMI version claim is not what the sources show** — `README.md:328-329`: "from AMD SMI
   26.5.0 or later; earlier versions pause the work running on every GPU of the node".
   Problem: `checks/clock/disruption.md` tested AMD SMI 26.5.0 **with amdgpu 6.19.14** (0 of 10 trials
   disturbed) and attributes the old behavior to "amdgpu 6.16.6, AMD SMI 26.2.0". But the 9 Dec run on
   the old driver (`checks/checks.json`, `checks/summary.md`) captured `amd-smi` printing "Version:
   26.5.0+2b22ab01" and measured the stretched replays (353 to 585 µs). So either the tool was already
   26.5.0 when it disturbed work, or the label in `disruption.md` is wrong. The sources cannot separate
   the tool from the driver.
   Fix: state the tested pair ("with AMD SMI 26.5.0 and amdgpu 6.19.14 it did not disturb running work
   in 10 of 10 trials; with amdgpu 6.16.6 it did") and resolve which AMD SMI ran on 9 Dec.

3. **"Can't be corrected by dividing by the real clock" is followed by exactly that correction** —
   `README.md:439`: "So a held clock can't be corrected afterwards by dividing by the real clock", then
   `README.md:470`: "219.3 × 1,332 ÷ 1,355".
   Problem: a reader sees a contradiction. The difference is the size of the clock gap: 1.7 to 2.5%
   in Table 3, against 54% (1,348 to 2,070 MHz) in Table 2, and the ledger's C1 row says cycles are
   constant below about 1.9 GHz. The post never says this. A second point: under the same cap the
   stripped kernels need 2.6% fewer cycles than the real kernel (`strip/summary.md`, ledger C9), while
   the scaled comparison gives 3.3 and 3.4%, because it compares a capped run with an uncapped one
   (the real kernel's cycles are about 0.8% higher at its default clock than under the cap).
   Fix: one sentence: "scaling is safe over the 2% gap here because cycles do not change over so small
   a step; it fails over the 54% gap of Table 2". Write "about 3%" and give the 2.6% as the like-for-like
   check.

4. **Which clock is quoted changes the story, and "lowers its power" is not what was measured** —
   `README.md:215-217`: "reads less from memory (139 against 908 GB/s), which lowers its power and
   raises its clock (1,718 against 1,681 MHz)".
   Problem: `warm/summary.md` shows socket power at 1,401 W in both conditions; memory power falls (113
   to 56 W) and compute power rises (785 to 848 W). The clocks quoted are the mean over the dies (+2.2%),
   which leaves 3 of the 5.3 points unexplained. With the slowest die's clock, which the post tells
   readers to use, it is 1,609 to 1,695 MHz (+5.3%) and the cycles are unchanged (−0.2%): the whole
   effect is clock. Mean clocks are also quoted at `:615` and `:621-623` and in endnote [c], and the
   slowest die's at `:350` and all of Part 3, without labels.
   Fix: "which leaves more of the power budget for compute and raises its clock (1,695 against
   1,609 MHz)"; label every clock as mean or slowest, or use one throughout.

5. **Table 7 is not a recap of the post** — `README.md:674-684`.
   Problem: (a) four rows carry numbers that appear nowhere in the body: the 1,670 MHz cap ("+6%",
   "+15 to +60%", "+18.6–18.7%"), "Removing the main loop's loads", "1.15% (read) | 0.23%", and "within
   0.84% (read) | within 0.6%". (b) "−12.8% / −1.3%" for removing the loop's loads sits beside a body
   that says 18.8% and 3.3% for deleting every load on another firmware; a reader cannot reconcile them.
   (c) Row 1 puts two methods and two GPUs in one row: "+246%" is one event pair around a loop, "+23 to
   +26%" is per-call `do_bench`, and the starred cells are MI450. (d) "`do_bench`'s writing flush" for the
   power-bound GEMM (−1.6%) is `do_bench` as shipped, not the flush isolated; against no flush the flush
   adds 3.9% (`dobench/summary.md`: −1.64 against −5.36%). (e) The header "Mistake" undoes the opening:
   "Neighboring kernels" and "a 0.5 s + 2 s run" are choices by the post's own closing section. (f) Blank
   cells do not say whether they are "not measured" or "does not apply". All values I checked match
   their sources except item Blocking 1; the −6.9% and −1.3% recompute from `ablation/summary.md` with
   the slowest die's clock.
   Fix: keep only rows the body discusses, one condition and one GPU per row, head it "Condition changed
   (against what)", and write "n/m" or "n/a" in empty cells.

6. **The same quantity has two values a screen apart** — `README.md:135-137`: "reports 9.4 µs per
   kernel for a 1 MiB read. The kernel itself runs for 2.95 µs by its own timestamps, and graph replay
   reports 2.72 µs".
   Problem: Figure 1, directly above, shows 8.93, 2.65 and 2.23 µs for the same three methods on the
   same kernel; Table 7's "+246%" (9.4 ÷ 2.72) is +300% from Figure 1's numbers. Both sets are sourced
   (`kernel_timing.md:94-124`, November; `tools/summary.md`, December), but the reader sees a mismatch.
   Fix: use Figure 1's numbers in this paragraph and in Table 7, or say "in an earlier run".

7. **The heat bullet credits a power-limit effect to temperature** — `README.md:318-320`: "On MI450,
   a flush or a power-bound neighbor increases the time of a GEMM below the limit by 3.6% and 2.8%,
   respectively, this way".
   Problem: `g12:update_2215_mi450.md:166-169` attributes the 3.6% to heat ("the flush heats the whole
   chip"). For the 2.8%, lines 96-100 show the block was at the power limit ("yes (alone: no)"): that
   is the shared power budget, the previous bullet's mechanism.
   Fix: keep the 3.6% under heat and move the 2.8% to the power-budget bullet.

8. **"Eviction by a real workload" was not measured** — `README.md:281`: "while eviction by a real
   workload increases it by 6 to 23%".
   Problem: `updates/progress_update.md:129` says synthetic straight-line code fetched from the
   last-level cache adds 6 to 14% and from memory 14 to 23%, and that "Real GEMMs, whose code is small
   and loops, change by only about 1% in any case". The draft drops the sentence that tells most
   readers this does not affect them.
   Fix: "code that has to be fetched again from memory", and add the 1% for real GEMMs.

9. **Table 5's first MI355X cell is an SD from one 8 s run** — `README.md:600`: "Same GPU, same
   memory, re-measured minutes apart | within 0.08 to 0.09%".
   Problem: `cache_rotating_buffers.md:97-110` is the pass-to-pass SD of one set between two passes of
   an 8 s run. It is neither "minutes apart" nor a bound ("within").
   Fix: "SD 0.08 to 0.09% between two passes seconds apart".

10. **Endnote [a] does not describe everything cited to it** — `README.md:734`: "Testing conducted by
    AMD from December 7 to 9, 2026. Kernels: a 1 MiB and a 64 MiB read; …".
    Problem: (a) numbers cited to [a] come from 22 November to 9 December (`llm_power/README.md`,
    `kernel_timing.md`, `updates/progress_update.md` by git date). (b) The kernel list omits kernels the
    text quotes: the short GEMM (2048×2048×1024, `:279`), the short power-bound GEMM (4096×4096×1024,
    `:346`), the 1 GiB read (`:168`), the empty kernel (`:157`), the 4096×4096×7168 GEMM behind the
    1.65% (`:236`), and the straight-line code (`:281`). (c) The rule says "at least 8" copies
    (`:239`) and the reference uses "at least 32" with no reason given. (d) No rocprofv3 version (1.3.2
    in `environment.txt`), AMD SMI version or AITER commit, and no run-to-run spread statement. (e) It
    does not say which numbers are single-process "quick mode" (Figure 3, zeros, neighbors, Part 3,
    the boost bursts) and which are three processes; the source summaries warn that quick mode is safe
    only for effects "well above 0.5%". (f) No FLOP formula for the TFLOPS at `:491-493` (2·M·N·K).
    Compare the endnote in `reference_posts/artificial-intelligence/gfx942-moe-mxfp4`.
    Fix: correct the dates, list every kernel, add the pins and one sentence on spread and on quick
    against full mode.

11. **Limitations understates the scope limits** — `README.md:709-710`: "We measured one node of each
    GPU, and four kinds of kernel, each at one shape."
    Problem: "each at one shape" is not true of the text (item 10b). Missing: most MI355X effects are one
    process on one GPU with four 5 s rounds; Part 3 is one GPU and one run per clock mode on a different
    driver and firmware; FP16 GEMMs and reads only.
    Fix: add those three sentences.

12. **Triton details are out of date or incomplete at the pinned commit** — `README.md:125-126`: "and
    `do_bench_cudagraph` when you pass `use_cuda_graph=True`"; `README.md:115`: "a 256 MB buffer";
    `README.md:130`: "it needs `ROCR_VISIBLE_DEVICES` rather than `HIP_VISIBLE_DEVICES`".
    Problem: at Triton `bbe38e5742`, `runtime/autotuner.py:119-123` deprecates `use_cuda_graph` in favor
    of the `do_bench=` argument; `backends/amd/driver.py:376` sizes the flush as 256 × 1024 × 1024 bytes
    (256 MiB); and the ledger's H9 gives a second condition (a Proton session started before the first
    GPU call, or `rocprofiler_force_configure` fails with error 16).
    Fix: name `do_bench=`, write "256 MiB", add the second condition.

13. **`do_bench`'s "error" assumes a correct method, and the stated cause does not fit two kernels** —
    `README.md:259-260`: "For the other kernels, `do_bench`'s error comes from timing each call, not from
    the flush".
    Problem: "error" departs from the framing. For the power-bound GEMM `do_bench` reports 1.6% *less*
    time, because gaps between calls raise its clock (ledger H10), not because of per-call timing. And
    the **Why** at `README.md:143` ("when a kernel runs for less time than the host needs to launch the
    next one") cannot explain +23 to +26% on a 12 µs read, which runs longer than the 7.2 µs launch; the
    sources attribute it to the events' own GPU work and the gaps between calls.
    Fix: "difference from our reference"; give the 64 MiB read and the power-bound GEMM their own
    one-line causes.

14. **Departures from DECISIONS.md** —
    (a) "never 'takes'": 14 uses for measured times, all in Part 3 and after, for example
    `README.md:407` "a dispatch takes 221.5 µs", `:410` "post-ReLU data takes 21% less time", `:435`
    "It takes 153.9 µs", `:492`, `:497` "it took", `:591` "took 2.8 to 3.3% less time", `:712` "reads
    take 0.4 to 0.7% longer", and Figure 4's alt text and caption. `:380` "read 0.17 to 0.27% less time"
    uses "read".
    (b) Intensifiers: `:403` "a model could really give it", `:442` "the data it will really get".
    (c) Hardware-unit names: "XCD" (`:329-331`, `:351`, `:657`, Figure 4's footer), "LDS" (`:456`,
    `:458`), "L2" (`:268`, `:295`), "launch-time code prefetch" (`:287`), "fabric and memory clocks"
    (`:499`), "Translation-cache misses" (`:714`). XCD may be "needed" for K4, but `amd-smi` labels the
    values `gfx_0` to `gfx_7` (`checks/summary.md`), so the post can say "eight clock values".
    (d) "throughput and time are never mixed in one comparison": `:526-535`, `:566-568` ("the first
    replay measures 8.5% less time … then throughput over the next 5 ms is 11.7% lower"), Figure 6
    (panel A time, panel B rate), `:669-670`.
    (e) The boost is "defined once" at `:520-521` but used at `:75`, `:185`, `:322` first; "the
    cold-start boost" (`:564`) is never given a size (20.2% less time over the first 20 ms, ledger G4), so
    "about 80% of the cold-start boost: about 17%" cannot be followed. The ledger's 0.82 to 0.83 is also
    rounded to "about 80%" next to an exact "77%".
    (f) `:105` defines "X% faster" and the post never uses it.
    (g) `:267-269`, the MI450 writing flush: DECISIONS.md says it is dropped; the ledger's F5 says it
    was added back on 10 Dec. Update DECISIONS.md so the next reviewer does not flag it.

### Structure and reader test (owner's priority 1)

15. **The first screen has no vocabulary paragraph, and terms are used long before they are defined.**
    The style guide's fourth job of the first screen (§5, "Terms") is missing. In order of first use:
    - "power-bound", "memory-bound" (`:56`): defined at `:314` and `:204`. "launch-bound": `:103`.
    - "graph replay" (`:68` "host launch gaps", `:110`): never explained. A newcomer needs "record a
      sequence of kernel launches once, then replay it with one host call".
    - "event pair" (`:115`): never defined.
    - "dispatch" (Figure 1's deck, `:178`): never defined, and used beside "call", "launch", "kernel"
      and "replay" for the same thing. "Replay of four dispatches" (`:529`) assumes the reader knows the
      graph held four.
    - "clock" (`:71`): Part 3 says it can change but never says what it is (the frequency the GPU
      runs its compute at, chosen moment to moment, up to 2,400 MHz here) or what the power budget is
      (1,400 W, only in the endnote). "Clock cap" and how to set one are only in endnote [c].
    - "flush" (`:140` "with the read and write flushes"): explained in Part 2.
    - "Proton" (`:128`), "cache modifiers" and "`.cg` loads" (`:261-263`), "compute-bound" (`:263`, a
      fifth kernel type), "instruction cache" and "cold code" (`:280-284`), "switching activity"
      (`:316`), "late level" (used in Table 6 before the reader may have met it), "roofline" (`:450`),
      "near-idle gap" (`:548`), "K tiles" (`:590`), "our rule" (`:586`, the MI450 20 s + 5 s rule, not
      stated until Table 6), "hot result" (`:587`), "K1" to "K8" (`:157`, explained at `:652`).
    Fix: one paragraph after the roadmap that fixes eight words (kernel types, dispatch, graph replay,
    event pair, clock, power limit, flush, rotation), as `triton-warp-pipeline` does; drop or define
    the rest where used.

16. **A how-to about harnesses contains no code.** The only fence is the placeholder at
    `README.md:701`. Table 1 describes seven methods in 28 cells of prose; ten lines showing the
    reference (capture a graph over rotating copies, one event pair around the replays) and the
    `amd-smi metric --clock` output a reader will see would explain more. Style guide §9: median 6 code
    blocks.

17. **Sentences that carry too many numbers to follow.** The worst, with the count:
    - `README.md:135-141`, one paragraph: 9.4, 1 MiB, 2.95, 2.72, 2.5, 7.2, 64 MiB, 12, 23 to 26.
    - `README.md:167-172`: "6.99 TB/s … 6.7 TB/s, against 7.1 TB/s … 3 to 43% … 86%", with a unit
      change and a new kernel (1 GiB read).
    - `README.md:174-179`: "8.6 to 10.3% shorter … 14 to 29% longer … 15 to 16% shorter … 1.9 to 3.0
      times longer … three dispatches … 0.9%".
    - `README.md:356-363`: 0.5 s, 2 s, 1.4%, 0.8 to 0.9%, 60 s, 33 s, 0.06 to 0.21%, 0.13%, 60 s, 0.6
      to 0.9%; and "a short measurement" changes meaning between the two paragraphs (0.5 s + 2 s, then
      2 s + 10 s per `start_state/summary.md`) without saying so.
    - `README.md:584-587`: an SD (0.083%), a mean range (0.19%) and a median shift (0.17%) in one
      sentence, three different statistics on two GPUs.
    - `README.md:620-624`: eight numbers for the Qwen3 run.
    Fix: one number per sentence where it is the point; the rest into the tables proposed in item 22.

18. **Mechanisms asserted without an explanation a newcomer could follow.**
    - `README.md:249-251`: "On GPUs whose largest cache writes some of its changed data back to memory
      while the next kernel runs … a writing flush hands that work to the timed kernel." This needs three
      plain steps: the flush writes zeros; the written data waits in the cache; the next kernel's data
      pushes it out, and that write-back happens inside the timed kernel.
    - `README.md:261-262`: "loads that keep less data in cache displace less of the flush's changed
      data, so less of the flush's work falls inside the timed kernel."
    - `README.md:235-236`: "Where each copy is allocated also changes the result": no reason is given.
      If it is not known, say so.
    - `README.md:230`: "Data stays in cache longer than the cache's size suggests", and "pass about
      twice the size": the reader gets no formula for the number of copies (the endnote's rule is
      max(8, ⌈384 MiB ÷ bytes per set⌉ + 1) on MI450).
    - `README.md:215`: why would reading less from memory raise the clock? (item 4).
    - `README.md:357-358`: "its clock has a slow cycle of about 33 s": no cause, and the rule depends on
      it.
    - `README.md:406-408`: "We capped the clock … so that it reached 1,355 MHz": that a 1,680 MHz cap
      yields 1,355 MHz is explained only one section later ("A cap doesn't set the clock exactly",
      `:461`) and in Figure 4's footer.
    - `README.md:286-287`: "The GPU behaves as if it remembers the last 5 to 8 programs it ran and skips
      the launch-time code prefetch for them".
    - `README.md:520`: why does a pause raise the clock? One clause ("the power limiter has headroom
      after idle") is enough.

19. **Sign and unit conventions switch.**
    - Time, then bandwidth: `README.md:168-169` (TB/s). Time, then TFLOPS: `:491-493`.
    - Time against throughput inside one argument: `:526-535`, `:564-568`, `:669-670`, and the two
      panels of Figure 6, whose footer has to explain that up is bad in A and good in B.
    - Three words for one quantity: "throughput" (text), "dispatch rate" (Figure 6, its alt text and
      caption), "bandwidth".
    - "% longer" then "times longer" for the same measure on two GPUs: `:176-177`.
    - Prose says "X% more time" and "shorter"; Table 7 uses "+" and "−", "within", and unsigned
      "largest error" in one table; Figures 3, 5, 6 and 7 use negative percentages.
    - "8.5% less time" (`:567`) sits between two throughput statements.
    Fix: one convention, time, everywhere; convert the boost section and Figure 6B to "time per dispatch
    over the first 20 ms"; if throughput is kept anywhere, label it once and never in the same sentence.

20. **Sections whose point is not stated first.**
    - `README.md:103-105` (Part 1) opens with definitions, not with "a timer can include time the kernel
      did not run".
    - `README.md:247-251` ("A per-call flush adds work of its own") opens with "**Why:**" before any
      observation, then lists four unrelated cases in one bullet list.
    - `README.md:276-288` ("Neither cache extreme…") starts on the data cache and changes to the
      instruction cache in its second sentence without a signpost.
    - `README.md:163-165` opens with three definitions.
    - `README.md:356` ("Test whether the GPU has settled") opens with a definition of "cold" and "hot".
    - `README.md:584` ("Repeat comparisons on the same GPU") opens with the three-statistic sentence.
    Fix: first sentence of each section states the finding with its one number.

21. **Order and naming.**
    - The checks appear as K1, K5, K2/K3, K4, K7, K6, K8. Number them in reading order.
    - `README.md:378-382`: the MI450 settling paragraph comes after the Rule and the Check it supports.
    - `README.md:372-373`: "discard a warm-up long enough for your accuracy target" is not a rule a
      reader can apply; Table 6, 270 lines later, has the numbers.
    - "The top step is a choice" (`:76`, `:577`) is the ladder's metaphor from outline B; this version
      has no steps. A plain title such as "Choose what your benchmark should reproduce" would serve.
    - Part 3 has nine subsections and about 2,300 words, more than Parts 1 and 2 together.
    - Figure 1 is shown before Table 1 explains its row names.
    - "Try it" and "Limitations" are under "Summary"; a reader who lands on the Summary reads the
      Limitations last.

22. **Length: about 7,600 words against a corpus median of 2,870 (validator).** What could move to a
    table or be cut:
    - Cut to two sentences each: the instruction-cache subsection (`:276-291`), "Could a schedule use
      the boost?" (`:562-573`), the direction check (`:590-593`), "Check that the cap changed only the
      compute clock" (`:499-502`).
    - Cut: "The same applies to stand-in data" (`:495-497`, repeats `:406-408`), the "[NOT MEASURED]"
      paragraph, the unused "X% faster" definition, the Proton tip (move to a note under Table 1).
    - To a table: the Qwen3 paragraph (three rows: decode, prefill, GEMM alone; two columns: clock, share
      of time at the power limit); the tool effects at `:167-179` (tool, reported time, wall time, both
      GPUs); merge Tables 3 and 4 into one (kernel; at its own clock: time, % less; at the real kernel's
      clock: time, % less) and move the arithmetic to one worked line under it.
    - Table 6: two GPU columns that "measure different things" and must not be compared should not
      share a table; give MI450 its own line under it.

### Figures (owner's priority 2)

All seven PNG renders and the thumbnail were opened. Numbers on Figures 1, 3, 4, 6B, 7 and the MI450
curves of Figures 5 and 6 match their sources (see Checked).

23. **Across all figures.**
    - Numbering: Figure 5 (`README.md:365`) appears before Figure 4 (`:413`); this is the validator's
      warning. Renumber, and rename the files to match.
    - Minus signs: every negative number uses the ASCII hyphen ("-9.9%", "-12%", "-20%", "-4%", "-10%",
      "-9.0%"), from `percent()` and the f-strings in `make_redesign_figures.py`. The unused
      `zeros_estimates()` already replaces it with "−"; do that in one place for labels and ticks.
      Figure 7 also mixes "~50%" (ASCII tilde) with "≈0%".
    - Color has no fixed meaning: blue is "random normal" in Figure 4, MI355X in Figures 5 and 6, host
      and GPU lanes in Figure 2 and the spread bars in Figure 7A; rust is post-ReLU in Figure 4, MI450 in
      Figures 5 and 6, and "longer" in Figure 1; teal is used for Figures 3 and 7B with no stated meaning.
      The captions and footers call the rust color "orange". Style guide §8: "one colour per meaning held
      across every figure". Suggested: blue MI355X and rust MI450 only where both GPUs appear; one
      neutral dark color for single-series charts; a separate pair for input data.
    - Four layers of text per figure (kicker, title, deck, footer) plus the MyST caption, with
      duplication: Figure 2's footer and caption both say tracing changes the timings; Figure 6's footer
      and caption both describe the estimators. The 10.4 pt footers are about 12 px at a 750 px column and
      under 6 px on a phone. Move what the reader needs into the caption and delete the footers and the
      kickers ("MEASUREMENT / METHODS"), which carry no information.
    - Vocabulary differs from the text: "Timing protocols" (Figure 1 title) for "methods"; "workload"
      (Figure 3) for "kernel"; "dispatch rate" (Figure 6) for "throughput"; "Light kernel" and "Light
      neighbor" for one thing (Figure 7).
    - Text is exported as outlines (Matplotlib's default `svg.fonttype`), so it cannot be selected or
      searched; set `svg.fonttype: none` if the site's fonts allow.

24. **Figure 1 (methods).** Chart type: a shaded table is right for 28 values. Problems:
    - The eye lands on the blue "564% 37% 29% 6%" row, which matches the caption. Good. But the blue
      outline marks `do_bench_cudagraph` in all four columns and reads as "the winner", and shading by
      "longer than the shortest" makes the shortest the implied baseline. That works against "Neither,
      and both". The row the text compares everything with ("Graph + rotating buffers") is unmarked.
    - The top bin "50% or more" holds both +78% and +564%, so the 1 MiB column, the figure's point,
      shows five cells in two tints. The three tints (#fbe4d9, #f3cbb7, #e6a487) are close in lightness
      and hard to tell apart.
    - "Longest vs. shortest 564%" does not say "above"; "6.6×, 1.37×, 1.29×, 1.06×" would need no
      explanation and matches "3.4 times as long" in the opening.
    - Row labels differ from Table 1: "Event pair per kernel" / "Event pair around every kernel";
      "Event pair per loop" / "One event pair around a plain loop"; "Graph + rotating buffers" / "Graph
      replay over rotating copies (our reference)". Only three of the four tool names are monospace.
    - REDESIGNS.md says the colors "encode change from each kernel's median"; the script uses the
      shortest. Update the note.
    Fix: mark the shortest with a small neutral tag, label the reference row, use a continuous or
    five-step scale with a separate top color, state the unit in the column header, and consider a
    one-line strip per kernel (time relative to the shortest, log axis) under the table so the spread is
    seen, not read.

25. **Figure 2 (loop against graph).** Chart type: a two-lane timeline is right. Problems:
    - What the eye sees first is the long diagonal arrow in panel B and a 13 µs blank between the two
      graphs (88.0 to 100.9 µs in `figure_data.json`). The text says a replay adds 2.4 to 3.3 µs, so the
      figure appears to show graph replay idling too. Nothing on the figure says the gap is the trace's.
    - The kernels are 2.6 µs wide in panel A and 4.2 µs in panel B, so the same kernel looks 60% longer
      under graph replay. The caption's "appear at the trace's minimum duration" will not rescue a
      newcomer.
    - The caption leads with a detail ("The host queues a second graph while the first is running")
      instead of the point. The title ("A graph changes the launch pattern") does not state it either.
    - The point is not annotated: 12 kernels against 32 in the same 180 µs, and the GPU idle for most of
      panel A. The second graph's lighter blue is unexplained.
    Fix: annotate "GPU idle" on one gap in A and the kernel counts on both panels; add "trace overhead"
    on the gap in B; title it with the finding ("A plain loop leaves the GPU idle between kernels").
    The excerpt's times exist only in `figure_data.json`; I could not check them against the raw trace.

26. **Figure 3 (warm cache).** Three bars repeat the three numbers of the sentence above it and of
    the alt text; the figure adds no argument. Nearly half of the plate is title, deck and footer. It
    omits the skinny GEMM (Blocking 1), which is the case that would teach something (inputs larger than
    the cache: no change). The x axis has no label, and bars grow leftward from zero, which is correct
    but reads as "loss".
    Fix: either cut it and keep the sentence, or make it earn its place: paired absolute bars (rotating
    against one set, in µs) for four kernels including the skinny GEMM, with the memory traffic printed
    beside each pair.

27. **Figure 4 (held against default clock).** Bars from zero with values labeled: good. Problems:
    - The clock, which is the figure's subject, is not drawn; it is only in two bold sentences that
      float above the bars and duplicate the tick labels ("Same clock", "Default clocks").
    - The random-normal bar is the same run drawn twice, and it was not held, so the title "A held clock
      hides the difference" describes only one of the four bars.
    - The footer is the only place that says the cap was 1,680 MHz and reached 1,355 MHz, in jargon
      ("the slowest XCD's") with a straight apostrophe.
    - Blue and rust mean input data here and the two GPUs in the next two figures.
    Fix: three bars (random normal, default; post-ReLU, default; post-ReLU capped to random normal's
    clock), each with its clock printed at the bar's end, and a bracket "−21%" between the first two;
    or plot time against clock with the constant-cycles curve, which shows the identity directly.

28. **Figure 5 (warm-up from cold).** Problems:
    - The eye lands on the +40% spike and the −21% plateau in panel A, in the first 40 ms. The section
      around the figure is about 1% over seconds (`README.md:356-363`) and never mentions the first
      milliseconds; the caption says they are "different effects" without naming the first. The spike
      belongs to the boost section, where "349 against about 188 µs" (+86%, first replay) is quoted
      against this figure's +40% (bin mean of three runs).
    - The text says "MI450 settles sooner" (`:378`). The figure draws the slowest of four MI450 starts.
      In panel B MI450 is farther from zero than MI355X until about 5 s (−2.3% against −1.0% at 1 s);
      after that the curves are 0.1 to 0.25 points apart (−0.45% against −0.69% at 10 s, −0.29% against
      −0.39% at 20 s, −0.20% against −0.15% at 60 s; from `mi450_curves.json` and `figure_data.json`),
      which cannot be seen at the panel's scale. The figure does not show the claim.
    - The MI355X curve silently drops its first two points. The cached series has gaps between them
      (`figure_data.json`, `warmup.mean`: −0.8% at 1.9 ms, a gap, +4.4% at 2.7 ms, a gap, +33% at
      3.9 ms), and a line without markers does not draw isolated points, so the curve starts at +33%.
      The undrawn first point is the one replay below the late level that the boost section describes.
    - The panels are stacked but not aligned: A runs from 0.001 s and B from 0.1 s, so the same time is
      at different horizontal positions. Panel A has no x label, neither panel has a y label, and the
      first quarter of A (1 to 4 ms) is drawn empty.
    - Nothing marks the windows the text discusses (0.5 s + 2 s; 20 s + 5 s). Shading them would tie the
      figure to the rule.
    - "B  Detail · magnified time differences" does not state a point.
    Fix: one panel from 0.1 s with the measurement windows shaded and a mean with a band for both GPUs
    (or all four MI450 starts as thin lines); move the first 100 ms to the boost section. The MI355X
    series exists only in `figure_data.json`; I could not check it against the raw runs.

29. **Figure 6 (boost after a pause).** Problems:
    - Panel A is time (up is worse) and panel B is rate (up is better); see item 19. Both y axes are
      labeled with the quantity but show a change in percent.
    - Panel A draws three raw MI355X runs and a four-run mean for MI450: two kinds of line in one
      panel. "First replay" and its leader sit on the MI450 curve; "Shading: first 20 ms" is a legend
      written inside the data.
    - Panel B uses a boxed legend where every other figure labels directly. The MI450 marks are ranges
      over four test conditions but are drawn as error bars. The x axis runs to 1,000 ms though MI450
      stops at 20 ms and MI355X is flat after 50 ms; its ticks skip 200 and 500.
    - The text says the MI450 boost "lasts about 20 ms"; panel A shows it at −5% at 25 ms and still
      about −2% at 50 ms.
    - The title ("The boost can reverse after a pause") is ambiguous.
    Checked: panel B's MI355X points recompute from `mre/results/stop/power_limit/summary.md` (5 ms:
    −6.1%; 10 ms: −9.9%; 20 ms: −12.4%), panel A's three runs give −5.3 to −6.7% over 20 ms, and the
    MI450 ranges match `g12:mres/results/long/boost_short/summary.md` cell for cell.
    Fix: both panels in time; mean and band for both GPUs in A; direct labels in B; end the x axis at
    100 ms with a note that MI355X stays near +15% time beyond it.

30. **Figure 7 (repeatable against realistic).** Problems:
    - Panels A and B are both "% of time" on different scales (0 to 2.65 and −10 to 1.6), so the 2.2%
      bar is drawn longer than the −9.0% stem. The figure's message, that neighbors change the result
      more than another GPU and another GPU more than another process, is not visible.
    - "Light neighbor, 10% of time −4.8%" is not in the text, and the same kernel is called "Light
      kernel" one row up.
    - The source gives 95% intervals of ±1.1 to ±1.3 points for panel B (`neighbours/summary.md`); none
      is drawn or mentioned, on a quick-mode, one-process run.
    - The deck says "three ways to change the comparison" and does not name them. Blue in A and teal in
      B have no stated reason. Value labels in B float above the stems.
    - The figure follows the Qwen3 paragraph, which it does not show.
    Fix: one panel, one 0 to 10% scale, six rows from "another process" to "next to a light kernel",
    values at the bar ends, intervals where the source has them.

31. **Thumbnail.** It reads "What changes a kernel time?", not the post's title; "Timing boundary" is
    a term the post never uses; the bars-and-dots graphic means nothing; "DIAGNOSTIC FEATURE" is the
    redesign's internal label; the file name carries the variant letter (`kernel-timing-a-thumbnail.png`).
    At 38 KB the size is fine.
    Fix: use the post's title or the hook's four numbers, and a final file name.

## Polish

1. `README.md:432`: "0.8% more at 1,725 MHz" is 0.85% (300,996 ÷ 298,462); write 0.8 or 0.9
   consistently with the ledger's "+0.85%". Table 2's products do not reproduce from the rounded
   factors shown (221.5 × 1,348 = 298,600; 153.9 × 2,070 = 318,600); add "from unrounded values".
2. `README.md:491-493`: the 1,275 TFLOPS is at the fill-carrying kernel's clock (1,355 MHz) and the
   1,241 TFLOPS is the kernel without the fill (1,352 MHz); with the fill it is 1,232 TFLOPS. Both are
   97%; say which kernel.
3. `README.md:263-264`: "reduce it by 6.4% under `do_bench`, in each of three processes" reads as 6.4%
   in each; the processes gave 4.9 to 8.8% (ledger F7).
4. `README.md:340`: "less than 0.41%": the largest is 0.41% (`fills/summary.md`, ones); "at most".
5. `README.md:682`: "+18.6–18.7%" uses an en dash where the rest of the post writes "to".
6. `README.md:500-501`: the 1,389 and 1,727 MHz compare the full kernel uncapped with a stripped
   kernel under a 1,600 MHz cap (`g12:ablation_clock_mi450.md:137-142`); say so.
7. `README.md:779`: PyTorch 2.15.0 on MI450 is the ROCm 10.2 wheel (`torch 2.15.0+rocm10.2.0`) under
   ROCm 10.3.0; one clause avoids a question from a reader who checks.
8. Trademarks: "AMD Instinct™" is marked three times (`:55`, `:749`, `:775`) and "ROCm™" three times
   (`:753`, `:779`, `:786`); mark the first use only.
9. The HTML comments with ledger IDs (`<!-- H10 -->`, `<!-- Draft A, "hidden variables" … -->`) and the
   `redesign-a-` anchor prefixes are internal; strip them before the PR.
10. Repository links are to the default branch; pin a tag when the Try-it section is written.
11. `README.md:157-158`: K1's threshold is "within 10% of the back-to-back floor, 1.55 µs on MI355X"; a
    reader on another GPU has no floor to compare with. Add MI450's 1.24 µs or say how to find it.
12. `README.md:610`: K8 is the only check with no number; fine, but "both versions should share it"
    could say "and say which GPU in the report".
13. Key takeaways for Part 2 (`README.md:295`) is one 50-word bullet with three claims; split it.
14. The front-matter description says "mistakes"; the title and opening say "depends on". Pick one
    framing (see Should fix 5e).

## Checked

Numbers verified: about 300 of about 325, counted by claim (Figure 1's 28 cells, the seven tables and
the endnote pins included). Every derived value in the hook, Figure 1's spread row, Tables 2 to 4, the
TFLOPS, Table 7's "+246%" and cycle columns, and Figure 6B was recomputed.

Wrong, mislabeled or inconsistent (in the findings above): the skinny GEMM's 23 to 34% (Blocking 1);
the neighbor clocks (Blocking 2); 224 MiB (Blocking 3); the stale-operand range and its percentages,
219.6 and 214.1 (Blocking 4); the Summary's "4 to 37%" (Blocking 5); "256 MB" (Should fix 12); the
endnote [a] dates (Should fix 10); "minutes apart … within" (Should fix 9); the AMD SMI version
threshold (Should fix 2).

Not verified, and why:
- 1,526 to 2,103 MHz for the stale-operand kernel: per-block clocks are only in the raw firmware
  file (`strip_free_pm.npz`), not in `strip/summary.md` or `summary.json`. The 139.4 and 191.0 µs
  reproduce (139.3; 191.2 to 191.3) only from warm-up blocks of the raw replays.
- Power management firmware "04.86.18.00" (endnote [c]): not in any source file I found.
- "firmware metrics read every 250 µs" (endnote [c]): `checks/clock/summary.md` does not state the
  interval; the 1 ms `gpu_metrics` rate and the 12 `amd-smi` readings are consistent with it.
- "288 GB HBM3E each" (endnote [a]): not in the sources; it matches the public product specification.
- Figure 5's MI355X curve (the +40% peak and the band), Figure 6A's three MI355X runs, and Figure 2's
  trace excerpt: these exist only in the cached `figure_data.json`; the raw runs and traces are not
  tracked. Figure 6A's runs are consistent with the source's −6% over 20 ms.
- Whether AMD SMI before 26.5.0 is what paused the GPUs: the two source files disagree (Should fix 2).

Verified against the machine rather than a file: the CPU (2× AMD EPYC 9575F, `lscpu`), amdgpu
6.19.14 (`/sys/module/amdgpu/version`), and Triton `bbe38e5742` (`~/repos/triton`): default
benchmarker, flush size, the deprecation of `use_cuda_graph`, Proton's device-variable check.
`mi450_curves.json` is byte-identical to `g12:mres/results/blog_curves_mi450.json`.

Links: all eight URLs return 200; all ten internal anchors resolve. Commands executed: no (the Try-it
block is a placeholder; no GPU command or benchmark was run). Validator: 0 errors, 1 warning ("figure
numbers are not sequential: [1, 2, 3, 5, 4, 6, 7]"); it also reports about 7,609 words against a corpus
median of 2,870.

Legal: every performance claim needs clearance. Flag in particular the pre-release MI450 numbers and
product name, the 18% difference between the two MI355X driver and firmware sets (Should fix 1), and
statements about a third-party tool's results (`do_bench` "would select `.cg` for the wrong reason").
