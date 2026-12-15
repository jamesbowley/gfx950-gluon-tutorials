# Kernel timing: the three revised versions

`revised-a`, `revised-b` and `revised-c` are new versions of the three redesigns, written from the
independent reviews in `redesign-a/review.md`, `redesign-b/review.md` and `redesign-c/review.md`. The
redesigns and their figures are unchanged.

The revised drafts were then reviewed again in a fresh context (`revised-*/review.md`; all three
"Ready after fixes"). Each `revised-*/review-response.md` lists what was done about every item.

- [A · Three questions](revised-a/README.md): what did you time, where did the data come from, what
  clock did it run at.
  - [A · Figure-review draft](revised-a-figure-1/README.md): the opening figure focuses on three
    workloads, the cache figure compares buffer reuse under one timer, and the two clock comparisons
    share one AITER baseline. The 256×256-tiled small square GEMM is a below-limit example, not a
    tuning recommendation.
- [B · The ladder](revised-b/README.md): a naive loop becomes the reference harness in four fixes,
  each with its code and its measured effect on three kernels.
- [C · Field guide](revised-c/README.md): ten pitfalls, each with a symptom, what to do, a check, the
  reason and the measurements.

Edit `README.md` for publication; open `PREVIEW.md` in an editor's Markdown preview. To rebuild the
SVGs, the thumbnails and the previews from the checked-in result summaries (no GPU needed):

```bash
python docs/blog/drafts/kernel-timing/make_revised_figures.py             # every draft's images/
python docs/blog/drafts/kernel-timing/make_revised_figures.py --draft a   # revised-a only
python docs/blog/drafts/kernel-timing/make_revised_figures.py --draft a-figure-1  # figure-review draft
python docs/blog/drafts/kernel-timing/make_revised_figures.py --all DIR   # every figure as SVG and PNG
```

## What changed from the redesigns

**Easier to follow**

- The first screen answers its own question (what each Triton function does), then gives the roadmap,
  the audience, the five kernels in one table and the words the post relies on.
- Every section states its point first, then *what we saw*, *why*, a *rule* and a *check*, in that order.
- One sign convention: "reports X% less time than Y". The boost section and its figure are in time
  throughout; the throughput results of the ledger are converted (see the table below).
- Numbers that readers compare moved into tables: the profilers, the pause lengths, the three inputs,
  the stripped kernels, the model's clocks, the ladder with its range at every step.
- Mechanisms are explained in plain steps (why a writing flush is charged to the timed kernel, why a
  power-bound GEMM gains from cached inputs, why a pause raises the clock), and what is not known is
  said to be not known.
- Code: the reference harness (graph replay over rotating copies, one event pair) is shown in all
  three, condensed from `mre/timing_common/graph_time.py`; B has a listing at every step.
- The checks are named, not numbered K1 to K8, and collected in one table with their pass marks.
- All three versions now give the same advice. B and C have the "kernel you will run / kernel you
  won't run" treatment, the slowest-die clock and endnote [c], which only A had.

**Figures**

One visual system (`make_revised_figures.py`): the title states the finding, the subtitle says what
is plotted, a footnote says how it was measured; Inter typeface on white; values labelled on the
marks; bars from zero; U+2212 minus signs. Colors mean one thing each: blue is MI355X and orange is
MI450 wherever both appear; teal is "reports less time than the baseline" and rose "reports more".

| Figure | In | What is new |
|---|---|---|
| `methods-hero` | A | four spreads above an aligned timing matrix; blue draws attention to the 1 MiB read |
| `methods` | C | bars per kernel from zero replace the shaded table; the opening's two functions are dark and the reference is outlined |
| `loop-vs-graph` | A, B, C | idle gaps labelled, kernels counted, the queued second graph marked |
| `cache-state` | A, B, C | new: one set of buffers, the three flush variants and the `.cg` reversal on one axis |
| `clock-and-inputs` | A | new: three inputs at default and capped clocks on the equal-work curve |
| `clock-and-zeros` | B, C | redrawn on the slowest die's clock, with one curve, direct labels and one run per cap |
| `stripped-kernel` | A, B, C | new: the stripped kernels at their own clock and at the real kernel's |
| `warmup-from-cold` | A, B, C | two panels side by side on one time axis (the first 0.1 s, then a scale ten times finer), the first replays drawn, two measurement windows shaded |
| `boost-after-pause` | A, B, C | both panels in time; both GPUs as binned means; the 5 ms pause marked |
| `repeatable-vs-realistic` | A, B, C | one axis for all six rows, with sample sizes and 95% intervals |
| `ladder` | B | one shared scale with an explicit break; values in a column; steps named as in the text |
| `effects-by-kernel` | C | new: the effect matrix as a figure (the ledger's "recap figure") |

A uses a linked sentence for the three-question roadmap in place of the former equation diagram.
Figures 4 and 5 in the figure-review draft use the
[December 11 AITER rerun](../../../../projects/benchmarking/mre/results/blog/clock_figures_aiter_dec11/summary.md).
Both use the same uncapped random-normal GEMM measurement. Their final rows scale the capped
measurements to that baseline's achieved clock; nominal TFLOPS for the stripped kernel uses the
full GEMM's operation count. The earlier clock and ablation figures remain in the other drafts.

## Numbers that differ from `outlines/claims_inventory.md`

The reviews found numbers that were wrong, superseded, or not reproducible from their cited source.
The revised drafts use the values below. Paths are under `projects/benchmarking/`.

| Claim in the revised drafts | Ledger row and its value | Source of the new value |
|---|---|---|
| One timer around a plain loop reports 8.93 µs for the 1 MiB read; the kernel runs for 2.65 µs; the reference reports 2.23 µs; +300% | T1: 9.4, 2.95, 2.72 µs; +246% (a November run) | `mre/results/blog/tools/summary.md`, full mode, the runs of the methods figure |
| `do_bench` and `do_bench_cudagraph` against the reference: +196% / −14%, +23% / −10%, +21% / −7%, −1.3% / −5.3% | H10 note (same values; −6.6% for the skinny GEMM) | same |
| An event pair per kernel reports 12.52 µs for the 64 MiB read, one pair around the loop 10.57 µs | not in the ledger | same |
| The skinny GEMM of the post reports the same time on one set of buffers, within 0.3%; 23 to 34% less is for K = 256 to 2,048 | R1a: "a skinny GEMM is 23 to 34% faster" | `cache_rotating_buffers.md:484-488`; tools summary (199.88, 199.94 against 200.37 µs) |
| Power-bound GEMM on one set: same cycles within 0.2%, memory power 113 to 56 W, clock 1,609 to 1,695 MHz (slowest die) | R1: 1,681 to 1,718 MHz (mean clock) | `mre/results/blog/warm/summary.json` (`clk_slowest_mhz`, `hbm_w`) |
| The first 256 MiB of reads after filling run for 1.5 to 1.9 times as long | R4: "224 to 256 MiB" (224 is MI350X) | `cache_rotating_buffers.md:823-826`; `updates/progress_update.md:102` |
| The flush was replaced by a 512 MiB read | F1a: "a read flush" | `mre/blog_dobench.py:9` |
| Zeros: 1,589 to 2,182 MHz, 9.5% more cycles | I1: 1,666 to 2,227 MHz, 6.5% (mean clock) | `mre/results/blog/fills/summary.json` (`clk_slowest_mhz`, `cycles_slowest`); ledger C7 |
| A 1,670 MHz cap: the power-bound GEMM runs at 1,345 MHz; the GEMM below the limit +33 to +35%; the 64 MiB read +6% | L1: "about 1,390 MHz" (mean clock); "+15 to +60% over the caps" | `mre/results/blog/lock/summary.json` |
| 58% of the peak at the maximum clock, 88% at the clock it ran at | Q1: 83.7% (mean clock), 87.9% (slowest die) | `mres/results/roofline_clock/summary.md` |
| Stripped kernel at the real kernel's clock: 215.5 µs and 214.0 µs, 3.4% less for both | C9: 215.6 µs (3.3%) and 214.1 µs (3.4%), computed from rounded values | `mre/results/blog/strip/summary.json`, `matched[].at_ref_clock_us` (215.543, 214.003) |
| Stale operands at the default clock: 155.3 to 190.5 µs, 14 to 30% less | C9: 139.4 to 191.0 µs, 14 to 37%, at 1,526 to 2,103 MHz | per-block means of the four measured rounds in `strip/strip_free_replays.npz` (190.5, 181.0, 190.5, 155.3); 139.3 and 191.3 occur only in warm-up blocks; the clocks could not be checked |
| The real kernel with the fill reports 1,232 TFLOPS | C9 text: 1,241 TFLOPS (the kernel without the fill) | 2·4096·4096·8192 ÷ 223.03 µs |
| Bursts after a gap: 5.6 to 8.2% and 3.1 to 4.4% less time | G11: "5.5 to 8%", "3 to 4.5%" | `mre/results/blog/gemmgap/summary.md`, `gemmgap_gpu95/summary.md` |
| A per-call timer with host gaps: 5.6% less to 15.6% more | G1: "−1.8 to +15.6%" (first and last gap, not the range) | `mre/results/blog/neighbours/summary.md` |
| Next to another power-bound GEMM: +0.1%, 95% interval ±1.1 points; no clocks quoted for the neighbor runs | N1: "+0.1%", "clock 1,694 to 2,163 MHz" (the block's clock, not the GEMM's) | `mre/results/blog/neighbours/summary.json` (`us_vs_base_ci`) |
| The GEMM alone runs at 1,620 to 1,750 MHz | M1: "about 1,660 to 1,750 MHz" | `mre/results/blog/parts/summary.md` |
| Same memory, measured again in the same run: standard deviation 0.08 to 0.09% | A1: "re-measured minutes apart: within" | `cache_rotating_buffers.md:97-110` |
| Counter collection: the whole run is 1.29 to 1.54 times as long (GEMM below the limit) and 4.6 to 7.6 times as long (64 MiB read) | not in the ledger | `mre/results/blog/profiler/summary.md`, "event us" |
| Thread trace on MI450: the tool's time is 1.5% less and the whole run 0.9% longer | P2: "+0.92%" (the whole run, read as the tool's time in the first revision) | `g12:mres/results/sessions/report.md:258-267` (116.718, 119.622 against 118.529 µs) |
| Under a 1,680 MHz cap the real kernel reached 1,274 MHz and reported 5.3% more time | not in the ledger | `mre/results/blog/strip/summary.json` (`strip_sclk1680`, `v9_full`: 233.24 against 221.55 µs) |
| Under one cap, zeros still report 10 to 14% less time than random normal (0 to 4% under the 1,700 MHz cap) | L1b | `mre/results/blog/lock/summary.md` |
| A 0.5 s warm-up and 2 s measurement from cold reports 1.15% less on average for the power-bound GEMM | S1 gives only the largest difference | `mres/results/quick_vs_repeatable/summary.md` (mean / worst) |
| The peak: 58% × 2,400 ÷ 1,583 MHz = 88% | Q1 | `mres/results/roofline_clock/summary.md` |
| `amd-smi metric` did not disturb work with amdgpu 6.19.14; it did with amdgpu 6.16.6 | O1, K4: attributed to the AMD SMI version | `mre/results/blog/checks/summary.md:133` shows AMD SMI 26.5.0 on 9 Dec with the old driver |
| Endnote [a]: November 20 to December 9; rocprofv3 1.3.2; AITER `6350d6f0ca` | the redesigns: December 7 to 9 | git dates of the cited sources; `environment.txt`; `DECISIONS.md` |

**Converted from throughput to time** (time = 1 ÷ (1 + rate change) − 1), so that the boost section
uses one unit:

| Ledger (throughput over the next 20 ms) | In the drafts (time per kernel) |
|---|---|
| G2, MI355X, 1 / 5 / 20 ms pause: +0.8% / −6.1% / −12.4% | 0.8% less / 6.5% more / 14% more |
| G4, MI450, 1 / 5 / 20 ms pause: +0.5 to +2.7% / +6.1 to +6.6% / +18.1 to +19.2% | 0.5 to 2.6% less / about 6% less / 15 to 16% less |
| G8, MI355X, after a light load: −11.7% over the next 5 ms | 13% more |

## Open items for the authors

Carried over from the redesigns: author names, the date, the MI450 product name and CPU, the Try-it
commands (they need the upgraded tutorial benchmarks), public examples for B's step 0, and legal
review of every performance claim. New, from the reviews:

1. **The stale-operand range.** Confirm that the measured rounds (155 to 190 µs) are what should be
   quoted, and add a per-predecessor table to `strip/summary.md`.
2. **Which AMD SMI ran on 9 December.** The ledger says 26.2.0 and the captured output says 26.5.0;
   the drafts attribute the pause to the driver version and say what was tested.
3. **The memory explanation** for the 6.8% more cycles at 2,070 MHz is still "likely"; a thread trace
   would confirm it. The "a stripped kernel could also run at a lower clock" paragraph was cut as
   unmeasured.
4. **`DECISIONS.md`** still says the MI450 writing-flush result is dropped; the ledger (F5) and the
   drafts include it. The section title "The top step is a choice" is kept in B only; A and C use
   "Repeatable or representative: choose what to reproduce" for the same section.
5. **Hardware words.** The drafts say "compute die" (for the eight clocks of `amd-smi`), "cache", and
   "a second clock that memory access depends on", and avoid XCD, L2, LDS and fabric clock.
6. **Length.** About 6,400 to 6,700 words of prose each, plus tables. If a version has to be shorter,
   the first candidates are the ranking check under "The reference repeats", the cold-start and
   per-call-timer paragraphs of the boost section, and the MI450 paragraphs of the warm-up and
   stripped-kernel sections.
7. **The skinny GEMM under `do_bench_cudagraph`** reports 7% less time than the reference, and a
   plain loop on one set of buffers reports the same time within 0.3%. The drafts say the 7% is not
   explained.
8. **Endnote details the reviews could not verify:** the AITER commit of each run (the drafts give
   `2273f00f72` for November and `6350d6f0ca` for December), the power-management firmware version
   of [c], "288 GB HBM3E", and the first dates of [a] and [b].
9. **Tuned skinny GEMM for Figures 1 and 3.** Consider a representative `64×N×K` shape and select the
   best measured configuration from the AITER kernels that support it. Use the same shape and kernel
   in both figures. Rerun the seven timing methods and the reused-vs-rotating graph comparison; do
   not carry over percentages from the diagnostic `64×256` tile. For `64×65536×8192`, the `64×128`
   tile was the fastest in the [saved tile sweep](../../../../projects/benchmarking/mre/results/stop/tune/summary.md)
   and is a starting candidate, not a result for a new shape or harness.
