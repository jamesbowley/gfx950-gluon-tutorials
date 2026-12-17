# Edit notes: revised-a-v2

Copied from `revised-a-figure-1/README.md` (December 17). Body prose cut from about 10,300 to about
7,400 words (tables included); endnotes from about 3,600 to 3,100. Validator: 0 errors, 0 warnings.

## Numbers corrected to match the figures

The figures for Figure 1 (power-bound GEMM column), Figure 3 and Figure 9 were redrawn from
December 15 BF16 reruns, but the text still quoted the earlier FP16 runs.

| Where | Was | Now | Source |
|---|---|---|---|
| Opening: `do_bench` vs `do_bench_cudagraph`, GEMM | 8% more | 10% more (189.36 / 172.70 µs) | Figure 1, `naive10_bf16` |
| Figure 1 alt text: power-bound spread | 8% | 10% | Figure 1 |
| Table 6 (was 11): power-bound `do_bench` / `do_bench_cudagraph` vs reference | 7.8% more / within 0.1% | 9% more / 1% less | Figure 1 |
| Figure 3 alt text | 467 µs, 383 µs gaps, 132 µs | 531 µs, 445 µs gaps, 130 µs | `timeline_bf16.csv` |
| Endnote [c], Figure 3 panel C | FP16 GEMM | BF16 GEMM (as the figure says) | figure label |
| Part 1 loop example | 8.93 µs vs 2.65 µs (a different run) | 8.46 µs vs 2.12 µs | Figure 1 |
| Figure 9 text, alt, caption, Summary | 1:1 −2.0% / +24.1%; 1:26 −4.5% / +1.5%; 52%; 1,305 W, 2,076 MHz; solo 1,654 MHz | 1:1 −1.0% / +20.2%; 1:26 −5.7% / +1.0%; 53%; 1,325 W, 2,147 MHz; solo 1,733 MHz | `interleave_bf16_dec15` |
| Figure 9 repeat | +26.6% / +1.8% | +19.0% / +1.2% | `interleave_bf16_dec15_repeat` |
| Endnote [d], launch counts | December 12 FP16 protocol and warm-ups | December 15 BF16 run (189 s, 72 s warm-ups; control −0.09%) | summaries |
| Summary: pause effect on GLM-5 | "Pauses ... 0.5% or less" | "A 5 ms pause ..." (20 ms pause gave +1.1%) | Table 6 of the original |
| Table 1: power-bound GEMM time | 185 to 187 µs | about 175 µs (BF16), 185 µs (FP16) | Figures 1, 4 |

`claims.md` here is a copy of the old ledger and still holds the FP16 values above; it needs updating
before review.

## Structural changes

- The opening now does the four first-screen jobs before any figure: the hook, the main message in
  bold, the three questions as a numbered roadmap, and the audience.
- New H2 "Seven ways to time one kernel" holds Figures 1–2, the recommendation (as a bulleted list
  with links to the part that justifies each item) and the kernels and terms.
- The recommendation and Part 3 now give the same warm-up advice: two windows for a reference number,
  25 s + 5 s when the starting state is unknown. The original said only 25 s + 5 s at the top.
- The boost section now goes "what we saw → why → rule → check"; it had the rule before the why.

## Removed or condensed

- Code: the PyTorch listing (replaced by one sentence) and two `text` formula blocks (one inline
  formula kept).
- Tables duplicating figures: Table 4 (Figure 5), Table 5 (Figure 6), Table 6 (Figure 8B).
- Tables condensed to a sentence: Table 7 (allocation and GPU spread), Table 8 (Qwen3 run).
- Table 12 (effects by kernel type): a recap of numbers already in the body, many cells "n/m".
- Experimental detail moved to or kept only in the endnotes: per-run GPUs, warm-up seconds, CIs,
  graph sizes, launcher pre-binding, below-limit pair statistics, remaining-traffic split.
- Removed: AITER harness comparison, `.cg`-style secondary statistics (process ranges), MI455X clock
  numbers after the pause, the wider-skinny-GEMM detail (kept as one sentence), the 349 µs cold-start
  example, the per-call-timer-with-gaps range, and the `do_bench_proton` environment-variable detail.
- Removed the claim that "Part 3 shows" a flush can heat the GPU and change the next kernel's clock:
  Part 3 never showed it.
- Removed all repo-relative links into `projects/benchmarking/...` (body and endnote [d]); they won't
  resolve on rocm.blogs.amd.com.
- Removed the internal claim-ID comments (`<!-- H10 -->` etc.).

## Naming

The 4096×4096×8192 BF16 GEMM is "the power-bound GEMM" everywhere: text, alt text, captions,
endnotes, and the labels of Figures 3, 7 and 8 and the recovery plot (`make_revised_figures.py`,
re-rendered into `images/` here; `revised-a-figure-1/images` was not regenerated).

## Fixes after the independent review (`review.md`)

- Figure 9: the order sentence now gives both partners (read +12%, GLM-5 skinny GEMM penalty 17% → 4%);
  the Summary says "when alternated one launch at a time"; the "Why the mix matters" prose no longer
  repeats Figure 9's watts and MHz.
- Figure 4: the leftover traffic is "the output being written back" (about 80% of the output for the
  power-bound GEMM), and the power-bound GEMM's 3.3% is explained through the clock (HBM power
  117 → 58 W, slowest-die clock +2.5%, cycles −0.9%; `figure3_bf16_dec15/gpu5`). Figure footer updated.
- Figure 5: the table shows each time's achieved clock, and the footer and text say a cap is a ceiling.
- Figures 7–8: "the same two BF16 GEMM shapes, each with an optimized implementation for that GPU".
- 4.2 µs trace floor scoped to graphs (Figure 3B), with Figure 1's plain loop as the exception.
- Naming: "GLM-5 skinny GEMM" everywhere (text, Figures 1 and 2); "our recommended method" in text to
  match the figures; AITER and FlyDSL introduced; v8 and v9 removed from the endnotes.
- Cuts: the counter-collection table became one sentence (tables renumbered 3–5); the driver note
  moved to endnote [c]; the two-window protocol moved to endnote [a]; the wider-skinny-GEMM aside and
  its endnote text removed; endnote [b]'s clock-cap paragraph trimmed; the 58% / 88% ceiling moved to
  the clock introduction.
- Declined: Table 5's 64% (the unrounded value is 64.4994%); collapsing Table 5 into two sentences.
- Deferred until the BF16 reruns: the FP16 eight-GPU spread and warm-up accuracy numbers.

## December 17, after the author's review

Backup of the pre-edit README, preview, images and figure script: `.bak-20261217/`.

- Naming: "GLM-5 decode GEMM" everywhere (text and the labels of Figures 1, 2, 4, 7, 8, 9 and the
  recovery plot); "skinny" removed, including "large-input GEMM". M = 64 is in the decode range of
  AITER's `glm5_bf16_tuned_gemm.csv` (M = 1–256, plus one prefill row at 16384).
- Recommendation: fixed 25 s warm-up + 5 s measurement (what Figures 1 and 2 used) and the 256 MiB
  read after filling the copies; "two windows" is now a check, not a stopping rule (Part 3 rule and
  check, key takeaways, Table 3, Summary, Try it). The method is named before Figure 1, and the
  captions, alt text and Figure 2 row say "our recommended method".
- Table 1: only the four figure kernels; FP16 time removed; 1 MiB read is "overhead-bound" (empty
  kernel 1.55 µs of 2.26 µs). The below-limit and large-input GEMMs are defined where they first
  appear. A sentence names the MI455X implementations; Figure 7 no longer calls them "optimized".
- Intro: the power-bound GEMM is the final kernel of the Gluon GEMM post, as ported to AITER (linked).
  FlyDSL linked.
- Small fixes: graph replay says why (removes the host's cost per launch); "from a previous launch";
  Figure 2 text names the two flushing helpers and drops "so check both before you quote a speedup";
  Figure 1 footer drops the data-type line; Figure 2 footer says 3.1%.
- Endnotes cut from about 3,100 to 1,500 words. The full text is in `endnotes-full.md` (not for
  publication). Dropped from the post: per-figure PCI addresses, launch counts, graph sizes, the
  Figure 5 confidence intervals and cap list, Figure 7/8 binning, and the equal-count repeat.
- Figure script: `--draft a-v2` now works (same variants as `a-figure-1`); `make_preview.py` converts
  `\(…\)` math to `$…$`. The label renames also apply to `a-figure-1` if it is re-rendered.

## December 17, the BF16 reruns

Every MI355X GEMM claim that cited [a] now uses the December 17 BF16 reruns and cites a new endnote
[e]. Those runs used the driver of [c] but the earlier GPU firmware (04.86.11.02, VBIOS build
`00167319`), after a December 16 reboot, so they are not under [c]. Values, sources and the old FP16
numbers are in `claims.md` (new section) and `BF16_RUN_RESULTS.md`; the full protocol is appended to
`endnotes-full.md`. Validator: 0 errors, 1 warning (the unreferenced `bf16-pauses.svg`, as before).

- Changed in the text: profiler (4.8 to 5.2% faster; 42 to 86 µs idle; below-limit within 0.3%), the
  large-input GEMM on one set (now 1.2% *more*, from `do_bench` without a flush), allocation (1.06%,
  0.13%), flush (21% / 0.9% / 1.2%), `.cg` (+2.2% / about −14%), ceiling (62% / 87%), clock check
  (up to 24% high), zeros (13%, 1.9%, 0.13%, 2,202 vs 1,726 MHz), `trig_float` (1.25% less), warm-up
  (300 s runs; 25 s + 5 s within 0.60%), bursts (3 to 4% after 0.1 to 1 ms, none after 5 or 20 ms),
  eight GPUs (4.2% with either method), Table 3, Table 5's large-input row (14% more, within 0.1%;
  the unexplained 7% is gone in fresh processes and moved to endnote [e] as a warmed-up result),
  Summary (21% → [e]; zeros 13%), Limitations ("Three software sets").
- The flush section now says 21% is warmed up and 14% is one call in a fresh process (Table 5), so
  the two numbers for the same kernel don't look contradictory.
- Endnote [a] keeps only non-GEMM results (reads, empty kernel, 16 MiB read, Qwen3 run); its FP16
  GEMM kernels, FP16 peak, warm-up protocol and the 0.02% power-bound repeatability moved out or were
  dropped. Endnote [c]'s clock-accuracy protocol moved to [e]; its `amd-smi` disturbance sentence stays.
- The 33 s window in the two-window check is kept: the BF16 cycle's dominant period is 34 s at the
  resolution of a 240 s window, and the FP16 runs give the same 34 s with that method.

## December 17, BF16 check and second author pass

- FP16 check: no FP16 result left in the text or figures (every figure loads BF16 data; the reads are
  FP32). Endnote [e]'s peak sentence no longer mentions FP16.
- Bursts: now paired with Figure 8B's 1 ms pause (sustained +1.3% against bursts 3 to 4% less), so the
  "boost versus dip" sentence rests on a gap where both exist.
- Large-input GEMM on one set: the evidence is now Table 5's `do_bench_cudagraph` (within 0.1%, fresh
  processes) instead of no-flush `do_bench` (+1.2%, which also includes per-call timing).
- Opening: "two of Triton's timing functions"; Summary: "the two Triton timers from the opening".
- The sentence introducing "our recommended method" above Figure 1 removed; the figure and the
  recommendation block after it define it.
- The GLM-5 direct-launch note moved from endnote [c] to Part 1, next to the 57 µs launcher result.
- Table 1: a clock column (slowest die, Figure 1's recommended-method runs: 2,390, 2,288, 2,379 and
  1,728 MHz; `naive10` and `naive10_bf16`, `clk_slowest_mhz`).
- The recommendation's "not the true time" now cites [c] (Figure 1), not [a].

## Still open

- **33 s or 34 s.** The text says the clock swings about every 33 s and the check asks for windows of
  at least 33 s, but the BF16 runs give 34 s (240 s window resolution). The 0.27% two-window result
  used 33 s windows.

- **Bursts against Figure 8.** Figure 8 ([c] firmware) shows the power-bound GEMM 3.2% faster in the
  first millisecond after a 5 ms pause; the [e] bursts after 5 ms took no less time. The Limitations
  bullet notes that firmware can change power-limited behavior, but the text doesn't tie the two
  together. Rerunning the bursts on 04.86.18.00 would settle it. The FP16 bursts (3 to 8%,
  `gemmgap`, December 9) were on 04.86.11.02 too, so the FP16 → BF16 change in the bursts is the data
  type, not the firmware.
- **Firmware.** Figure 8 stays as it is (December 15, 04.86.18.00). See "Firmware" below before any
  rerun.

## Firmware: check before rerunning anything on MI355X

The MI355X node's GPU firmware has changed twice under this post, and power-limited results move with it
(for example, the FP16 spread across eight GPUs was 2.2% on 04.86.11.02 and 4.7% on 04.86.18.00).

| Power management firmware | VBIOS | When | Results in the post |
|---|---|---|---|
| 04.86.11.02 (`0x04560b02`) | `113-M355-01-1K1-010C`, build `00167319` | to about December 9, and from the December 16 reboot | endnote [e] (all December 17 supporting GEMM results); endnote [a] ran on it too, with the older driver |
| 04.86.18.00 (`0x04561200`) | `113-M355-01-1K1-040C`, build `00193069` | December 10 to 16 | every figure: endnotes [c] and [d] |

**Check the current version** (no GPU context is opened, so it doesn't disturb running work), from
`projects/benchmarking/mre/`:

```bash
python3 -c "
from timing_common import pm_sampler as pm
for b in ['05','15','65','75','85','95','e5','f5']:
    v = pm.HEADER.unpack_from(open(f'/sys/bus/pci/devices/0000:{b}:00.0/pm_metrics','rb').read(pm.READ_BYTES))[3]
    print(b, '%02x.%02d.%02d.%02d' % (v >> 24, (v >> 16) & 255, (v >> 8) & 255, v & 255))"
cat /sys/bus/pci/devices/0000:95:00.0/vbios_version
```

Every run also records it: `pmfw_version` in each `_pm.npz`, and `gpu.vbios` in each run JSON.

**If it changes:**

- **Back to 04.86.18.00:** rerun the [e] jobs with `results/blog/logs/chain_bf16_rerun.sh` (from
  `mre/`; it refuses to start unless all three lane GPUs report 04.86.18.00). Use a new results suffix:
  delete or rename `results/blog/logs/bf16_rerun/` (its `date.txt` and `.done` files), or the chain skips
  finished steps. Add the burst job first if time is short: it settles the burst-versus-Figure 8 question
  above. Then fold [e] into [c] and drop the "Three software sets" caveat in Limitations.
- **To a third version:** neither the figures nor [e] match it. Don't mix its results into the post
  without a new endnote. Run the preflight (`blog_bf16_preflight.py`) and one figure job (for example
  Figure 8's pause runs, `blog_bf16_timing.py gap`) to see how far it moves the numbers before deciding
  what to rerun.
- **Either way:** don't overwrite existing results; write to new directories, as the run plan says.

- `images/bf16-pauses.svg` is written by the script but not referenced (validator warning).
- `claims.md` still uses the old names ("GLM-5 skinny GEMM", "large-input skinny GEMM") and the
  two-window recommendation.
- Once the BF16 reruns land on the updated driver, endnotes [a], [c] and [d] can merge into one
  MI355X endnote, and the below-limit and large-input GEMMs could be replaced by the GLM-5 decode GEMM
  and a model shape larger than the cache (for example GLM-5 64×38720×6144).

- (Resolved by the December 17 reruns above; kept for the record.) BF16 status (checked December 17):
  every figure is BF16, and the MI455X supporting jobs 0–8 are
  BF16. The MI355X supporting results cited to [a] were not rerun (the December 15 BF16 chain covered
  only the figures). Still FP16: Table 3; zero inputs (20%, 2,182 vs 1,589 MHz, 3.1%, 0.41%,
  `trig_float` 0.83%); the flush (21% / 0.9% / 0.5%) and Table 6's large-input row; the `.cg`
  reversal; the 58% / 88% ceiling; warm-up drift, the 33 s cycle, the 0.34% and 0.87% window
  accuracy and Table 4's last column; short bursts; the eight-GPU spread and allocation spread; the
  clock-reading accuracy check. The run plan is in `BF16_RUN_PLAN.md`; the Qwen3 comparison
  already uses BF16 data from Figure 1's reference runs. Non-GEMM [a] results (empty
  kernel, launch cost, trace floor, cache size, first-read penalty, driver pause, idle share) don't
  depend on the data type.
- The supporting launch-ratio figure (`figure-9-interleave-counts.svg`) is removed from this version;
  the equal-count result stays as one sentence with its numbers in endnote [d]. In that sweep the
  partner's change is not monotonic in the ratio: the skinny GEMM is +15.3% at 3:1, +7.4% at 2:1,
  +20.2% at 1:1 and +2.6% at 1:2; the read is +23.9%, +4.4%, +0.7% and +10.7%. Figure 9 shows only
  1:1 and 1:26 (1:16), so it reads as a smooth trend for the partner. The power-bound GEMM's side is
  monotonic.
- Try-it section is still a placeholder; date and authors are placeholders.
- These edits are mine, so they need a fresh-context review (the reviewer skill) after your pass.
