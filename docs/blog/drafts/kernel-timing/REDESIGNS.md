# Kernel timing: three editorial redesigns

These are alternate presentations of the same benchmark study. The original `draft-a`, `draft-b`,
and `draft-c` are unchanged. Each redesign has a MyST source, a plain-Markdown preview, and its own
publication images and thumbnail.

- [A · Diagnostic feature](redesign-a/README.md): start with seven tools reporting different times,
  then investigate what the timer counted, where the data came from, and what clock the GPU reached.
- [B · Benchmarking ladder](redesign-b/README.md): build a harness one change at a time. Follow three
  workloads against the measured Step 4 reference; Step 5 verifies repeatability.
- [C · Troubleshooting field guide](redesign-c/README.md): use the symptom map and jump links to find
  a check, then read the measured evidence behind it.

To regenerate the SVGs, PNG thumbnails, and `PREVIEW.md` files, run this from the repository root
with NumPy and Matplotlib installed:

```bash
python docs/blog/drafts/kernel-timing/make_redesign_figures.py
```

Open `PREVIEW.md` in your editor’s Markdown preview. Edit `README.md` for publication.

## Figure provenance

The [claims inventory](outlines/claims_inventory.md) remains the shared ledger for the three
versions. The redesign does not require new GPU runs or change the data:

- **Methods (H10):** draw absolute µs from `tools/summary.json`, full mode. The cell colors
  encode change from each kernel's median; the spread row is `100 × (max / min − 1)`.
  This is separate from the H7 opening comparison.
- **Ladder (LD0–LD5):** draw `ladder/summary.json`'s change from settled time. Show distinct, labeled
  scales so the 1 MiB read's launch overhead does not obscure the other workloads. Steps 0–4 are
  cumulative protocols; Step 5 summarizes the same Step 4 trials, then uses separate allocation
  and device experiments to show what to keep fixed when comparing versions.
- **Host versus GPU (T1, T2):** redraw the measured system trace excerpts in `figure_data.json`
  on a common time axis. The trace is evidence for the launch pattern, not the untraced durations.
- **Cache and clock (R1, I1, L1, L1b):** use the `warm`, `fills`, and `lock` summaries. The clock
  guides use the uncapped cycle counts for random normal inputs and zeros, divided by clock.
- **Cold start and pause (S1–S5, G2, G4–G6):** use the cached MI355X series and the MI450 curves in
  `mi450_curves.json`, a copy of gfx12-gluon-tutorials `mres/results/blog_curves_mi450.json`
  (commit `68ca38f`). The warm-up plot draws the MI450 stage 1 cold run of the power-bound GEMM, the
  slowest of four to settle, against its own last minute. The pause plot draws the MI450 mean of four
  runs after a 5 ms GPU pause in 1 ms bins, and ranges across four MI450 pause conditions (ratios of
  replay medians, `mres/results/long/boost_short/summary.md`) from 0.2 to 20 ms. It estimates the
  MI355X rate from two time bins.
- **Repeatability and neighbors (RP1, X1, N1):** `parts` supplies the average of eight within-GPU
  ranges and the range from a separate one-process-per-GPU run. `neighbours` supplies signed
  time changes against the no-neighbor run. The two comparisons use separate panels.
- **Triage:** a navigation diagram, not a result or a substitute for the checks.

The MI450 verifications that were outstanding (M450-1 to M450-7 in the claims inventory) are now
written into the redesigns from the 10 December MI450 runs. The source drafts' publication
metadata, public reproduction commands, the MI450 product name and CPU, and legal review still need
to be finalized before submission.

## Review

The independent review led to four data-presentation fixes: the ladder names its bundled
protocol changes and reuses the Step 4 trials for repeatability; the pause plot identifies the
two rate estimators and the MI450 condition ranges; the cold-start callout names the separate
hot reference; and the repeatability panel names the populations behind both ranges. Each
variant now uses distinct explicit MyST targets. The ROCm validator and a combined MyST build
passed for all three variants. No GPU measurements were rerun.
