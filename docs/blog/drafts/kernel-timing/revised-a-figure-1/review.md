# Review: What Your Kernel Time Depends On — BF16 Figures 6–7 and Table 6

**Verdict:** Ready after fixes — the measured results reproduce, but one Figure 6 label points to the wrong series.

**Strengths to keep:**
- All 12 Table 6 entries match the per-trial ratios, including the 64- and 96-launch skinny sweeps. The 5 ms results agree across the figure, alt text and Summary.
- The endnotes disclose the MI355X replacement run, the MI455X reference stall and the separate wider-shape control. The text correctly avoids attributing the difference to power alone.

## Blocking
1. **Figure 6B misidentifies a curve** — `make_revised_figures.py:1112`: “MI355X large”. The leader targets (4 s, −1%), beside orange MI455X (−0.95%), not blue MI355X (−0.76%) after the retry substitution. Anchor it to the plotted blue mean where the curves separate, e.g. 1.30 s (−0.92% vs −2.17%), with the label above the blue line.

## Should fix
1. **Define the starting states** — `README.md:1118`: “three cooled starts”. MI355X additionally waited for the mean clock to stay below 1,800 MHz for 1 s; all six starts qualified (`blog_bf16_timing.py:89`, `power_limit.py:55–57`, `summary.json`). MI455X used temperature alone and started around 2,235 MHz (`blog_figure6_mi455x.json`). State both criteria so readers can reproduce the conditions and distinguish cooling from deep idle.
2. **Qualify the time scale** — `make_revised_figures.py:1257`: “MI455X large: faster throughout”. All 50 one-ms means are negative, but the first four-launch replay averaged **+1.15%**, and one trial’s first ms was +0.28%. Say “faster in every 1 ms mean.” At `README.md:758` (“initial gain”), name the large BF16 GEMM and compare equal windows: first 20 ms **−18.0% cold vs −5.6% after 5 ms**, each against its own reference (MI455X `early` / `probe` replay midpoints).

## Polish
`make_revised_figures.py:1260–1263`: “Bands and bars show the timing range” excludes the 0 ms markers. Draw their ranges too or label them means only.

## Checked
Verified 32/32 pause means (including 12/12 Table 6 cells), 8/8 cold-start changes and 6/6 highlighted recovery deltas. Both exports reproduced in memory from MI355X traces and MI455X results at `60f3955`. Checked clocks, power residency, controls, previews and linked SVG labels. CPU checks only; no GPU runs. Validator: 0 errors, 0 warnings. Performance claims require AMD clearance before publication.
