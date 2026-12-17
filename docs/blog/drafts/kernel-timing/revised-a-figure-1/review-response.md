# BF16 Figures 6–7 review response

- Figure 6B: anchored the MI355X label to the plotted mean near 11.5 s, where the blue line lies below the orange one. Verified the rendered figure.
- Starting states: endnote [b] now gives the shared temperature criterion, the extra MI355X clock check and both measured idle clocks.
- Boost: Figure 7A now refers to 1 ms means, not individual replays. The cold-versus-pause comparison uses the first 20 ms of the large BF16 GEMM in both cases, each relative to its own baseline.
- Figure 7B: added min–max bars to the uninterrupted 0 ms points.

The three compact exports reproduced from source. The post validator reported zero errors and warnings after the changes.

## Clock tuning, Figures 4–5

- Figure 4 now describes the two padding methods. The text distinguishes masked loads from
  clamping and limits the output equality check to the first buffer set.
- The clock sweep measures a ranking reversal, not the crossover frequency or a memory-stall
  breakdown. The explanation now presents memory waits as an interpretation.
- Recomputed paired intervals from the archived rounds, including the ±0.24 percentage point
  half-width without a cap. The earlier global-load comparison (December 15–16) is superseded below.

## Figure 5: hot-loop LDS reads

- The new experiment uses December 16 runs and two matched pairs. Verified all four
  comparisons and confidence intervals against the archived measurements.
- Reported the capped repeated-BF16 clock gap as less than 2 MHz using the unrounded
  difference (1.52 MHz), not the difference between rounded labels.
- Compared the same MI455X `noload_pro` kernel at both settings for the fabric-clock
  caveat. Updated endnote [b] and the claims ledger.
