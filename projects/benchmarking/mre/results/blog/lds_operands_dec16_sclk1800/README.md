# Does the 1,800 MHz cap close the cycle gap?

Yes, for the controlled BF16 operand comparison. On MI355X `0000:65:00.0`,
the two stripped loops have the same instructions. The masks used to initialize
the MFMA operands before the loop select either zeros (`seed_zero`) or repeated
BF16 values from the first inputs (`seed_repeat`). The remainder of the input
buffers and the instructions that copy them into LDS are unchanged.

## Zero vs. repeated BF16 operands

- [No added cap](../lds_operands_dec16/summary.md), `operands_free`: 2,188 vs.
  1,745 MHz; 153.28 vs. 172.15 µs. Zeros took **10.96% less time** but
  **11.66% more estimated cycles** (95% half-width 0.56 percentage points).
- [1,800 MHz cap](summary.md), `operands_sclk1800`: 1,655 vs. 1,659 MHz;
  179.07 vs. 178.68 µs. Time changed by +0.22% ± 0.39 points and estimated
  cycles by **−0.01% ± 0.34 points**. Neither difference is resolved. Socket
  power still differed by −524 ± 7 W. The cap did not equalize power.

## Removing the loop reads while preserving the result

On inputs made of repeating 16×64 panels, compare `periodic_seed_repeat`
against `periodic_seed_full`. Both initialize the same registers. The former
omits the 64 static LDS operand reads in the hot loop. Both matched the
original GEMM's output on all 32 buffer sets under each policy.

- Uncapped: 1,768 vs. 1,704 MHz; **4.03% less time** (± 0.24 points).
- Capped: 1,657 vs. 1,662 MHz; 178.98 vs. 180.57 µs, **0.88% less time**
  (± 0.23 points). Estimated cycles changed by −1.14% ± 0.40 points.

These are direct comparisons, with no scaling. The small residual clock gap
matters for sub-percent effects. The result includes changes in register writes
and dependencies; it is not a measurement of LDS latency. This control is
distinct from deleting all 128 operand reads without initializing registers.

## Reproduction

Run [blog_lds_operands.py](../../../blog_lds_operands.py) with the `_free`
condition list and seed 0, using `--suffix _sclk1800` and this separate output
directory after setting the cap externally. Both sweeps used the same kernel
hash, condition order specification, 32 rotating sets and four shuffled rounds
of 5 s blocks after 110 s of warm-up, excluding the first second of each block.
The cap was verified at the start and end. The fabric clock stayed at 1,500 MHz.

Use `blog_common.block_rows(*blog_common.load(out, tag))` followed by
`blog_common.paired(rows, reference)[test]`. The numbers above use
`cycles_slowest_vs_base_pct` and `cycles_slowest_vs_base_ci`, not the generic
summary's mean-clock column. Estimated cycles are time in µs × slowest-die MHz
per block. The intervals are paired Student t intervals across rounds within
each process, not across devices or clock policies.
