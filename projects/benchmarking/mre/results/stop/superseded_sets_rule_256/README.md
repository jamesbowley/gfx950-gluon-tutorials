Results superseded by the change of set rule on 2026-11-26.

These runs used max(8, ceil(256 MiB / D) + 2) rotating sets and a 256 MiB flush read. The rule is
now max(8, ceil(512 MiB / D) + 1) with a 512 MiB flush, which gives these kernels more sets:
gemm_short 18 -> 33 (its runs were warm: HBM/D 0.63 to 0.79), gemm_lp 8 -> 9 and read64 8 -> 9
(both measured cold, HBM/D 1.000). The summaries as they were before the rerun are kept here.
