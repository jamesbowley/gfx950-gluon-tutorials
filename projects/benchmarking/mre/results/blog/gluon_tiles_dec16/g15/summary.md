# AITER Gluon a16w16: large tiles on AITER's compute-heavy shapes (MI355X)

Compare tiles within a shape. Each shape's three tiles share one set of rotating inputs.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## g15

AITER Gluon a16w16, BF16, shapes 4096x201088x2880, 8192x201088x2880, 16384x201088x2880.

Run `g15` on 0000:95:00.0 (amd-smi 5): warm-up settled after 74 s (4 rounds, PPT 0.98), then 3 measured rounds of 2 s blocks.

| shape and tile | rounds | us per dispatch | vs 4096x201088x2880_256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4096x201088x2880_256x256 | 3 | 3232.140 | baseline | baseline | 1828 | 1770 | 1500 | 2000 | 1400 | 800 | 118 | 0.98 | 63.2 | 875 |
| 4096x201088x2880_256x128 | 3 | 4025.039 | +24.53 (0.23) | +35.81 (0.68) | 1993 | 1882 | 1500 | 2000 | 1400 | 790 | 107 | 0.98 | 62.1 | 703 |
| 4096x201088x2880_128x256 | 3 | 4316.190 | +33.54 (0.23) | +56.42 (0.42) | 2141 | 2085 | 1500 | 2000 | 1401 | 798 | 105 | 0.99 | 62.6 | 656 |
| 8192x201088x2880_256x256 | 3 | 6412.397 | +98.39 (0.32) | +98.84 (0.15) | 1832 | 1777 | 1500 | 2000 | 1400 | 813 | 104 | 0.98 | 63.0 | 702 |
| 8192x201088x2880_256x128 | 3 | 8000.711 | +147.54 (0.50) | +171.26 (0.79) | 2003 | 1887 | 1500 | 2000 | 1400 | 799 | 97 | 0.98 | 62.4 | 562 |
| 8192x201088x2880_128x256 | 3 | 8596.871 | +165.98 (0.83) | +210.67 (0.50) | 2135 | 2076 | 1500 | 2000 | 1400 | 798 | 105 | 0.99 | 62.5 | 658 |
| 16384x201088x2880_256x256 | 3 | 12732.796 | +293.94 (0.71) | +291.77 (0.22) | 1818 | 1762 | 1500 | 2000 | 1401 | 810 | 105 | 1.00 | 63.0 | 707 |
| 16384x201088x2880_256x128 | 3 | 15868.914 | +390.97 (0.36) | +432.16 (1.57) | 1981 | 1875 | 1500 | 2000 | 1400 | 797 | 98 | 0.98 | 62.3 | 567 |
| 16384x201088x2880_128x256 | 3 | 16983.978 | +425.47 (0.68) | +508.67 (0.48) | 2117 | 2027 | 1500 | 2000 | 1401 | 797 | 106 | 0.98 | 62.4 | 666 |

![g15](fig_g15.png)

