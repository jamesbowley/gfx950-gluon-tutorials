# Warm C: why a single output buffer is fast or slow by allocation (v9, 4096 x 4096 x 1024)

16 C allocations per process, 2 processes; every variant on the same allocations in the same process. Fast/slow: split at the largest gap in the sorted W1 baseline times of that process. Gap: mean slow - mean fast in the variant, with the same labels. r: correlation of the variant's per-C time with the baseline's.

## Process 1: 8 fast, 8 slow (cut at 30.57 us)

| variant | fast us | slow us | gap us | gap % | r with base | clock fast / slow MHz | busy % fast / slow | PPT fast / slow | HBM bytes / C fast / slow |
|---|---|---|---|---|---|---|---|---|---|
| base | 30.42 | 30.70 | +0.28 | +0.9% | +1.00 | 1937 / 1911 | 100.0 / 100.0 | 0.69 / 0.53 | 0.60 / 0.59 |
| flush | 28.95 | 30.70 | +1.75 | +6.1% | +0.98 | nan / nan | nan / nan | nan / nan | nan / nan |
| serial | 33.07 | 33.44 | +0.37 | +1.1% | +0.49 | nan / nan | nan / nan | nan / nan | nan / nan |
| hint.cs | 30.99 | 31.18 | +0.19 | +0.6% | +0.91 | 1869 / 1866 | 100.0 / 100.0 | 0.48 / 0.48 | 1.00 / 1.00 |
| hint.wt | 29.18 | 29.51 | +0.33 | +1.1% | +0.97 | 1892 / 1878 | 100.0 / 100.0 | 0.70 / 0.62 | 0.56 / 0.55 |
| k2048 | 51.75 | 51.87 | +0.12 | +0.2% | +0.67 | 1814 / 1809 | 100.0 / 100.0 | 0.97 / 0.96 | 0.63 / 0.63 |
| k4096 | 93.13 | 93.28 | +0.15 | +0.2% | +0.27 | 1762 / 1766 | 100.0 / 100.0 | 1.00 / 1.00 | 0.70 / 0.71 |
| base_end | 30.42 | 30.70 | +0.28 | +0.9% | +0.96 | 1940 / 1911 | 100.0 / 100.0 | 0.74 / 0.54 | 0.60 / 0.59 |

## Process 2: 15 fast, 1 slow (cut at 30.78 us)

| variant | fast us | slow us | gap us | gap % | r with base | clock fast / slow MHz | busy % fast / slow | PPT fast / slow | HBM bytes / C fast / slow |
|---|---|---|---|---|---|---|---|---|---|
| base | 30.49 | 30.85 | +0.36 | +1.2% | +1.00 | 1930 / 1910 | 100.0 / 99.8 | 0.69 / 0.58 | 0.59 / 0.59 |
| flush | 29.46 | 30.67 | +1.21 | +4.1% | +0.95 | nan / nan | nan / nan | nan / nan | nan / nan |
| serial | 32.61 | 33.20 | +0.59 | +1.8% | +0.65 | nan / nan | nan / nan | nan / nan | nan / nan |
| hint.cs | 31.05 | 31.18 | +0.14 | +0.4% | +0.76 | 1868 / 1868 | 100.0 / 100.0 | 0.50 / 0.44 | 1.00 / 1.00 |
| hint.wt | 29.28 | 29.51 | +0.23 | +0.8% | +0.92 | 1886 / 1878 | 100.0 / 100.0 | 0.68 / 0.62 | 0.56 / 0.55 |
| k2048 | 51.81 | 51.83 | +0.02 | +0.0% | +0.35 | 1812 / 1809 | 100.0 / 100.0 | 0.97 / 0.95 | 0.63 / 0.63 |
| k4096 | 93.18 | 93.54 | +0.37 | +0.4% | +0.05 | 1757 / 1771 | 100.0 / 100.0 | 1.00 / 1.00 | 0.70 / 0.73 |
| base_end | 30.51 | 30.68 | +0.17 | +0.5% | +0.82 | 1931 / 1915 | 100.0 / 100.0 | 0.67 / 0.56 | 0.60 / 0.59 |

## W7: what writing C costs, by what the cache holds (kernel trace, v9 dispatches only)

graph us per launch includes the read or write kernel in (c) and (d); HBM GB/s is the whole period's traffic.

| state | v9 us per dispatch (median, kernel trace) | v9 / warm | graph us per launch | HBM GB/s | clock MHz |
|---|---|---|---|---|---|
| a_warm | 30.60 | 1.000 | 30.77 | 642 | 1908 |
| b_c_rot | 32.44 | 1.060 | 32.57 | 1031 | 1889 |
| c_c_rot_clean | 31.20 | 1.020 | 73.44 | 4028 | 2281 |
| d_c_rot_dirty | 33.20 | 1.085 | 61.52 | 4772 | 2047 |
| e_all_rot | 32.24 | 1.054 | 32.42 | 1552 | 1900 |

## W8: cycles instead of time (rocprofv3 --pmc: L2 reset before each counted dispatch, MALL kept)

GRBM_GUI_ACTIVE = kernel cycles (clock-independent). Median over periods 2-3 of each state.

| state | cycles | / warm | L2->memory writes / warm | L2->memory reads / warm | L2 writebacks / warm |
|---|---|---|---|---|---|
| a_warm | 622066 | 1.000 | 1.00 | 1.00 | 1.00 |
| b_c_rot | 651746 | 1.048 | 1.00 | 1.00 | 1.00 |
| c_c_rot_clean | 644320 | 1.036 | 1.00 | 1.00 | 1.00 |
| d_c_rot_dirty | 670568 | 1.078 | 1.00 | 1.00 | 1.00 |
| e_all_rot | 638891 | 1.027 | 1.00 | 1.00 | 1.00 |

16 C allocations, serialized launches under --pmc: event time slow/fast 1.0113 (1 fast, 15 slow), kernel cycles slow/fast 1.0220, r(cycles, time) = +0.33. Equal cycle ratios mean the slow allocations take more cycles; a time ratio above the cycle ratio means a lower clock.

## W9: which limiter holds the clock (firmware residency, fraction of the window, mean over XCDs)

| quantity | r with time over the 16 allocations | fastest 4 | slowest 4 |
|---|---|---|---|
| time us | +1.00 | 30.396 | 30.684 |
| clock MHz | -0.99 | 1938.770 | 1911.729 |
| slowest XCD MHz | -0.99 | 1867.349 | 1839.008 |
| below limit: PPT | +nan | 0.000 | 0.000 |
| below limit: thermal | +nan | 0.000 | 0.000 |
| below limit: total | +nan | 0.000 | 0.000 |
| low utilization | +nan | 0.000 | 0.000 |

## Decision

- Baseline fast/slow gap: +0.32 us (mean of the processes).
- flush: gap +1.48 us (465% of the baseline gap).
- serial: gap +0.48 us (150% of the baseline gap).
- hint.cs: gap +0.16 us (51% of the baseline gap).
- hint.wt: gap +0.28 us (88% of the baseline gap).
- k2048: gap +0.07 us (23% of the baseline gap).
- k4096: gap +0.26 us (82% of the baseline gap).
- base_end: gap +0.22 us (70% of the baseline gap).
- T-L2 predicts: flush ~0%, hint.cs ~0%, k2048/k4096 smaller than base; base_end ~100% (labels held).
