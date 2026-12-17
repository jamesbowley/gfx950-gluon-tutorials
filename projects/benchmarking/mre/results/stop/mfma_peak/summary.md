# A pure bf16 MFMA loop against the 2.5 PFLOPS peak (`mfma_peak.py`)

Peak: 256 CUs x 4096 FLOP/clk x 2400 MHz = 2516.6 TFLOPS. Kernel: one workgroup (4 waves, one per SIMD) per CU, operands in registers, four independent 128x128x64 dots per iteration (2048 MFMA-pipe cycles per CU at full issue), 1024 iterations per dispatch, c CUs on each of the 8 XCDs. Per run: a graph of >= 4 ms replayed back to back for 10 s, an event after each replay, the 1 ms firmware sampler; steady state 5 to 10 s. In-kernel clock and utilisation: s_memtime / s_memrealtime of every workgroup in the last replay. Mean of 2 runs (shuffled); +- is half the range.

Check (full grid): 256 distinct CUs for 256 workgroups; MFMA ops v_mfma_f32_16x16x32_bf16; spills 0.

| CUs (per XCD) | MFMA | data | TFLOPS | % of 2516.6 | clock in kernel MHz (slowest to fastest XCD) | MFMA util | ceiling at that clock | socket W | XCD W | at PPT limit | socket C | pJ/FLOP socket | pJ/FLOP XCD above idle | XCD W above idle per CU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 (1) | 16x16x32 | randn | 77 +- 0 | 3.1 | 2395 (2387 to 2404) | 99.0% | 78 | 344 | 116 | 0.00 | 42.1 | 4.465 | 0.843 | 8.11 |
| 16 (2) | 16x16x32 | randn | 154 +- 0 | 6.1 | 2393 (2388 to 2400) | 99.0% | 157 | 389 | 160 | 0.00 | 42.2 | 2.534 | 0.708 | 6.79 |
| 32 (4) | 16x16x32 | randn | 306 +- 0 | 12.2 | 2390 (2386 to 2396) | 99.0% | 313 | 476 | 249 | 0.00 | 43.2 | 1.554 | 0.645 | 6.18 |
| 64 (8) | 16x16x32 | randn | 611 +- 1 | 24.3 | 2385 (2378 to 2392) | 99.0% | 625 | 656 | 412 | 0.00 | 45.0 | 1.075 | 0.591 | 5.64 |
| 128 (16) | 16x16x32 | randn | 1225 +- 0 | 48.7 | 2388 (2376 to 2397) | 99.0% | 1252 | 1055 | 757 | 0.00 | 56.4 | 0.862 | 0.576 | 5.52 |
| 192 (24) | 16x16x32 | randn | 1750 +- 1 | 69.5 | 2308 (2271 to 2354) | 99.0% | 1815 | 1388 | 1000 | 0.75 | 68.5 | 0.793 | 0.542 | 4.94 |
| 256 (32) | 16x16x32 | randn | 1943 +- 0 | 77.2 | 1910 (1835 to 1992) | 99.0% | 2003 | 1339 | 951 | 0.47 | 64.8 | 0.689 | 0.463 | 3.51 |
| 256 (32) | 16x16x32 | zeros | 2445 +- 1 | 97.1 | 2386 (2374 to 2395) | 99.0% | 2502 | 798 | 539 | 0.00 | 45.7 | 0.326 | 0.200 | 1.91 |
| 256 (32) | 16x16x32 | ones | 2450 +- 1 | 97.3 | 2390 (2372 to 2399) | 99.0% | 2506 | 965 | 680 | 0.00 | 51.8 | 0.394 | 0.257 | 2.46 |
| 256 (32) | 32x32x16 | randn | 1742 +- 1 | 69.2 | 1734 (1680 to 1782) | 99.6% | 1818 | 1316 | 924 | 0.13 | 63.9 | 0.755 | 0.501 | 3.41 |

Idle, before each run: socket 285 W, XCDs 51 W.

Inside one dispatch (last replay): the in-kernel rate while all workgroups run (CUs x 4096 x clock x utilisation), the rate over the dispatch's own span, and the event-timed rate; the firmware's clock against the kernel's.

| CUs | MFMA | data | TFLOPS all busy | TFLOPS over span | TFLOPS by events | start skew us | span us | firmware clock MHz | kernel clock MHz | PPT clock limit MHz |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 16x16x32 | randn | 78 | 77 | 77 | 0.2 | 891 | 2396 | 2395 | 2400 |
| 16 | 16x16x32 | randn | 155 | 154 | 154 | 0.3 | 893 | 2393 | 2393 | 2400 |
| 32 | 16x16x32 | randn | 310 | 307 | 306 | 0.2 | 895 | 2390 | 2390 | 2400 |
| 64 | 16x16x32 | randn | 619 | 610 | 611 | 0.3 | 901 | 2388 | 2385 | 2400 |
| 128 | 16x16x32 | randn | 1239 | 1227 | 1225 | 0.3 | 896 | 2389 | 2388 | 2400 |
| 192 | 16x16x32 | randn | 1797 | 1755 | 1750 | 0.3 | 940 | 2306 | 2308 | 2367 |
| 256 | 16x16x32 | randn | 1983 | 1896 | 1943 | 0.4 | 1161 | 1968 | 1910 | 2376 |
| 256 | 16x16x32 | zeros | 2477 | 2450 | 2445 | 0.4 | 898 | 2387 | 2386 | 2400 |
| 256 | 16x16x32 | ones | 2480 | 2456 | 2450 | 0.3 | 895 | 2389 | 2390 | 2400 |
| 256 | 32x32x16 | randn | 1810 | 1748 | 1742 | 0.4 | 1258 | 1748 | 1734 | 2357 |

Burst from 2 s idle: 160 dispatches of 128 iterations back to back (in-kernel clock per dispatch, mean of workgroups).

| CUs | MFMA | data | first dispatch MHz | highest MHz | last 10 MHz | burst length ms |
|---|---|---|---|---|---|---|
| 8 | 16x16x32 | randn | 2393 | 2409 | 2404 | 18.4 |
| 16 | 16x16x32 | randn | 2377 | 2402 | 2395 | 18.5 |
| 32 | 16x16x32 | randn | 2342 | 2408 | 2390 | 18.5 |
| 64 | 16x16x32 | randn | 2272 | 2406 | 2393 | 18.9 |
| 128 | 16x16x32 | randn | 2137 | 2368 | 2362 | 19.8 |
| 192 | 16x16x32 | randn | 2003 | 2200 | 2190 | 21.9 |
| 256 | 16x16x32 | randn | 1879 | 1944 | 1935 | 24.8 |
| 256 | 16x16x32 | zeros | 2228 | 2399 | 2391 | 19.0 |
| 256 | 16x16x32 | ones | 2174 | 2399 | 2387 | 19.3 |
| 256 | 32x32x16 | randn | 1769 | 1789 | 1755 | 27.0 |

Clock per XCD in the kernel (MHz, mean of runs):

| CUs | MFMA | data | XCD 0 | XCD 1 | XCD 2 | XCD 3 | XCD 4 | XCD 5 | XCD 6 | XCD 7 |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 16x16x32 | randn | 2397 | 2400 | 2391 | 2403 | 2387 | 2390 | 2397 | 2398 |
| 16 | 16x16x32 | randn | 2389 | 2393 | 2391 | 2398 | 2395 | 2396 | 2391 | 2392 |
| 32 | 16x16x32 | randn | 2391 | 2391 | 2388 | 2390 | 2396 | 2390 | 2389 | 2386 |
| 64 | 16x16x32 | randn | 2389 | 2383 | 2387 | 2381 | 2392 | 2384 | 2388 | 2379 |
| 128 | 16x16x32 | randn | 2394 | 2385 | 2393 | 2378 | 2395 | 2379 | 2397 | 2380 |
| 192 | 16x16x32 | randn | 2299 | 2276 | 2306 | 2273 | 2338 | 2299 | 2354 | 2323 |
| 256 | 16x16x32 | randn | 1943 | 1914 | 1876 | 1835 | 1992 | 1922 | 1906 | 1894 |
| 256 | 16x16x32 | zeros | 2393 | 2387 | 2391 | 2382 | 2395 | 2377 | 2391 | 2374 |
| 256 | 16x16x32 | ones | 2397 | 2390 | 2396 | 2384 | 2397 | 2372 | 2399 | 2382 |
| 256 | 32x32x16 | randn | 1782 | 1757 | 1724 | 1681 | 1763 | 1692 | 1742 | 1730 |
