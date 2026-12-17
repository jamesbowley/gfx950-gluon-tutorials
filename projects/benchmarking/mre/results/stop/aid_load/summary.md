# Memory traffic through the AIDs against the GEMM's clock (`aid_load.py`)

One launch: the GEMM on 16 CUs of each of XCDs 0-3 (one 256x256x8192 tile each), and a read on XCDs 4-7, from HBM (rotating over 4 GiB) or re-reading 64 KiB per workgroup from L2 (the control). The read is calibrated to 75% of the GEMM's time alone. Per run: rotating GEMM inputs, a 512 MiB flush read, a graph of at least 4 ms replayed back to back for 10 s with an event after each, the 1 ms firmware sampler. Steady state: 5 to 10 s. Mean of 2 runs (shuffled).

| load | read MiB per workgroup | read alone / GEMM alone (us) | us per dispatch | GEMM XCDs MHz (slowest; range of runs) | read XCDs MHz | socket W | XCD W | AID W | HBM W | DRAM GB/s | at PPT limit | PPT clock limit MHz | socket C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GEMM alone | - | - / 139 | 137.9 | 2392 (2375; 1) | 2401 | 868 | 471 | 153 | 95 | 669 | 0.00 | 2400 | 66.5 |
| + HBM read, 4 CUs x 4 XCDs | 8.00 | 81 / 139 | 152.3 | 2389 (2371; 3) | 2394 | 954 | 463 | 192 | 144 | 1487 | 0.00 | 2400 | 63.7 |
| + HBM read, 8 CUs x 4 XCDs | 6.74 | 73 / 139 | 141.4 | 2388 (2374; 2) | 2391 | 1061 | 509 | 222 | 179 | 2254 | 0.00 | 2400 | 68.1 |
| + HBM read, 16 CUs x 4 XCDs | 4.53 | 93 / 140 | 149.0 | 2390 (2372; 2) | 2393 | 1088 | 503 | 229 | 189 | 2660 | 0.00 | 2400 | 66.4 |
| + HBM read, 32 CUs x 4 XCDs | 1.62 | 56 / 139 | 155.5 | 2390 (2373; 1) | 2395 | 988 | 473 | 202 | 157 | 1996 | 0.00 | 2400 | 64.1 |
| + L2 read, 8 CUs x 4 XCDs | 18.94 | 133 / 138 | 138.4 | 2387 (2368; 2) | 2391 | 964 | 567 | 153 | 95 | 667 | 0.00 | 2400 | 66.3 |
| + L2 read, 32 CUs x 4 XCDs | 13.30 | 122 / 139 | 138.6 | 2385 (2368; 2) | 2386 | 1172 | 745 | 154 | 95 | 666 | 0.01 | 2400 | 66.5 |
| + MFMA loop, constant operands, 4 CUs x 4 XCDs | 1.82 | 104 / 139 | 139.4 | 2387 (2371; 1) | 2393 | 880 | 492 | 154 | 95 | 664 | 0.00 | 2400 | 65.4 |
| + MFMA loop, constant operands, 8 CUs x 4 XCDs | 1.83 | 106 / 141 | 139.4 | 2388 (2371; 3) | 2390 | 906 | 518 | 154 | 95 | 664 | 0.00 | 2400 | 65.8 |
| + MFMA loop, constant operands, 16 CUs x 4 XCDs | 1.80 | 105 / 139 | 139.4 | 2387 (2370; 1) | 2391 | 957 | 563 | 154 | 95 | 664 | 0.00 | 2400 | 65.9 |
| + MFMA loop, constant operands, 32 CUs x 4 XCDs | 1.73 | 104 / 138 | 139.5 | 2386 (2366; 1) | 2388 | 1053 | 649 | 154 | 95 | 663 | 0.00 | 2400 | 65.9 |
| + MFMA loop, random operands, 4 CUs x 4 XCDs | 1.77 | 105 / 140 | 139.6 | 2387 (2369; 0) | 2389 | 922 | 533 | 154 | 95 | 664 | 0.00 | 2400 | 65.5 |
| + MFMA loop, random operands, 8 CUs x 4 XCDs | 1.73 | 105 / 138 | 139.7 | 2385 (2366; 6) | 2385 | 987 | 592 | 154 | 95 | 664 | 0.00 | 2400 | 65.5 |
| + MFMA loop, random operands, 16 CUs x 4 XCDs | 1.62 | 103 / 139 | 139.6 | 2385 (2366; 1) | 2386 | 1120 | 712 | 154 | 96 | 664 | 0.03 | 2399 | 65.7 |
| + MFMA loop, random operands, 32 CUs x 4 XCDs | 1.18 | 91 / 139 | 148.7 | 2156 (2131; 27) | 2124 | 1102 | 681 | 152 | 93 | 624 | 0.00 | 2400 | 58.2 |

Clock per XCD (MHz):

| load | XCD 0 | XCD 1 | XCD 2 | XCD 3 | XCD 4 | XCD 5 | XCD 6 | XCD 7 |
|---|---|---|---|---|---|---|---|---|
| GEMM alone | 2398 | 2394 | 2401 | 2375 | 2399 | 2389 | 2409 | 2407 |
| + HBM read, 4 CUs x 4 XCDs | 2395 | 2389 | 2400 | 2371 | 2395 | 2389 | 2399 | 2395 |
| + HBM read, 8 CUs x 4 XCDs | 2395 | 2388 | 2397 | 2374 | 2395 | 2388 | 2394 | 2388 |
| + HBM read, 16 CUs x 4 XCDs | 2397 | 2390 | 2400 | 2372 | 2397 | 2391 | 2394 | 2389 |
| + HBM read, 32 CUs x 4 XCDs | 2395 | 2391 | 2399 | 2373 | 2397 | 2395 | 2396 | 2393 |
| + L2 read, 8 CUs x 4 XCDs | 2393 | 2387 | 2398 | 2368 | 2396 | 2387 | 2394 | 2387 |
| + L2 read, 32 CUs x 4 XCDs | 2392 | 2383 | 2399 | 2368 | 2399 | 2373 | 2395 | 2378 |
| + MFMA loop, constant operands, 4 CUs x 4 XCDs | 2393 | 2387 | 2399 | 2371 | 2394 | 2389 | 2396 | 2391 |
| + MFMA loop, constant operands, 8 CUs x 4 XCDs | 2394 | 2387 | 2399 | 2371 | 2394 | 2387 | 2393 | 2385 |
| + MFMA loop, constant operands, 16 CUs x 4 XCDs | 2394 | 2387 | 2399 | 2370 | 2396 | 2388 | 2392 | 2389 |
| + MFMA loop, constant operands, 32 CUs x 4 XCDs | 2393 | 2386 | 2397 | 2366 | 2397 | 2379 | 2396 | 2379 |
| + MFMA loop, random operands, 4 CUs x 4 XCDs | 2392 | 2386 | 2399 | 2369 | 2394 | 2383 | 2393 | 2387 |
| + MFMA loop, random operands, 8 CUs x 4 XCDs | 2391 | 2384 | 2398 | 2366 | 2397 | 2373 | 2397 | 2371 |
| + MFMA loop, random operands, 16 CUs x 4 XCDs | 2392 | 2383 | 2398 | 2366 | 2397 | 2375 | 2390 | 2384 |
| + MFMA loop, random operands, 32 CUs x 4 XCDs | 2158 | 2134 | 2201 | 2131 | 2137 | 2086 | 2143 | 2128 |
