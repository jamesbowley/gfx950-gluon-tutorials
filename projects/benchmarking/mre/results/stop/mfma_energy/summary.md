# Energy per cycle of the matrix core and the vector ALU (`mfma_energy.py`)

Register-only loops, one workgroup per CU (MFMA: 4 waves, one per SIMD; VALU: 16 waves), 64 and 128 CUs. Marginal power of a busy CU: the XCD power's slope between the two (W per CU); energy per SIMD-cycle = slope / 4 / clock (mean clock of the two runs). FLOP/clk/CU from the in-kernel cycle counts. Steady state 3 to 8 s of 8 s; one run per point.

| kind | data | FLOP/clk/CU (% of peak) | clock MHz (64 / 128 CUs) | XCD W (64 / 128) | W per busy CU | pJ per SIMD-cycle | pJ/FLOP | socket W at 128 | intercept W (XCD at 0 CUs) | distinct CUs |
|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | randn | 4056 (99.0%) | 2387 / 2391 | 412 / 753 | 5.32 | 557 | 0.549 | 1048 | 72 | 64 / 128 |
| bf16 | zeros | 4056 (99.0%) | 2392 / 2399 | 196 / 314 | 1.84 | 192 | 0.189 | 545 | 78 | 64 / 128 |
| bf16 | ones | 4056 (99.0%) | 2393 / 2389 | 230 / 380 | 2.34 | 244 | 0.241 | 618 | 81 | 64 / 128 |
| bf16 | a_rand_b_zero | 4056 (99.0%) | 2395 / 2388 | 218 / 354 | 2.13 | 223 | 0.220 | 589 | 81 | 64 / 128 |
| bf16 | repeat | 4056 (99.0%) | 2387 / 2386 | 411 / 748 | 5.28 | 553 | 0.545 | 1043 | 73 | 64 / 128 |
| bf16 | sign | 4056 (99.0%) | 2388 / 2394 | 295 / 510 | 3.36 | 352 | 0.347 | 767 | 80 | 64 / 128 |
| bf16 | mant | 4056 (99.0%) | 2389 / 2390 | 338 / 594 | 4.01 | 420 | 0.414 | 866 | 81 | 64 / 128 |
| bf16 | expo | 4056 (99.0%) | 2394 / 2382 | 341 / 602 | 4.08 | 427 | 0.421 | 874 | 80 | 64 / 128 |
| bf16 | sparse50 | 4056 (99.0%) | 2392 / 2387 | 371 / 665 | 4.59 | 480 | 0.473 | 945 | 77 | 64 / 128 |
| e4m3 | randn | 8105 (98.9%) | 2389 / 2379 | 383 / 691 | 4.82 | 505 | 0.249 | 979 | 75 | 64 / 128 |
| e4m3 | zeros | 8105 (98.9%) | 2391 / 2392 | 180 / 285 | 1.64 | 172 | 0.085 | 514 | 75 | 64 / 128 |
| e2m1 | randn | 15903 (97.1%) | 2373 / 2383 | 456 / 857 | 6.27 | 659 | 0.166 | 1179 | 55 | 64 / 128 |
| e2m1 | zeros | 15903 (97.1%) | 2397 / 2394 | 216 / 352 | 2.12 | 221 | 0.056 | 587 | 80 | 64 / 128 |
| valu_f16 | chaos | 242 (94.4%) | 2395 / 2387 | 272 / 459 | 2.93 | 306 | 5.065 | 708 | 85 | 64 / 128 |
| valu_f16 | zeros | 242 (94.4%) | 2393 / 2393 | 166 / 256 | 1.41 | 147 | 2.436 | 483 | 75 | 64 / 128 |
| valu_f32 | chaos | 248 (97.1%) | 2383 / 2392 | 400 / 728 | 5.11 | 535 | 8.619 | 1021 | 73 | 64 / 128 |
| valu_f32 | zeros | 248 (97.1%) | 2398 / 2393 | 232 / 378 | 2.28 | 238 | 3.835 | 615 | 86 | 64 / 128 |

XCD idle before the runs: 51 W.

All 256 CUs:

| kind | data | TFLOPS | peak at 2400 MHz | % of peak | clock MHz | util at that clock | socket W | XCD W | at PPT limit |
|---|---|---|---|---|---|---|---|---|---|
| e2m1 | randn | 6958 | 10066 | 69.1 | 1770 | 97.1% | 1315 | 932 | 0.16 |
| e4m3 | randn | 4145 | 5033 | 82.4 | 2085 | 98.9% | 1351 | 964 | 0.59 |

Instructions in each kernel (static count of the FMA / MFMA opcodes) and registers:

| kind | opcodes | VGPRs | AGPRs | occupancy | spills |
|---|---|---|---|---|---|
| bf16 | mfma_peak_kernel: x1, v_mfma_f32_16x16x32_bf16 x128 | 205 | 256 | 1 | 0 |
| e2m1 | mfma_scaled_kernel: x1, v_mfma_scale_f32_16x16x128_f8f6f4 x64 | 158 | 256 | 1 | 0 |
| e4m3 | mfma_scaled_kernel: x1, v_mfma_scale_f32_16x16x128_f8f6f4 x64 | 216 | 256 | 1 | 0 |
| valu_f16 | v_pk_fma_f16 x144 | 36 | 0 | 8 | 0 |
| valu_f32 | v_pk_fma_f32 x144 | 66 | 0 | 7 | 0 |
