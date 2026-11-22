| phase | kernel/wall | comm | norm_elementwise | moe | attention | gemm | other |
|---|---:|---:|---:|---:|---:|---:|---:|
| train_2k | 0.26 | 0.0 | 32.0 | 34.3 | 8.7 | 13.9 | 11.1 |
| train_8k | 0.77 | 0.0 | 25.0 | 14.0 | 32.6 | 19.7 | 8.7 |
| train_32k | 0.92 | 0.0 | 14.5 | 6.2 | 64.9 | 9.6 | 4.8 |

Power and clock by dominant kernel class (1 ms windows, class with most kernel time; fill = that class's summed kernel time / window time, above 100 % where kernels overlap):

| phase | dominant class | windows | fill % | socket W | XCD W | clk MHz | PPT % |
|---|---|---:|---:|---:|---:|---:|---:|
| train_2k | norm_elementwise | 413 | 83 | 922 | 356 | 2265 | 18.4 |
| train_2k | moe | 1047 | 36 | 585 | 264 | 2331 | 4.2 |
| train_2k | attention | 112 | 85 | 1054 | 578 | 1989 | 75.0 |
| train_2k | gemm | 222 | 63 | 986 | 514 | 2060 | 58.1 |
| train_2k | other | 127 | 77 | 1025 | 385 | 2298 | 24.4 |
| train_8k | norm_elementwise | 775 | 84 | 929 | 359 | 2286 | 8.4 |
| train_8k | moe | 677 | 48 | 699 | 328 | 2318 | 6.1 |
| train_8k | attention | 946 | 97 | 1119 | 707 | 2103 | 45.3 |
| train_8k | gemm | 1014 | 48 | 791 | 387 | 2235 | 19.7 |
| train_8k | other | 201 | 78 | 1059 | 410 | 2312 | 19.9 |
| train_32k | norm_elementwise | 792 | 84 | 940 | 360 | 2315 | 7.1 |
| train_32k | moe | 436 | 58 | 827 | 404 | 2289 | 5.0 |
| train_32k | attention | 3507 | 99 | 1218 | 806 | 2192 | 39.5 |
| train_32k | gemm | 758 | 57 | 923 | 465 | 2161 | 28.0 |
| train_32k | other | 202 | 78 | 1050 | 403 | 2338 | 20.8 |

Top kernels per phase (share of kernel time):

**train_2k** (29727 dispatches)

-   4.7% attention        n=    24   2442.2 us  `flyc_bwd_dkdv`
-   4.6% moe              n=  2018     27.9 us  `Cijk_Ailk_Bjlk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT96x128x64_MI16x16x1_SN_LDSB0_AFC0_AG1_AGGSU`
-   4.2% gemm             n=    58    898.7 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-   3.8% gemm             n=    70    670.4 us  `Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-   3.8% norm_elementwise n=   288    161.4 us  `void at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_impl_noca`
-   3.6% norm_elementwise n=  1548     28.6 us  `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous n`
-   3.5% moe              n=  2281     19.0 us  `Cijk_Ailk_Bjlk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x96x64_MI16x16x1_SN_LDSB0_AFC0_AG1_AGGSUA`
-   3.0% moe              n=    24   1559.9 us  `void at::native::indexFuncLargeIndex<c10::BFloat16, long, unsigned int, 2, 2, -2, true, at`

**train_8k** (56771 dispatches)

-  19.9% attention        n=    48  13142.3 us  `bwd_kernel_dk_dv`
-   7.2% attention        n=    48   4745.7 us  `bwd_kernel_dq`
-   5.6% attention        n=    48   3700.6 us  `attn_fwd`
-   3.9% gemm             n=   530    233.8 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-   3.6% moe              n=   735    156.7 us  `Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-   2.8% norm_elementwise n=   576    156.9 us  `void at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_impl_noca`
-   2.8% norm_elementwise n=  3096     28.5 us  `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous n`
-   2.4% moe              n=    48   1561.3 us  `void at::native::indexFuncLargeIndex<c10::BFloat16, long, unsigned int, 2, 2, -2, true, at`

**train_32k** (46994 dispatches)

-  39.6% attention        n=    48  47248.4 us  `bwd_kernel_dk_dv`
-  14.9% attention        n=    48  17792.5 us  `bwd_kernel_dq`
-  10.4% attention        n=    48  12335.2 us  `attn_fwd`
-   2.6% moe              n=   676    222.6 us  `Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-   2.3% gemm             n=   357    375.9 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-   1.6% norm_elementwise n=   576    162.9 us  `void at::native::elementwise_kernel_manual_unroll<128, 8, at::native::gpu_kernel_impl_noca`
-   1.5% norm_elementwise n=  3096     28.5 us  `void at::native::(anonymous namespace)::multi_tensor_apply_kernel<at::native::(anonymous n`
-   1.3% moe              n=    48   1550.0 us  `void at::native::indexFuncLargeIndex<c10::BFloat16, long, unsigned int, 2, 2, -2, true, at`
