| phase | kernel/wall | comm | norm_elementwise | moe | attention | gemm | other |
|---|---:|---:|---:|---:|---:|---:|---:|
| decode_b1 | 0.99 | 0.0 | 19.5 | 43.3 | 17.7 | 18.8 | 0.7 |
| decode_b8 | 0.99 | 0.0 | 15.0 | 53.0 | 14.6 | 17.0 | 0.5 |
| decode_b32 | 1.00 | 0.0 | 9.5 | 66.6 | 11.9 | 11.6 | 0.3 |
| decode_b128 | 1.00 | 0.0 | 6.9 | 63.1 | 18.4 | 11.3 | 0.3 |
| decode_b256 | 1.00 | 0.0 | 5.5 | 55.0 | 27.8 | 11.3 | 0.3 |
| prefill_2k | 0.98 | 0.0 | 5.4 | 52.8 | 29.1 | 12.7 | 0.0 |
| prefill_8k | 0.99 | 0.0 | 3.2 | 31.2 | 58.1 | 7.5 | 0.0 |
| prefill_32k | 1.00 | 0.0 | 1.2 | 11.8 | 84.1 | 2.8 | 0.0 |

Power and clock by dominant kernel class (1 ms windows, class with most kernel time; fill = that class's summed kernel time / window time, above 100 % where kernels overlap):

| phase | dominant class | windows | fill % | socket W | XCD W | clk MHz | PPT % |
|---|---|---:|---:|---:|---:|---:|---:|
| decode_b1 | norm_elementwise | 1061 | 40 | 501 | 134 | 2390 | 0.0 |
| decode_b1 | moe | 3053 | 50 | 498 | 133 | 2391 | 0.0 |
| decode_b1 | attention | 51 | 39 | 493 | 133 | 2374 | 0.0 |
| decode_b1 | gemm | 350 | 44 | 502 | 134 | 2389 | 0.0 |
| decode_b8 | norm_elementwise | 1344 | 54 | 710 | 203 | 2367 | 0.0 |
| decode_b8 | moe | 3778 | 81 | 713 | 203 | 2367 | 0.0 |
| decode_b8 | attention | 765 | 62 | 710 | 202 | 2366 | 0.0 |
| decode_b8 | gemm | 519 | 63 | 709 | 202 | 2366 | 0.0 |
| decode_b32 | norm_elementwise | 1838 | 55 | 859 | 255 | 2365 | 0.1 |
| decode_b32 | moe | 7588 | 80 | 859 | 254 | 2365 | 0.0 |
| decode_b32 | attention | 424 | 52 | 863 | 257 | 2365 | 0.0 |
| decode_b32 | gemm | 308 | 56 | 861 | 257 | 2365 | 0.0 |
| decode_b128 | norm_elementwise | 1526 | 70 | 963 | 318 | 2352 | 0.2 |
| decode_b128 | moe | 9827 | 91 | 965 | 317 | 2352 | 0.2 |
| decode_b128 | attention | 1566 | 62 | 968 | 318 | 2352 | 0.2 |
| decode_b128 | gemm | 686 | 69 | 969 | 319 | 2352 | 0.4 |
| decode_b128 | other | 21 | 7 | 936 | 336 | 2347 | 0.0 |
| decode_b256 | norm_elementwise | 1097 | 106 | 1021 | 376 | 2339 | 2.3 |
| decode_b256 | moe | 9605 | 116 | 1023 | 374 | 2339 | 1.5 |
| decode_b256 | attention | 2426 | 61 | 1022 | 373 | 2339 | 1.9 |
| decode_b256 | gemm | 1329 | 55 | 1023 | 377 | 2339 | 2.1 |
| decode_b256 | other | 101 | 7 | 1044 | 401 | 2337 | 4.0 |
| prefill_2k | norm_elementwise | 311 | 107 | 1222 | 629 | 2083 | 45.7 |
| prefill_2k | moe | 2140 | 118 | 1226 | 659 | 2081 | 71.6 |
| prefill_2k | attention | 1594 | 86 | 1026 | 586 | 2182 | 11.2 |
| prefill_2k | gemm | 342 | 54 | 1173 | 613 | 2105 | 33.6 |
| prefill_8k | norm_elementwise | 135 | 105 | 1131 | 575 | 2003 | 80.0 |
| prefill_8k | moe | 1066 | 118 | 1197 | 638 | 2074 | 89.4 |
| prefill_8k | attention | 2493 | 95 | 913 | 557 | 2204 | 6.2 |
| prefill_8k | gemm | 142 | 54 | 1087 | 558 | 2060 | 64.8 |
| prefill_32k | norm_elementwise | 163 | 106 | 1134 | 558 | 2070 | 81.0 |
| prefill_32k | moe | 1118 | 117 | 1208 | 652 | 2162 | 86.3 |
| prefill_32k | attention | 9714 | 99 | 997 | 599 | 2338 | 1.5 |
| prefill_32k | gemm | 180 | 53 | 1071 | 518 | 2145 | 58.9 |

Top kernels per phase (share of kernel time):

**decode_b1** (712935 dispatches)

-  22.1% moe              n= 49152     22.4 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-  14.0% gemm             n= 99232      7.0 us  `void wvSplitK_hf_sml_<__hip_bfloat16, 64, 2, 16, 8, 2, 1>(int, int, int, int, int, int, __`
-   9.0% moe              n= 49152      9.2 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-   8.8% attention        n= 49152      8.9 us  `void paged_attention_ll4mi_QKV_mfma16_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVC`
-   8.8% norm_elementwise n= 98304      4.4 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   6.3% moe              n= 49152      6.4 us  `void vllm::moe::topkGatingSoftmax<std::bfloat16_t, 16, 128, 8, 32, true, 0, (vllm::moe::Sh`
-   5.8% moe              n= 49104      5.9 us  `void aiter::opus_moe_sorting_entry<aiter::MoeSortingKernel<aiter::MoeSortingProblemEx<int,`
-   4.8% gemm             n= 49104      4.9 us  `void wvSplitK_hf_sml_<__hip_bfloat16, 64, 1, 16, 8, 4, 1>(int, int, int, int, int, int, __`

**decode_b8** (712935 dispatches)

-  28.0% moe              n= 49104     39.3 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-  16.0% moe              n= 49104     22.5 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-   7.7% attention        n= 49152     10.8 us  `void paged_attention_ll4mi_QKV_mfma16_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVC`
-   6.9% norm_elementwise n= 98304      4.9 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   6.9% gemm             n= 49104      9.7 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT32x16x512_MI16x16x1_SN_LDSB1_AFC0_AG0_AGGSU`
-   4.9% gemm             n= 49104      6.9 us  `hgemm_bf16_t16x32x64x9_ksd_w1x1x1_gm0_bias0_lnt_pft_0`
-   4.6% moe              n= 49152      6.5 us  `void vllm::moe::topkGatingSoftmax<std::bfloat16_t, 16, 128, 8, 32, true, 0, (vllm::moe::Sh`
-   4.2% moe              n= 49104      6.0 us  `void aiter::opus_moe_sorting_entry<aiter::MoeSortingKernel<aiter::MoeSortingProblemEx<int,`

**decode_b32** (713031 dispatches)

-  38.8% moe              n= 49104     85.2 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-  19.9% moe              n= 49104     43.8 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-   7.5% attention        n= 49152     16.4 us  `void paged_attention_ll4mi_QKV_mfma16_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVC`
-   5.6% gemm             n= 50128     12.1 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT32x32x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSU`
-   4.7% moe              n= 49104     10.3 us  `void aiter::opus_moe_sorting_entry<aiter::MoeSortingKernel<aiter::MoeSortingProblemEx<int,`
-   4.3% norm_elementwise n= 98304      4.8 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   3.5% gemm             n= 49104      7.8 us  `hgemm_bf16_t32x32x64x6_ksd_w2x2x1_gm0_bias0_lnt_pft_0`
-   3.0% moe              n= 49152      6.6 us  `void vllm::moe::topkGatingSoftmax<std::bfloat16_t, 16, 128, 8, 32, true, 0, (vllm::moe::Sh`

**decode_b128** (762135 dispatches)

-  37.8% moe              n= 49104    115.6 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-  19.3% moe              n= 49104     58.9 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-  13.7% attention        n= 49152     42.0 us  `void paged_attention_ll4mi_QKV_mfma16_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVC`
-   4.3% gemm             n= 49104     13.1 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x48x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSU`
-   3.7% gemm             n= 49104     11.4 us  `hgemm_bf16_t32x32x128x4_ks1_w2x2x1_gm4_bias0_lnt_pft_0`
-   3.2% norm_elementwise n= 98304      4.9 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   2.8% attention        n= 49104      8.6 us  `void paged_attention_ll4mi_reduce_kernel<__hip_bfloat16, __hip_bfloat16, 128, 128, 256, 3>`
-   2.4% moe              n= 49152      7.4 us  `void vllm::moe::topkGatingSoftmax<std::bfloat16_t, 16, 128, 8, 32, true, 0, (vllm::moe::Sh`

**decode_b256** (762135 dispatches)

-  32.4% moe              n= 49104    128.2 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-  22.8% attention        n= 49152     90.0 us  `void paged_attention_ll4mi_QKV_mfma16_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVC`
-  17.4% moe              n= 49104     68.9 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-   4.6% gemm             n= 49104     18.1 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x128x128_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGS`
-   3.8% gemm             n= 49104     15.0 us  `hgemm_bf16_t32x64x128x4_ks1_w2x2x1_gm4_bias0_lnt_pft_0`
-   3.4% attention        n= 49104     13.5 us  `void paged_attention_ll4mi_reduce_kernel<__hip_bfloat16, __hip_bfloat16, 128, 128, 256, 3>`
-   2.6% norm_elementwise n= 98304      5.2 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   1.9% moe              n= 49152      7.7 us  `void vllm::moe::topkGatingSoftmax<std::bfloat16_t, 16, 128, 8, 32, true, 0, (vllm::moe::Sh`

**prefill_2k** (14320 dispatches)

-  26.8% attention        n=   768   1888.1 us  `_fwd_kernel`
-  26.5% moe              n=   768   1864.5 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-  24.9% moe              n=   768   1751.9 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-  12.2% gemm             n=  1536    430.0 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-   2.6% norm_elementwise n=   752    188.2 us  `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_vi`
-   2.3% norm_elementwise n=  1536     79.5 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   2.1% attention        n=   768    150.8 us  `void vllm::reshape_and_cache_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVCacheDataT`
-   1.0% moe              n=   768     71.3 us  `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSorting`

**prefill_8k** (7160 dispatches)

-  56.8% attention        n=   384   6776.6 us  `_fwd_kernel`
-  15.7% moe              n=   384   1872.8 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-  14.7% moe              n=   384   1749.4 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-   7.2% gemm             n=   768    429.0 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-   1.6% norm_elementwise n=   376    191.7 us  `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_vi`
-   1.3% norm_elementwise n=   768     79.6 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   1.3% attention        n=   384    151.0 us  `void vllm::reshape_and_cache_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVCacheDataT`
-   0.6% moe              n=   384     71.7 us  `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSorting`

**prefill_32k** (7160 dispatches)

-  83.6% attention        n=   384  25983.5 us  `_fwd_kernel`
-   5.9% moe              n=   384   1837.4 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-   5.6% moe              n=   384   1739.8 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-   2.7% gemm             n=   768    423.6 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-   0.6% norm_elementwise n=   376    189.6 us  `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_vi`
-   0.5% norm_elementwise n=   768     79.5 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   0.5% attention        n=   384    151.5 us  `void vllm::reshape_and_cache_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVCacheDataT`
-   0.2% moe              n=   384     71.7 us  `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSorting`
