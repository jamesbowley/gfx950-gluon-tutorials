| phase | kernel/wall | comm | norm_elementwise | moe | attention | gemm | other |
|---|---:|---:|---:|---:|---:|---:|---:|
| decode_b32 | 1.00 | 0.0 | 9.3 | 66.7 | 12.0 | 11.7 | 0.3 |
| prefill_2k | 0.98 | 0.0 | 6.7 | 64.9 | 12.8 | 15.5 | 0.0 |
| prefill_8k | 0.98 | 0.0 | 5.4 | 52.4 | 29.7 | 12.6 | 0.0 |
| prefill_32k | 0.99 | 0.0 | 3.0 | 29.5 | 60.4 | 7.1 | 0.0 |

Power and clock by dominant kernel class (1 ms windows, class with most kernel time; fill = that class's summed kernel time / window time, above 100 % where kernels overlap):

| phase | dominant class | windows | fill % | socket W | XCD W | clk MHz | PPT % |
|---|---|---:|---:|---:|---:|---:|---:|
| decode_b32 | norm_elementwise | 207 | 38 | 867 | 262 | 2357 | 0.0 |
| decode_b32 | moe | 10252 | 68 | 865 | 257 | 2362 | 0.0 |
| decode_b32 | gemm | 32 | 35 | 860 | 267 | 2359 | 0.0 |
| prefill_2k | norm_elementwise | 52 | 48 | 1265 | 636 | 2159 | 23.1 |
| prefill_2k | moe | 2731 | 91 | 1285 | 699 | 2056 | 51.0 |
| prefill_2k | attention | 706 | 60 | 1314 | 729 | 2008 | 76.1 |
| prefill_2k | gemm | 477 | 48 | 1317 | 687 | 2100 | 35.6 |
| prefill_8k | norm_elementwise | 73 | 46 | 1216 | 633 | 2152 | 27.4 |
| prefill_8k | moe | 2791 | 91 | 1262 | 680 | 2006 | 50.6 |
| prefill_8k | attention | 1633 | 84 | 1419 | 849 | 1817 | 90.5 |
| prefill_8k | gemm | 526 | 47 | 1309 | 712 | 2016 | 43.5 |
| prefill_32k | norm_elementwise | 40 | 48 | 1212 | 607 | 2125 | 27.5 |
| prefill_32k | moe | 1354 | 91 | 1284 | 696 | 2077 | 54.5 |
| prefill_32k | attention | 2695 | 95 | 1362 | 882 | 1630 | 91.6 |
| prefill_32k | gemm | 221 | 47 | 1159 | 601 | 2039 | 23.1 |

Top kernels per phase (share of kernel time):

**decode_b32** (712937 dispatches)

-  39.0% moe              n= 49104     87.1 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-  20.0% moe              n= 49104     44.7 us  `void ck::kernel_moe_gemm<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::tensor`
-   7.6% attention        n= 49104     17.0 us  `void paged_attention_ll4mi_QKV_mfma16_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVC`
-   5.8% gemm             n= 50128     12.7 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT32x32x256_MI16x16x1_SN_LDSB0_AFC0_AG0_AGGSU`
-   4.6% moe              n= 49104     10.3 us  `void aiter::opus_moe_sorting_entry<aiter::MoeSortingKernel<aiter::MoeSortingProblemEx<int,`
-   4.2% norm_elementwise n= 98304      4.7 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   3.4% gemm             n= 49104      7.7 us  `hgemm_bf16_t32x32x64x6_ksd_w2x2x1_gm0_bias0_lnt_pft_0`
-   2.8% moe              n= 49152      6.2 us  `void vllm::moe::topkGatingSoftmax<std::bfloat16_t, 16, 128, 8, 32, true, 0, (vllm::moe::Sh`

**prefill_2k** (12816 dispatches)

-  32.7% moe              n=   768   1877.1 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-  30.5% moe              n=   768   1750.3 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-  15.0% gemm             n=  1536    429.8 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-  11.7% attention        n=   768    673.9 us  `aiter::fmha_fwd_hd128_bf16_causal_group`
-   3.2% norm_elementwise n=   752    187.3 us  `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_vi`
-   2.8% norm_elementwise n=  1536     80.1 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   1.3% moe              n=   768     72.4 us  `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSorting`
-   1.1% attention        n=   768     64.1 us  `void vllm::reshape_and_cache_flash_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVCach`

**prefill_8k** (12816 dispatches)

-  28.7% attention        n=   768   2047.8 us  `aiter::fmha_fwd_hd128_bf16_causal_group`
-  26.2% moe              n=   768   1867.3 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-  24.6% moe              n=   768   1752.9 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-  12.1% gemm             n=  1536    431.2 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-   2.6% norm_elementwise n=   752    188.2 us  `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_vi`
-   2.3% norm_elementwise n=  1536     80.4 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   1.1% moe              n=   768     77.9 us  `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSorting`
-   0.9% attention        n=   768     64.9 us  `void vllm::reshape_and_cache_flash_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVCach`

**prefill_32k** (6408 dispatches)

-  59.9% attention        n=   384   7430.7 us  `aiter::fmha_fwd_hd128_bf16_causal_group`
-  14.7% moe              n=   384   1819.2 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-  14.0% moe              n=   384   1735.0 us  `void ck::kernel_moe_gemm_2lds<ck::GridwiseMoeGemm<ck::tensor_layout::gemm::RowMajor, ck::t`
-   6.8% gemm             n=   768    421.7 us  `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x256x64_MI16x16x1_CMS_SN_LDSB0_AFC0_AG1_`
-   1.4% norm_elementwise n=   376    182.1 us  `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with_sizes_sub_unsqueeze_vi`
-   1.3% norm_elementwise n=   768     80.0 us  `void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 8, true, false`
-   0.6% moe              n=   384     74.0 us  `void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P23<aiter::MoeSorting`
-   0.5% attention        n=   384     64.0 us  `void vllm::reshape_and_cache_flash_kernel<__hip_bfloat16, __hip_bfloat16, (vllm::Fp8KVCach`
