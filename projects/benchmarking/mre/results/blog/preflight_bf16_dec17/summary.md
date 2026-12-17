# BF16 preflight (MI355X)

Per kernel: one set of inputs checked against an FP32 matmul; then its rotating ring as a 4 ms graph, back to back for 120 s after the GPU cooled (up to 120 s). PPT: fraction of firmware ticks at the power limit from 2 s on.

| kernel | BDF | PMFW | A / B / C | MFMA | rel L2 vs FP32 | us | TFLOPS | PPT | clock MHz | socket W | socket C | limit W | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemm_lp_bf16 | 0000:95:00.0 | 0x4560b02 | torch.bfloat16 / torch.bfloat16 / torch.bfloat16 | v_mfma_f32_16x16x32_bf16 | 1.66e-03 | 137.444 | 500 | 0.000 | 2315 | 765 | 46.5 | 1400 | 120 |
| gemm_pb_bf16 | 0000:95:00.0 | 0x4560b02 | torch.bfloat16 / torch.bfloat16 / torch.bfloat16 | v_mfma_f32_16x16x32_bf16 | 1.66e-03 | 174.204 | 1578 | 0.996 | 1799 | 1401 | 61.5 | 1400 | 120 |
| skinny64_bf16 | 0000:95:00.0 | 0x4560b02 | torch.bfloat16 / torch.bfloat16 / torch.bfloat16 | v_mfma_f32_16x16x32_bf16 | 1.66e-03 | 200.676 | 342 | 0.018 | 2389 | 1240 | 50.3 | 1400 | 121 |

**Stop conditions:** none met, go ahead.

