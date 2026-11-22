# LLM inference and training: power, clock and power-limiter state by phase

MI355X (gfx950), HIP device 4 = `0000:f5:00.0`, 1,400 W socket limit, idle 287 W. vLLM
0.32.1.dev0 (ROCm 10.2), aiter 0.1.24.post1, torch 2.14, rocprofv3 from ROCm 10.2. Model
Qwen3-30B-A3B (BF16, 128 experts, 8 active). Power, clock, busy and power-limiter (PPT)
residency come from the 1 ms firmware metrics sampler
([`../mre/timing_common/pm_sampler.py`](../mre/timing_common/pm_sampler.py)). Everything
runs in one container. The sampler's `CLOCK_MONOTONIC` timestamps line up with the phase
markers and with the rocprofv3 kernel trace.

The question this answers (mistake 4): at what clock and power-limiter state should a
kernel taken out of a model be benchmarked?

## Layout

| File | What it does |
|---|---|
| `phases.py` | Offline `LLM` driver. A warm-up pass first, then decode at batch 1/8/32/128/256 (128 tokens in, 1024 out) and prefill-only phases (2k/8k/32k-token prompts, `max_tokens=1`, `max_num_batched_tokens=32768`). Each phase lasts at least 10 s with 3 s idle before it. Writes `phases.json` and `pm.npz` |
| `serve_sweep.sh` | `vllm serve` plus `vllm bench serve --dataset-name random` (1024 tokens in, 256 out, `--ignore-eos`), at concurrency 1/8/32/128 and Poisson rates of 2/8/32 requests/s |
| `train_proxy.py` | Plain torch forward, backward and AdamW on 12 Qwen3-MoE layers (8.1 B parameters, 172 GiB peak memory), random tokens, 32k tokens per step, SDPA flash attention, experts via `torch._grouped_mm` |
| `analyze_phases.py` | Per-phase table (`summary.md`/`summary.json`) and `timeline.png`. Inference is not saturated, so every window in a phase counts; nothing is filtered on busy % |
| `attribute_kernels.py` | Kernel classes per phase from a rocprofv3 `--kernel-trace` run, plus power and clock of 1 ms windows grouped by their dominant kernel class (`attribution.md`) |

`PmSampler` now also accepts a list of PCI addresses, starting one sampler process per GPU.
It also makes output paths absolute, because its process runs with the working directory
set to `mre/`.

## Running

```bash
export HF_HOME=/home/jbowley/hf_cache VLLM_ROCM_USE_AITER=1 HIP_VISIBLE_DEVICES=4
python phases.py --out results/qwen3_aiter && python analyze_phases.py results/qwen3_aiter      # ~4 min
python phases.py --out results/qwen3_aiter_fa --attention-backend ROCM_AITER_FA                 # ~4 min
./serve_sweep.sh results/qwen3_serve_aiter && python analyze_phases.py results/qwen3_serve_aiter  # ~7 min
python train_proxy.py --out results/qwen3_train && python analyze_phases.py results/qwen3_train  # ~1 min
VLLM_ENABLE_V1_MULTIPROCESSING=0 rocprofv3 --kernel-trace --output-format csv \
    -d results/qwen3_aiter_trace/rocprof -o trace -- python phases.py --out results/qwen3_aiter_trace --min-s 4
python attribute_kernels.py results/qwen3_aiter_trace
```

Things that went wrong on the way, and are now handled:

- HIP numbers devices in a different order from rocm-smi. rocm-smi's GPU 7 (`f5:00.0`) is HIP
  device 4. With `HIP_VISIBLE_DEVICES=7`, the first run sampled an idle GPU (1% busy in every
  phase). `phases.py`, `serve_sweep.sh` and `train_proxy.py` now ask HIP for the PCI addresses
  of the devices they use (`pm_sampler.bdfs_of_visible_devices`).
- `VLLM_ROCM_USE_AITER` defaults to off. Without it, vLLM uses Triton MoE kernels. With it,
  vLLM uses aiter's CK MoE (`AiterExperts`), but attention still defaults to `ROCM_ATTN`,
  whose prefill path is a Triton `_fwd_kernel`. `ROCM_AITER_FA` has to be requested
  explicitly (see below: it is what changes prefill).
- rocprofv3 loses most records from vLLM's engine subprocess, which is terminated at
  shutdown. `VLLM_ENABLE_V1_MULTIPROCESSING=0` keeps the engine in-process.
- Each `vllm bench serve` client takes about 30 s to start. Serving phases are narrowed to
  the first-to-last window where busy, averaged over 0.5 s, is above 50%. The narrowed spans
  match the client's reported durations to within 0.5 s.

## Results

Socket, XCD and HBM power are means over the phase. "clk" is the busy-weighted mean XCD
clock. "slowest" is the slowest XCD's mean clock. PPT % is the fraction of firmware ticks
spent at the power limit. J/token is socket power divided by output tokens/s for decode and
serving, and by input tokens/s for prefill and training.

Mean power below 1,400 W does not mean the limiter is idle. The limiter acts on each 1 ms
tick. In prefill, 1 ms socket power swings between about 1,100 and 1,700 W (p99 1,450 to
1,590 W). Ticks at the limit average 1,340 to 1,400 W, and ticks off it 890 to 1,210 W. The
phase mean averages the two. The timeline plots show raw 1 ms power, the 1,400 W line, the
per-tick PPT clock limit and the fraction of ticks at the limit.

### Offline, aiter on, default attention (`ROCM_ATTN`), `results/qwen3_aiter`

| phase | tok/s | socket W | XCD W | HBM W | clk MHz | slowest XCD | PPT % | DRAM GB/s | mJ/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| decode_b1 | 229 | 526 | 142 | 115 | 2387 | 2370 | 0.0 | 1417 | 2294 |
| decode_b8 | 1254 | 737 | 213 | 179 | 2370 | 2342 | 0.0 | 2990 | 588 |
| decode_b32 | 3191 | 870 | 259 | 214 | 2366 | 2338 | 0.0 | 3832 | 273 |
| decode_b128 | 8877 | 984 | 323 | 228 | 2352 | 2316 | 0.2 | 4174 | 111 |
| decode_b256 | 13574 | 1025 | 375 | 220 | 2336 | 2297 | 1.6 | 3893 | 76 |
| prefill_2k | 94125 | 1146 | 622 | 119 | 2129 | 2060 | 44.8 | 1096 | 12.2 |
| prefill_8k | 56173 | 1007 | 575 | 89 | 2145 | 2093 | 36.5 | 647 | 17.9 |
| prefill_32k | 21844 | 1026 | 604 | 65 | 2310 | 2285 | 14.2 | 254 | 47.0 |

![timeline](results/qwen3_aiter/timeline.png)

### Offline, aiter on, `ROCM_AITER_FA` attention, `results/qwen3_aiter_fa`

Decode is unchanged, within 1%. Prefill is 1.2x, 1.7x and 2.5x faster at 2k, 8k and 32k
tokens, and now sits at the power limit:

| phase | tok/s | socket W | XCD W | HBM W | clk MHz | slowest XCD | PPT % | DRAM GB/s | mJ/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prefill_2k | 115355 | 1279 | 689 | 129 | 2056 | 1935 | 52.2 | 1251 | 11.1 |
| prefill_8k | 94159 | 1313 | 731 | 114 | 1954 | 1795 | 62.8 | 1006 | 13.9 |
| prefill_32k | 54623 | 1326 | 802 | 87 | 1793 | 1697 | 75.6 | 577 | 24.3 |

### aiter off (`VLLM_ROCM_USE_AITER=0`, Triton MoE), `results/qwen3_noaiter`

| phase | tok/s | socket W | clk MHz | PPT % | mJ/token | vs aiter on |
|---|---:|---:|---:|---:|---:|---|
| decode_b32 | 2581 | 859 | 2387 | 0.0 | 333 | 19% slower, same power, 22% more energy per token |
| prefill_8k | 53129 | 1028 | 2090 | 37.4 | 19.4 | 5% slower, same power-limiter state |

### Online serving, aiter on, `ROCM_ATTN`, `results/qwen3_serve_aiter`

| point | out tok/s | TTFT ms | TPOT ms | socket W | XCD W | clk MHz | slowest XCD | PPT % | mJ/out token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| concurrency 1 | 220 | 48 | 4.4 | 530 | 146 | 2386 | 2369 | 0.0 | 2408 |
| concurrency 8 | 1192 | 123 | 6.3 | 741 | 227 | 2359 | 2330 | 0.9 | 622 |
| concurrency 32 | 2878 | 270 | 10.1 | 877 | 293 | 2338 | 2305 | 4.6 | 305 |
| concurrency 128 | 6252 | 523 | 18.5 | 1010 | 390 | 2285 | 2240 | 13.5 | 162 |
| 2 req/s | 483 | 55 | 5.4 | 626 | 186 | 2373 | 2351 | 0.3 | 1297 |
| 8 req/s | 1866 | 68 | 11.6 | 832 | 274 | 2352 | 2320 | 0.5 | 446 |
| 32 req/s | 6805 | 114 | 31.3 | 1018 | 425 | 2292 | 2247 | 4.0 | 150 |

Mixed prefill and decode batches sit between the two offline extremes. At high
concurrency, the prefill chunks push the GPU onto the power limiter (13.5% at concurrency
128) and the clock down by about 100 MHz.

![serving timeline](results/qwen3_serve_aiter/timeline.png)

### Training proxy, `results/qwen3_train`

| phase | tok/s | model TFLOP/s | socket W | XCD W | HBM W | clk MHz | slowest XCD | PPT % | mJ/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train_2k (batch 16) | 44558 | 293 | 941 | 441 | 141 | 2232 | 2154 | 22.6 | 21.1 |
| train_8k (batch 4) | 37032 | 310 | 1003 | 516 | 126 | 2203 | 2133 | 21.0 | 27.1 |
| train_32k (batch 1) | 22214 | 347 | 1150 | 682 | 94 | 2220 | 2171 | 34.8 | 51.8 |

The training proxy runs at the same power level as prefill with `ROCM_ATTN`, but below
prefill with `ROCM_AITER_FA` (1280 to 1330 W). Its kernels are less efficient: the expert
GEMMs reach about 500 TFLOP/s against 1314 TFLOP/s for a dense GEMM of the same size. On
ROCm, `torch._grouped_mm` launches one hipBLASLt GEMM per expert. At 32k tokens, attention
backward dominates (`bwd_kernel_dk_dv` alone is 40% of kernel time). Treat these as a lower
bound on what a tuned training stack would draw.

### Kernel attribution (`attribution.md` in each `*_trace` directory)

Share of kernel time by class. Traced runs were 4 s per phase. vLLM throughput under the
tracer was within 11% of the untraced runs. Training steps were 5% slower at 32k and 16%
slower at 8k. At 2k they were three times slower, with the GPU busy only 26% of the time,
so train_2k's attribution is not representative.

| phase | MoE | attention | GEMM | norm/elementwise |
|---|---:|---:|---:|---:|
| decode_b1 | 43 | 18 | 19 | 20 |
| decode_b32 | 67 | 12 | 12 | 10 |
| decode_b256 | 55 | 28 | 11 | 6 |
| prefill_2k, ROCM_ATTN | 53 | 29 | 13 | 5 |
| prefill_32k, ROCM_ATTN | 12 | 84 | 3 | 1 |
| prefill_2k, AITER_FA | 65 | 13 | 16 | 7 |
| prefill_32k, AITER_FA | 30 | 60 | 7 | 3 |
| train_8k | 14 | 33 | 20 | 25 |
| train_32k | 6 | 65 | 10 | 15 |

Power and clock of 1 ms windows grouped by the class with the most kernel time, for prefill
with `ROCM_AITER_FA`:

| phase | dominant class | windows | socket W | XCD W | clk MHz | PPT % |
|---|---|---:|---:|---:|---:|---:|
| prefill_8k | MoE (CK `kernel_moe_gemm_2lds`) | 2791 | 1262 | 680 | 2006 | 50.6 |
| prefill_8k | attention (`aiter::fmha_fwd_hd128_bf16_causal_group`) | 1633 | 1419 | 849 | 1817 | 90.5 |
| prefill_32k | MoE | 1354 | 1284 | 696 | 2077 | 54.5 |
| prefill_32k | attention | 2695 | 1362 | 882 | 1630 | 91.6 |

In decode, the dominant class makes no difference to power (within 10 W at every batch size):
a decode step is about a thousand kernels of 5 to 85 us, so every 1 ms window averages a
mix of them. Prefill kernels last 0.4 to 7 ms, so their windows separate.

### 8 GPUs, tensor parallel 8, `results/qwen3_tp8_aiter`

This checks the multi-GPU path (eight samplers, aiter custom all-reduce) with the same model.
Values are means per GPU. The slowest-XCD column is the minimum over GPUs, and PPT % the
maximum.

| phase | tok/s | socket W | clk MHz | slowest XCD | PPT % |
|---|---:|---:|---:|---:|---:|
| decode_b32 | 5677 | 509 | 2389 | 2369 | 0.0 |
| decode_b256 | 32472 | 668 | 2385 | 2356 | 0.1 |
| prefill_8k | 155907 | 779 | 2319 | 2259 | 11.9 |

A 30B-A3B model split eight ways leaves each GPU lightly loaded. This run validates the
tooling and is not a deployment point. DeepSeek-V3 FP8 (about 690 GB) is still blocked: 383
GB of disk is free after the 57 GB Qwen3 download.

## Answer: what state to benchmark an extracted kernel at

- **Decode kernels** (MoE GEMM at small M, paged attention, skinny dense GEMMs, norms) run at
  2.34 to 2.39 GHz with the power limiter essentially never engaged (at most 1.6% at batch
  256), at 530 to 1025 W. Benchmarking them in isolation at full clock is representative.
  Their 1 ms power cannot be attributed to individual kernels.
- **Prefill kernels** run on the power limiter. With the production attention kernel
  (`ROCM_AITER_FA`), the GPU is at PPT 52 to 76% of the time and the mean clock is 1.79 to
  2.06 GHz. Within that, attention windows run at about 1.63 to 1.82 GHz with PPT about 90%,
  and MoE GEMM windows at about 2.0 to 2.08 GHz with PPT about 50%. A prefill kernel
  benchmarked cold, or in a short loop, sees 2.3 to 2.4 GHz: 15 to 30% more clock than it
  gets in the model. Benchmark it under sustained load until PPT residency matches (as in
  `s1_gates.py`), and report the clock.
- **Mixed serving** sits in between: 2.24 to 2.39 GHz, PPT up to 13.5% at concurrency 128.
- **Training** (this proxy) runs at 2.13 to 2.23 GHz, PPT 21 to 35%.
- The attention backend choice moves prefill from about 1,000 W and 2.1 GHz to about
  1,300 W and 1.8 GHz. Any comparison has to state the backend and `VLLM_ROCM_USE_AITER`.
  `phases.json` records both.
