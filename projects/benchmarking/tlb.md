# TLB: does a cold translation cache slow a kernel?

Kernel launches do not reset the translation caches (UTCL0, UTCL1, UTCL2). A kernel timed on the
same buffers keeps its translations; in a model, the weights of every other layer pass through
between two uses of the same pages. With 2 MiB fragments and about 16,384 UTCL2 entries per XCD
(Chips and Cheese's MI300X figure), the TLB would cover about 32 GiB. This page measures whether
going past that matters on MI355X.

## The experiment

The TLB state is changed only through the size of the rotation, with no extra dispatch: the same
kernel runs back to back in a graph over a footprint of 1 to 128 GiB (`rotating.measure`, 0.5 s
warm-up, 1 s of replays, kernel trace, firmware sampler). The data is cold at every footprint, so
the only difference is how many translations the kernel needs between two visits to the same
pages: 512 2 MiB regions at 1 GiB, 65,536 at 128 GiB.

- **read64, read16:** a streaming read of D = 64 or 16 MiB per dispatch, walking one slab of the
  footprint's size (rot_read's ring, forward order). Each program also reads `s_memtime` and
  `s_memrealtime`, which gives the clock inside the dispatch.
- **skinny:** AITER's skinny GEMM (M = 64, N = 65536, K = 1024, D = 136 MiB), over separately
  allocated input sets (8 to 963 sets).

Two repeats per point, each in a fresh process (fresh allocations), GPU 0.

## No effect up to 128 GiB

![Time, cycles and HBM traffic against footprint](mre/results/tlb/tlb.png)

| Footprint | 2 MiB regions | read64 (us) | read16 (us) | skinny (us) |
|---|---|---|---|---|
| 1 GiB | 512 | 11.50 | 4.36 | 27.24 |
| 4 GiB | 2,048 | 11.64 | 4.36 | 27.64 |
| 16 GiB | 8,192 | 11.54 | 4.40 | 27.58 |
| 32 GiB | 16,384 | 11.54 | 4.38 | 28.28 |
| 64 GiB | 32,768 | 11.54 | 4.40 | 27.68 |
| 128 GiB | 65,536 | 11.56 | 4.36 | 27.64 |

- **The reads stay within 1%** from 1 to 128 GiB, in time and in cycles. There is no step at the
  32 GiB the 2 MiB estimate predicts.
- **The skinny GEMM stays within 1.5%**, except one 3.8% point at 32 GiB. Its own repeats at
  1 GiB spread from 26.60 to 27.88 us (±2%), and 64 and 128 GiB, further past the estimate, are
  back at +1.5%.
- **Everything else is held fixed:** HBM bytes per dispatch / D stays at 1.000 to 1.016, the
  firmware clock at 2,329 to 2,382 MHz, and power at 834 to 1,295 W depending on the kernel, the
  same at every footprint.

## The translation counters: cold translations are real, and rare

Counts per dispatch of read64 from a separate `rocprofv3 --pmc` run. Unlike the caches (see
[icache.md](icache.md)), `--pmc` does not reset translations between counted dispatches: the
1 GiB point shows no misses at all.

| Footprint | UTCL1 translation misses | UTCL1 translation hits | UTCL2 busy / GPU busy |
|---|---|---|---|
| 1 GiB | 0 | 1,054,720 | 0.002 |
| 128 GiB | 128 | 1,051,815 | 0.009 |

At 128 GiB each 64 MiB dispatch takes 128 translation misses: a cold TLB, as intended, but 128
misses spread over 32 shader engines in an 11.5 us kernel cost nothing measurable. A dispatch
touches 32 2 MiB regions, and every shader engine reads every region, so 2 MiB fragments that
were fully cold in every UTCL1 would give about 1,000 misses, not 128. And at 1 GiB, 512 regions
fit with zero misses. Both point to these allocations being mapped with fragments larger than
2 MiB (or more UTCL1 reach than assumed). This was not measured directly.

## What this means

- **Rotating buffers do not distort translations in a way that matters.** Even 128 GiB of
  rotation, about the per-GPU footprint of a large model's weights, does not change the time of a
  streaming read or a skinny GEMM. Weight translations in inference being cold costs nothing here.
- **The Chips and Cheese reach (16,384 entries, latency step at 64 MB) is for 4 KB pages.** Large
  `torch` allocations on MI355X get far more reach per entry.
- **Not covered:** memory with small fragments (host, managed or fragmented memory), scattered
  access across many regions per dispatch (paged KV cache), and very short kernels where a few
  misses are a larger share. A TLB effect could still appear there, but mostly from the
  kernel's own access within one dispatch, which no flush changes. What a benchmark then has to
  reproduce is the data layout (pool size, block scatter, allocator), not the TLB state left by
  earlier kernels.

## Reproducing

From `mre/`, on an idle GPU with at least 136 GiB free:

```bash
HIP_VISIBLE_DEVICES=0 python tlb.py --out results/tlb                  # 18 points x 2 repeats, about 15 min
HIP_VISIBLE_DEVICES=0 python tlb.py --out results/tlb --pmc --only 0,5 # UTCL1 counters, read64 at 1 and 128 GiB
python tlb.py --out results/tlb --plot                                 # summary.md, summary.json, tlb.png
```
