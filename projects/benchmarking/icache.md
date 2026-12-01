# Instruction cache: the flush kernel against rotating code copies

A kernel timed back to back runs from a warm instruction cache: nothing evicts its code between
dispatches. In a model, dozens of other kernels run in between. This page measures how much a warm
instruction cache flatters a kernel on MI355X, and whether ck_tile's `flush_icache` kernel
(`s_icache_inv` on 60 one-wave workgroups per CU) reproduces the cold case.

## The experiment

Kernel A is timed in a graph (`rotating.measure`: 0.5 s warm-up, 1 s of replays, kernel trace for
A's own duration, 1 ms firmware sampler for clock, power and HBM traffic) under eight conditions:

| Condition | Period | Where A's code comes from |
|---|---|---|
| warm | `[A]` | instruction cache |
| dummy | `[D, A]` | instruction cache; D is the flush kernel without `s_icache_inv` |
| flush | `[F, A]` | L2 (F invalidates the instruction caches) |
| copies_l2 | `[A_1 .. A_N]`, N x code of about 1 MiB | L2 |
| copies_mall | about 32 MiB of copies | Infinity Cache |
| copies_hbm | about 512 MiB of copies (at most 16,384 copies) | HBM |
| dummy_read | `[D, R, A]`, R = a 512 MiB read | instruction cache if it fits, else HBM |
| flush_read | `[F, R, A]` | HBM (the read evicts L2 and the Infinity Cache) |

The copies are the same binary loaded N times (`kernels.copies`, Triton's `load_binary`), so they
add no dispatch; each copy runs at its own code address. Each module load takes a 2 MiB device
allocation, so 8,000 copies take 16 GiB.

Kernels: a straight-line kernel (`kernels.make_straight`: one dependent chain of 4-byte VALU
instructions, 16 to 256 KB of code, 256 workgroups of 4 waves, so 1 wave per SIMD, or 1,024
workgroups, 4 waves per SIMD), and the skinny (6.2 KB of code) and square (15.9 KB) GEMMs with one
warm data set or a cold rotation over at least 1 GiB. Two repeats in shuffled order, GPU 0. The
straight kernel also reads `s_memtime` and `s_memrealtime` in every program, which gives the clock
inside the dispatch (2,340 to 2,395 MHz in every condition without the 512 MiB read).

## Cold code costs up to 33%, and the flush only gives the L2 part

![A's time and cycles against warm, by code size](mre/results/icache/icache.png)

Straight-line kernel, 1 wave per SIMD, A's traced duration in us (added time against warm in
brackets):

| Code | warm | flush | copies_l2 | copies_mall | copies_hbm |
|---|---|---|---|---|---|
| 16 KB | 8.44 | 8.88 (+5%) | 9.06 (+7%) | 9.62 (+14%) | 10.16 (+20%)* |
| 32 KB | 15.44 | 16.22 (+5%) | 16.30 (+6%) | 17.60 (+14%) | 19.00 (+23%) |
| 64 KB | 29.50 | 30.72 (+4%) | 30.70 (+4%) | 32.76 (+11%) | 35.38 (+20%) |
| 128 KB | 59.64 | 59.78 (0%) | 59.68 (0%) | 63.30 (+6%) | 68.10 (+14%) |
| 256 KB | 117.70 | 118.08 (0%) | 117.68 (0%) | 124.22 (+6%) | 133.68 (+14%) |

\* 16,384 copies of 16 KB is only 266 MiB, so part of it still came from the Infinity Cache.

With 4 waves per SIMD, code up to 64 KB shows no effect in any condition (at most 1%). The
other waves keep the SIMDs busy while the leading wave waits on instruction fetch. At 128 and
256 KB, code from the Infinity Cache costs 15% and 11%, and code from HBM 33% and 19%.

- **The flush reproduces code in L2, not code in HBM.** Flush and copies_l2 agree (within 2 points)
  at every size, but in a model the code is usually gone from L2 as well. At 64 KB the flush adds
  1.2 us against 5.9 us when the code comes from HBM.
- **Above 64 KB the flush does nothing.** Code larger than the 64 KB instruction cache is refetched
  from L2 on every pass even when warm, so warm, flush and copies_l2 are the same; only code that
  has left L2 costs more.
- **Where the code comes from is as intended.** HBM bytes per A, minus the warm condition's, is 0
  for copies_l2 and copies_mall and 1.00 to 1.03 times the code size for copies_hbm (32 to 256 KB).
  It is fetched from HBM once per dispatch, not once per XCD: the first XCD's miss puts it in the
  Infinity Cache, which is shared, and the other seven find it there.
- **It is not the clock.** The clock inside the kernel is the same in every condition, and the
  added cycles match the added time.

## The real GEMMs barely notice

| Kernel | Data | flush | copies_l2 | copies_mall | copies_hbm |
|---|---|---|---|---|---|
| skinny (6.2 KB) | warm | +1.4% | +1.1% | +1.0% | +1.3% |
| skinny | cold | +1.5% | -0.5% | +1.9% | -0.7% |
| square (15.9 KB) | warm | +1.2% | +0.3% | -0.3% | -1.0% |
| square | cold | -0.4% | +0.4% | +0.3% | +0.9% |

Their code is small and loops, so it is fetched once per wave and then reused. The skinny GEMM
with warm data is consistently about 0.25 us slower with any cold code (1%). Everything else is
within the 1 to 2% spread between repeats. (copies_hbm is capped at 16,384 copies: 97 MiB of skinny
code and 249 MiB of square code, so that code comes mostly from the Infinity Cache.)

## The flush kernel costs a dispatch, and moves the clock

- **Its own time:** F takes 4.3 to 4.4 us next to the straight kernel (up to 6.5 us next to the
  square GEMM), so each A costs 4.4 us more in event time. The dummy takes the same time to within
  0.1 us, so the dummy against flush comparison is fair without padding.
- **It changes the clock of power-bound kernels.** The square GEMM runs at the power limit (1,720
  MHz). With a dummy or flush kernel between dispatches it runs at 1,765 to 1,778 MHz, because the
  short low-power kernel lets the clock recover. A's cycles go up 2 to 5% while its time barely
  moves. The skinny GEMM with cold data goes the other way: 2,318 MHz against 2,380. The copies
  conditions leave the clock unchanged (1,720 to 1,726 MHz for the square GEMM).
  These GEMM clocks are the firmware's 1 ms averages over the whole period, D or F included, not
  the clock inside A (the GEMMs have no in-kernel stamps), so the cycle ratios derived from them
  are uncertain. What A's own traced time does show: with the dummy kernel in between, the square
  GEMM is 0.7% faster (183.6 against 184.8 us warm, 183.2 against 184.6 us cold).

## Flush plus a 512 MiB read: right for one wave per SIMD, but the read moves the clock

The cheap way to get code from HBM without copies: the flush, then a 512 MiB read (`make_read`,
87 us) to evict L2 and the Infinity Cache, then A. The read conditions ran for the straight
kernel and for the GEMMs with cold data only (the read would also evict warm data). A's traced
time against warm, and the clock inside the kernel:

| Kernel | Code | Waves/SIMD | dummy_read | flush_read | copies_hbm | Clock: warm, flush_read, copies_hbm |
|---|---|---|---|---|---|---|
| straight | 16 KB | 1 | +5% | +22% | +20% | 2,382, 2,319, 2,375 |
| straight | 32 KB | 1 | +3% | +21% | +23% | 2,388, 2,311, 2,385 |
| straight | 64 KB | 1 | +8% | +20% | +20% | 2,385, 2,340, 2,386 |
| straight | 128 KB | 1 | +15% | +15% | +14% | 2,388, 2,327, 2,393 |
| straight | 256 KB | 1 | +14% | +14% | +14% | 2,386, 2,358, 2,392 |
| straight | 16 to 64 KB | 4 | +6% | +6% | 0 to 1% | 2,360 to 2,371, 2,194 to 2,218, about 2,360 |
| straight | 128 KB | 4 | +38% | +37% | +33% | 2,387, 2,228, 2,366 |
| straight | 256 KB | 4 | +24% | +24% | +19% | 2,372, 2,291, 2,379 |
| skinny GEMM, cold data | 6.2 KB | - | -5% | -4% | -1% | 2,382, 2,357, 2,379 (firmware) |
| square GEMM, cold data | 15.9 KB | - | +2% | +2% | +1% | 1,669, 1,980, 1,669 (firmware) |

- **At one wave per SIMD, flush plus read matches the copies in time** (within 2 points), unlike
  the flush alone. Above 64 KB the flush adds nothing: the read alone (dummy_read) gives the same
  result, because the code no longer fits in the instruction cache anyway.
- **But part of the match is the clock.** The read lowers A's clock by 2 to 4%. In cycles, flush
  plus read is 1 to 6 points below the copies (1.168 to 1.191 against 1.200 to 1.229 at 16 to
  64 KB), and the lower clock makes up the difference in time.
- **With 4 waves per SIMD the read alone costs 6%**, all of it clock: the clock drops from about
  2,365 to 2,194 to 2,238 MHz, and A's cycles are unchanged (0.986 to 1.004). Copies show the real
  effect, 0 to 1%. Above 64 KB the read conditions overstate the copies by 4 to 5 points for the
  same reason.
- **For power-bound kernels the read moves the power state a lot.** The square GEMM's period
  averages 1,669 MHz at 1,401 W back to back, and 1,980 MHz (+19%) at 1,360 W with the read in
  between, because the read draws less power. That clock is the firmware's 1 ms average over the
  whole period [F, R, A], and the read is a third of it (92.5 of 286.7 us), so it is not A's own
  clock: the "21% more cycles" that follows from A's time (+2%) does not stand. What does stand is
  that the GPU leaves its power limit (1,360 against 1,401 W) and A is 1.8 to 2.4% slower. The
  skinny GEMM is 4 to 5% faster after the read, with almost the same clock; the cause is not
  established.
- **The cost:** each A costs 92 to 100 us more in event time (5 us flush plus an 87 to 93 us read),
  against 4.4 us for the flush alone and nothing for copies.

## rocprofv3 --pmc resets the instruction cache and L2 between dispatches

The counter pass planned to check where each condition's code comes from could not be used:
under `rocprofv3 --pmc` every counted dispatch starts with a cold instruction cache and a cold L2
(`mre/pmc_reset_check.py`, `mre/results/pmc_reset/summary.md`). Twenty back-to-back dispatches of
the same kernel all show the first dispatch's counts:

| Kernel | Counter | dispatch 1 | dispatches 2 to 20 |
|---|---|---|---|
| straight 16 KB | SQC_ICACHE_MISSES | 720 | 720 |
| straight 64 KB | SQC_ICACHE_MISSES | 2,448 | 2,448 |
| 1 MiB read | TCC_MISS_sum | 8,368 | 8,352 |
| 1 MiB read, read twice per dispatch | TCC_HIT_sum | 11,880 | 11,880 |

The 1 MiB buffer fits easily in L2, yet every dispatch misses all of it (8,352 lines of 128 B).
Reading it twice inside one dispatch adds 8,470 L2 hits and no misses, so the counters do see
reuse within a dispatch. Without the profiler the instruction cache does stay warm (warm is
faster than flush above). Translations are kept: the TLB counter check in [tlb.md](tlb.md) sees
zero UTCL1 misses when warm.

So `--pmc` cache counts describe a dispatch that starts with cold caches, whatever ran before
it. That is fine for a kernel's own reuse, but cannot show what one dispatch leaves for the next.
This study used the firmware sampler's HBM traffic instead.

## What to do

- **Kernels with small looping code (the GEMMs here):** a warm instruction cache changes nothing
  measurable. Do not add an icache flush: it costs a dispatch and can move the clock by 2 to 3%.
- **Kernels with a lot of straight-line code at low occupancy** (large unrolled bodies, one or two
  waves per SIMD): a warm instruction cache flatters them by 5 to 23%. The flush kernel measures
  only the smaller, L2-level part of that. To time the realistic case, rotate code copies with
  `kernels.copies` (no extra dispatch), sized past the Infinity Cache, or report both. Flush plus
  a 512 MiB read gets close in time at low occupancy, but only because the read also lowers the
  clock, and it overstates the effect at higher occupancy and for power-bound kernels.
- **Counters:** use `--pmc` for counts within a dispatch only.

## Reproducing

From `mre/`, on an idle GPU:

```bash
HIP_VISIBLE_DEVICES=0 python icache.py --out results/icache      # 108 points x 2 repeats, about 30 min
python icache.py --out results/icache --plot                     # summary.md, summary.json, icache.png
HIP_VISIBLE_DEVICES=0 python pmc_reset_check.py                  # the --pmc reset check, about 1 min
```

`icache.py --pmc` (the counter pass) still exists. It runs, but per the section above its
numbers show every dispatch cold.
