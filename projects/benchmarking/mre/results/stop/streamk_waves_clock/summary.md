# Is the clock constant within a dispatch? (`streamk_waves_clock.py`)

AITER's gemm_pb kernel (256x256 tile, K = 8192) at M = 4096, N = 16 T, as in `streamk_waves.py`. Every workgroup reads s_memtime (its XCD's shader-clock cycles) and s_memrealtime (the 100 MHz clock) at its start and after its last stores, and its XCD (HW_REG_XCC_ID). A clock is cycles over 10 ns ticks, summed over the workgroups and sampled dispatches it covers. First wave: the workgroups that start before the first one ends (one workgroup per CU). Per run: 5 s warm, then 5 s of back-to-back replays, the stamps of the last replay of every ~100 ms batch.

## Findings (runs of 2026-12-14, MI355X 0000:05:00.0)

**Takeaway:** the clock is **not** constant within a dispatch. It follows the number of busy CUs within one 5 us
bin, so AITER's cost model is right to give each wave its own clock. Its `dp` over-prediction comes from its
cycles, not its clock.

- **The clock changes at each wave.** With randn inputs, the first wave of a 272-tile dispatch runs at 1720 MHz
  and its 16-workgroup last wave at 2393 MHz (1.40x). At 384 tiles the step is 1722 to 2107 MHz. With two full
  waves (512 tiles) both waves run at about 1645 MHz (1.00x, the control).
- **The change is immediate.** The loop-stamp traces show the clock dropping to its full-wave value within the
  first 5 us of every dispatch and rising to the last-wave value within 5 us of the first wave draining.
  Consecutive dispatches make a square wave (trace_272.png).
- **The firmware's 1 ms clock is the time average of these per-wave clocks.** The stamps' time-weighted clock
  is within 1-2% of the firmware's, which is why the 1 ms sampler could not tell the two apart.
- **Two controllers set the clock.**
  - A fast limiter (microseconds) sets it from the busy CUs and how much the inputs toggle: about 1720 MHz with
    256 CUs busy on randn, 2260-2380 MHz on zeros, up to the 2.39-2.43 GHz cap with few CUs busy.
  - The 1400 W power controller (milliseconds) acts on the average power. In about 4 ms blocks of full waves it
    pulls the clock from 1720 down to about 1400 MHz within 1.5 ms. After the switch to 16-tile dispatches
    the clock jumps to about 1800 MHz at once and takes about 2 ms more to reach 2390 MHz (probe.png). Back-to-back
    256-tile dispatches settle at 1649 MHz with the power limit engaged; partial last waves keep the average power
    lower (at the limit 2-26% of the time at 272, 320 and 528 tiles), so mostly only the fast limiter acts.
- **The cost model's per-wave clocks are close; its cycles are not.**
  - Clock, randn: within 0-7% of measured for the full waves (1743-1772 against 1649-1726 MHz) and the last waves
    (2392 against 2393 MHz at 272 tiles, 2154 against 2107 MHz at 384). It is furthest off (7%) where the power
    limit is engaged (448 and 640 tiles), because it applies the limit per wave, not to the average power.
  - Cycles: the model's cycles per workgroup are 12-16% **higher** than measured in every wave (for example 337
    against 294 thousand). In a single wave that is mostly hidden: the model's clock is also 7% high, and the
    dispatch has about 10 us of workgroup skew the model does not have (186.9 us against a mean workgroup of 177.2
    us). With two or three waves the excess adds up: `dp` is predicted 7-8% long at 272-384 tiles.
- **Not modelled: power that depends on the data.** With zeros the full waves run at 2258-2380 MHz, against the
  model's 1743-1772 MHz (27-37% higher).

**For the cost model** (a separate change in aiter):
1. Keep the per-wave (per-phase) clock.
2. Apply the 1400 W limit to the average power over the dispatch, and the fast cap (the `h`, `load0` term) to
   each wave.
3. Look at the cycles (`c`, `s0`) and at a per-dispatch skew term, so that `dp`'s error stops growing with the
   number of waves.
4. Data-dependent power stays out of scope; the README should say the clock law assumes randn-like inputs.

## What the stamps cost

Stamped kernel against the plain kernel on the same tensors (randn), events per replay, blocks in rotating order; ± is a 95% interval over the blocks. STAMP_EVERY 0: start and end stamps only.

| tiles | STAMP_EVERY | loop stamps per workgroup | plain us | stamped us | stamped vs plain % |
|---|---|---|---|---|---|
| 256 | 0 | 0 | 186.76 | 186.82 | +0.04 ± 0.15 |
| 256 | 1 | 63 | 186.76 | 189.00 | +1.20 ± 0.11 |
| 256 | 2 | 32 | 186.76 | 188.32 | +0.84 ± 0.14 |
| 256 | 4 | 16 | 186.76 | 187.64 | +0.47 ± 0.11 |
| 256 | 8 | 8 | 186.76 | 187.44 | +0.37 ± 0.11 |
| 272 | 0 | 0 | 305.20 | 305.57 | +0.12 ± 0.01 |
| 272 | 1 | 63 | 305.20 | 310.93 | +1.88 ± 0.01 |
| 272 | 2 | 32 | 305.20 | 309.15 | +1.29 ± 0.02 |
| 272 | 4 | 16 | 305.20 | 307.65 | +0.80 ± 0.01 |
| 272 | 8 | 8 | 305.20 | 306.88 | +0.55 ± 0.02 |

## The clock of each wave (start and end stamps)

First / middle / last: the clock of the workgroups of the first wave, the middle wave (3 waves only) and the last wave, mean over the eight XCDs (slowest XCD in brackets). Last / first: the ratio per XCD, mean (range). Time-weighted: the clock averaged over the dispatch's time (each wave weighted by its duration), the quantity the firmware averages. Firmware: the 1 ms metrics table over the same seconds. Cost model: AITER's a16w16 cost model's clocks for the full waves and the last wave of this dp kernel (it gives each phase its own clock). Mean of 2 runs.

### randn

| tiles | waves | us per dispatch | first-wave MHz | middle-wave MHz | last-wave MHz | last / first | time-weighted MHz | firmware MHz | at PPT limit | cost model full / last MHz |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 1 | 186.9 | 1649 (1614) | - | - | - | 1649 | 1657 | 1.00 | 1772 / 1772 |
| 272 | 2 | 308.5 | 1720 (1529) | - | 2393 (2368) | 1.397 (1.289-1.595) | 1995 | 2017 | 0.02 | 1770 / 2392 |
| 320 | 2 | 311.0 | 1726 (1525) | - | 2306 (2240) | 1.343 (1.240-1.594) | 1972 | 1986 | 0.21 | 1770 / 2350 |
| 384 | 2 | 322.7 | 1722 (1571) | - | 2107 (2002) | 1.228 (1.142-1.456) | 1892 | 1907 | 0.95 | 1766 / 2154 |
| 448 | 2 | 345.1 | 1695 (1607) | - | 1860 (1783) | 1.098 (1.060-1.190) | 1773 | 1789 | 1.00 | 1760 / 1986 |
| 512 | 2 | 369.4 | 1649 (1611) | - | 1643 (1610) | 0.996 (0.987-1.001) | 1646 | 1651 | 1.00 | 1756 / 1756 |
| 528 | 3 | 496.4 | 1715 (1526) | 1716 | 2377 (2353) | 1.392 (1.281-1.590) | 1887 | 1919 | 0.26 | 1755 / 2392 |
| 640 | 3 | 505.9 | 1698 (1583) | 1697 | 2056 (1963) | 1.214 (1.136-1.410) | 1800 | 1816 | 1.00 | 1743 / 2154 |

### zeros

| tiles | waves | us per dispatch | first-wave MHz | middle-wave MHz | last-wave MHz | last / first | time-weighted MHz | firmware MHz | at PPT limit | cost model full / last MHz |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 1 | 149.7 | 2258 (2215) | - | - | - | 2258 | 2261 | 0.00 | 1772 / 1772 |
| 272 | 2 | 261.4 | 2355 (2332) | - | 2433 (2428) | 1.033 (1.025-1.047) | 2391 | 2391 | 0.00 | 1770 / 2392 |
| 320 | 2 | 272.6 | 2355 (2335) | - | 2429 (2424) | 1.032 (1.024-1.046) | 2390 | 2390 | 0.00 | 1770 / 2350 |
| 384 | 2 | 274.3 | 2363 (2346) | - | 2418 (2410) | 1.023 (1.017-1.032) | 2389 | 2390 | 0.00 | 1766 / 2154 |
| 448 | 2 | 277.5 | 2380 (2365) | - | 2402 (2392) | 1.010 (1.007-1.013) | 2390 | 2391 | 0.00 | 1760 / 1986 |
| 512 | 2 | 292.2 | 2263 (2215) | - | 2239 (2179) | 0.990 (0.984-0.993) | 2251 | 2255 | 0.00 | 1756 / 1756 |
| 528 | 3 | 402.3 | 2359 (2326) | 2342 | 2430 (2422) | 1.030 (1.021-1.043) | 2375 | 2373 | 0.00 | 1755 / 2392 |
| 640 | 3 | 408.5 | 2380 (2363) | 2370 | 2426 (2420) | 1.019 (1.013-1.027) | 2391 | 2392 | 0.00 | 1743 / 2154 |

## Clock against cycles: the cost model's dp prediction per wave

Per workgroup of each wave: duration (us), shader-clock cycles (thousands) and clock, measured (mean over the wave's workgroups) against AITER's cost model for the same phase. Dispatch: measured us per dispatch against the cost model's prediction. A cycles ratio away from 1 with a clock ratio near 1 puts the error in the cycles, not the clock.

| fill | tiles | dispatch us: measured / model | first wave us: measured / model | first wave kcycles | first wave MHz | last wave us: measured / model | last wave kcycles | last wave MHz |
|---|---|---|---|---|---|---|---|---|
| randn | 256 | 186.9 / 190.1 (0.983) | 177.2 / 190.1 | 292 / 337 (0.867) | 1649 / 1772 (0.931) | - | - | - |
| randn | 272 | 308.5 / 332.9 (0.927) | 171.5 / 190.2 | 294 / 337 (0.874) | 1720 / 1770 (0.972) | 119.7 / 142.7 | 286 / 341 (0.839) | 2393 / 2392 (1.001) |
| randn | 320 | 311.0 / 338.5 (0.919) | 171.2 / 190.2 | 294 / 337 (0.875) | 1726 / 1770 (0.975) | 130.2 / 148.3 | 300 / 348 (0.861) | 2306 / 2350 (0.981) |
| randn | 384 | 322.7 / 351.3 (0.919) | 170.8 / 190.5 | 294 / 336 (0.873) | 1722 / 1766 (0.975) | 140.2 / 160.8 | 295 / 346 (0.851) | 2107 / 2154 (0.978) |
| randn | 448 | 345.1 / 364.3 (0.947) | 172.9 / 190.9 | 293 / 336 (0.872) | 1695 / 1760 (0.963) | 157.3 / 173.4 | 292 / 344 (0.849) | 1860 / 1986 (0.936) |
| randn | 512 | 369.4 / 382.3 (0.966) | 177.7 / 191.1 | 293 / 336 (0.873) | 1649 / 1756 (0.939) | - | - | - |
| randn | 528 | 496.4 / 525.2 (0.945) | 172.6 / 191.3 | 295 / 336 (0.879) | 1715 / 1755 (0.977) | 121.0 / 142.7 | 287 / 341 (0.843) | 2377 / 2392 (0.994) |
| randn | 640 | 505.9 / 545.2 (0.928) | 173.1 / 192.1 | 294 / 335 (0.877) | 1698 / 1743 (0.974) | 142.7 / 160.9 | 293 / 347 (0.845) | 2056 / 2154 (0.955) |
| zeros | 256 | 149.7 / 190.1 (0.788) | 145.3 / 190.1 | 328 / 337 (0.974) | 2258 / 1772 (1.274) | - | - | - |
| zeros | 272 | 261.4 / 332.9 (0.785) | 141.0 / 190.2 | 332 / 337 (0.986) | 2355 / 1770 (1.331) | 117.6 / 142.7 | 286 / 341 (0.839) | 2433 / 2392 (1.017) |
| zeros | 320 | 272.6 / 338.5 (0.805) | 140.9 / 190.2 | 332 / 337 (0.986) | 2355 / 1770 (1.331) | 128.3 / 148.3 | 312 / 348 (0.894) | 2429 / 2350 (1.034) |
| zeros | 384 | 274.3 / 351.3 (0.781) | 141.2 / 190.5 | 334 / 336 (0.992) | 2363 / 1766 (1.338) | 129.0 / 160.8 | 312 / 346 (0.900) | 2418 / 2154 (1.123) |
| zeros | 448 | 277.5 / 364.3 (0.762) | 142.4 / 190.9 | 339 / 336 (1.009) | 2380 / 1760 (1.352) | 130.4 / 173.4 | 313 / 344 (0.910) | 2402 / 1986 (1.209) |
| zeros | 512 | 292.2 / 382.3 (0.764) | 148.0 / 191.1 | 335 / 336 (0.998) | 2263 / 1756 (1.288) | - | - | - |
| zeros | 528 | 402.3 / 525.2 (0.766) | 145.3 / 191.3 | 343 / 336 (1.021) | 2359 / 1755 (1.345) | 119.2 / 142.7 | 290 / 341 (0.849) | 2430 / 2392 (1.016) |
| zeros | 640 | 408.5 / 545.2 (0.749) | 141.1 / 192.1 | 336 / 335 (1.002) | 2380 / 1743 (1.365) | 130.4 / 160.9 | 316 / 347 (0.913) | 2426 / 2154 (1.126) |

![clock of each wave](waves.png)

## The clock over a dispatch (loop stamps)

Each workgroup's stamped intervals (start, every STAMP_EVERY-th K-loop iteration, end) spread over 5 us bins measured from the dispatch's first workgroup start, summed over every sampled dispatch: clock = cycles / ticks in the bin (mean over XCDs, weighted by ticks). Full waves: the interior of the bins where at least 95% of the peak workgroups are busy (the first wave, and the middle one at 528 tiles). Last wave: the median over the second half of the bins where at most the last wave's workgroups are busy. Half-way: time after the last wave starts until the clock has moved half of the way from the full-wave clock to the last-wave clock. Start/end clock: the same runs' first-wave clock from the start and end stamps; waves run: the waves run without loop stamps (instrumentation check).

| fill | tiles | STAMP_EVERY | full-wave MHz | last-wave MHz | last / full | half-way us | start/end clock MHz | waves run MHz | trace vs waves run % |
|---|---|---|---|---|---|---|---|---|---|
| randn | 256 | 4 | 1649 | - | - | - | 1657 | 1649 | +0.48 |
| randn | 272 | 4 | 1704 | 2392 | 1.404 | 0 | 1731 | 1720 | +0.64 |
| randn | 384 | 4 | 1712 | 2106 | 1.230 | 0 | 1736 | 1722 | +0.80 |
| randn | 528 | 4 | 1711 | 2402 | 1.404 | 0 | 1727 | 1715 | +0.73 |
| zeros | 256 | 4 | 2257 | - | - | - | 2262 | 2258 | +0.16 |
| zeros | 272 | 4 | 2353 | 2433 | 1.034 | 0 | 2354 | 2355 | -0.06 |
| zeros | 384 | 4 | 2361 | 2416 | 1.023 | 0 | 2363 | 2363 | -0.00 |
| zeros | 528 | 4 | 2296 | 2422 | 1.055 | 0 | 2298 | 2359 | -2.58 |

![clock within a dispatch](trace.png)

Eight consecutive dispatches of one replay at 272 tiles (no averaging):

![272 tiles, consecutive dispatches](trace_272.png)

## How fast the clock follows the busy CUs (probe)

A 256-tile and a 16-tile dispatch of the same kernel: alt alternates them one by one; block runs about 4 ms of each. Per dispatch: the clock of all its workgroups (mean over XCDs), averaged over the sampled replays. Settled: the median clock over the last third of a block. 90%: time after the switch until a dispatch's clock has covered 90% of the step.

| fill | pattern | 256-tile MHz | 16-tile MHz | 90% of the step after (us) | socket W | at PPT limit |
|---|---|---|---|---|---|---|
| randn | alt | 1721 | 2390 | - | 1081 | 0.00 |
| randn | block | 1417 | 2385 | 1917 | 879 | 0.53 |
| zeros | alt | 2256 | 2413 | - | 723 | 0.00 |
| zeros | block | 2236 | 2404 | 150 | 670 | 0.12 |

![probe](probe.png)

