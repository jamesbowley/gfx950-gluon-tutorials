# Tile size, padding fill and the clock: DeepSeek V4's split LM head on MI355X

**Status, December 16.** Candidate lead example for "when not to cap" (see
[the clock-cap plan](CLOCK_CAP_PLAN.md)). All numbers are from one set of runs on December 16;
reproduction at the end.

## In one paragraph

On a real, tuned BF16 shape, the best configuration of AITER's Gluon GEMM depends on the clock it
runs at. With no cap the GPU is power-limited, and the 256x256 tile with zero-filled padding is
fastest, 4.6 to 5.6% faster than the kernel as shipped. Any clock cap low enough to hold the kernels
at one clock (1,200 to 1,465 MHz here) makes the 128x256 tile look 6 to 12% better instead. A tuning
run done under such a cap would pick the wrong tile and would undervalue the zero-fill change. The
figure shows why: the larger tile's time falls in proportion to the clock, the smaller tile's does
not, and the two lines cross just below the clocks the power limit allows.

## The experiment

- **Shape:** x (M, 4096) @ w.T with w (64640, 4096), BF16, M = 320, 352 and 384. This is DeepSeek
  V4's LM head (vocabulary 129,280, hidden 4,096) split across two GPUs, at decode batch sizes. The
  shape and these M values are in AITER's tuned BF16 shape set, which tunes this N x K at every
  multiple of 32 up to M = 1024.
- **Kernel:** AITER's gfx950 Gluon compute-bound a16w16 kernel (a port of the tutorial's v9), at
  two tiles and with two ways of filling the padding of a ragged last M tile:

| | Padding fill | What the padded rows hold |
|---|---|---|
| clamp | as shipped: the row index is clamped to M - 1 | copies of the last real row (full-power MFMA work) |
| mask | `timing_common/masked.py`: a row mask on every load of A | zeros (masked buffer loads read zeros) |

- **Padding:** at M = 384 a 256-row tile computes 512 rows, so a quarter of its work is padding; a
  128-row tile computes exactly 384 rows, so masking cannot change it. At M = 320 and 352 both tiles
  pad (256-row: 38% and 31%; 128-row: 17% and 8%).
- **Waves:** every configuration fills its waves of workgroups to 99% (2 waves of 256x256 tiles, 3 of
  128x256), so wave quantization does not separate them.
- **Correctness:** clamped and masked outputs are bitwise identical for both tiles.
- **Protocol:** the post's harness. One process per M, the four configurations interleaved in
  shuffled 5 s blocks after a warm-up, 4 measured rounds, rotating copies of every tensor (each
  larger than the caches), random-normal inputs, graph replay timed with events. Clocks are the
  slowest XCD's, from the firmware's 1 ms samples. PPT: the fraction of time at the power limit.
- **Clock settings:** no cap, and caps of 2,080, 1,800, 1,750, 1,700, 1,650 and 1,500 MHz
  (`amd-smi set -L sclk max`), each checked in sysfs at the start and end of every run.

## The figure

![Time per call against the clock each configuration reached, for M = 320, 352 and 384](images/candidate-tile-padding-clock.png)

Each point is one configuration at one clock setting; the circled point is the fastest at that
setting. The left cluster is from the caps that bind (every configuration held at 1,200 to
1,465 MHz, PPT 0). The right cluster is from no cap and from the 1,800 and 2,080 MHz caps, which do
not bind: the GPU settles at its power-limited clocks (PPT about 1). No setting landed between
1,465 and 1,580 MHz.

## What it shows

### 1. The larger tile is compute-bound: its time follows the clock

The 256x256 lines fall almost in proportion to the clock across the whole range. As a measure, take
the clock elasticity of time, ln(t_low / t_high) / ln(f_high / f_low): 1 means the time scales fully
with the clock, 0 means the clock does not help.

| Tile | Held clocks (1,500 to 1,750 MHz caps) | From the 1,750 MHz cap to no cap |
|---|---|---|
| 256x256, clamp | 0.90 to 0.97 | 0.85 to 0.89 |
| 256x256, mask | 0.91 to 0.97 | 0.80 to 0.85 |
| 128x256, clamp | 0.65 to 0.70 | 0.32 to 0.39 |
| 128x256, mask | 0.65 to 0.69 | 0.30 to 0.38 |

The 256x256 tile reuses each loaded byte for more MFMAs, so nearly all of its time is MFMA work
(padded rows included), which runs on the compute clock.

### 2. The smaller tile is less compute-bound, and memory shows as the clock rises

The 128x256 tile moves more bytes per FLOP. At low clocks it still gains 0.65 to 0.70 of each clock
increase; above about 1,450 MHz only 0.30 to 0.39, because the time spent waiting on memory, which
runs on its own fixed clocks, does not shrink when the compute clock rises. Its line flattens while
the 256x256 line keeps falling, so the two cross, at about 1,560 to 1,600 MHz.

### 3. The larger tile, being compute-bound, gains from zero padding through a higher clock

Masking does not reduce the work. It adds a few instructions, and the cycle count of the 256x256 tile
is unchanged when the clock is held, and 1.0 to 1.4% higher with no cap. Its whole gain comes from
the clock: zero-filled rows draw less power than copies of real data, so the GPU can run faster.

| 256x256: mask against clamp | Time | Clock | Cycles (time x clock) |
|---|---|---|---|
| No cap, M = 320 / 352 / 384 | -5.6 / -4.6 / -4.6% | +6.9 / +6.2 / +6.1% | +1.0 / +1.4 / +1.1% |
| 1,750 MHz cap (held), M = 320 / 352 / 384 | -4.7 / -2.3 / -2.9% | +4.9 / +2.4 / +3.0% | +0.0 / +0.0 / +0.0% |

Because the tile is compute-bound, almost all of that extra clock turns into time. Even under a cap
that holds the clock well below the power limit, the masked kernel settles 2 to 5% higher: the cap
is a ceiling, and the clock below it still depends on the work.

With no cap, the shipped 256x256 kernel is held to about 1,580 to 1,610 MHz by its own power draw;
masked, the same tile reaches 1,660 to 1,720 MHz and moves to the winning side of the crossover.

### 4. A cap would choose the wrong tile, and the figure shows why

| M | Fastest with no cap | Fastest under any binding cap | The capped pick, run with no cap |
|---|---|---|---|
| 320 | 256x256, mask (185.6 µs) | 128x256, mask | 185.9 µs: +0.2%, a tie |
| 352 | 256x256, mask (187.0 µs) | 128x256, mask | 191.3 µs: 2.3% slower |
| 384 | 256x256, mask (189.9 µs) | 128x256 (clamp and mask identical) | 191.8 µs: 1.0% slower |

A tuning run under a binding cap gets three things wrong:

- **The tile.** It picks 128x256, 1.0 to 2.3% slower in real use at M = 352 and 384.
- **The value of zero padding.** Capped, masking is worth 1.8 to 4.7% on the 256x256 tile, and at
  M = 384 nothing on the 128x256 tile it picks; with no cap it is worth 4.6 to 5.6% and decides
  which tile wins.
- **The size of the difference.** Capped, the 128x256 tile looks 6 to 12% faster than the shipped
  kernel; with no cap the gap is 2.1 to 5.4%.

Why it flips: the two tiles' lines cross. A cap that binds puts every configuration on the low-clock
side of the crossover, where the smaller tile's lower padding and memory-friendlier schedule win
because memory waits are cheap there. With no cap, the power limit puts each configuration on the
high-clock side: the compute-bound 256x256 tile gains most from the clock, and zero padding raises
its clock further.

## Caveats

- **Caps behave like a switch on this GPU.** The 1,800 and 2,080 MHz caps did not bind; 1,750 MHz and
  below held every configuration at 1,200 to 1,465 MHz. The crossover between 1,465 and 1,580 MHz is
  read from the lines on either side, not measured at a held clock.
- **Time x clock does not predict a capped ranking.** Measured with no cap, the shipped kernel has
  the fewest cycles, which predicted it would win at a held clock; at a held clock it is the slowest
  configuration, 7 to 14% behind the fastest. Cycles taken at different clocks carry different
  memory costs.
- **The tile effect is modest; the padding effect is not.** The wrong tile costs up to 2.3%; the
  zero-fill change the cap undervalues is worth about 5%.
- **M = 320, 352 and 384 are not powers of two.** For an LM head, M is the number of sequences that
  need logits, which in decode is the batch size; serving frameworks pad decode batches to graph
  capture sizes in steps of 8 to 32, and AITER tunes these M values. At M = 512 there is no padding
  and the 256x256 tile wins clearly.
- **One GPU per M** (M = 320 on `0000:75:00.0`, 352 on `0000:05:00.0`, 384 on `0000:65:00.0`), one
  process per setting, 5 s blocks; paired 95% intervals on the time differences are 0.1 to 0.6
  percentage points.
- **Random-normal inputs.** Real LM-head inputs are the final hidden states, not random data.

## Test environment and reproduction

MI355X (VBIOS build 00193069, 1,400 W power limit), PyTorch 2.13.0+rocm7.14.0, Triton 3.9.0,
AITER's Gluon a16w16 kernel loaded from the AITER checkout used throughout the sweep
(`projects/benchmarking/mre/timing_common/kernels.py`). In `projects/benchmarking/mre/`:

```bash
# one GPU per M; the clock setting is whatever was set by hand on the host
HIP_VISIBLE_DEVICES=0 python3 blog_pad_tiles.py --groups m320 --out results/blog/pad_tiles_dec16/m320 [--suffix _sclk1750]
HIP_VISIBLE_DEVICES=1 python3 blog_pad_tiles.py --groups m352 --out results/blog/pad_tiles_dec16/m352 [--suffix _sclk1750]
HIP_VISIBLE_DEVICES=2 python3 blog_pad_tiles.py --groups m384 --out results/blog/pad_tiles_dec16/m384 [--suffix _sclk1750]
```

Caps were set on the host with `amd-smi set -g <0..7> -L sclk max <MHz>` and restored with
`amd-smi set -g <0..7> -L sclk max 2400` and `amd-smi set -g <0..7> -l AUTO`. The figure was drawn
from the run JSON in `results/blog/pad_tiles_dec16/m*/` (`clock_vs_winner_v2.png`).

## All measurements

Time per call, slowest-XCD clock and PPT for each configuration; the fastest per row in **bold**.

### M = 320

| Cap | 256x256, clamp | 256x256, mask | 128x256, clamp | 128x256, mask |
|---|---|---|---|---|
| 1,500 | 255.1 µs, 1,203 MHz, 0.00 | 245.1 µs, 1,254 MHz, 0.00 | 226.5 µs, 1,223 MHz, 0.00 | **224.2 µs**, 1,238 MHz, 0.00 |
| 1,650 | 239.2 µs, 1,287 MHz, 0.00 | 232.6 µs, 1,323 MHz, 0.00 | 213.6 µs, 1,308 MHz, 0.00 | **211.2 µs**, 1,327 MHz, 0.00 |
| 1,700 | 231.6 µs, 1,333 MHz, 0.00 | 222.1 µs, 1,393 MHz, 0.00 | 209.3 µs, 1,359 MHz, 0.00 | **207.4 µs**, 1,379 MHz, 0.02 |
| 1,750 | 225.5 µs, 1,379 MHz, 0.00 | 215.0 µs, 1,447 MHz, 0.00 | 203.6 µs, 1,424 MHz, 0.00 | **201.9 µs**, 1,443 MHz, 0.00 |
| 1,800 | 196.1 µs, 1,604 MHz, 1.00 | **183.4 µs**, 1,718 MHz, 1.00 | 185.6 µs, 1,713 MHz, 1.00 | 184.1 µs, 1,756 MHz, 0.80 |
| 2,080 | 196.1 µs, 1,607 MHz, 1.00 | 186.2 µs, 1,705 MHz, 0.72 | 187.1 µs, 1,730 MHz, 1.00 | **185.5 µs**, 1,720 MHz, 0.51 |
| none | 196.5 µs, 1,609 MHz, 1.00 | **185.6 µs**, 1,721 MHz, 1.00 | 188.6 µs, 1,736 MHz, 1.00 | 185.9 µs, 1,790 MHz, 1.00 |

### M = 352

| Cap | 256x256, clamp | 256x256, mask | 128x256, clamp | 128x256, mask |
|---|---|---|---|---|
| 1,500 | 248.3 µs, 1,240 MHz, 0.00 | 241.7 µs, 1,275 MHz, 0.00 | 226.2 µs, 1,263 MHz, 0.00 | **225.3 µs**, 1,271 MHz, 0.00 |
| 1,650 | 231.5 µs, 1,335 MHz, 0.00 | 225.9 µs, 1,366 MHz, 0.00 | 213.3 µs, 1,369 MHz, 0.00 | **212.4 µs**, 1,377 MHz, 0.00 |
| 1,700 | 226.2 µs, 1,371 MHz, 0.00 | 218.3 µs, 1,431 MHz, 0.00 | 209.0 µs, 1,420 MHz, 0.01 | **208.3 µs**, 1,428 MHz, 0.00 |
| 1,750 | 219.6 µs, 1,408 MHz, 0.00 | 214.5 µs, 1,442 MHz, 0.00 | 206.5 µs, 1,454 MHz, 0.01 | **205.7 µs**, 1,464 MHz, 0.00 |
| 1,800 | 198.1 µs, 1,581 MHz, 1.00 | **185.9 µs**, 1,705 MHz, 1.00 | 193.8 µs, 1,690 MHz, 0.53 | 193.2 µs, 1,705 MHz, 0.40 |
| 2,080 | 195.5 µs, 1,613 MHz, 1.00 | **190.0 µs**, 1,670 MHz, 0.44 | 196.8 µs, 1,714 MHz, 0.17 | 196.5 µs, 1,727 MHz, 0.12 |
| none | 196.0 µs, 1,609 MHz, 1.00 | **187.0 µs**, 1,710 MHz, 1.00 | 192.0 µs, 1,830 MHz, 1.00 | 191.3 µs, 1,869 MHz, 1.00 |

### M = 384

| Cap | 256x256, clamp | 256x256, mask | 128x256, clamp | 128x256, mask |
|---|---|---|---|---|
| 1,500 | 255.5 µs, 1,201 MHz, 0.00 | 250.8 µs, 1,224 MHz, 0.00 | **229.4 µs**, 1,223 MHz, 0.00 | **229.4 µs**, 1,223 MHz, 0.00 |
| 1,650 | 239.3 µs, 1,290 MHz, 0.00 | 232.3 µs, 1,328 MHz, 0.00 | **217.6 µs**, 1,318 MHz, 0.00 | **217.6 µs**, 1,318 MHz, 0.00 |
| 1,700 | 232.2 µs, 1,329 MHz, 0.00 | 228.1 µs, 1,355 MHz, 0.00 | **213.0 µs**, 1,364 MHz, 0.00 | **212.9 µs**, 1,364 MHz, 0.00 |
| 1,750 | 227.2 µs, 1,360 MHz, 0.01 | 220.6 µs, 1,401 MHz, 0.00 | **209.5 µs**, 1,398 MHz, 0.10 | **209.2 µs**, 1,397 MHz, 0.10 |
| 1,800 | 199.3 µs, 1,579 MHz, 1.00 | **190.0 µs**, 1,664 MHz, 1.00 | 191.7 µs, 1,732 MHz, 1.00 | 191.7 µs, 1,730 MHz, 1.00 |
| 2,080 | 198.6 µs, 1,587 MHz, 1.00 | **189.6 µs**, 1,662 MHz, 0.96 | 191.6 µs, 1,688 MHz, 0.38 | 191.7 µs, 1,689 MHz, 0.39 |
| none | 199.1 µs, 1,582 MHz, 1.00 | **189.9 µs**, 1,678 MHz, 1.00 | 191.9 µs, 1,774 MHz, 1.00 | 191.8 µs, 1,778 MHz, 1.00 |
