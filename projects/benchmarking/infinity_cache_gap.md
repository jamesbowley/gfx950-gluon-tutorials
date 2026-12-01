# How much other data clears the Infinity Cache

A kernel timed in a loop on the same inputs finds them in the cache from the second iteration on.
A rotating buffer avoids this. It keeps N copies (sets) of every tensor the kernel touches and uses
them in turn, so that other data passes through the cache between two uses of a set. This page
measures how much other data that has to be on MI355X, whose last cache level is the 256 MiB
Infinity Cache. It reports what the cache was observed to do, not how it works inside.

**In short:**
- **Data read once per visit is gone soon after the gap passes 256 MiB:** from 288 MiB when the
  data around it is reused too, from 304 MiB when it isn't.
- **Data re-read within a visit can survive up to 504 MiB.** When the data around it isn't
  re-read, it stays fully cached up to 352 MiB while the other data goes. When everything is
  re-read, part of it stays. A third read adds nothing to the second.
- **Nothing is cached from 512 MiB,** in any case.
- **Default stores take cache space like loads. `.cg` loads and `.cs` stores take none.**
- **Rule: count D as the bytes per set that install in the cache, and use the smallest N >= 2
  with (N - 1) x D >= 512 MiB.** A benchmark doesn't control how its kernel re-reads data, so the
  rotation has to cover the worst case.

## The question

Call the **gap** the amount of other data that passes through the cache between two uses of a
line. A 256 MiB cache that evicts the least recently used line (LRU) would keep a line whose gap is
under 256 MiB and lose it above. The experiment measures what fraction of the data is still cached,
against the gap.

## The model: a probe and a filler

- **The probe** (64 MiB) stands for any part of a rotating set that is used more often per visit
  than the rest: GEMM tiles that many workgroups re-read, or a small tensor that is reused.
- **The filler** (W MiB) stands for everything else that passes through the cache between two
  uses: the rest of the set, the other sets of the rotation, other kernels' traffic, and outputs.
  - **Streaming filler** is never reused. It stands for data used once.
  - **Reused filler** is one window, read every visit. It stands for the rest of the rotation.

None of the cases is a real kernel. Real kernels also differ in when their re-reads come and in how
their data is laid out in memory, and both change how much survives below 512 MiB (appendix). The
experiment gives the envelope that a rotation has to cover; the next phase checks the rule on real
kernels.

## The experiment

`mres/rotation_gap.py` runs, on one GPU, a repeating visit:

```
visit = the probe, read P times (P launches), then the filler
        streaming: one launch of window j of a ring of 16 windows (j = 0, 1, ..., 15, 0, ...)
        reused:    the same window every visit, read F times
```

Between two visits to a probe line the cache sees the rest of the probe, the filler and the start
of the probe again, so **the gap is 64 + W MiB** for every line. Two knobs, with the probe size
fixed and the filler windows back to back in memory:

1. **The gap,** set by the filler size W.
2. **Reads per visit** of the probe (P) and of the filler (F). Every read is its own launch.
   Repeats of the probe start one chunk over. The reused filler is re-read in pieces of at most
   32 MiB, each piece F times back to back, so a repeat finds its data still cached.

| panel | cases (P, F) | what it shows |
|---|---|---|
| A | (1, streaming), (2, streaming) | the probe against data used once |
| B | (1, 1), (2, 2) equal use; (2, 1), (3, 2) probe used once more | the probe against reused data |
| C | (1, streaming) with default loads, `.cg` loads, default stores, `.cs` stores | the filler's access kind |

Each point, and why each step is there:

1. **A flush: one read of 1 GiB that isn't used again.** Every point starts from the same, empty
   cache. 256 MiB of other data isn't enough to clear it: re-read data survives 504 MiB. 1 GiB is
   twice that.
2. **0.5 s of warm-up, untimed.** The first visits after the flush are a transition: the first
   misses everything, and write-back lags behind the first stores. That is a few visits out of
   14,000 to 30,000 per second, so the warm-up is a safeguard; the checks below show what it
   changes.
3. **1 s measured, HBM bytes from the GPU firmware counter** (`DramBandwidthAcc`, reads and
   writes, every 1 ms). The counter can't see one kernel, so the result is a mean over about
   1,000 windows. Bytes from HBM are the bytes that missed the Infinity Cache.
4. **The filler's cost and a floor are subtracted.** Each process measures the filler alone, for
   each access kind, and the probe alone (gap 64 MiB: it fits). Then:
   - streaming filler: **probe miss fraction** = (HBM per visit - filler cost - floor) / 64 MiB;
   - reused filler: **fraction of probe + filler from HBM** = (HBM per visit - floor - launch
     overhead) / (64 + W) MiB. The counter can't split probe from filler, so panel B reports them
     together. 1.0 means the whole rotation is cold.
5. **Writes:** the filler stores W bytes instead of loading them. A written filler line is evicted
   long before its window comes back, so in steady state it costs W bytes of write-back; its
   calibration confirms this (1.0000 HBM bytes per byte). The probe is still read, so its miss
   fraction shows whether written data takes cache space from other data.
6. **Gaps** 128 to 640 MiB, every 8 MiB from 240 to 520 MiB, and up to 1024 MiB for panel C. 3
   processes on 2 GPUs, run one at a time, each in its own shuffled order.

## The MRE

`mres/mre_rotation_gap.py` is the experiment cut down to 42 points in one process (about 1 min).
From `mres/`:

```
$ HIP_VISIBLE_DEVICES=0 python mre_rotation_gap.py
Fraction of the reused data read from HBM, against the gap (MiB) between two uses of A
                             256     288     360     464     504     512     576
A x1, streaming filler     0.002   0.978   1.002   1.002   1.002   1.001   1.002
A x2, streaming filler     0.003   0.003   0.186   0.315   0.972   1.003   1.003
A x1, filler x1            0.002   0.997   1.002   1.002   1.002   1.002   1.002
A x2, filler x1            0.002   0.780   0.847   0.907   0.986   1.002   1.002
A x1, .cg load filler      0.002   0.002   0.002   0.002   0.002   0.002   0.002
A x1, .cs store filler     0.004   0.004   0.005   0.007   0.008   0.008   0.010

With default loads and stores, data was still cached at a gap of 504 MiB, and gone in every case from 512 MiB.
Non-temporal filler (.cg, .cs) doesn't push A out: count only bytes that install in the cache.
Rotation: N sets of D cache-installing bytes give a shortest gap of (N - 1) x D, so use the smallest N >= 2 with (N - 1) x D >= 512 MiB.
```

"A x2, filler x1" reads 0.780 at 288 MiB: that is W / (64 + W), all of A cached and all of the
filler from HBM. The MRE doesn't subtract floors (under 0.01). Its gaps avoid multiples of 64 MiB
other than 512, where back-to-back filler windows clear even re-read data (panel A).

## Results

![Rotation gap](results/mi355x/rotation_gap/fig1_rotation_gap.png)

### A. The probe against data used once

| gap (MiB) | 256 | 264 | 272 | 288 | 304 | 352 | 360 | 384 | 464 | 504 | 512 | 520 to 640 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| probe read once | 0.000 | 0.000 | 0.62 | 0.98 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| probe read twice | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.18 | 1.000 | 0.31 | 0.97 | 1.000 | 1.000 |

(Probe miss fraction, median of 3 processes.)

- **Up to 256 MiB nothing is lost.**
- **Read once, the probe is fully cached up to 264 MiB and gone from 304 MiB.** It hits on every
  visit and the filler never does, so for a few MiB past 256 the cache gives up filler instead.
- **Read twice, it is fully cached up to 352 MiB and partly cached up to 504 MiB** (3% at
  504 MiB). In between, the amount goes up and down with the gap; at 384, 416 and 448 MiB it is
  fully gone. Those dips come from the filler windows being aligned (appendix).
- **From 512 MiB nothing is cached,** at every gap measured up to 640 MiB.

### B. The probe against reused data

| gap (MiB) | 256 | 264 | 272 | 304 | 320 | 352 | 384 | 400 | 464 | 480 | 504 | 512 | 520 to 640 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| probe 1, filler 1 | 0.000 | 0.477 | 0.911 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| probe 2, filler 2 | 0.000 | 0.243 | 0.472 | 0.790 | 1.000 | 0.965 | 1.000 | 0.938 | 1.012 | 1.008 | 1.000 | 1.000 | 1.000 |
| probe 3, filler 2 | 0.000 | 0.243 | 0.472 | 0.790 | 1.000 | 0.965 | 1.000 | 0.935 | 0.958 | 1.067 | 1.000 | 1.000 | 1.000 |
| probe 2, filler 1 | 0.000 | 0.394 | 0.765 | 0.789 | 0.800 | 0.818 | 1.000 | 0.960 | 0.905 | 0.935 | 0.984 | 1.000 | 1.000 |
| W / (64 + W) | - | 0.758 | 0.765 | 0.789 | 0.800 | 0.818 | 0.833 | 0.840 | 0.862 | 0.867 | 0.873 | 0.875 | - |

(Fraction of probe + filler from HBM, median of 3 processes. The last row is the value when all of
the probe is cached and all of the filler comes from HBM.)

- **Read once each, data goes soon after 256 MiB:** half of it at 264 MiB, all of it from 288 MiB
  (probe 1, filler 1).
- **Re-read, part of the data stays even when everything is re-read:** probe 2, filler 2 still has
  21% cached at 304 MiB and some up to 504 MiB.
- **Re-read when the data around it isn't, the probe stays fully cached.** With the probe read
  twice and the filler once, the result equals W / (64 + W) from 272 to 352 MiB: all of the probe
  cached, all of the filler from HBM.
- **A third read adds nothing.** Probe 3, filler 2 matches probe 2, filler 2 within 0.002 up to
  352 MiB.
- **Everything is gone from 512 MiB** in every case.
- **Values above 1** (up to 1.07 at 480 MiB): near the edge, even a repeat read 32 to 64 MiB after
  the first sometimes misses, so a visit moves more than one read of the data from HBM.

### C. The filler's access kind

| gap (MiB) | 256 | 288 | 320 | 384 | 448 | 512 | 640 | 1024 |
|---|---|---|---|---|---|---|---|---|
| default loads | 0.000 | 0.98 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| default stores | 0.000 | 0.99 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `.cg` loads | 0.006 | 0.006 | 0.006 | 0.006 | 0.006 | 0.006 | 0.007 | 0.007 |
| `.cs` stores | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

(Miss fraction of the probe, read once, against streaming filler of each kind.)

- **Default stores push the probe out like loads,** at the same gaps. Written data takes its full
  size in the cache.
- **`.cg` loads and `.cs` stores don't push it out,** even with 1 GiB of filler between visits.
  The 0.006 under `.cg` is about the size of the `.cg` filler's own L2 residue (its calibration
  reads 0.3 MiB per launch less than W), not lost probe data.

### Edges

| case | fully cached up to | fully gone from | longest gap with data cached |
|---|---|---|---|
| probe read once, streaming filler | 264 | 304 | 296 |
| probe read twice, streaming filler | 352 | 512 | 504 |
| probe 1, filler 1 | 256 | 288 | 280 |
| probe 2, filler 2 | 256 | 512 | 504 |
| probe 3, filler 2 | 256 | 472 | 464 |
| probe 2, filler 1 | 256 | 512 | 504 |
| streaming default stores | 256 | 320 | 288 |
| streaming `.cg` loads or `.cs` stores | 1024 | not reached | 1024 |

(Gaps in MiB; "every process" within 0.01 of 0 or 1. Full tables:
`results/mi355x/rotation_gap/summary.md`.)

## Checks

- **The filler costs what it should.** Filler alone, per process: default loads 1.0000 HBM bytes
  per byte plus 0.06 MiB per launch; default stores 1.0000; `.cs` stores 1.0011; `.cg` loads
  0.9999 less 0.3 MiB per launch.
- **The processes agree:** within 0.01 at 258 of 277 points, and within 0.04 at all of them. No
  replay was flagged as a stall (the sign of another process attaching to the GPU).
- **The two halves of each measured second agree** within 0.008, except for the probe read once
  against streaming filler at 272 to 296 MiB (up to 0.015): partly cached points that are still
  settling.
- **The warm-up changes little.** The same points with no warm-up and with 0.5 s
  (`results/mi355x/rotation_gap/warmup.md`):

  | case | gap (MiB) | no warm-up | 0.5 s | difference |
  |---|---|---|---|---|
  | probe read once | 264 / 272 / 360 / 464 / 512 | 0.000 / 0.649 / 0.998 / 1.000 / 1.000 | 0.001 / 0.620 / 1.000 / 1.000 / 1.000 | up to 0.029 |
  | probe read twice | 264 / 272 / 360 / 464 / 512 | 0.000 / -0.002 / 0.184 / 0.310 / 0.999 | 0.001 / 0.011 / 0.184 / 0.313 / 1.001 | up to 0.013 |
  | probe 3, filler 2 | 264 / 272 / 360 / 464 / 512 | 0.247 / 0.475 / 0.942 / 0.960 / 1.002 | 0.247 / 0.477 / 0.962 / 0.960 / 1.002 | up to 0.021 |

  The two larger differences are at partly cached points. Read once at 272 MiB still drifts during
  the measured second (0.664 to 0.634 with no warm-up); probe 3, filler 2 at 360 MiB doesn't drift
  but settles at a different value in each run. No edge moves.
- **The copied measurement code** (`mres/common/`) reproduces the original
  (`mre/timing_common/`) within 0.01 MiB per visit on three points.

## The rule

How long data stays depends on whether it is re-read within a visit and on how the data around it
is used, which a benchmark doesn't control: a GEMM re-reads tiles from workgroups on other XCDs by an amount that depends on
its sizes, tiles and launch order, next to an output written once. So a rotation has to give every
line a gap past the worst case: **512 MiB**, the first gap measured at which no case had data left.
(With the filler at random offsets, 0.2% was still cached at 512 MiB and none from 520 MiB:
appendix.)

In a rotation of N sets, the last line touched in one visit to a set can be the first touched in
the next, with only the other N - 1 sets in between. And only bytes that install in the cache count
towards the gap. Hence:

**Rule: let D be the bytes per set read with default loads or written with default stores (not
`.cg` loads or `.cs` stores). Use the smallest N >= 2 with (N - 1) x D >= 512 MiB.**

| D per set | sets | shortest gap |
|---|---|---|
| 40 MiB | 14 | 520 MiB |
| 64 MiB | 9 | 512 MiB |
| 144 MiB | 5 | 576 MiB |
| 512 MiB or more | 2 | D |

**Non-temporal inputs change D, not the gap.** A set of a 16 MiB tensor read with default loads
and a 512 MiB tensor read with `.cg` has a footprint of 528 MiB, and a footprint rule would give 2
sets. But only the 16 MiB install in the cache, so D = 16 MiB and N = 33.

**Not covered:** re-reading written data (an output read by the next kernel), other probe sizes, and
MI350X.

## Next phase

Apply the rule to every kernel in the benchmark set, and compare it with two less suitable rules:
ceil(L / D) + 1 sets (the bound for an LRU cache) and a total footprint of 2L. The comparison
should show the kernels where those rules leave data cached and this one doesn't.

## Reproducing

From `mres/`, one process at a time on an otherwise idle node (a process that opens the GPU empties
L2 on every busy GPU). Results go to `results/mi355x/rotation_gap/`.

```
HIP_VISIBLE_DEVICES=0 python mre_rotation_gap.py | tee ../results/mi355x/rotation_gap/mre.txt   # ~1 min
HIP_VISIBLE_DEVICES=0 python rotation_gap.py --plan warmup --tag w0      # ~2 min: no warm-up against 0.5 s
HIP_VISIBLE_DEVICES=0 python rotation_gap.py --tag p0                    # ~10 min each
HIP_VISIBLE_DEVICES=1 python rotation_gap.py --tag p1
HIP_VISIBLE_DEVICES=0 python rotation_gap.py --tag p2
python rotation_gap_plot.py              # fig1_rotation_gap.png, summary.md, summary.json
python rotation_gap_plot.py --warmup     # warmup.md
```

Run on 1 Dec 2026, MI355X.

## Appendix: earlier results

These came from `mre/gap_survival.py` (`mre/results/mi355x/gap/`), which re-reads the probe inside one
launch and has variants for timing and layout. Same method: flush, 0.5 s warm-up, 1 s measured,
3 processes on 2 GPUs.

**Re-reads inside one launch** ([figure](mre/results/mi355x/gap/fig1_survival.png)). Reading the
probe two or three times in one launch, each later pass one chunk over (so the re-read runs on
another XCD), gives the same edges as two launches: fully cached to 352 MiB, gone from 512 MiB, 1
to 3% left at 504 MiB. A third pass changes the amount, not the edges. Under `rocprofv3 --pmc` the
in-launch re-read costs 2.00 L2 misses per line (it reaches the Infinity Cache), against 1.01 for a
positive control re-read on the same XCD.

**The uniform ring** ([figure](mre/results/mi355x/gap/uniform/fig1_survival.png)). Launches of
64 MiB windows walking through a ring of F MiB, every line used alike. Data starts to go just past
256 MiB (4% at 258 MiB, 15% at 264 MiB) and is gone from 320 MiB, so the cache holds 256 MiB.
Reading the whole ring twice, by a second pass in the same launch, makes it go sooner, not later.
(With the re-reads in separate launches, probe 2, filler 2 in panel B, part of the data stays.)

**When the re-read comes** ([figure](mre/results/mi355x/gap/timing/fig1_survival.png)). Re-read at
once by the neighbouring workgroup, one pass later in the same launch, or by a second launch: the
edges are the same, but the later the re-read, the more survives in between (at 360 MiB, 63%, 44%
and 18% missed). Which workgroup does the second launch's re-read doesn't matter (within 0.006).

**The filler layout** ([figure](mre/results/mi355x/gap/layout/fig1_survival.png)). With each filler
window at a random 128 B offset, re-read data is no longer fully gone at 384, 416 and 448 MiB, so
those dips come from the aligned layout. The edges barely move: data starts to go at 352 MiB, 0.2%
is left at 512 MiB, none from 520 MiB.

**Why `rocprofv3 --pmc` can't measure L2 across launches.** In dispatch counting, the profiling
library ends every counted dispatch with a cache flush (`ACQUIRE_MEM` with L2 write-back and
invalidate, in `BuildCacheFlushPacket`), so every launch starts with an empty L2. `rocprofv3` has
no option to turn it off. Counts within one dispatch are correct.
