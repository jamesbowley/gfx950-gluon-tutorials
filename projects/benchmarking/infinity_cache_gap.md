# How much other data clears the Infinity Cache

A kernel timed in a loop on the same inputs finds them in the cache from the second iteration on.
A rotating buffer avoids this. It keeps N copies (sets) of every tensor the kernel touches and uses
them in turn, so that other data passes through the cache between two uses of a set. This page
measures how much other data that has to be on MI355X, whose last cache level is the 256 MiB
Infinity Cache. It reports what the cache was observed to do, not how it works inside.

**In short:**
- **Data read once per visit starts to go as soon as the gap passes 256 MiB.** When everything is
  used alike, half of it is gone at 264 MiB and all of it by 288 MiB. Next to data that is never
  reused it lasts a little longer: fully cached to 264 MiB, gone by 304 MiB.
- **Data re-read within a visit can survive up to 504 MiB.** When it is a small part of the traffic
  and the data around it isn't re-read, it stays 100% cached up to a gap of 352 MiB: 64 MiB of
  probe plus 288 MiB of other data, more than the whole cache. The other data is evicted instead.
  When everything is re-read, part of it stays. When the re-read part is most of the traffic, it
  goes like data read once. A third read adds nothing to the second.
- **Nothing is cached from 512 MiB,** in any case.
- **Default stores take cache space like loads. `.cg` loads and `.cs` stores take none.**
- **Rule: give every input and output its own ring of copies.** If the cache hints are known, the
  installing tensors share N with (N - 1) x D_inst >= 512 MiB, D_inst being the bytes per launch
  that install, and each non-temporal tensor gets 2 GiB of its own copies for the L2 residue. If
  they are not known (tuning runs), every tensor gets 512 MiB of its own copies, rounded up to a
  power of two and capped at 2048. A benchmark doesn't control how its kernel re-reads data, so
  the rotation has to cover the worst case.
- **On the test kernels:** the square GEMM is cold under every rule. The skinny GEMM keeps 0.2% of
  its traffic in cache under hipBLASLt's and the LRU rule, none under either approach. A read with
  `.cg` loads keeps 15.5% in L2 unrotated, 1.4% and 2.4% under hipBLASLt's and the LRU rule, none
  under approach 1, and 1.5% under approach 2, because approach 2 also rotates its 4 KiB output.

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
| B | (1, 1), (2, 2) equal use; (2, 1), (3, 2), (3, 1) probe used more; (1, 2) filler used more | the probe against reused data |
| C | (1, streaming) with default loads, `.cg` loads, default stores, `.cs` stores | the filler's access kind |

**Why a 64 MiB probe.**
- **Its size doesn't set the edges.** In the earlier study, probes of 16 to 128 MiB, read once,
  gave the same edges ([cache_rotating_buffers.md](cache_rotating_buffers.md)).
- **L2 can't serve its repeats.** One launch puts 8 MiB through each XCD, twice that XCD's 4 MiB
  L2, so a re-read in a later launch has to come from the Infinity Cache.
- **It keeps all 2,048 workgroups busy**, with two 16 KiB chunks each.
- **It is small against 256 MiB,** so the filler sets the gap in fine steps and the probe stays a
  minority of the data.
- **Its floor is 0.1% of it.**

Re-read data at other probe sizes wasn't tested.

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

   For example, in process p0 the filler alone costs a = 1.0000 HBM bytes per byte plus
   b = 0.064 MiB per launch, and the floor is 0.063 MiB per probe launch.
   - **Probe read once, streaming filler, gap 320 MiB (W = 256):** a visit moves H = 320.114 MiB, so
     (320.114 - 256.064 - 0.063) / 64 = 1.000, all of the probe from HBM. With all of the probe
     cached, H would be 256.13 MiB and the result 0.000. Without subtracting the filler, the
     cold point would read 5.0; without the two small overheads, 1.002.
   - **Probe 2, filler 1, gap 320 MiB:** H = 256.619 MiB, with two probe launches (floor
     0.126 MiB) and eight filler pieces (8 x 0.064 = 0.509 MiB). So
     (256.619 - 0.126 - 0.509) / 320 = 0.800, which is W / (64 + W): all of the probe cached and
     all of the filler from HBM.
5. **Writes:** the filler stores W bytes instead of loading them. A written filler line is evicted
   long before its window comes back, so in steady state it costs W bytes of write-back; its
   calibration confirms this (1.0000 HBM bytes per byte). The probe is still read, so its miss
   fraction shows whether written data takes cache space from other data.
6. **Gaps** 128 to 640 MiB, every 8 MiB from 240 to 520 MiB, for panels A and B and for default
   loads and stores in panel C; `.cg` and `.cs` filler at nine gaps up to 1024 MiB. 3 processes
   on 2 GPUs, run one at a time, each in its own shuffled order.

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

**Why the read-twice result isn't an artefact.** A probe that stays 100% cached across 352 MiB of
other data is something an LRU cache of 256 MiB can't do. What was measured rules out the obvious
ways the experiment could fake it:
- **Only the second probe launch differs.** At 304 to 352 MiB, with the same filler and the same
  layout, the probe read once is fully gone (1.000) and read twice is fully cached (0.000).
- **The filler is installed in the cache.** Data read once goes from 304 MiB, and a uniform ring
  from 258 MiB (appendix); a filler that bypassed the cache couldn't push either out.
- **The counter counts the filler in full.** The filler alone costs 1.0000 HBM bytes per byte, and
  probe 2, filler 1 equals W / (64 + W) from 272 to 352 MiB: exactly the whole filler from HBM.
- **L2 can't hold the probe.** 64 MiB is twice all of L2 (8 XCDs x 4 MiB), and one launch puts
  8 MiB through each XCD's 4 MiB.
- **It reproduces** across 3 processes and 2 GPUs, and matches the earlier experiment, which
  re-read the probe inside one launch (appendix).

### B. The probe against reused data

| gap (MiB) | 256 | 264 | 272 | 304 | 320 | 352 | 384 | 400 | 464 | 480 | 504 | 512 | 520 to 640 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| probe 1, filler 1 | 0.000 | 0.477 | 0.911 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| probe 2, filler 2 | 0.000 | 0.243 | 0.472 | 0.790 | 1.000 | 0.965 | 1.000 | 0.938 | 1.012 | 1.008 | 1.000 | 1.000 | 1.000 |
| probe 3, filler 2 | 0.000 | 0.243 | 0.472 | 0.790 | 1.000 | 0.965 | 1.000 | 0.935 | 0.958 | 1.067 | 1.000 | 1.000 | 1.000 |
| probe 2, filler 1 | 0.000 | 0.394 | 0.765 | 0.789 | 0.800 | 0.818 | 1.000 | 0.960 | 0.905 | 0.935 | 0.984 | 1.000 | 1.000 |
| probe 3, filler 1 | 0.001 | 0.394 | 0.765 | 0.790 | 0.800 | 0.818 | 1.000 | 0.960 | 0.905 | 0.936 | 0.984 | 1.000 | 1.000 |
| probe 1, filler 2 | 0.000 | 0.133 | 0.249 | 0.902 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.004 | 1.000 | 1.000 |
| W / (64 + W) | - | 0.758 | 0.765 | 0.789 | 0.800 | 0.818 | 0.833 | 0.840 | 0.862 | 0.867 | 0.873 | 0.875 | - |
| 64 / (64 + W) | - | 0.242 | 0.235 | 0.211 | 0.200 | 0.182 | 0.167 | 0.160 | 0.138 | 0.133 | 0.127 | 0.125 | - |

(Fraction of probe + filler from HBM, median of 3 processes. The last two rows are the values when
all of the probe is cached and all of the filler comes from HBM, and the other way round.)

- **Read once each, data goes soon after 256 MiB:** half of it at 264 MiB, all of it from 288 MiB
  (probe 1, filler 1).
- **Re-read, part of the data stays even when everything is re-read:** probe 2, filler 2 still has
  21% cached at 304 MiB and some up to 504 MiB.
- **Re-read when the data around it isn't, the probe stays fully cached.** With the probe read
  twice and the filler once, the result equals W / (64 + W) from 272 to 352 MiB: all of the probe
  cached, all of the filler from HBM.
- **A third read adds nothing,** whether the filler is re-read or not. Probe 3, filler 2 matches
  probe 2, filler 2 within 0.002 up to 352 MiB, and probe 3, filler 1 matches probe 2, filler 1
  within 0.001 at almost every gap.
- **The mirror case isn't a mirror.** With the filler re-read and the probe read once (probe 1,
  filler 2), the result is close to 64 / (64 + W) only up to 272 MiB. From 288 MiB, where the
  re-read filler is 224 MiB, almost everything comes from HBM, and all of it from 384 MiB. So
  re-read data survives while it is a small part of what passes through the cache (the 64 MiB
  probe), not when it is most of it.
- **Everything is gone from 512 MiB** in every case.
- **Values above 1** (up to 1.07 at 480 MiB) mean a visit moved more than one read of the data from
  HBM, so some repeat reads missed as well. Only the cases with the filler read twice go above 1:
  probe 2, filler 2, probe 3, filler 2 and probe 1, filler 2. Probe 2, filler 1 and probe 3,
  filler 1 never do, although their probe repeats are the same. So the extra misses are repeats of
  filler pieces, evicted within the 32 MiB before their repeat: about 32 MiB of extra HBM traffic
  per visit at worst (probe 3, filler 2 at 480 MiB).

### C. The filler's access kind

| gap (MiB) | 256 | 264 | 272 | 280 | 288 | 296 | 304 | 320 | 384 | 448 | 512 | 640 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default loads | 0.000 | 0.000 | 0.616 | 0.619 | 0.978 | 0.994 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| default stores | 0.000 | 0.000 | 0.609 | 0.609 | 0.988 | 0.981 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `.cg` loads | 0.006 | - | - | - | 0.006 | - | - | 0.006 | 0.006 | 0.006 | 0.006 | 0.007 | 0.007 |
| `.cs` stores | 0.000 | - | - | - | 0.000 | - | - | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

(Miss fraction of the probe, read once, against streaming filler of each kind. Default loads and
stores are measured every 8 MiB from 240 to 520 MiB; `.cg` and `.cs` at the gaps shown.)

- **Default stores push the probe out like loads,** at the same gaps: fully cached to 264 MiB,
  gone from 304 MiB, and within 0.013 of loads in between. Written data takes its full size in
  the cache.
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
| probe 3, filler 1 | 256 | 512 | 504 |
| probe 1, filler 2 | 256 | 384 | 376 |
| streaming default stores | 264 | 304 | 296 |
| streaming `.cg` loads or `.cs` stores | 1024 | not reached | 1024 |

(Gaps in MiB; "every process" within 0.01 of 0 or 1. Full tables:
`results/mi355x/rotation_gap/summary.md`.)

## Checks

- **The filler costs what it should.** Filler alone, per process: default loads 1.0000 HBM bytes
  per byte plus 0.06 MiB per launch; default stores 1.0000; `.cs` stores 1.0011; `.cg` loads
  0.9999 less 0.3 MiB per launch.
- **The processes agree:** within 0.01 at 373 of 396 points, and within 0.04 at all of them. No
  replay was flagged as a stall (the sign of another process attaching to the GPU).
- **The two halves of each measured second agree** within 0.008, except for the probe read once
  against streaming loads or stores at 272 to 296 MiB (up to 0.015): partly cached points that are
  still settling.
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

**Every input and output gets its own ring of copies;** launch i uses copy i mod N_t of tensor t.
In a ring of N copies, the last line touched in one use of a copy can be the first touched in the
next, with only the other N - 1 launches in between. Non-temporal accesses don't push data out of
the Infinity Cache, but `.cg` loads keep about 10 MiB of a buffer read again in L2
([l2_residue.md](l2_residue.md)), so non-temporal tensors need rotating too. Two approaches,
depending on whether the cache hints are known.

### Approach 1: the hints are known

For benchmarking a kernel whose loads and stores are fixed.

1. **D_inst is the bytes per launch that install in the cache:** tensors read with default loads or
   written with default stores. `.cg` loads and `.cs` stores don't count.
2. **Every installing tensor gets the same N copies,** the smallest N >= 2 with
   (N - 1) x D_inst >= 512 MiB. Every launch moves all of D_inst, so each installing tensor gets at
   least 512 MiB of installing data between uses. When it is the only installing tensor, D_inst is
   its own size.
3. **Every non-temporal tensor gets copies of its own size up to 2 GiB,** the smallest N >= 2 with
   (N - 1) x s >= 2 GiB, for the L2 residue. On the 64 MiB `.cg` read that left nothing (33
   copies); 512 MiB left 1.0% and 1 GiB 0.3%. In a kernel that also makes default accesses, that
   traffic clears the residue anyway (the skinny GEMM's B: 0.3 MiB per launch with one copy), so
   2 GiB is conservative there.
4. **Tensors under 1 MiB are not rotated** (the read's 4 KiB of partial sums). Their reuse is at most
   their size per launch.
5. **If the counts don't divide each other** and their lcm, the rotation period, is long, round them
   up to powers of two, so the period is the largest count.

| D_inst per launch | installing copies | shortest gap |
|---|---|---|
| 40 MiB | 14 | 520 MiB |
| 64 MiB | 9 | 512 MiB |
| 144 MiB | 5 | 576 MiB |
| 512 MiB or more | 2 | D_inst |

**Non-temporal inputs change D_inst, not the gap.** A set of a 16 MiB tensor read with default
loads and a 512 MiB tensor read with `.cg` has a footprint of 528 MiB, and a footprint rule would
give 2 sets. But only the 16 MiB install in the cache, so the 16 MiB tensor needs 33 copies; the
512 MiB `.cg` tensor needs 5 for the L2 residue.

### Approach 2: the hints are not known

For tuning runs, where any combination of cache modifiers may be tried.

1. **Every tensor gets copies of its own size up to 512 MiB,** as if it were the only one in the
   launch that installs: the smallest N_t >= 2 with (N_t - 1) x s_t >= 512 MiB, non-temporal or not.
2. **Each count is rounded up to a power of two.** The counts then divide each other, the period is
   the largest count, and the graph runs one fixed set of combinations in the same order on every
   replay. Rounding uses up to twice the memory of the exact counts.
3. **Counts are capped at 2048.** Tensors of about 257 KiB or more are fully rotated; a smaller one
   gets 2048 copies and less than 512 MiB between uses, so it can save at most its size of HBM
   traffic per launch. The cap also bounds the graph: at most 2,048 launches per period, about
   20 ms per replay for a 10 us kernel.

**Limitations of approach 2:**
- **Capped tensors** (under about 257 KiB) are not fully rotated. The reproducer should list them
  with their share of D. This bounds bytes, not latency: a small tensor that every workgroup reads
  can stay cache-hot and matter more than its share.
- **Non-temporal tensors at 512 MiB can keep about 1 to 2% in L2** in a kernel whose every access is
  non-temporal. The residue, about 10 MiB, is spread over the copies; the 64 MiB `.cg` read kept
  1.0% at 9 copies (576 MiB) and 0.3% at 17 (1 GiB). Rounding to a power of two usually adds copies,
  which reduces it.

### What the two approaches give on the test kernels

| kernel | approach 1 | approach 2 |
|---|---|---|
| `gemm_pb` (A 64, B 64, C 32 MiB, default) | A, B, C 5 copies: 800 MiB, period 5 | A 16, B 16, C 32: 3.0 GiB, period 32 |
| `read64` (x 64 MiB `.cg`, out 4 KiB) | x 33 (2.1 GiB), out not rotated: period 33 | x 16 (1.0 GiB), out capped at 2048 (8 MiB): period 2048 |
| `skinny64_nt` (A 1, C 8 MiB default; B 1 GiB `.cg`) | A, C 58, B 3: 3.5 GiB, period 174 | A 1024, B 2, C 128: 4.0 GiB, period 1024 |

Both are measured on the test kernels in the next section.

**Not covered:** re-reading written data (an output read by the next kernel), re-read data at other
probe sizes, and MI350X.

## Checking the rule on the test kernels

`mres/mre_rotation_rule.py` runs the three test kernels under the two approaches and the two
common rules, and reports how much of each kernel's HBM traffic the rotation leaves served from
cache. Nothing is timed.

| kernel | shape | hints | per launch |
|---|---|---|---|
| `gemm_pb` | AITER a16w16, 4096 x 4096 x 8192, 256 x 256 tile | none | A 64, B 64, C 32 MiB |
| `read64` | 64 MiB read, 1,024 workgroups | `.cg` loads (default loads as a check) | x 64 MiB, out 4 KiB |
| `skinny64_nt` | AITER a16w16, M 64, N 65536, K 8192, 64 x 256 tile | `.cg` loads of B | A 1, B 1024, C 8 MiB |

**Rotation is per tensor.** Every input and output has its own ring of copies; launch i uses copy
i mod n of each. That lets each tensor be sized by how it is accessed:

| rule | copies | gemm_pb | read64 (.cg) | skinny64_nt |
|---|---|---|---|---|
| hipBLASLt (`--rotating 512`) | whole sets, N = ceil(512 MiB / D), D all bytes | 4 sets | 8 sets | 1 set |
| LRU any-order | whole sets, N = ceil(256 MiB / D) + 1 | 3 sets | 5 sets | 2 sets |
| approach 1 (hints known) | installing tensors share (N - 1) x D_inst >= 512 MiB; non-temporal 2 GiB of own copies | 5 of A, B, C | 33 of x | 58 of A and C, 3 of B |
| approach 2 (hints not known) | every tensor 512 MiB of own copies, powers of two, at most 2048 | 16, 16, 32 | 16 of x, 2048 of out | 1024 of A, 2 of B, 128 of C |

Each point: a graph of the rotation, a 1 GiB flush, 0.5 s of warm-up and 1 s of the HBM counter,
repeated round-robin. The lowest repeat is kept, because the counter covers the whole GPU and
traffic from other processes can only add to it. "Served from cache" is 1 - HBM / HBM(cold), with
cold a rotation with 2 GiB of data between uses of every copy.

![Rotation rules on the test kernels](results/mi355x/rotation_rule/fig2_rotation_rules.png)

(Labels: served from cache, copies of each tensor, memory. The y axis is linear below 0.1%, so 0
stays on it.)

| kernel | no rotation | hipBLASLt | LRU any-order | approach 1 | approach 2 |
|---|---|---|---|---|---|
| `gemm_pb` | 83.3% | cold (0.6 GiB) | cold (0.5 GiB) | cold (0.8 GiB) | cold (3.0 GiB) |
| `skinny64_nt` | 0.2% (2.1 MiB/launch) | 0.2% (1.0 GiB) | 0.2% (2.0 GiB) | cold (3.5 GiB) | cold (4.0 GiB) |
| `read64`, `.cg` loads | 15.5% (9.9 MiB/launch) | 1.4% (0.5 GiB) | 2.4% (0.3 GiB) | cold (2.1 GiB) | 1.5% (1.0 GiB) |
| `read64`, default loads | 100% | cold | cold | cold (9 copies) | not measured |

(% of the cold HBM traffic served from cache, memory in brackets. The default-load read is from the
sweep runs below.)

- **`gemm_pb`:** unrotated, 83% of its traffic comes from cache. 2 sets (160 MiB between uses)
  leave 1.8%; from 3 sets (320 MiB) it is cold, so every rule is enough. Approach 2 costs 3.0 GiB
  for the same result.
- **`read64` with default loads:** fully cached up to a gap of 192 MiB, cold from 256 MiB, the step
  of data used alike. The LRU rule's 5 sets land exactly on 256 MiB, with no margin.
- **`skinny64_nt`:** hipBLASLt sees 1 GiB per launch and doesn't rotate; the LRU rule's 2 sets
  barely help. Only A and C (9 MiB) install, so 2.1 MiB per launch stays cached (A, and some of
  C), 0.2% of the traffic. Both approaches make it cold. Approach 1 rotates A and C 58 times in
  0.5 GiB; as whole sets that would be 60 GiB.
- **`read64` with `.cg` loads:** nothing installs in the Infinity Cache, but about 10 MiB per launch
  stays in L2 when x is not rotated ([l2_residue.md](l2_residue.md)). Rotating x itself, the reuse
  falls roughly as one over the number of copies: 6.7% at 2, 2.2% at 5, 1.0% at 9 (512 MiB),
  0.3% at 17 (1 GiB), nothing at 33 (2 GiB). Approach 1 (33 copies) is cold; hipBLASLt and the LRU
  rule leave 1.4% and 2.4%.
- **Approach 2 leaves 1.5% on the `.cg` read, because it rotates the read's 4 KiB output.** With x
  at 16 copies in every case (`--out-check`):

  | copies of the 4 KiB output | `.cg` read served from cache |
  |---|---|
  | 1 | 0.4% |
  | 16 | 0.7% |
  | 2048 (approach 2's cap) | 1.5% |

  Default stores to fresh lines make more of the `.cg` data stay in L2. Why is not known: it is
  the same unexplained placement above the eviction end. A minimum size for approach 2 as well
  (tensors under 1 MiB not rotated) would leave 0.4% here.

![Rotation sweeps](results/mi355x/rotation_rule/fig1_rotation_rule.png)

(Lines: rotations at more gaps (`--sweep`); markers: where each rule lands in the comparison runs.
Approach 2's marker on the `.cg` read sits above the line because of the output copies.)

**Measuring on a shared node.** While this was written, another tenant's job held 191 GB on every
GPU and at times ran all eight at 100%. Its traffic and evictions made the counter read up to
0.4 D more and emptied L2 on every GPU. For default loads that only adds HBM traffic, so the lowest
repeat is safe; for `.cg` it can go either way, because an L2 clear lets more `.cg` data settle in
L2. On a busy node the LRU rule's `.cg` read measured 5.1%, against 2.4% idle. The runs above
started with every GPU idle and their repeats agree within 0.001 D.

**Next:** time the kernels with these rotations, once there is a timing method to trust.

## Reproducing

From `mres/`, one process at a time on an otherwise idle node (a process that opens the GPU empties
L2 on every busy GPU). Results go to `results/mi355x/rotation_gap/`.

```
HIP_VISIBLE_DEVICES=0 python mre_rotation_gap.py | tee ../results/mi355x/rotation_gap/mre.txt   # ~1 min
HIP_VISIBLE_DEVICES=0 python rotation_gap.py --plan warmup --tag w0      # ~2 min: no warm-up against 0.5 s
HIP_VISIBLE_DEVICES=0 python rotation_gap.py --tag p0                    # ~10 min each
HIP_VISIBLE_DEVICES=1 python rotation_gap.py --tag p1
HIP_VISIBLE_DEVICES=0 python rotation_gap.py --tag p2
HIP_VISIBLE_DEVICES=0 python rotation_gap.py --plan extra --tag e0       # ~4 min each: probe 3, filler 1;
HIP_VISIBLE_DEVICES=1 python rotation_gap.py --plan extra --tag e1       #   probe 1, filler 2; the rest
HIP_VISIBLE_DEVICES=0 python rotation_gap.py --plan extra --tag e2       #   of the store gaps
python rotation_gap_plot.py              # fig1_rotation_gap.png, summary.md, summary.json
python rotation_gap_plot.py --warmup     # warmup.md

# the test kernels (results in results/mi355x/rotation_rule/)
HIP_VISIBLE_DEVICES=4 python mre_rotation_rule.py --kernels gemm_pb,skinny64_nt --repeats 2 --tag approaches2  # ~1 min
HIP_VISIBLE_DEVICES=4 python mre_rotation_rule.py --kernels read64 --out-check --repeats 2 --tag outcheck      # ~40 s
HIP_VISIBLE_DEVICES=4 python mre_rotation_rule.py --kernels gemm_pb,skinny64_nt --sweep --tag sweep            # ~3 min
HIP_VISIBLE_DEVICES=4 python mre_rotation_rule.py --kernels read64 --read-cache "" --sweep --tag sweepread     # ~1.5 min
HIP_VISIBLE_DEVICES=4 python mre_rotation_rule.py --kernels read64 --sweep --tag sweepreadcg                   # ~1.5 min
python mre_rotation_rule_plot.py --bars approaches2,outcheck        # fig2_rotation_rules.png
python mre_rotation_rule_plot.py --markers approaches2,outcheck     # fig1_rotation_rule.png
```

Run on 1 and 2 Dec 2026, MI355X.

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
