# How big the rotating buffer has to be

A kernel timed in a loop on the same inputs finds them in the cache from the second iteration
on. A rotating buffer avoids this. It keeps N copies (sets) of every tensor the kernel touches
and uses them in turn, so that each dispatch finds its data gone from the cache. This document
measures how many sets are needed on MI355X, with checks on MI350X (section "MI350X"). The
timing method is the one from
[kernel_timing.md](kernel_timing.md): a graph replay with one event pair around it.

Let D be the bytes of one set (inputs and outputs) and L = 256 MiB, the Infinity Cache, which is
the last cache level. The published rule is a total footprint of at least 2L (CUTLASS; AMD's
`hipblaslt-bench --rotating 512` uses the same 512 MB). If the Infinity Cache were a 256 MiB LRU
cache, the way the data is reused would give two bounds:

- **Any access order:** the last line touched in one visit to a set can be the first touched in
  the next. Only the other N-1 sets pass through the cache in between, so N = ceil(L/D) + 1.
- **An order that repeats exactly:** every line's reuse distance is the whole footprint, so
  N = floor(L/D) + 1 is enough, and one set once D > L.

For D < L the 2L rule asks for more sets than either bound. Real kernels mostly followed the
any-order bound, but a few needed one set more. This page first tests the LRU model behind both
bounds directly with a probe experiment, which gives the gap the cache needs. It then checks that
gap against the read and GEMM sweeps.

**In short:**
- **Nothing survives 512 MiB of cached traffic between two uses of a line.** Only default loads
  and stores count; `.cg` and `.cs` loads and `.cs` stores put nothing in the cache. How to turn
  this into a rotating buffer for timing (copies per tensor, how many to average allocation) waits
  for a settled way to measure steady state ([stopping_method.md](stopping_method.md)): until then,
  a timing difference between two rings can come from when and where they were timed.
- **The Infinity Cache is not a 256 MiB LRU cache.** In the probe experiment, data
  survives up to 256 MiB of other traffic between two uses, as LRU predicts. Between 256 and
  384 MiB part of it still survives. Data that has been re-read survives longer: up to about
  512 MiB, and that also happens inside a plain rotation when a set mixes a small re-read tensor
  with tensors used once. Nothing survived a 512 MiB gap.
- **We don't know how the cache does it.** The measurements fit a replacement policy that
  protects data which has hit (static RRIP is the closest of nine policies simulated), but that
  is a hypothesis. The 512 MiB rests only on the longest gap measured.
- **A GEMM needs the full 512 MiB too.** Skinny K = 256 (40 MiB per set) reads 0.93 to 0.999 of
  its bytes from HBM at 8 to 10 sets (gaps of 280 to 360 MiB), depending on what ran before. Only
  from 14 sets (a 520 MiB gap) does it read 1.000 in every repeat.
- **Non-temporal accesses don't count.** A `.cg` load doesn't install the line, so it pushes
  nothing out of the cache. Counted as if they did, they leave the rest cached:
  - `skinny64_nt`'s 8 whole sets of 1,033 MiB leave its small tensors partly cached (0.998);
  - a ring of 64 MiB `.cg` reads keeps about 3% of its data in L2 at 9 sets (0.969).
- **Each allocation runs at its own speed.** Separately allocated sets of a cold ring (HBM/D 1.000)
  differ by up to 1.7% in one process, the same in two passes (correlation +0.96), and in a
  different order in a new process.
- **GEMMs are the better test.** If the cache protects re-read data, a GEMM exercises it: it
  re-reads the same tiles from workgroups on other XCDs, by an amount that depends on its sizes,
  tiles and order, and writes its output once. A plain read touches every line alike.
- **The cache remembers.** Between 256 and 384 MiB, how much survives depends on what ran just
  before.
- **Written data takes cache space like read data. `.cs` stores take none.**

## Four small experiments

Each experiment is one process on one idle GPU and takes 8 to 30 s. Run them from `mre/`
with `HIP_VISIBLE_DEVICES=<gpu>`; results go to `mre/results/mi355x/mre/`. They were run on
30 Nov 2026 with the node's 10 s monitoring poll switched off. Over 25 s, an L2 probe (`l2probe.hip`)
saw no clear while the GPUs were idle.

Any process that opens the GPU still empties L2 on every busy GPU when it starts and when it
exits, even on GPUs it never uses. So run one experiment at a time on the node. `timing_common/mre.py`
flags any replay that ran a stall longer than the rest.

**1. The gap needed** (`python cache_survival.py --r-mib 64 --sets 2 --reuse 1,2 --gaps 256,320,448,512`,
26 s). The probe is 64 MiB in two sets, against filler that is never reused. It is read once, or
twice with the second read from another XCD.

| gap (MiB) | 256 | 320 | 448 | 512 |
|---|---|---|---|---|
| read once: fraction missed | 0.002 | 0.004 | 1.002 | 1.002 |
| read twice: fraction missed | 0.002 | 0.002 | 0.948 | 1.002 |

An LRU cache would have lost everything at 320 MiB. Data read once is still there, and data read
twice is still 5% cached at 448 MiB. Nothing is left at 512.

**2. The gap on a GEMM** (`python rot_gemm.py --kernel skinny --k 256 --sets 6,7,8,9,10,14,24 --repeats 2`,
30 s). This is AITER's skinny GEMM at M = 64, N = 65536, K = 256, with D = 40 MiB. The shortest gap
is (N - 1) x 40 MiB, so 14 sets is the first count past 512 MiB. Each repeat visits the set counts
in a different order.

| sets | 1 | 6 | 7 | 8 | 9 | 10 | 14 | 18 | 24 |
|---|---|---|---|---|---|---|---|---|---|
| HBM / D, repeats | 0.117 | 0.125 | 0.65, 0.80 | 0.93 to 0.999 | 0.98, 0.999 | 0.994 to 1.000 | 1.000 | 1.000 | 1.000 |
| us | 7.0 | 8.3 | 8.9 to 9.3 | 10.15 to 10.40 | 10.25 | 10.27 to 10.30 | 10.27 to 10.41 | 10.37 | 10.32 to 10.37 |

(Two processes, two repeats each.)

- **14 sets, the first past a 512 MiB gap, is the first count cold in every repeat.** Between 8
  and 10 sets the result depends on what ran just before: 8 sets read 0.999 in one repeat and
  0.934 in the next.
- **Hot, it is 32% faster** (7.0 against 10.3 us). The smaller time differences between cold rings
  are not interpreted here.

**3. Allocation** (`python mre_alloc.py`, 8 s). The GEMM is AITER 128x128 at 4096 x 4096 x 7168,
with 144 MiB per set. There are 16 sets, each tensor its own allocation, and the ring is cold
(HBM/D 1.000). Each set's median time is taken over 64 laps, in two passes, under the kernel trace.

| | process 1 | process 2 |
|---|---|---|
| spread between sets (slowest - fastest) | 1.65% | 1.34% |
| SD between sets | 0.41% | 0.38% |
| pass-to-pass difference of one set (SD) | 0.08% | 0.09% |
| correlation of the two passes | +0.96 | +0.95 |
| error of an 8-set ring's mean (95th percentile) | 0.21% | 0.19% |

- **Each set keeps its speed within a process, and the order changes in a new one.** The set-by-set
  correlation between the two processes is -0.15. Their 16-set means agree within 0.03%.
- **It is not cache state.** The ring is cold, and sets larger than the 256 MiB cache show the
  same spread (`per_set_large`).

**4. Non-temporal loads don't push data out** (`python mre_nt.py`, 27 s). A 16 MiB tensor S with
default loads rotates over N copies. After each read of S comes a read of one 512 MiB tensor B,
with default or `.cg` loads. The table gives the fraction of S read from HBM.

| B's loads | N = 2 | 8 | 17 | 33 |
|---|---|---|---|---|
| default | 1.008 | 1.008 | 1.008 | 1.007 |
| `.cg` | 0.003 | 0.003 | 0.993 | 1.003 |
| no B | 0.004 | 0.004 | 0.873 | 1.004 |

With default loads, B flushes S even at N = 2. With `.cg`, S behaves as if B weren't there: it is
cached until (N - 1) x 16 MiB reaches 512 MiB. A set of S and B is 528 MiB, so counting B as if it
flushed the cache gives 2 sets and leaves S fully cached.

## The Infinity Cache is not a 256 MiB LRU

### The experiment: set the gap directly

Call the **gap** the distinct data that passes through the cache between two uses of a line. LRU
predicts a step: below 256 MiB the line is still cached, above it the line is gone. Rotation
relies on that step. `mre/cache_survival.py` measures what fraction survives at a chosen gap.

![The experiment](mre/results/mi355x/survival/fig1_method.png)

- **Two kernels alternate.** A probe kernel reads one of N probe sets of R MiB in turn, first
  chunk to last. A filler kernel after each streams W MiB that is never reused: window j mod 32
  of a ring of 32 W, so a filler line comes back only after more than 2 GiB.
- **The gap is the same for every probe line.** Between two uses of a line the cache sees the
  rest of its set, one filler, the other N - 1 sets with their fillers, and the start of its set
  again. That is N x (R + W), whatever the line's position. The kernels of a stream run in order,
  so the sequence is exact. W is the dial.
- **Measurement.** HBM bytes per probe and filler pair in steady state, from the firmware counter:
  a graph of 384 dispatches for every point, 0.5 s warm-up, 1 s measured.
- **What's subtracted.** Filler lines always miss, so the filler costs a known amount. Each process
  measures it with filler-only points: 1.000 HBM bytes per filler byte, plus 0.06 MiB. It also
  measures a floor of 0.063 MiB per dispatch with a probe that fits. Then
  probe miss fraction = (HBM per pair - filler - floor) / R. It runs from 0 (all cached) to 1.
- **Variants.**
  - Filler as reads, default stores or `.cs` stores.
  - The probe read 1, 2 or 3 times per dispatch. Later passes are shifted by one chunk, so each
    line is re-read by the next workgroup, on another XCD. The re-read misses L2 and goes to the
    Infinity Cache (checked below).
  - R = 16 to 128 MiB and N = 2 to 4.
- **Placement.** Each process allocates afresh and runs its points in its own shuffled order.
  The headline curve uses 7 processes on two GPUs, the others 3 processes each
  (`mre/survival_jobs.py`, `mre/results/mi355x/survival/`).

### The survival curve

![Survival curve](mre/results/mi355x/survival/fig2_survival.png)

| gap (MiB) | 256 | 272 | 288 | 320 | 336 | 352 | 384 | 400 | 448 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|
| read once (7 processes) | 0.000 | 0.07-0.32 | 0.00-0.97 | 0.15-1.00 | 0.83-1.00 | 0.79-1.00 | 1.000 | 1.000 | 1.000 | 1.00 |
| read twice | 0.000 | 0.01 | 0.000 | 0.000 | 0.739 | 0.860 | 1.000 | 0.818 | 0.946 | 1.00 |
| read three times | 0.000 | 0.001 | 0.000 | 0.002 | 0.647 | 0.813 | 1.000 | 0.782 | 0.872 | 1.00 |
| `.cs` store filler, read once | 0.000 | 0.000 | 0.000 | 0.001 | - | 0.000 | 0.000 | - | 0.000 | 0.00 |

(Miss fraction of a 64 MiB probe, N = 2. Read filler unless stated; ranges are over processes.)

- **Up to a 256 MiB gap nothing is lost,** in every configuration, as LRU predicts. That rules
  out random replacement. Every filler miss would then evict a random line, and the simulation
  of it loses half the probe at 240 MiB.
- **Data read once is fully gone only from 384 MiB, whatever the history.** Between 256 and
  384 MiB it partly survives, and processes disagree: from 0.00 to 0.97 at 288 MiB. The next
  section shows why.
- **Data read twice survives a longer gap.** It is fully cached up to 320 MiB. Then it follows a
  sawtooth: cold at 384 and 512 MiB, but partly cached again at 392 to 448 MiB. It is cold for
  good only from 512 MiB. Unlike data read once, it is reproducible: 7 processes on two GPUs
  agree to the third decimal (0.859 to 0.861 at 352 MiB).
- **A third read adds little.** It is slightly more cached than two reads (0.81 against 0.86 at
  352 MiB), with the same edges. The protection saturates after one hit.
- **Writes count like reads.** Write filler with default stores goes cold at the same gaps as
  read filler, so a GEMM's output C takes its full size in the cache.
- **`.cs` stores take no Infinity Cache space.** With `.cs` write filler the probe stays cached
  (0.001 or less) at every gap up to 640 MiB.

### It remembers: hysteresis

The once-read scatter comes from history. `cache_survival.py --prime 128,640` measures each gap
right after 0.5 s at a gap that fits (128 MiB) or one that doesn't (640 MiB), in the same
process. The target point then gets its own 0.5 s warm-up and 1 s measurement.

![Hysteresis](mre/results/mi355x/survival/fig2b_hysteresis.png)

| gap (MiB) | 272 | 280 | 288 | 304 | 320 | 336 | 352 |
|---|---|---|---|---|---|---|---|
| read once, after a hot state | 0.07 | 0.36 | 0.35 | 0.54 | 0.73 | 0.87 | 0.91 |
| read once, after a cold state | 0.30 | 0.54 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 |
| read twice, after either | - | - | - | - | 0.00 | 0.74 | 0.86 |

(3 processes each; the cold-primed and twice-read values agree within 0.01.)

- **The state persists through 1.5 s and thousands of visits.** After a hot state, data read
  once keeps getting hit, so it stays protected and partly survives gaps up to 350 MiB and more.
  After a cold state it keeps missing, gets no protection, and is gone from about 300 MiB.
- **Data read twice has no memory.** Its second read hits in every visit, so every line is
  re-protected whatever happened before.
- **For benchmarking this means a rotation in the zone gives a result that depends on what ran
  before it.** That is the process-to-process and run-to-run scatter seen in the GEMM sweeps
  below. A rotation sized past the zone doesn't have the problem.

### What replacement policy could do this (a hypothesis)

The 512 MiB doesn't depend on this section: it is only the longest gap measured. But a policy that
fits says which kernels are likely to need the margin. Replacement policies that keep data which
has been hit ahead of data streamed through once are usually called scan-resistant; RRIP is the
best-known family. `mre/policy_sim.py` simulates nine policies on a scaled-down 256 MiB set-associative cache. For
each policy it sweeps the associativity, the set index (linear or hashed) and the policy's own
parameters. Each one is fed the exact access sequence of every measured point (245 points: all
probe sizes, set counts, read counts and the hysteresis pairs). It is scored by the distance from
each measurement to the band between a cold-start and a hot-start simulation.

| policy (best configuration) | RMS error | worst error |
|---|---|---|
| static RRIP, hit promotes to 0: 8-way, hashed, 2-bit, insert at RRPV 1 | 0.153 | 0.56 |
| static RRIP, hit decrements by 1 (frequency): 4-way, 2-bit, insert at RRPV 1 | 0.194 | 0.54 |
| LRU or tree pseudo-LRU (4-way) | 0.230 | 1.00 |
| random replacement | 0.324 | 0.66 |
| dynamic RRIP (set dueling SRRIP/BRRIP) | 0.399 | 0.77 |
| dynamic insertion (set dueling LRU/BIP) | 0.483 | 0.93 |
| bimodal RRIP | 0.515 | 0.89 |
| bimodal insertion (BIP) | 0.600 | 0.99 |

![Model](mre/results/mi355x/survival/fig2c_model.png)

**How static RRIP produces each observation.** Every line carries a 2-bit re-reference
prediction value (RRPV, 0 to 3). New lines go in at 1, and a hit sets the line to 0. The victim is
a line at 3; if there is none, every line in the set ages by one first.
- **Up to 256 MiB:** nothing has to be evicted.
- **Re-read data is protected:** a line that hit needs three agings to be evicted, a line
  inserted fresh only two. So re-read probe data outlasts filler that never hits.
- **The protection is bounded:** the 3-to-2 ratio of agings is why twice-read data goes cold
  near 384 MiB rather than never.
- **A third read adds nothing:** a single hit already sets RRPV to 0.
- **Hysteresis:** once-read data is protected only if its previous visit hit, so it is bistable.
- **The sawtooth:** with a linear set index it comes from how the filler windows land on sets.

**What the model misses.** No single set-index function gets every edge. The hashed index
(best overall) has twice-read data going cold too early and gradually. The linear index (RMS
0.167) gets the sharp onset at 320 MiB and the sawtooth, but makes data read once fall off too
sharply. The real index function presumably lies between the two. The measured third read is
slightly better protected than the model's.

**The model predicts the read rings.** The plain rings below reuse every line alike, so no data is
protected relative to other data. Against all ring points, the fitted policy's mean error in HBM/D
is 0.021, LRU's 0.016, random's 0.10 and dynamic RRIP's 0.22. Only the probe experiments separate
RRIP from LRU, and there LRU fails.

The oracle (AMD's internal design-docs wiki) has no description of the Infinity Cache's policy;
it lists only "128 slices x 2 MB". So "static RRIP" is the policy these measurements are
consistent with, not a documented fact. The model also underestimates how long a small re-read
part survives (section "Inside a rotation"), which is one more reason the 512 MiB doesn't rest on it.

### Checks

- **The re-read misses L2.** Under `rocprofv3 --pmc` (`cache_survival.py --pmc-check`), each line
  re-read by the next workgroup (another XCD) costs 2.00 L2 misses per line, for both the 64 and
  the 8 MiB probe. A positive control, re-read by workgroup + 8 (the same XCD, 8 MiB), costs 1.01
  misses: the second pass hits L2. So workgroups do go round-robin over the XCDs, and the counters
  do see L2 hits.

| case | lines | TCC_HIT | TCC_MISS | misses per line |
|---|---|---|---|---|
| 64 MiB, read once | 524,288 | 5,312 | 524,912 | 1.00 |
| 64 MiB, read twice, re-read on another XCD | 524,288 | 5,304 | 1,049,208 | 2.00 |
| 8 MiB, read twice, re-read on another XCD | 65,536 | 5,312 | 131,696 | 2.01 |
| 8 MiB, read twice, re-read on the same XCD | 65,536 | 70,848 | 66,160 | 1.01 |

- **Probe size and set count change the path through the zone, not its edges.** Every once-read
  configuration (R = 16, 32, 64, 128 MiB at N = 2; R = 64 MiB at N = 3, 4) is cached to 256 to
  264 MiB and cold by 384 MiB.
- **One kernel or two.** The pilot put probe and filler in one kernel (`mre/rot_wpressure.py`). It
  gives the same edges: cached to 256 MiB, cold by 352 MiB. In between the values differ (0.35
  against 0.59 at 288 MiB), as two orderings of the same traffic can under hysteresis.

![Probe size and set count](mre/results/mi355x/survival/fig3_collapse.png)

- **It costs time.** The 64 MiB probe kernel takes 10.5 us cached and 11.4 us cold (+9%). The
  twice- and three-times-read probes take the same time either way: their second pass, from the
  Infinity Cache, sets their speed.

![Probe kernel time](mre/results/mi355x/survival/fig6_probe_time.png)

### Inside a rotation: sets whose parts are used differently

The probe's filler is never reused, but a rotating buffer reuses all its data. Its shortest gap
is (N - 1) x D, for the lines touched last on one visit and first on the next; most lines have a
longer one, up to N x D. Two synthetic rotations show when the protection matters there.

**If every set is used the same way, the protection does nothing.** A rotation of 64 MiB sets,
each read twice, has nothing but other twice-read sets between two visits to set A. It is fully
cached at a 256 MiB gap (4 sets: 0.001 missed) and fully cold at 320 MiB (5 sets: 1.00 missed).
The same twice-read data against never-reused filler is still fully cached at 320 MiB (0.000
missed). Every line in the plain rotation is protected alike, so the cache evicts the oldest,
which is LRU's order (`mre/results/mi355x/survival/rotation_only/`).

**But one set can mix tensors that are re-read with ones that aren't,** and then the re-read part
can outlast the rest within the rotation itself. `mre/mixed_rotation.py` tests this. It rotates
sets of D = 64 MiB made of three parts:
- A, read 3 times (each re-read from another XCD),
- B, read once,
- C, written once with default stores.

It runs in two kernel orders (A first, or A last), at 3 to 10 sets, in 3 processes each. Every
line's gap is the footprint N x D.

![Mixed sets](mre/results/mi355x/survival/fig7_mixed.png)

| mix per set (MiB) | gap 256 (4 sets) | 320 (5) | 384 (6) | 448 (7) |
|---|---|---|---|---|
| A 32 + B 16 + C 16 | 0.86 | 0.000 | 0.000 | 0.000 |
| A 16 + C 48 | 0.57 | 0.25 | 0.001 | 0.001 |
| A 48 + B 16 | 1.00 | 0.31 | 0.003 | 0.000 |
| B 64 only | 1.00 | 0.000 | 0.000 | 0.000 |
| A 64 only | 1.00 | 0.000 | 0.000 | 0.000 |

(Fraction of D still served from cache, mean of 3 processes, A-first order; A-last agrees within
0.01. Below 256 MiB, mixes with C read less than 1 because writes reach HBM even when cached.)

- **Mixing does keep data longer.** At a 320 MiB gap two mixes still have 25 and 31% cached, where
  the uniform rotations are fully cold.
- **With A at a quarter of D or more, everything is cold by 384 MiB** (within 0.3%), and within
  0.1% by 448 MiB. Every set has its own A part, and those parts are as protected as each other.
  So a protected line outlasts B and C, but among the other sets' A parts it still goes in order
  of age.

**When A is a small part of the set, A can stay cached until the gap is nearly 2 L.** The other
sets' A parts then take almost no cache, so nearly everything passing through is unprotected,
which is the probe experiment's situation. Working the policy by hand gives the bound:
- a line that has hit needs three agings to be evicted, a fresh line two;
- with U MiB of the cache holding unprotected lines, about U/2 MiB of new data arrives per aging;
- so a protected line lasts 3 to 4 agings, 1.5 U to 2 U MiB, which is up to 2 L = 512 MiB when U
  is close to L.

It is measured both ways, with 2 processes each (`results/mi355x/survival/mixed_small_a/`,
`runs_small_a/`):

| gap (MiB) | 320 | 384 | 448 | 480 | 512 |
|---|---|---|---|---|---|
| rotation, A 4 (read 3x) + B 30 + C 30: fraction of A missed | 0.01 | 0.79 | 0.98 | - | 0.99 |
| rotation, A 4 (read 3x) + B 60: fraction of A missed | 0.01 | 0.94 | 1.00 | - | 1.00 |
| probe against filler, 2 sets of 8 MiB read twice: missed | 0.26 | 0.53 | 0.79 | 0.92 | 1.00 |
| probe against filler, 2 sets of 16 MiB read twice: missed | 0.14 | 0.58 | 0.86 | 1.00 | 1.00 |

(A's fraction is (HBM per visit - B - C) / A, valid where B and C are certainly cold, from 320 MiB.)

- **At 320 MiB B and C are gone but A is still fully cached; at 384 MiB 6 to 21% of A is.** As a
  share of D that is small, 1.3% at 384 MiB. But a small tensor that the kernel re-reads (scales,
  a skinny GEMM's A, a bias) can matter more to its time than its share of the bytes.
- **The model underestimates this.** The fitted policy puts the end at about 416 MiB for a small
  protected part; the hardware holds on to 480 to 512 MiB. So the 512 MiB below rests on the
  measurements and the hand bound, not on the model.

### The result: a 512 MiB gap

**Nothing survived 512 MiB of cached traffic between two uses.** For whole sets of D bytes that
all go into the cache, the shortest gap is (N - 1) x D, so the first set count past 512 MiB is
N = max(2, ceil(512 MiB / D) + 1). The table is that arithmetic, used below to read the sweeps. It
is not yet a recipe for building a rotating buffer: that waits for the steady-state method. D here
is only the bytes that go into the cache: with non-temporal accesses it is less than the set.

| D (MiB) | 32 | 40 | 48 | 64 | 72 | 100 | 128 | 160 | 192 | 256 | 384 | >= 512 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sets for a 512 MiB gap | 17 | 14 | 12 | 9 | 9 | 7 | 5 | 5 | 4 | 3 | 3 | 2 |

- **512 MiB is the longest gap at which any data survived.** Re-read probe data against filler
  that is never reused was cold for good from 512 MiB with 64 and 8 MiB sets (the 8 MiB probe to
  within its 2 to 3% noise), and from 480 MiB with 16 MiB sets. A small re-read part inside a rotation was gone at 448 to 512 MiB. Data read
  once was cold from 384 MiB whatever the history.
- **It needs no model of the cache.** The protection of re-read data is inferred from these
  measurements; the 512 MiB is only the longest gap measured.

## Backing it up: read kernels and GEMMs

The read-ring and GEMM sweeps below were made with the any-order rule in mind, before the probe
experiment. All of them are cold at the 512 MiB rule's set count. Several are not at
ceil(L/D) + 1, which puts the shortest gap at 256 MiB or just over, the bottom of the zone.

![Real kernels at their shortest gap](mre/results/mi355x/survival/fig4_kernels.png)

- **Each GEMM that needed one set more had its shortest gap inside the zone at the old rule's
  count.** Reruns in 5 fresh processes each (`mre/results/mi355x/survival/bridge/`):

| case | D (MiB) | sets: HBM/D relative to cold (range over 5 processes) | cold from | old rule | 512 MiB rule |
|---|---|---|---|---|---|
| AITER 256 x 128 tile, 4096 x 4096 x 8192 | 160 | 3: 0.960-0.975; 4: 1.000 | 4 | 3 | 5 |
| square 2048 x 2048, K = 15360 | 128 | 3: 0.987-0.998; 4: 1.000 | 4 | 3 | 5 |
| skinny K = 256 | 40 | 8: 0.981-0.988; 9: 0.980-0.987; 10: 1.000 | 10 | 8 | 14 |
| skinny K = 512 | 72 | 4: 0.70; 5: 0.999-1.000 | 5 | 5 | 9 |
| square 4096, K = 1024 | 48 | 6: 0.667; 7: 0.999-1.000 | 7 | 7 | 12 |

  ("Old rule": ceil(L/D) + 1.) Skinny K = 512 and square K = 1024 were cold at the old rule's
  count this time, unlike in the first sweep (5 sets of skinny K = 512 read 0.986 there). That is
  the zone's history and placement dependence. Skinny K = 256 needs 10 sets, two more than the
  old rule: one safety set is not enough.

- **GEMMs are the better test of a rule.** If the Infinity Cache protects data that has hit, a
  read kernel that touches every line once per visit can't show it: every line is treated alike.
  A GEMM re-reads the same A and B tiles from different workgroups, often on other XCDs. Those
  re-reads miss L2 and hit the Infinity Cache within the dispatch. How much they do depends on
  the matrix sizes, the tile and the order the workgroups walk the tiles, while the output is
  written once. That mix is the case where re-read data can outlast the rest (section "Inside a
  rotation"). The two GEMMs that needed the most (AITER 256 x 128, skinny K = 256) are the cases
  that broke the old rule. Not every GEMM re-reads much: the skinny GEMM's B is read once.

- **The plain read rings go cold earlier.** In a ring every line is reused alike, so none is
  protected relative to another, and the ring behaves almost like LRU. They are cold at the old
  rule's count or one more, well inside a 512 MiB gap. The fitted policy predicts them; the
  probe curve, which has protected data against unprotected filler, does not:

![Read rings: measured against predicted](mre/results/mi355x/survival/fig5_rings.png)

  Why skinny K = 256 needs 10 sets while a 40 MiB read ring is cold at 9 (0.998 to 1.000) is not
  established.

### The sweeps

Three kernels:
- a streaming read over a ring of r x D bytes, in the same order every lap, and reversed on
  alternate laps (the worst case);
- AITER's skinny GEMM (M = 64, N = 65536);
- the tutorial's square GEMM (4096 x 4096).

Each point is a graph of at least 128 dispatches covering whole periods of the rotation. It is
warmed up for 0.5 s (1 s for the square GEMM), then timed over 1 s (2 s) of replays.

A run counts as **cold** when the firmware's HBM traffic per dispatch, divided by D, has reached
its plateau: "cold from" is the smallest r or N from which every larger point is within 0.5% of
the HBM/D at the largest r or N. The plateau is 1.00 for most kernels (0 means everything came
from cache). An earlier version of this page used HBM/D >= 0.95, which called points cold up to
1% short of the plateau (D = 100 MiB at r = 3.5 read 0.989; the plateau, 1.001, starts at
r = 3.75 to 4). Compare points within a curve: each job ran on one GPU, and GPUs differ.

### The read kernel needs the any-order rule's whole sets

![HBM traffic per dispatch, read kernel](mre/results/rotating/read/read_hbm_over_d.png)

| D (MiB) | 32 | 64 | 100 | 128 | 192 | 256 | 320 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| any-order rule, r = 1 + L/D | 9 | 5 | 3.56 | 3 | 2.33 | 2 | 1.8 | 1.5 | 1.25 |
| any-order rule, whole sets ceil(L/D) + 1 | 9 | 5 | 4 | 3 | 3 | 2 | 2 | 2 | 2 |
| 2L rule, r = 2L/D | 16 | 8 | 5.12 | 4 | 2.67 | 2 | 1.6 | 1 | 0.5 |
| cold from r, alternating order | 10 | 5.5 | 4 | 3 | 3 | 2 | 2 | 2 | 1.75 |
| cold from r, forward order | 12 | 5.5 | 3.75 | 2.75 | 2 | 1.75 | 2 | 1 | 1 |

- **In the worst order, the any-order rule's whole number of sets, ceil(L/D) + 1, is what is
  needed.** The extra sets of the 2L rule change nothing. When D divides L at small D (32 and
  64 MiB, where (N - 1) D = L exactly), a little more is needed: r = 10 and 5.5. The shortest gap
  is then exactly 256 MiB, the bottom of the zone. (The forward-order 32 MiB point at r = 12 is the
  0.5% criterion catching a 0.995 at r = 10.) Boundary checks in three repeats
  (`mre/results/mi355x/survival/ring_check/`): D = 64 MiB at 6 sets reads 0.998 to 1.001, and
  D = 40 MiB at 9 sets 0.998 to 1.000.
- **In a repeated order the footprint has to be 1.25 to 1.75 L, not just above L.** Forward order
  is cold from footprints of 320 MiB (D = 64), 375 (D = 100), 352 (D = 128), 384 (D = 192) and
  448 MiB (D = 256). In forward order every line's gap is the footprint, so this is the zone
  again. An earlier version of this page read the same table as "a footprint just above L is
  enough". For D > L one set is already cold.
- **The step is not sharp.** Between a 256 MiB footprint and full coldness, D = 64 and 128 MiB read
  0.61 and 0.65 at 288 MiB. An earlier version of this page called the cache LRU-like; the survival
  experiment above shows it isn't.
- **It matters.** A hot run is 9 to 12% faster (D = 64 to 256 MiB) and draws about 300 W less.

### The GEMMs mostly need no more than the read

![skinny GEMM](mre/results/rotating/skinny/skinny_m64_n65536.png)
![square GEMM](mre/results/rotating/square/square_m4096_n4096.png)

| GEMM | K | D (MiB) | cold from N | any-order N | 2L N | time with 1 set / cold |
|---|---|---|---|---|---|---|
| skinny | 256 | 40 | 8 (largest tested, 0.958) | 8 | 13 | 0.67 |
| skinny | 512 | 72 | 6 (5 sets: 0.986) | 5 | 8 | 0.74 |
| skinny | 1024 | 136 | 3 | 3 | 4 | 0.77 |
| skinny | 2048 | 264 | 2 | 2 | 2 | 0.66 |
| skinny | 3072 to 8192 | 392 to 1033 | 1 | 2 | 1 to 2 | 1.00 |
| square | 1024 | 48 | 8 (7 not tested) | 7 | 11 | 0.96 |
| square | 4096 | 96 | 4 | 4 | 6 | 1.01 |
| square | 8192 | 160 | 3 (2 sets: 0.98) | 3 | 4 | 1.02 |
| square | 16384 to 32768 | 288 to 544 | 1 to 2 | 2 | 1 to 2 | 0.98 to 1.00 |

- **Most shapes go cold at or below the any-order rule.** M = 16 to 256 and N = 32K to 128K for
  skinny, and M = N = 2048 to 8192 for square, behave the same
  (`mre/results/rotating/skinny_mn`, `square_mn`).
- **A few need one set more:** skinny K = 512 (6 against 5), square K = 1024 (8 against 7),
  square 2048 x 2048 at K = 15360 (D = 128 MiB: 4 against 3; 3 sets read 0.987), and AITER's
  256 x 128 tile on the 4096 x 4096 x 8192 GEMM (4 against 3, next section). In each case the
  any-order count leaves 1 to 4% of the data in the cache, and the shortest gap (N - 1) D is 256 to
  320 MiB, inside the zone. See "Backing it up" for the reruns in 5 processes.
- **The memory-bound skinny GEMM is 23 to 34% faster hot.** That is the error from timing it
  without rotation.
- **The power-bound square GEMM barely moves in this sweep** (within 4% either way), but that was
  2 s windows with all 8 GPUs of the node busy. Measured cleanly over 5 minutes (3 rounds of 1
  against 3 sets, one GPU, `long_run.py --methods v9_1set,v9_3sets`, `mre/results/v9_hot/`), the
  v9 square GEMM at K = 8192 is **5.0% faster hot** (179.3 against 188.8 us, p = 0.001). Hot, HBM
  draws 57 W less and the I/O dies 9 W less; at the 1,400 W limit the compute dies get 860
  instead of 800 W, and the slowest die runs at 1,659 instead of 1,581 MHz. So even for a
  power-bound kernel, timing without rotation flatters it, here through power, not memory time.
  MI350X shows the same: 4.6% faster hot (227.3 against 238.3 us), HBM 53 against 107 W, clock
  1,370 against 1,318 MHz at its 1,000 W limit (`mre/results/mi350x/v9_hot/`).

## Tiles and row-stride padding (4096 x 4096 x 8192)

AITER's kernel with four tiles, at 1, 3, 4, 5 and 6 sets (D = 160 MiB; ceil(L/D) + 1 = 3), with
the leading dimension K = 8192 (a 16 KiB row stride) and padded to K + 128 (the MI300/MI350
workload optimization guide warns that a stride that is a multiple of 512 bytes hotspots L2
channels). 3 repeats each, timed after 2 s idle and again after 1 s of replays
(`mre/tiles_pad.py`).

![Tiles: rotating sets and padding](mre/results/tiles_pad/tiles_pad.png)

| tile | 3 sets: us, HBM/D | 4 sets: us, HBM/D | padded, 4 sets: us | 1 set: us |
|---|---|---|---|---|
| 256x256 | 186.2, 0.999 | 186.0, 1.000 | 186.0 | 187.3 |
| 128x256 | 226.7, 1.006 | 226.7, 1.000 | 229.0 | 208.7 |
| 256x128 | 219.4, 0.965 | 222.3, 1.000 | 223.2 | 212.5 |
| 128x128 | 243.0, 0.997 | 242.9, 1.000 | 262.0 | 222.8 |

(warm window, mean of 3 repeats)

- **256 x 128 needs 4 sets.** With 3 it reads 0.965 D from HBM and is 1.3% fast. 4, 5 and 6
  sets agree. The other tiles are cold at 3.
- **Padding does not help this kernel.** 256 x 256 is unchanged; 128 x 256 and 256 x 128 are
  0.4 to 1% slower; 128 x 128 is 7.6% slower, with higher L2-to-memory latency (777 against 658
  cycles) and L1-to-L2 latency (421 against 376). The guide's recommendation is for its TN
  hipBLASLt case; for this kernel the unpadded stride is the better one.
- **Reusing one set flatters the smaller tiles** by 4 to 9%, and makes 256 x 256 0.7% slower, so
  it changes how the tiles compare.

### On MI350X, timed cleanly

`mre/pad_lock.py`: 4 sets, `graph_time` (1 s warm-up, graphs of at least 4 ms, 2 s timed), no
profiler, one process per run after 2 s idle, 3 to 5 runs per point (`mre/results/pad_lock/`).

- **The 128 x 128 penalty is real but smaller here:** padding by 128 elements makes it 2.1 to
  2.2% slower (300.8 against 307.3 us); the other three tiles change by 0.05 to 0.3%.
- **It does not depend on the clock.** The ratio is 1.022 free-running, 1.024 with the clock
  capped at 1,300 MHz, and 1.022 and 1.024 in performance-determinism mode at 1,200 and 1,300 MHz.
- **The padding amount matters more than whether to pad** (128 x 128, free-running):

| pad (elements) | row stride change | us | / unpadded | clock (MHz) | HBM/D |
|---|---|---|---|---|---|
| 0 | - | 300.4 | 1.000 | 1,308 | 1.005 |
| 32 | +64 B | 364.3 | 1.213 | 1,537 | 1.010 |
| 64 | +128 B | 324.3 | 1.080 | 1,424 | 1.010 |
| 128 | +256 B | 306.7 | 1.021 | 1,350 | 1.008 |
| 256 | +512 B | 318.7 | 1.061 | 1,407 | 1.007 |
| 512 | +1 KiB | 314.8 | 1.048 | 1,385 | 1.007 |

  HBM traffic is the same for every pad, so the cost is inside the GPU. A stride that leaves
  rows off a 128-byte line boundary (+64 B) is worst, but the order of the others (128 < 512 <
  256 B) is not explained by alignment alone.
- **What matters first is 128-byte alignment, the cache line size.** A finer sweep (128 x 128)
  ranks strides by the fraction of 128-byte row segments that straddle two lines:
  7/8 of them (+16 B) 1.37x, 3/4 (+32 B, +96 B) 1.32 and 1.35x, 1/2 (+64 B, +192 B) 1.21 and
  1.22x. Strides that are multiples of 128 B cost 2 to 8% with no 256-byte pattern: +128 B 1.08,
  +256 B 1.02, +384 B 1.02 (median), +512 B 1.06, +640 B 1.02, +768 B 1.03, +1 KiB 1.05,
  +2 KiB 1.03. HBM bytes stay at 1.01 D for all of them, so no extra data comes from memory.
  L2's requests to memory are all 128 B (`TCC_EA0_RDREQ_128B`, `open_checks.py`), and so are the
  TCP's requests to L2.
- **It is the stride, not the unused columns.** A contiguous GEMM with K = 8192 + pad, scaled
  to K = 8192, takes the same time as the padded one at every pad (128 x 128: 365.5, 325.7,
  307.4, 318.7 and 314.6 against 364.3, 324.3, 306.7, 318.7 and 314.8 us). So a model whose K is
  simply 8224 or 8448 pays the same.
- **The smaller the tile, the larger the cost.** The pad sweep on every tile (time / unpadded):

| tile | +64 B | +128 B | +256 B | +512 B | +1 KiB |
|---|---|---|---|---|---|
| 256x256 | 1.029 | 1.002 | 1.000 | 1.003 | 1.004 |
| 128x256 | 1.213 | 1.028 | 0.999 | 1.052 | 1.008 |
| 256x128 | 1.166 | 1.036 | 1.003 | 1.030 | 1.008 |
| 128x128 | 1.213 | 1.080 | 1.021 | 1.061 | 1.048 |

- **The counters point at the vector memory path** (`mre/pad_counters.py`, `--pmc`, so counts and
  cycles, not time; `mre/results/mi350x/pad_counters/`). 128 x 128 makes twice the TCP (vector
  L1) accesses of 256 x 256 per dispatch (6.8e7 against 3.4e7) for the same FLOPs. Unpadded, its
  address unit (TA) is already stalled by the TCP 7.6 times as much as 256 x 256's (2.2e7 against
  2.9e6 cycles), and its MFMA-busy share is 27% lower. Padding adds no TCP accesses and, beyond
  +64 B, no L2 requests (+64 B splits half the 128-byte row segments over two lines: 1.5x L2
  reads, for every tile), and the TCP-to-L2 latency does not rise. Yet for 128 x 128 the kernel
  cycles rise by 8 to 33%, the TCP pending-request stalls by 1.3 to 2.2x, the TA stalls by 1.25
  to 2.1x, and the MFMA-busy share falls by 7 to 25%. For 256 x 256 the same counters stay flat
  except at +64 B. So the small tile, with half the reuse, works close to the limit of
  requests the TCP can hold in flight, and a stride that changes how its requests arrive pushes it
  over; the large tile has room to absorb it. Which property of the stride matters (the
  128-byte split explains +64 B, not the order of the others) is for the ATT trace below.
- **Over a whole dispatch the L2 channels are balanced, but not over a short window at +128 B.**
  Requests and memory reads per (XCD, channel), all 128 pairs, are within 0.5% of each other for
  every pad over the full K = 8192 (`mre/pad_xcd_channels.py`, rocprofv3 `--pmc` with
  `select(TCC_REQ, [DIMENSION_XCC=[j], DIMENSION_INSTANCE=[k]])`). To approximate one moment of
  the GEMM, the same script runs a K = 1024 or 256 slice with the same row stride, since every
  workgroup walks K in the same order. There, the +128 B stride concentrates memory reads: in
  each XCD, half the channels take 1.32x the mean and the other half 0.68x (128 x 128,
  K = 1024), channels 8 to 15 for XCDs 0, 1, 4, 5 and 0 to 7 for XCDs 2, 3, 6, 7. The other
  strides stay within 1 to 3% (+512 B: 2.7% at K = 256). Summed over the XCDs the pattern
  cancels, which is why per-channel totals looked flat. 256 x 256 shows the same pattern at
  +128 B (requests 0.84 to 1.15) and loses only 0.2%, so the imbalance costs only the tile that
  is already short of request slots. This accounts for +128 B being the worst aligned stride
  (1.08); it does not explain +512 B and +1 KiB (1.05 to 1.06), which show no imbalance. HBM bank
  conflicts beyond L2, address translation and the order the tiles issue their loads in remain
  for those.

![per (XCD, channel), K = 1024 slice](mre/results/mi350x/pad_xcd_channels/heatmap_k1024_128x128.png)

- **The same in a plain strided read, and why** (`mre/strided_read.py`,
  `mre/results/mi350x/strided_read/`). The kernel reads a 1 GiB (65536, 8192 + pad) fp16 matrix
  the way the GEMM reads A: each program takes 128 rows and walks K, one 128-byte segment per row
  per step. Without any math, +128 B is 17.5% slower than unpadded, while +64 B and +256 B to
  +1 KiB are 2% faster (+16 B is 4x slower only because Triton does not vectorize a stride that
  is not a multiple of 16 elements). So +128 B is a memory-side cost, and +64 B's cost in the
  GEMM comes from its extra line requests in the TCP, not from memory.
- **The L2 channel hash.** Reading one line per dispatch (256 workgroups, 64 volatile loads
  each) under `--pmc` maps each address to its channel. The channel changes every 256 bytes and
  is a linear XOR hash of the address bits: bits 8, 9, 10 give 1, 2, 4; bit 11 gives 15; bits 12
  to 18 repeat 1, 2, 4, 1, 2, 4, 15; bits 22 to 25 give 1, 2, 4, 15 again. The fit reproduces all
  527 probed addresses. XCDs 2, 3, 6 and 7 use channel XOR 8, the other half from XCDs 0, 1, 4
  and 5, which is the checkerboard in the heatmap.
- **Why +128 B cancels.** Row i of a +128 B matrix starts at i x 2^14 + i x 2^7. The second term
  puts bits 1 to 3 of i at address bits 8 to 10 (hash 1, 2, 4); the first puts them at bits 15
  to 17, which hash to the same 1, 2, 4. XORed together they cancel, so 16 consecutive rows land
  on only 2 channels instead of 8 or 16. From the fitted hash, one K step of the walk should give
  1.97x the mean on the busiest (XCD, channel) and 0.31x on the idlest; the counters measured on
  the first step give 1.965 and 0.306. +384 B cancels partly (predicted 1.22/0.77, measured
  1.22/0.77) and costs nothing measurable; the other strides stay within 2%.
- **ATT: the waves are blocked issuing loads, not waiting for data** (`mre/att_pad.py`,
  `mre/results/mi350x/att_pad/summary.md`; one dispatch traced on each of CUs 0 to 7 of shader
  engine 0, mean over the 8). Instruction counts are identical for every pad. Per CU and the
  same FLOPs, 128 x 128 issues 2x the `buffer_load_dwordx4 ... lds` (16,384 against 8,192),
  2x the LDS reads and 4x the barriers of 256 x 256. Unpadded, its waves spend 29% of their
  cycles stalled issuing those loads (256 x 256: 9%) and reach 63.6% MFMA utilization (89.1%).
  Padding raises the load-issue share to 45% (+64 B), 38% (+128 B), 31% (+256 B) and 37%
  (+512 B), with the CU's time 1.33, 1.16, 1.04 and 1.15x unpadded (the `--pmc` cycle counts
  give 1.325, 1.165, 1.08 and 1.14). Waiting on `vmcnt` stays at 1 to 2% throughout, so the cost
  is the rate at which the vector memory path accepts load instructions, not their latency.
  Barrier time rises with it (waves wait for the one still issuing). 256 x 256 goes from 9 to
  15% at +64 B and is otherwise unchanged. A traced CU's span varies by about 15% between CUs,
  hence the 8-CU mean; ATT also exaggerates 256 x 256's +64 B cost (1.12x against 1.03x timed),
  so read the shares, not small span differences.
- **Why short windows matter.** The counters give one total per dispatch. As K advances, the
  step adds 128 s to every address, which moves the busy channels around, so over the whole
  walk every channel gets the same count (1.006/0.992 at +128 B) even though at each step half
  of each XCD's channels are idle and the other half queue twice the requests. Bandwidth depends
  on the requests in flight together, not on the totals, so the distribution has to be measured
  over a window short enough to see that: here, a dispatch that does only 1 or 16 steps. This is
  the kind of layout effect a benchmark should catch: a 2 to 21% change from the row stride alone.
- **Every aligned pad costs something; some cost more.** Sweeping 128 x 128 over +0 to +4 KiB in
  128 B steps (`pad_lock.py`, `results/mi350x/pad_fine/`), unpadded is uniquely the fastest and
  every other stride is 1.9 to 3% slower, with spikes at +128 B (1.078), +512 B (1.060), +1 KiB,
  +2,304 B and +4 KiB (1.047 to 1.049), +3,072 B and +3,712 B (1.038 to 1.039). The per-instruction
  L2 channel spread doesn't predict the spikes (+512 B spreads its rows over as many channels as
  +256 B). The counters across all 33 strides (`pad_counters.py`, `pad_counters_fine_a|b`) do place
  them: L2 requests, hits and misses are identical to 0.3%, L2 tag stalls are no higher and the
  TCP-to-L2 latency is 2 to 10% *lower*, while what tracks the time is inside the CU — TA stalled
  on the TCP (correlation 0.75 to 0.81), TD stalled on the TCP (0.76), TCP pending-request stalls
  (0.71) and, falling with it, MFMA busy (-0.81). UTCL1 misses rise 1.4 to 2.5x with any pad but
  don't follow the spikes.
- **A plain L2-resident read has the floor but different spikes.** 2,048 programs sharing 1,024
  rows, each reading 128 rows x 2 KiB eight times (`strided_read.py --l2`), so the TCP misses and
  L2 serves it all: unpadded 28.2 TB/s; every pad 1 to 4% slower; spikes at +128 B and +256 B
  (1.24 to 1.26), +2,176 B (1.18), +1,792 B and +384 B (1.06 to 1.07); +512 B is 1.016. So the
  floor is a property of the stride (the exact 2^14 stride suits the CU's load path best), but
  which strides spike depends on the kernel's access pattern: its load shape, and in the GEMM the
  relative placement of A and B.
- **Which set it lands on.** Timing each of 8 sets separately (`set_stride.py`), sets differ by at
  most 0.9% for pad 0, +512 B and +1 KiB, and by 1.6 to 3.1% for +128 B (which sets are slow
  changes between allocations). Pad 0 placed at 1, 3 or 7 MiB offsets is not slower. Shifting B
  against A by 256 B steps (`--layout wshift`) moves +128 B from 327.9 to 316.5 us (3.7%) and
  +512 B from 317.3 (no shift, the worst) to 311 to 315 us; pad 0 stays within 0.7%. A rotating
  ring of padded tensors can therefore vary by a few percent from set to set, and a padded
  benchmark can depend on where the allocator puts B relative to A. A controlled-placement read
  (`alloc_read.py`) confirms this for the 16 KiB and +128 B strides (1.2 to 2.6%, reproduced in a
  second process) but finds it under 0.5% at the tuned strides K 7168, 4224 and 35840 (1.2%
  between allocations at K 1536); see "What a rotating buffer has to respect".
- **It's a load-path effect, not just low MFMA efficiency.** The 256 x 256 tile, which issues half
  the loads per FLOP and spends 9% of wave cycles issuing them, hides everything but +64 B; the
  128 x 128 tile (29%) exposes the spikes. That matches "padding hurts when the loads can't be
  hidden". But +128 B also costs 17.5% in an HBM-bound read (L2 channel pairing) and 24% in an
  L2-bound read, with no MFMA at all: any kernel that is load-bound — memory- or L1-throughput-
  bound — sees it.
- **Do not lock clocks to benchmark.** The slower, padded kernels run at a *higher* clock under the
  power limit (1,350 to 1,537 against 1,308 MHz), because they draw less power per cycle; time,
  not clock-normalized throughput, is what to compare. Capping the clock at 1,300 MHz made the
  actual clock settle at about 0.81 of the cap (1,043 to 1,050 MHz, with no limiter reported by
  the firmware) and the kernel 11% slower than free-running; a fixed clock also hides differences
  that come through power, like the 4.6% hot-cache gain above, so it can flatter or penalize one
  variant against another. Setting a minimum clock is not supported on this GPU.

## Run-to-run spread follows the slowest compute die (superseded)

> **Superseded (30 Nov 2026).** The per-process spread below comes from rings of only 3 or 4 sets.
> With rings of up to 100 separately allocated sets, a new process adds 0 to 0.02% for the square
> GEMMs (the stopping study's chain 11). For `read64` and `skinny64_nt`, repeats in one process on
> one allocation vary as much as separate processes do: that is their level shifts, not the
> process. So what is described below as a per-process clock is most likely the allocation of a
> few sets, acting through the clock. A fixed C allocation does the same (`warm_c`: slow
> allocations take the same cycles at a lower clock). The text is kept for the record.

In the 25 five-minute runs of the 256 x 256 GEMM (5 methods x 5 rounds, one GPU), steady-state
time varies by 1.4% between runs. It correlates with the clock of the slowest of the 8 compute
dies (XCD 3 in every run: 1,573 to 1,596 MHz) at -0.99, and with compute-die power (+0.92,
797 to 802 W), not with HBM power (+0.10) or temperature at the start. The fastest dies run at
about 1,690 MHz; the GEMM, which spreads its work evenly over the dies, waits for the slowest.
The 4-set runs read 0.6% slower than the 3-set runs mostly because they landed at the low end of
that clock range (1,578 to 1,583 MHz); their HBM traffic was the same (1.000 D).

A same-memory check confirms it (`long_run.py --methods rot_ab`, `mre/results/rot_ab/`): 6
processes, each allocating 4 sets once and alternating eight 60 s windows over sets 0-2 and 0-3.

![Same memory, 3 against 4 sets](mre/results/rot_ab/rot_ab.png)

- **The spread is per process:** 188.5 +- 1.2 us with 3 sets and 188.9 +- 0.8 us with 4 sets
  between processes, while windows within one process and rotation differ by only 0.07%. The
  fast processes are the ones whose slowest die runs fast (1,592 against 1,574 to 1,580 MHz), for
  3 and 4 sets alike. The smaller spread of the earlier 4-set runs was chance.
- **On the same memory, 4 sets is 0.20% +- 0.08% slower than 3** (all 6 processes agree), with
  the slowest die 0 to 7 MHz lower and HBM/D 1.000 for both. Whether that is a residue of 3 sets
  below what the HBM counter resolves, or the 4-set graph costing slightly more power, is not
  settled; at 0.2% it does not change the gap.

## Other observations

- **Cache hints.** The bits Triton sets for buffer loads and stores on gfx950
  (`getCtrlBitsForCacheModifierOn_CDNA3_CDNA4` in
  `third_party/amd/lib/TritonAMDGPUToLLVM/Utility.cpp`; global loads and stores go through LLVM's
  volatile and nontemporal flags instead, not checked):

| modifier | load bits | store bits |
|---|---|---|
| default, `.ca` / `.wb` | none | none |
| `.cg` | `nt sc0` | none |
| `.cs` | `nt sc0` | `nt sc0` |
| `.cv` / `.wt` | `sc0 sc1` | `sc0 sc1` |

  - `.cv` loads and `.wt` stores behave like the defaults: the Infinity Cache keeps them, with its
    default policy (RRIP-like; section "The Infinity Cache is not a 256 MiB LRU").
  - **`.cg` loads are hit-evict in the Infinity Cache:** a miss does not install the line, and a
    hit is served and evicts it. On MI350X (`mre/cg_probe.py`, S = 32 to 128 MiB): two default
    reads leave S in the Infinity Cache; a 48 MiB read of another buffer then clears L2; the
    first `.cg` read of S takes 0% from HBM and the second 96 to 99%. A `.cg` read of data not in
    the cache leaves nothing there for the next one.
  - **In L2, `.cg` is hit-stream and miss-stream; the default is LRU.** A `.cg` miss puts the
    line at the eviction end, so `.cg` lines displace each other and not the lines other loads
    put there, and a `.cg` hit leaves the line in place. `cg_probe.py` shows both halves. After a
    `.cg` read of S = 32 MiB (which fits in L2), a default read of the same data finds 0.3% of
    it cached, and a second `.cg` read about 1 MiB. After two default reads, the same data
    survives one `.cg` read and then another: 31, 23 and 22 MiB of S = 32, 64 and 128 MiB are
    still served from L2, and a default read after them finds the same.
  - **That is the "about 21 MiB that stays cached" seen with `.cg` on MI355X** (22% of D at
    r = 1, 7% at r = 3, 2.8% at r = 8, D = 100 MiB): about 21 MiB of the ring sits in L2 from
    its default-hint initialization, the `.cg` ring's own misses never evict it, and each lap
    hits it once. 21 MiB / (r x 100 MiB) gives 21%, 7% and 2.6%. The earlier check that ruled L2
    out (`rot_cg_check.py`) used rocprofv3 `--pmc`, which resets L2 before every dispatch, so it
    could not see it. On MI350X the `.cg` ring sweep likewise plateaus at 0.975 to 0.997 D.
  - **Correction (30 Nov 2026): a flush read before timing doesn't remove it, and it isn't only L2
    clears.** The tuned 64 MiB `.cg` read (4,096 programs; `nt_residue.py`) runs after a 512 MiB
    default-hint flush read. Without any clear during the timed 6 s (checked with `l2probe` on
    another GPU), its ring still reads:
    - 0.969 at 9 copies (2 MiB per dispatch, 18 MiB per lap, constant over 30 minutes);
    - 0.985 at 16 copies;
    - 1.000 at 100 copies (`nt_residue.py`, `sets100`).

    An L2 clear while the kernel runs makes it worse. The `.cg` misses then fill the empty L2,
    and with few programs up to 30 MiB stays (`nt_buildup.py`). The node's 10 s monitoring poll
    did that until it was switched off.

    **The flush works; the residue comes back within milliseconds.**
    - The compiled flush read has no cache bits (`buffer_load_dwordx4 ... offen`), and the ring's
      loads have `sc0 nt`.
    - Timed in chunks straight after the flush (`mre_nt_flush.py`), the 9-copy ring already reads
      0.983 in its first 12 ms, which is 10 MiB per lap from cache. It settles at 0.979 to 0.981,
      or 11 to 12 MiB per lap, for the next 6 s.
    - `l2probe` on another GPU saw no clear until the process exited.

    **It is in L2, not the Infinity Cache** (`mre_nt_where.py`, 13 s). Each XCD has its own L2,
    while the Infinity Cache is shared by all eight. In this run each lap reads every chunk from
    the next XCD (program p reads chunk p + lap % 8). A line left in one XCD's L2 can then never
    be hit, while one in the Infinity Cache still could.

    | 9 x 64 MiB `.cg` ring | HBM / D | from cache per lap |
    |---|---|---|
    | each chunk read from the same XCD every lap (twice) | 0.968, 0.969 | 18 MiB |
    | each lap reads every chunk from the next XCD | 0.998 | 0.9 MiB |
    | default loads (reference) | 1.002 | -1.1 MiB |

    So it is not left over from before the flush. The ring's own `.cg` lines end up above the
    eviction end of some L2 sets, and since a `.cg` hit leaves a line where it is, they are hit on
    every lap. How they get there without a clear is not established. One candidate is several
    misses to one set in flight at once: with 4,096 programs it forms at once, and the build-up
    probe saw 7.7 to 10.5 MiB before any clear. With 16 programs it stayed at 0.2 to 1.2 MiB until
    a clear filled L2 (`nt_buildup.py`).

    Only default-hint loads between the dispatches remove it (a 64 MiB read after every dispatch:
    1.003). In a kernel that also makes default accesses, its own traffic does that: `skinny64_nt`
    (`.cg` only for B) reads 1.000 at 63 sets. So the residue matters only for a kernel whose every
    load is non-temporal. Each residue line is hit at most once per lap, so it serves at most
    32 MiB (L2) per lap.
  - The same policy explains why `.cg` sends the GEMM's re-reads to HBM (next bullet): a tile
    that another workgroup will read again goes in at L2's eviction end, and the Infinity Cache
    did not keep it either.
  - `.cv` (`sc0 sc1`, system scope) bypasses L2 only for coherent memory. These buffers are
    ordinary device memory, so L2 and the Infinity Cache keep them with their default policies
    (LRU in L2), which is why `.cv` measured the same as the default.
  - In the square GEMM, `.cg` loads also send the kernel's own re-reads of A and B to HBM (2.6 to
    3.3 D), with no change in time.
- **Writes reach HBM even when the data fits.** With one set, a write-only kernel sends 56% of
  its bytes to HBM, and with `.cs` stores it sends 100%. Rotation only removes read traffic.
- **About half of what was written stays dirty, and nothing cleans it while idle.** On MI350X
  (`mre/write_dirty.py`), after 0.3 s of rewriting S MiB, a 512 MiB read finds 47 to 48% of S
  still dirty (it moves 0.47 to 0.48 S more HBM bytes than after the same loop of reads), for
  S = 64, 128 and 200 MiB, and the same after 5 ms, 100 ms or 1 s of idle.
- **Dirty lines are written back by whatever runs next.** After a kernel writes 512 MiB, a
  16 MiB read rotating over 17 sets is 1.45 to 1.86x slower, with 2.2 to 2.5x the L2-to-memory
  latency, on exactly its first 16 dispatches (256 MiB / 16 MiB); the 17th is normal
  (`rot_init.py --configs drain16`). On MI350X it is 14 dispatches (224 MiB, the capacity found
  in the section "MI350X"), and a read flush of R MiB in between removes exactly R MiB of it:

| flush after the 512 MiB write | slow dispatches (8.6 against 4.8 us) | (224 - R) / 16 |
|---|---|---|
| none | 14 | 14 |
| read 128 MiB | 6, then one partly slow | 6 |
| read 192 MiB | 2, then one partly slow | 2 |
| read 256, 320, 384 or 512 MiB | 0 | 0 |

  (3 trials each, all alike; `mre/results/mi350x/flush_size_dirty/`.) **A 256 MiB read is
  enough; 512 MiB adds nothing.** After initializing the sets on the GPU (`read100`), a 256 MiB
  read is likewise as good as 512 MiB. A first-dispatch cost of 1 to 9% remains whatever the
  flush size, so it is not the cache.
- **Initializing the sets on the GPU leaves them in the cache for one period.** Depending on the
  initialization order, the first visit to each set is up to 1.7x slower (draining the dirty
  lines of the last 256 MiB written) or up to 20% faster than steady state.
- **Data copied from the host is not cached, but the first dispatch after the copy is slow** (1.2
  to 1.6x). About 10 ms of arithmetic before it only partly helps (1.07 to 1.2x); a 512 MiB read
  removes most of it (1.02 to 1.09x). It is not a clock: the compute clock is already at 2.2 to
  2.4 GHz, and the fabric and memory clocks stay at 1,500 and 2,000 MHz through the copy and the
  first dispatch (`results/rotating/init3`). The first dispatch after GPU initialization plus a
  read is still 1.27x, so part of it is a first-dispatch cost unrelated to the copy. Cache
  maintenance after the copy, or address translation for pages the copy engine wrote, remain
  possible causes.
- **Graph size changes what a 32 MiB read keeps in the Infinity Cache.** In the graph-size runs
  (`mre/graph_size.py`), the same 10,000 kernels of a 32 MiB read (grid fitted to the data) read
  3.07 us per kernel in graphs of 100, 3.4 us in graphs of 1000 and 4.6 us in graphs of 10,000.
  The firmware's HBM traffic per dispatch is 1.3%, 6.7% and 45% of the 32 MiB (power 600 against
  859 W, clock the same). So for a footprint between the L2 and the Infinity Cache, how often the
  graph ends changes how much the Infinity Cache serves. Why a replay boundary keeps data cached
  is not known; a rotating buffer with a 512 MiB gap avoids the question.

## MI350X

The same scripts on an MI350X (1,000 W limit, compute clock up to 2,200 MHz; software in
[HANDOVER.md](HANDOVER.md)), results in `mre/results/mi350x/`.

- **The 512 MiB gap holds.** The read ring at D = 64, 100 and 256 MiB is cold from r = 5, 4 and 2 in
  alternating order and 5, 3.25 and 1.5 in forward order: at or below the MI355X values.
- **A single stream gets about 224 to 232 MiB of the Infinity Cache, not 256.** A forward-order
  ring, whose lines all have reuse distance F, swept in 8 MiB steps of F
  (`rotating/hit_curve/summary.md`): fully hot at F = 224 MiB, 12 to 54% from HBM at 232, and
  cold by 248 to 256 MiB for D = 16 and 32 MiB. The dirty-line drain above (14 dispatches of
  16 MiB) gives the same 224 MiB.
- **With a fractional number of sets the hit curve is a sawtooth for large D.** For D = 128 and
  256 MiB the ring is cold only when F is a multiple of 32 MiB (288, 320, 352, 384) and partly
  hot in between (still 0.89 at F = 400 MiB, D = 256). 32 MiB is one pass of the read kernel's
  2,048 programs, so the guess is that only then does each lap repeat the same order; it is not
  tested. Whole sets are not affected (every rule-sized run was cold), but a ring that wraps in
  the middle of a set can stay partly hot well above L.
- **The 1 GiB read is power-bound here:** 987 W at 5.9 TB/s (7.1 TB/s on MI355X, which drew
  1,152 W for it), so memory-bound times are longer than on MI355X even where the traffic is the
  same. Reading with fewer programs (`mre/bw_power.py`, `mre/results/mi350x/bw_power/`), power
  rises linearly with bandwidth, about 360 W plus 120 W per TB/s (0.93 TB/s: 470 W; 4.65 TB/s:
  918 W, limiter off, clocks at 2,199/1,500/1,900 MHz). That line reaches 1,000 W at about
  5.4 TB/s and predicts about 1,210 W for 7.1 TB/s. Every full-grid read sits at the limit
  (5.2 to 5.9 TB/s, PPT residency 0.7 to 0.95). Most of the extra power per TB/s is in the I/O
  dies and HBM, not the compute dies. The limiter's visible actions are small (compute clock
  2,000 to 2,150 MHz, fabric clock 1,390 to 1,490 against 1,500), so it presumably also
  throttles in ways the metrics table does not report. 8 TB/s is the HBM's peak rate; the
  spec sheet does not say it can be sustained within 1,000 W.

## What a rotating buffer has to respect

These are the cache's constraints on a rotating buffer. How to build one for timing (copies per
tensor, how many to average allocation, how to compare two kernels) is deferred until there is a
settled way to measure steady state ([stopping_method.md](stopping_method.md)). Until then, a time
difference between two rings can come from when and where they were timed, so the statements
below rest on HBM traffic, not time.

- **A 512 MiB gap of cached traffic.** Between two uses of a line, 512 MiB has to pass through the
  Infinity Cache. Only accesses that install lines count: default (`.ca`, `.cv`) loads and
  default (`.wb`, `.wt`) stores. `.cg` and `.cs` loads and `.cs` stores install nothing.
  - Why (N - 1) D for whole sets: in the worst order the last lines a dispatch touches in one set
    are the first it touches on the next visit. Between those two touches only the other N - 1
    sets pass through the cache, so the shortest gap is (N - 1) D. The alternating-order read shows
    it directly: D = 128 MiB is cold with 3 sets (256 MiB in between) but not with 2 (128 MiB).
  - Why 512 MiB and not L: it is the longest gap at which any data survived in the probe
    experiments (section "The result: a 512 MiB gap"). The cache is not LRU, and data that has
    been re-read can outlast data that hasn't. How it does that is not known, so this uses the
    measured limit, not a model.
  - Checked against the read and GEMM sweeps (section "Backing it up", and `summary.md`, "Sets
    needed"). Skinny K = 256 (experiment 2) is partly cached in some repeats at 8 to 10 sets and
    cold in every repeat from 14, the first count past 512 MiB.
  - Validate on a GEMM, not only a read: its re-reads are what a protecting cache keeps, and how
    many it does depends on the shape, the tile and the walk order.
  - For D between L and 2 L, every whole kernel measured was cold with 2 sets (reads at 256 to
    1,024 MiB, GEMMs at 264 to 1,033 MiB), but a small re-read tensor inside such a set could
    still be cached at a gap of D.
  - D counts every tensor that goes into the cache, outputs included: written lines take cache
    space like read ones. Outputs stored with `.cs` take none, and `.cg` or `.cs` loads push
    nothing out (experiment 4). Counted as if they did, they leave the other tensors cached:
    `skinny64_nt` reads 0.998 at 8 whole sets of 1,033 MiB, and 1.000 at 63.
- **A kernel whose every load is non-temporal keeps an L2 residue** that only default loads push
  out: 3% of a ring of nine 64 MiB `.cg` reads, at most L2 (32 MiB) per lap ("Other
  observations").
- **Allocate as production does:** one torch allocation per tensor and set, of the production
  shape (what `bench.py` does). Do not carve the ring from one big buffer: a tensor whose storage
  is over 2 GiB makes Triton compile global instead of buffer loads, which moved a GEMM-like read
  by -7.9% to +22.3% depending on the tile at the same addresses. At the tuned strides (K 7168,
  1536, 4224, 35840) the placement of separate allocations, reuse of freed blocks and random
  offsets all stay within 0.5%, and fresh rings agree within 0.41%; on one ring of 8 sets,
  differences between configurations below 0.33% are ties (`mre/alloc_read.py`,
  `mre/results/mi355x/alloc_read/summary.md`; a read kernel, the GEMM rerun is still to do).
- **Each separately allocated set runs
  at its own speed, by an amount larger than its own measurement noise, so a ring's average depends
  a little on which sets it got. Worst case measured: the AITER 128x128 GEMM at 8192 x 8192 x 7168,
  each set over 256 MiB. Its 32 sets spread by 1.7 to 2.8%; a
  2-set ring is within 0.8% (95th percentile), 8 sets within 0.4%. Elsewhere it is smaller (8 sets:
  0.1 to 0.3% at the tuned strides; 0.2 to 0.5% at the 16 KiB + 128 B stride;
  `mre/per_set.py`, `mre/results/mi355x/per_set{,_large}/`). Experiment 3 (`mre_alloc.py`) shows
  it in 8 s. How many sets a ring needs for this is part of the deferred timing method.
- **Rotate every tensor,** including biases, scales and split-K workspaces. A fixed tensor stays
  hot across dispatches, which a kernel inside a model would not see, and it takes cache space
  that the gap above would then have to subtract from L. A small tensor costs little to copy N
  times.
  - **Outputs too.** A write that misses the MALL has to allocate the line, and evict a victim
    first (written back if dirty). Warm, a fixed C overwrites its own lines in place. v9 at
    4096x4096x1024, in kernel cycles (`warm_c.py`, W8, MALL state kept), against a warm C:
    - C rotated over 16 copies: +4.8%;
    - C rotated with the MALL full of clean lines: +3.6%;
    - C rotated with the MALL full of other dirty lines: +7.8%;
    - everything rotated: +2.7%.

    So allocating C costs about 3.6% at this small K even when the victims are clean, and dirty
    victims add 1 to 4%. The L2's traffic to memory is identical in every state: the cost is behind
    the L2. It shrinks as K grows, because C becomes a smaller share of the traffic.
  - **A fixed warm C is also allocation-dependent.** Each C allocation is consistently fast or slow
    by about 1%, and a new process reshuffles which. The slow ones take the same cycles at a clock
    about 25 MHz lower (r = -0.99 between time and clock over 16 allocations), with less PPT
    residency and 100% busy. It survives an L2 flush between launches and serialized launches,
    halves with streaming (`.cs`) C stores, and fades at K 2048 and 4096. The limiter behind the
    lower clock is not identified: the firmware's limiter-residency fields read 0. Rotation removes
    it, as do all the rotating benchmarks above (`mre/results/mi355x/warm_c/summary.md`).
- **Warm-up:** at least one full period before timing, or a single 256 MiB read after
  initializing or after anything that wrote. Use a read, not a write: a write leaves dirty lines
  that the timed kernel then writes back (about half of what was written, for as long as the GPU
  idles). Discard the first replay anyway: a 1 to 9% first-dispatch cost remains after any flush.
- **Check:** HBM bytes per dispatch / D at its plateau: about 1 for most kernels. A large-tile
  GEMM whose own re-reads do not fit can be above 1, for example 1.2 to 2.3 D for an 8192 x 8192
  GEMM at large K. Below 0.998 means data stayed cached.
- **Keep other processes off the node while timing.** A process that opens the GPU empties L2 on
  every busy GPU when it starts and when it exits, and pauses running kernels for about 0.75 ms
  ([amd_smi_l2_clear_issue.md](amd_smi_l2_clear_issue.md)). That includes our own processes on
  other GPUs.
- **Do not lock the clock** (section "On MI350X, timed cleanly"): let the GPU run as it would in
  use, and compare times.

## Still to establish

- Why the rotation sweep showed the hot square GEMM 1 to 2% slower at K = 4096 to 8192, when the
  clean 5-minute runs show it 5% faster (the sweep's short windows on a busy node, or the
  hint-patched kernel copy it used, are the candidates).
- Why about half of written bytes go to HBM promptly and the other half stay dirty until
  evicted (the Infinity Cache's write policy).
- How `.cg` lines get above the eviction end of an L2 set full of ordinary lines, without an L2
  clear (the tuned `.cg` ring keeps 2 MiB per dispatch at 9 copies after a 512 MiB flush read).
- Why `skinny64_nt` is slower, not faster, when its small tensors stay partly cached (1.3 to 2.0%
  at 8 whole sets).
- Which property of the row stride pushes the small tiles over the TCP's limit (ATT trace).
- What makes the hit curve a sawtooth at large D on MI350X. The 32 MiB pass hypothesis may be
  wrong: on MI355X the twice-read probe has a sawtooth too, and the RRIP model with a linear set
  index reproduces it from how the filler windows land on sets alone. The same mechanism may
  explain the ring.
- The Infinity Cache's set-index function. Neither a linear nor a hashed index in the model gets
  every edge of the survival curves.
- Why the model lets a small protected part go at about 416 MiB when the hardware keeps it to 480
  to 512 MiB (more RRPV levels, or protection that lasts longer than three agings).
- Why skinny K = 256 is partly cached at 8 to 10 sets in some repeats while a 40 MiB read ring is
  cold at 9: the GEMM's mix of reused inputs and written outputs, or the history.
- The survival curves on MI350X, whose forward ring went partly cold at a 232 MiB footprint.

## Reproducing

From `mre/`:

```bash
# The five small experiments (results/mi355x/mre/), one process each
python cache_survival.py --r-mib 64 --sets 2 --reuse 1,2 --gaps 256,320,448,512 --out results/mi355x/mre/gap --tag gap_p0   # 26 s
python rot_gemm.py --kernel skinny --k 256 --sets 6,7,8,9,10,14,24 --repeats 2 --out results/mi355x/mre/gap_gemm            # 30 s
python mre_alloc.py                            # 8 s; run twice (--tag p1) for a second allocation
python mre_nt.py                               # 27 s
python nt_residue.py --variants base,sets1,plain --out results/mi355x/mre/nt_residue   # 25 s, the .cg residue
python mre_nt_flush.py                         # 10 s: the residue after a default flush read, in time
python mre_nt_where.py                         # 13 s: L2 or Infinity Cache (each lap on the next XCD)

# The survival study (results/mi355x/survival/)
python survival_jobs.py --gpus 4,5             # survival curves, collapse, filler types, GEMM reruns (~22 min)
python cache_survival.py --r-mib 64 --sets 2 --reuse 1 --gaps 264,272,280,288,296,304,312,320,336,352 \
    --prime 128,640 --out results/mi355x/survival/runs --tag hyst_x1_p0     # hysteresis (~2 min per process)
python cache_survival.py --pmc-check --out results/mi355x/survival/pmc      # L2 counters of the re-read
python rot_read.py --kind read --d-mib 64 --r 6,7,8 --orders alt --lhints none --repeats 3 \
    --out results/mi355x/survival/ring_check                                 # ring boundary checks
for n in 4 5 6 7 8; do python cache_survival.py --r-mib 64 --sets $n --reuse 1,2 --gaps $((n*64)) --ctrl-w "" \
    --out results/mi355x/survival/rotation_only --tag rot_r64_n${n}_p0; done     # plain rotations, no filler
python mixed_rotation.py --mix 32,16,16 --out results/mi355x/survival/mixed --tag a32b16c16_p0   # also 16,0,48 48,16,0 0,64,0 64,0,0
python mixed_rotation.py --mix 4,30,30 --sets 4,5,6,7,8,9,10,11,12 --orders a_first \
    --out results/mi355x/survival/mixed_small_a --tag a4b30c30_p0                    # small re-read part; also 4,60,0
python cache_survival.py --r-mib 8 --sets 2 --reuse 2 --gaps $(seq -s, 256 32 768) \
    --out results/mi355x/survival/runs_small_a --tag r8_x2_p0                        # also --r-mib 16
python policy_sim.py --fit --rings             # fit nine replacement policies, simulate the rings (~20 s, 96 cores)
python survival_plot.py                        # figures and summary.md
python policy_sim.py --check                   # each policy at a few points, cold and hot start

python rot_jobs.py --gpus 0,1,2,3,4,5,6,7     # every job, queued over 8 GPUs (~35 min)
python rot_read.py --kind read --d-mib 100     # one ring sweep (also --kind copy|write)
python rot_gemm.py --kernel skinny --k 1024 --hints none/none,.cg/.cs
python rot_init.py --configs read100           # initialization residue
python rot_init.py --configs drain16 --inits h2d --orders normal --flushes none,read512,write512,write512_read512
python rot_init.py --configs read100,read32 --inits h2d --orders normal --flushes none,alu10ms
python rot_cg_check.py                         # .cg: bandwidth sweep, HBM energy, L2 latency (~15 min)
python tiles_pad.py                            # four tiles x 1-6 sets x padded or not (~15 min)
python pad_lock.py --label free                # four tiles, padded or not, graph timing (~10 min)
python pad_lock.py --label sweep --tiles 128x128 --pads 0,32,64,128,256,512 --repeats 3
python pad_channels.py                         # per-channel L2 traffic under --pmc (~2 min)
python pad_lock.py --out results/mi350x/pad_fine --tiles 128x128 --pads 0,64,128,...,2048   # 128 B steps
python pad_counters.py --out results/mi350x/pad_counters_fine_a --tiles 128x128 --pads 0,128,...
python strided_read.py --l2 --out results/mi350x/strided_read   # L2-resident walk, 33 strides (~1 min)
python set_stride.py --out results/mi350x/set_stride --layouts separate,offsets   # time per set, 8-set ring
python set_stride.py --out results/mi350x/set_stride_wshift --layouts wshift --pads 0,128,512
python alloc_read.py --out results/mi355x/alloc_read   # allocation rules, controlled placements (~5 min)
python onebuf.py --out results/mi355x/onebuf           # 8 sets carved from one buffer, per-set times (~2 min)
python warm_c.py --out results/mi355x/warm_c           # warm C by allocation, MALL victims (~10 min; --pmc, --limits)
python cg_probe.py                             # .cg hit-evict (~2 min)
python write_dirty.py                          # dirty fraction after a write loop (~3 min)
python rot_init.py --out results/mi350x/flush_size_dirty --configs drain16 --inits h2d --orders normal --flushes write512,w512r128,w512r192,w512r256,w512r320,w512r384,w512r512,write512_read512 --modes trace --trials 3
python long_run.py --out results/long_run_repeats --repeats 5   # 5 methods x 5 rounds x 5 min (~2.5 h)
python long_run.py --out results/rot_ab --methods rot_ab --repeats 6   # same memory, 3 vs 4 sets (~1 h)
python rot_plot.py ring|gemm|pmc|init results/rotating/<dir>
```
