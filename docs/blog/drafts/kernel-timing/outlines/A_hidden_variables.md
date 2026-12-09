# Outline A: hidden variables

**Shape:** first principles, without the hardware. Every kernel time silently depends on what was timed,
where the data came from, and what clock the kernel ran at. Three Parts make the mistakes behind each
of these and turn them into rules. A separate section shows the boost a GPU gives after idle time, and
the post ends on the choice no recipe can make for you: whether to time the kernel alone or among the
kernels it really runs with. Models: `occupancy-math-mi355x` (hook then overturn, Parts) and
`mi450-lds-optimization` (Parts with key takeaways at the end of each).

Claim IDs refer to [`claims_inventory.md`](claims_inventory.md); checks K1 to K8 are in its last table.

**What readers can see.** The experiment scripts and results are internal and will not be published.
So:
- the only code the post links is the upgraded gfx950 tutorial benchmarks, the worked example and the
  Try it section;
- every check (K1 to K8) has to be runnable with that harness or with public tools (`rocprofv3`,
  `amd-smi`);
- each figure is published as an image, without its script or data;
- the Endnotes describe the method in prose (kernels, shapes, data, rotation, warm-up, how long each
  condition ran, interleaving);
- the source paths in this outline and the inventory are for us, not for the post.

## Title options

1. *What Your Kernel Time Depends On: Benchmarking GPU Kernels on AMD Instinct MI355X and MI450 GPUs* (96
   characters; at the corpus's 90th percentile, so it may need shortening)
2. *Every Way to Get a Kernel Time Wrong: A Field Guide to Benchmarking on AMD Instinct GPUs* (88)
3. *The Hidden Variables in Every Kernel Time* (41, hook only; would need a subtitle)

Description: "Learn which benchmarking mistakes move GPU kernel times by tens of percent on AMD Instinct
GPUs, why, and the rules that make results agree." (140)

## Opening (untitled, about 350 words)

**Job 1, the problem with a number.** The hook doesn't depend on a "correct" method the reader hasn't
seen yet. It compares two standard tools with each other [H7]:

> "Triton ships two functions for timing a kernel, `do_bench` and `do_bench_cudagraph`. On an AMD
> Instinct MI355X GPU, with the same kernels and the same data, they disagree by 4% on a power-bound
> GEMM, 30% on a skinny, memory-bound GEMM, 33% on a short GEMM and 37% on a 64 MiB read. Which one is
> right?"

Then the overturn, which states the framing up front: "Neither is wrong. They answer different
questions: one starts every call with cold data and times it alone, the other replays warm data back to
back. A kernel time always depends on choices like these, and there is no single true time. But every
choice moves the number in a way you can measure and explain, and how far it moves depends on what kind
of kernel it is."

- **Alternative hook, also reference-free:** filling the inputs with zeros instead of random numbers
  makes the power-bound GEMM 20% faster under the same tool [I1].
- *Parallel:* MI450 enters in the body, not the hook.

**Job 2, the roadmap.** The three Parts (what you timed, where the data came from, what clock it ran
at), the boost after idle time, and the closing section on timing a kernel alone or among others, as
anchor links.

**Job 3, the audience.** Kernel developers, compiler engineers, and anyone writing or running a
benchmark harness, including coding agents that tune kernels. No hardware background is needed. Link the
earlier Gluon GEMM post for the kernels used, and say how this post differs from "Measuring
Max-Achievable FLOPs – Part 2": that post lists the conditions for measuring the peak FLOPs of one GEMM.
This one measures what each mistake costs on four kinds of kernel, shows that some common advice (a few
seconds of warm-up, flushing the cache) is not enough or changes the result, and turns each mistake into
a rule with a check you can run.

**Job 4, the vocabulary.** One short paragraph:
- *launch-bound*, *memory-bound*, *power-bound*, and *below the power limit*;
- *the reference*: our recipe, a chosen condition we compare against, not the true time;
- "X% faster" means X% less time;
- *cold* and *hot* (the GPU's temperature and power state, not only its caches);
- *a rotating buffer* (several copies of the inputs, used in turn);
- *graph replay*.

## Figure 1, right after the opening: the same kernel, timed the ways people do it

- **Panels:** four kernels, one per kind: launch-bound, the 64 MiB read, the skinny GEMM, the power-bound
  GEMM.
- **Rows:** the methods people reach for: `do_bench`, `do_bench_cudagraph`, `do_bench_proton`, an event
  pair around every kernel, one event pair around a plain loop, `rocprofv3 --kernel-trace`, graph replay.
- **Each dot:** the measured time as a percentage of the median of all methods on that kernel, so no
  method is called correct.
- **Each panel:** labelled with its spread between all the methods, for example "37% between methods" on
  the read and "6%" on the power-bound GEMM. (The hook's 4% is the gap between only the two Triton
  functions.)
- It says three things at a glance: the methods disagree, how much depends on the kernel, and their
  order changes from kernel to kernel.
- **Data:** the tools sweep (E1), each method alone in its own process, 3 repeats [H10]:
  - on the 1 MiB read, the methods run from 1.9 to 12.8 us (564% apart);
  - on the 64 MiB read they spread 37%, and on the skinny GEMM 29%;
  - on the power-bound GEMM they spread 6%, with graph replay (our reference) the slowest, because it is
    the only method that is both cold and back to back: `do_bench` flushes, so its data is cold too, but
    the flush and the host leave gaps between its calls that raise the clock (1,798 against 1,662 MHz in
    the quick run); the other methods reuse one set of warm inputs.

  Working figure: `mre/results/blog/tools/fig_tools_full.png` (`fig_tools.png` is the superseded quick
  version).
- **An alternative opening figure:** the cumulative ladder (`fig_ladder.png`, rows LD0 to LD5), if the
  post wants to show the naive benchmark's error and its repeatability (2 to 31% between runs, against
  0.02 to 1.3% for our method) rather than the spread between tools.
- The effect matrix moves to the Summary as the recap figure.

## Part 1: What did you time?

**What it proves:** for short kernels a plain loop or a per-call timer measures the host, and some tools
measure a different run from the one you care about.

### The tools people reach for (about 200 words and a table)
A table with one row per method from Figure 1. The columns say:
- whether it times each call or a run of calls back to back;
- where the time comes from (events, the profiler, the trace);
- what it does to the cache (a writing flush, nothing, one set of inputs);
- how long it warms up and measures.

The later sections refer back to the rows.
- Note that Triton's autotuner uses `do_bench` by default (`do_bench_cudagraph` with
  `use_cuda_graph=True`), so these choices also decide which configuration wins.
- A practical box on `do_bench_proton` on AMD GPUs [H9]:
  - it needs `ROCR_VISIBLE_DEVICES` instead of `HIP_VISIBLE_DEVICES`;
  - it needs a Proton session started before the first GPU call;
  - once configured, it slows every other short dispatch in the process (a 1 MiB read's graph replay
    goes from 2.2 to 16.6 us), so nothing else in that process should be timed.
  - What it fixes and what it doesn't: it removes `do_bench`'s per-call error on short kernels, but keeps
    the writing flush's error on the skinny GEMM [H8].

### Time the GPU, not the host
- **You see:** a 1 MiB read reads 9.4 us per kernel in a plain loop. Replayed as a graph, it takes
  2.72 us [T1]. The difference depends on the launcher and the CPU: 2.5 us per launch from C++, 7.2 us
  through Triton [T2]. Timing each call separately has the same problem at 12 us: `do_bench` reads the
  64 MiB read 23 to 26% above the reference whatever it does to the cache [F1b].
- **Why:** when the kernel is shorter than a launch, the GPU waits for the host.
- **Rule:** replay the kernels as a graph of at least 4 ms of work, with one event pair around the whole
  region [T5].
- **Check:** K1.
- **A short box: don't time a kernel by subtraction.** We once inferred a 64 MiB read's time as (the read
  plus a gap) minus (the gap timed on its own), and it looked 11% faster after long gaps. Timed directly
  by its own timestamps, it was unchanged: the gap kernel costs a different amount next to itself than
  next to the read [T10, G10].
- *Parallel:* MI450 numbers alongside (9.67 against 1.58 us) [T6].
- **Figure 2:** two timeline strips (plain loop, then graph) for the same kernels.

### Events around every kernel, and profilers, change the run
- **Introduce the tools once, in plain words:**
  - the *kernel trace* records each kernel's start and end;
  - *counter collection* (`rocprofv3 --pmc`) reads hardware event counts for each kernel;
  - a *thread trace* records the instructions of a few kernels.
- **You see:**
  - With an event pair around every kernel, the per-kernel times look reasonable, but the whole run
    is slower. On the 1 GiB read, the per-kernel mean is 6.99 TB/s, while the run delivers 6.7 TB/s
    instead of 7.1 [T3]. The cost sits in idle gaps between kernels that no per-kernel number shows. Across
    four kernels, the whole loop takes 3 to 43% longer than its per-kernel times add up to, most on the
    short reads [T8]; a kernel trace shows the same idle share directly (86% of a 1 MiB read's plain loop,
    T9).
  - Under counter collection, the power-bound GEMM's reported time is 8.6 to 10.3% below the same kernel
    timed without the tool, while the run as a whole takes 14 to 29% longer [P1].
- **Why:** the tool spaces the kernels apart. The idle time lets a power-bound kernel run at a higher
  clock (see the boost section), so the tool measures a different run.
- **Rule:** take times from an uninstrumented run. Use the kernel trace for per-kernel detail only on
  kernels longer than about 5 us [T4, P1b], and use counters for counts, never for time.
- **Check:** K5.
- *Parallel:* on MI450, 15 to 16% below the uninstrumented time, with the run 1.9 to 3.0 times longer
  [P2].

**Key takeaways (Part 1):** two bullets.

## Part 2: Where did the data come from?

**What it proves:** a warm cache flatters every kind of kernel, and the usual fixes (a flush, or a fixed
number of copies) bring errors of their own.

### A warm cache flatters the kernel
- **You see:** replaying one set of buffers makes the 64 MiB read 9.9% faster, the GEMM below the limit
  9.4% faster, and even the power-bound GEMM 5.3% faster [R1]; earlier runs put a skinny GEMM at 23 to 34%
  [R1a].
- **Why:** from the second run on, the data comes from cache. The power-bound GEMM also moves less data
  from memory, which leaves it a little more power and a higher clock.
- **Rule:** rotate through several copies of every tensor the kernel touches, outputs included.
- **Check:** K2.
- *Parallel:* MI450 read -29.6%, GEMM below the limit -3.4% [R2].
- **Figure 3:** bars of the warm-cache error by kernel type.

### How many copies to rotate
- **You see:** the cache keeps data longer than its size suggests. The rotation has to pass about twice
  the largest cache between two uses of a copy [R3]. Where the memory lands moves the result too: copies
  of identical data run up to 1.4% apart on a read and 1.65% on a GEMM, and 8 copies bring that to 0.3 to
  0.5% and about 0.2% [R5, A2].
- **Rule:** use enough copies to pass twice the largest cache, and at least 8. On MI355X, flush once
  after filling them (next section).
- **Check:** K2 and K3.
- *Contrast:* "the rule transfers, the number does not: 512 MiB on MI355X, 384 MiB on MI450 [R3]".

### Rotate instead of flushing, and flush once after filling the buffers
- **You see:**
  - On MI355X, whatever wrote to memory last can leave part of that work to the next kernel. Filling the
    rotating buffers is such a write: after it, the first 224 to 256 MiB of reads are slow, and one 256 MiB
    read before timing removes it [R4].
  - `do_bench` makes the same mistake before every call, because its flush writes. On the skinny GEMM
    that costs 21%; the same flush reading instead costs 0.9%, and no flush 0.5% [F1a]. `do_bench_proton`
    has the same flush and the same 19% [H8], and Triton's autotuner uses `do_bench` by default, so on
    MI355X the flush can decide which configuration wins. (On the other kernels `do_bench`'s error comes
    from timing each call, not from the flush [F1b].)
  - It can also pick the wrong cache modifier. Loads that keep less in the cache leave fewer of the
    flush's writes for the kernel to finish, so the flush favours them. On a compute-bound
    512x32768x8192 GEMM, `.cg` loads are 3.2% slower with rotation, but `do_bench` reports them 6.4%
    faster, and faster in every one of three processes [F7]. A tuner that includes cache modifiers would choose `.cg` for the wrong reason.
  - `do_bench_cudagraph` doesn't flush and reuses one set of inputs, so a read looks 10% fast and a short
    GEMM 15% fast [F1c].
  - Flushing the instruction cache adds only 4 to 5% to long straight-line code, while code that a real
    workload has really pushed out costs 6 to 23% [F3].
- **Why:** a flush inserts a kernel of its own between the kernels you time, and it changes what the
  timed kernel finds. On GPUs whose largest cache writes some of its changed data back to memory while
  the next kernel runs, as on MI355X and MI350X, a writing flush hands that work to the timed kernel. A
  flush also doesn't empty the caches the way the neighbouring kernels of a real workload do.
- **Rule:** rotate instead of flushing before each call. On MI355X, flush once, with a read, after
  writing the rotating buffers and before timing. How other GPUs handle changed data differs between
  hardware versions, so there is no single recipe: on another GPU, check whether the first dispatches
  after filling the buffers are slow. Don't flush the instruction cache; to see the real cold-code cost,
  time the kernel among its real neighbours.
- **Check:** K2.
- *Parallel:* on MI450, a flush read before each dispatch moves the GEMM below the limit +3.6% and the
  power-bound GEMM -0.4% [F2]: even a flush that only reads changes the result through the clock.
- `[MI450: NEEDS UPDATE]` *Parallel:* the instruction cache on MI450 [F6], placeholder "as on MI355X".
  The writing flush and the flush after filling are MI355X results (F5 dropped; see `DECISIONS.md`).

**Key takeaways (Part 2).**

## Part 3: What clock did it run at?

About 1,700 words.

**What it proves:** on a power-bound kernel, almost every choice in a benchmark changes the clock, and so
the kernel's own time, not just the overhead around it.

### Why the clock moves (about 300 words, no hardware)
- **The power budget.** The GPU has a power budget. A kernel that would draw more than the budget gets a
  lower clock, so anything that lowers its power raises its clock: easier input data, stripped
  instructions, lighter neighbours, idle time.
- **Heat.** A hotter chip clocks lower, even below the power budget. On MI450, that is why a flush or a
  power-bound neighbour slows the GEMM below the limit by about 3% (3.6% and 2.8%) [F2, N2].
- **History.** How the GPU's power management reacts after idle differs between GPU generations; the
  boost section shows this.
- **Below the budget, much less moves**, but not nothing.
- **Figure 4, the unifying figure:** the power-bound GEMM's time against its measured clock, for random
  and zero inputs uncapped and under several caps. The points lie close to a curve of constant cycles,
  with zeros about 6% off it on MI355X because zeros take more cycles there.
  - Sources: `g12:sessions_gpu2/figs/lockdemo_gemm_pb.png` for MI450, and the MI355X fill and cap runs
    [I1, L1, L1b].

### The input data sets the clock
- **You see:** zeros make the power-bound GEMM 20% faster than random data, even though it needs 6.5%
  more cycles [I1]. The skinny GEMM doesn't move, and the GEMM below the limit moves 3.1% [I1b].
- **Rule:** use data with the statistics of the real workload; random normal is a reasonable default for
  activations. One sentence: the `trig_float` pattern that the Max-FLOPs post uses is within 0.83% of
  random normal on the power-bound GEMM, and 1.25% on a short one [I1b].
- **Check:** K4; a zero-filled run shows a far higher clock.
- *Parallel:* MI450 -33% [I2].

### Warm-up takes longer than you think
- **You see:**
  - A 0.5 s plus 2 s measurement of the power-bound GEMM is up to 1.4% off from cold, against the run's
    own late level [S1].
  - Its time keeps rising 0.8 to 0.9% over the first 60 s as the GPU heats [S2], and the clock has a
    slow cycle of about 33 s, worth 0.06 to 0.21% [S3].
  - Where the GPU starts matters: queued straight behind other heavy work, a short measurement lands
    within 0.13%; after 60 s of idle it is as far off as from cold [S6].
  - On MI450, `do_bench` lands a median 3.6% from its own hot result when it starts from a cold GPU [H3].
- **Rule:** discard a warm-up long enough for your accuracy target, measure over a whole slow cycle, and
  start every measurement from the same state.
- **Check:** K7.
- *Contrast:* on the runs we have, MI450 reaches 0.25% sooner and shows no slow cycle [S3, S5]. Hedged:
  MI450 has one cold run per kernel `[MI450: NEEDS UPDATE]` (repeated cold runs, M450-6). The rule's form is the same on both GPUs, but its numbers have to be
  measured per GPU.
- **Figure 5, both GPUs on one plot (both variants):** the power-bound GEMM from a cooled GPU, time per
  dispatch against its own late level, on a log time axis from 1 ms to 900 s:
  - in the first 20 ms, MI450 runs fast while MI355X runs slow;
  - MI355X drifts 0.8 to 0.9% over the first minute and carries the 33 s cycle;
  - MI450 settles in two steps over about 136 s, with no cycle.
  - `[MI450: NEEDS UPDATE]` The MI450 curve needs its raw data copied (M450-1). Until then the MI450
    side is the existing summary figure `g12:mres/results/report_figs/warmup.png`, drawn next to the
    MI355X curve rather than on the same axes.
  - MI355X is several runs and MI450 one, so draw MI355X's spread as a band, and say in the caption that
    each curve is against its own GPU's level.

### Capping the clock hides the effect
- **You see:**
  - A cap is not a lock: the power-bound GEMM runs below every cap we set. Capped at 1,670 MHz, the clock
    it reaches uncapped, it runs at about 1,390 MHz and 18.6% slower in all three runs [L1].
  - Under a cap, each block settles at one of two clock levels depending on what ran before it, so a
    comparison under a cap depends on which level each version hit. Zeros against random data is 20%
    free, 12% at a 1,670 MHz cap, and 0 to 4% at 1,700 MHz across three runs. Their cycles hardly move
    [L1b].
- **Rule:** time at the default clock, report the measured clock with the time, and compare work in
  cycles.
- **Check:** K4.
- *Parallel:* MI450 [L2]: below the limit the clock settles 12 to 20% under the cap.

### Rooflines and stripped kernels assume the wrong clock
- **You see:**
  - The power-bound GEMM reaches 58% of peak at the boost clock, but 84% at the clock it actually runs
    at [Q1].
  - With realistic operands, removing the loads from its loop makes it 12.8% faster, but only 2.3% of
    that is fewer cycles; the rest is a 12% higher clock [D1]. MI450 agrees: 13.5% faster, 4.1% less work
    [D2].
  - With stale operands the clock rises further, up to 27% [D1s], so the operands of a stripped kernel
    have to be realistic.
- **Why:** a stripped kernel draws less power, so it runs at a higher clock that the real kernel cannot
  reach.
- **Rule:** draw the roofline at the measured clock. Compare stripped kernels in cycles at the real
  kernel's clock, with realistic operands.
- *Parallel:* MI450's boost-clock roofline is 1.9 times the reachable one [Q2].

**Key takeaways (Part 3).**

## The boost after idle time (about 700 words)

This is a section of its own, not a rule to keep the GPU busy. Idle time before a power-bound kernel
changes its speed, differently on each GPU, and that is both a timing hazard and possibly an opportunity.

- **You see:**
  - On both GPUs, a power-bound kernel that starts after a short pause runs fast at first. On MI355X
    this holds for pauses of 1 ms to 1 s. After a long idle (60 s) its first replay is slow instead,
    while MI450 boosts from cold too [G2, G4].
  - On MI450 the boost lasts about 20 ms: after a 20 ms pause the next 20 ms are 18 to 19% faster, and
    after a 5 ms pause about 6% faster [G4].
  - On MI355X it lasts about one replay of four dispatches. After that the clock is pulled below its
    steady level for about 20 ms, so after a 5 ms pause the next 20 ms are about 6% slower [G6, G2].
  - Matched at the same 5 ms pause, the two GPUs move about 6% in opposite directions [G5].
  - An isolated kernel after each gap catches only the start. On MI355X, a burst of 4 power-bound GEMMs
    after a near-idle gap of 100 us to 1 ms is 5.5 to 8% faster than back to back, and 3 to 4.5% after 5
    to 20 ms, each GEMM timed by its own timestamps, without the host, the trace or a subtraction, on two
    GPUs [G11]; the trace's single kernels agree in direction [G1].
    The GEMM below the limit doesn't gain; it is 1.2 to 1.7% slower after long gaps [G11]. A memory-bound
    read doesn't gain either [G10]. A per-call timer on host gaps reports anything from 2% faster to 16% slower, because it
    measures the gaps and the wake-up, not the kernel [G1].
- **Figure 6, both GPUs on one plot (both variants):** the power-bound GEMM's time per dispatch for the
  first 100 ms after a 5 ms pause, each GPU against its own back-to-back level. Both start below zero;
  MI355X then crosses above it while MI450 stays below for about 20 ms. A second panel can show pause
  length (1 to 20 ms) against the change over the next 20 ms.
  - `[MI450: NEEDS UPDATE]` The MI450 curve needs its raw data copied (M450-1). Until then it is drawn
    from the `boost_short` summary table (speed-up over the first 20 ms against pause length), as points,
    not a time series.
  - The kernels differ (v9 against v8, same shape).
- **What it means for timing:**
  - A measurement includes the idle pattern it was taken with, so decide whether it should, and say so.
  - Back to back gives a repeatable number; reproducing the workload's own gaps gives a realistic one.
  - **Check:** K6.
- **Placing a kernel after a light phase (measured on both GPUs):**
  - On MI450, a 1 s burst of the power-bound GEMM after 20 ms of idle or light work gets back about 80%
    of its cold-start boost, about 17% faster for 20 ms. After a GEMM below the power limit it still gets
    back 77%. After only 1 to 2 ms it gets back almost nothing [G7].
  - On MI355X the same placement costs: after 50 ms of a 600 W load, the first replay is about 9% faster,
    then the next 5 ms have 12% less throughput [G8].
- **What it might mean for performance:** on MI450, a schedule that puts power-bound kernels straight
  after light phases could gain from the boost. Whether a scheduler or a model's kernel order can plan for
  it is an open question. On MI355X only a short, isolated kernel benefits.
- *Contrast and parallel:* the same in both variants; this section is the contrast.

## The top step is a choice (about 700 words)

This is the closing argument, in four steps, with one figure.

1. **Our method is repeatable.** Timed at different times and in new processes, the power-bound GEMM's
   result varies by an SD of 0.083% between runs from cold, hot and hot-then-idle starts on MI355X, and a
   range of 0.19% between processes on one GPU. On MI450, our rule from a cold GPU lands a median 0.17%
   from its own hot result [RP1]. Re-measuring the same memory agrees to 0.08% [A1].
2. **Caveat: the GPU and the memory matter.**

   | Compared | MI355X | MI450 | Rows |
   |---|---|---|---|
   | Same GPU, same memory, re-measured minutes apart | within 0.08 to 0.09% | within 0.03 to 0.05% | A1 |
   | Same GPU, same data in a new allocation | single sets up to 1.65% apart on a GEMM (1.4% on a read); an 8-set rotation about 0.2% | 8-set rotations 0.15% (below the limit), none (power-bound) | A2, A3, R5 |
   | Another GPU in the same node, at the same time | 2.2% (power-bound, all 8 GPUs); 4.2% with `do_bench` | 1.5% (power-bound), 3.6% (below the limit) | X1, X1b, X2 |

   So compare two versions on the same GPU, with many separately allocated copies, and name the GPU
   (checks K3, K8).
3. **The curve ball.** Put other kernels around the power-bound GEMM, as a real workload does, and the
   result changes completely:
   - next to a light kernel it is 9% faster, with its clock going from 1,694 to 2,163 MHz;
   - next to a read 6.5% faster;
   - next to another power-bound GEMM it doesn't change [N1];
   - on MI450, 3.7% faster straight after a read [N2].

   And in a real model the GPU is rarely where the isolated benchmark puts it. Running Qwen3-30B-A3B on
   MI355X, decode runs at 2,340 to 2,390 MHz with the power limit almost never active, and prefill at
   1,790 to 2,310 MHz with it active 14 to 76% of the time. The GEMM alone sits at about 1,700 MHz with
   the limit always active [M1]. We did not time the same GEMM inside the model, and the post says so.
4. **The open question, and the next post.** Repeatability is one goal. Speed in the real workload is
   another, and they need different measurements. Whether timing among neighbours changes which tile
   size or which optimizations win is an open question we will investigate in a future post.

- **Figure 7, one axis:** the power-bound GEMM's time against our method's result.
  - Our repeats in new processes and at different times are dots within a range of about 0.2% (the
    0.19% between processes of step 1).
  - The 8 GPUs spread over ±1%.
  - The same kernel among neighbours sits 6 to 9% away.

  All from existing data [RP1, X1, N1].
- **Then the recipe for each goal**, one metric per column, split by GPU:

  | Goal | What to fix | Cost per measurement | Worst offset from cold, MI355X | Median cold-to-hot shift, MI450 |
  |---|---|---|---|---|
  | Quick A/B: is version 2 faster? | graph, rotation, back to back, both versions interleaved on one GPU | seconds | up to 1.4% (0.5 s + 2 s) [S1] | 0.35% (10 s + 2 s) [H3] |
  | Tuning sweep over many configurations | the same, and start every candidate from the same state (queued straight behind the previous one) | seconds each | within 0.13% from that state, 0.6 to 0.9% after 60 s idle [S6] | depends on what ran before [N2] |
  | A repeatable reference number | a warm-up long enough to settle, then a stop when two windows agree | tens of seconds to minutes | 0.34% (stopping test) [S1] | 0.17% (20 s + 5 s) [H3] |
  | What the kernel does in the model | time it among its real neighbours, with the workload's own gaps | depends on the model | not comparable with the others | not comparable with the others |

  The two GPU columns are different measurements with different budgets (MI355X: the worst offset of
  several cold runs; MI450: the median shift from cold to hot), so the table's caption has to say they
  are not to be compared with each other. If the MI450 cold runs (M450-6) give a worst offset, use the
  same metric in both columns.

- **Then a checklist** of the rules, each with its check (K1 to K8), written so that a person or a coding
  agent can apply it. It links the gfx950 tutorial benchmarks as the worked example.

## Ending

- **Summary (H2):** second person, restating the hidden variables, the headline numbers (H7, I1, G5,
  N1), and the transferable lesson: report the clock with the time, measure the rules' numbers on your
  GPU, and decide whether you want a repeatable number or a realistic one. The effect matrix is the
  recap figure here. Two H3s under it:
  - **Try it:** the tutorial benchmark harness, with one command per goal (needs the upgraded gfx950
    tutorial benchmarks).
  - **Limitations:** one node per GPU; three kinds of kernel; the model run on a different software
    stack, without timing the GEMM inside it; on MI450, no thread trace over a range and no direct test
    of the cost of spreading data over many allocations yet `[MI450: NEEDS UPDATE]` (M450-4, M450-5).
- **Then:** Additional Resources (including `jax-profiler` and `agent-kernel-arena`), the Endnotes (one
  test environment per GPU, and the method in prose), and the three-part Disclaimers.

## Size

| Section | Words |
|---|---|
| Opening and Figure 1 | 400 |
| Part 1 | 1,050 |
| Part 2 | 950 |
| Part 3 | 1,700 |
| The boost after idle time | 700 |
| The top step is a choice, recipes and checklist | 1,100 |
| Ending | 350 |
| **Total, contrast variant** | **about 6,250** |
| **Total, parallel variant** | **about 7,000** |

- **H2 headings:** 9: Parts 1 to 3, the boost, the top step, Summary, Additional Resources, Endnotes,
  Disclaimers. Try it and Limitations are H3s under Summary.
- **Figures:** 7 plus the recap matrix. Figures 5 and 6 put both GPUs on one plot in either variant.
- Above 6,000 words, consider moving Part 1's tools table and the capping section into shorter forms.

## Open runs this outline depends on

From the inventory's "Still to run":
- **MI355X:** none outstanding. E1 (quick and full), E2, E3, E4 (the ladder) and E6 (the read after long
  gaps: a measurement artifact, now the Part 1 box T10) are done.
- **MI450, deferred:** every `[MI450: NEEDS UPDATE]` placeholder (M450-1 to M450-7), above all M450-1
  for Figures 5 and 6.
- **Not runs:** the MI450 product name, the upgraded tutorial benchmarks, and legal review.
