---
blogpost: true
blog_title: "What Your Kernel Time Depends On: Benchmarking GPU Kernels on AMD Instinct GPUs"
date: "DD Mon 2027"
author: "Author One, Author Two"
thumbnail: 'kernel-timing-a-thumbnail.png'
tags: "Performance, Benchmarking, Profiling, Optimization, Triton, Hardware"
category: "Software tools & optimizations"
target_audience: "GPU kernel developers, compiler engineers, and anyone writing or running a benchmark harness on AMD Instinct GPUs, including coding agents that tune kernels"
key_value_propositions: "Learn which benchmarking choices change a measured kernel time by tens of percent, why each one does, and a rule and a check for each"
language: English
myst:
    html_meta:
        "author": "Author One, Author Two"
        "description lang=en": "Learn which benchmarking mistakes change GPU kernel times by tens of percent on AMD Instinct GPUs, why, and the rules that make results agree."
        "keywords": "benchmarking, kernel timing, do_bench, do_bench_cudagraph, graph replay, rotating buffers, cache flush, power limit, clock, warm-up, rocprofv3, Triton, MI355X, MI450, ROCm"
        "vertical": "Developers, AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference, AI Training"
        "amd_blog_topic_categories": "Software & Ecosystem"
        "amd_blog_authors": "Author One, Author Two"
        "property=og:locale": "en_US"
---

<!---
Copyright (c) 2027 Advanced Micro Devices, Inc. (AMD)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
--->

# What Your Kernel Time Depends On: Benchmarking GPU Kernels on AMD Instinct GPUs

<!-- Draft A, "hidden variables". Claim IDs in comments refer to outlines/claims_inventory.md. -->

On an AMD Instinct™ MI355X GPU, Triton's `do_bench` reports **4% more time** than `do_bench_cudagraph`
for a power-bound GEMM, **29% more** for a skinny, memory-bound GEMM, **37% more** for a 64 MiB read
and **244% more** (3.4 times as long) for a 1 MiB read. The kernels and input data are the same in
each comparison [[a]](#redesign-a-kernel-timing-endnote-a). Which time is right? <!-- H10 -->

Neither, and both. The two functions answer different questions: `do_bench` times each call alone
after flushing the cache, and `do_bench_cudagraph` times many calls back to back on inputs already
in cache. There is no single true kernel time, only the time under the conditions you chose. This
post shows which conditions matter, by how much, and for which kinds of kernel.

**When two timings disagree, ask three questions:**

1. [What did you time?](#redesign-a-part-1-what-did-you-time) If short kernels disagree across tools, check
   whether the timer includes host launch gaps or the tool changes the run.
2. [Where did the data come from?](#redesign-a-part-2-where-did-the-data-come-from) If reusing buffers or
   flushing changes the result, check what the kernel finds in cache.
3. [What clock did it run at?](#redesign-a-part-3-what-clock-did-it-run-at) If inputs, warm-up, or a clock cap
   change the result, compare the measured clock with the time.

Each part explains the mechanism, gives a rule, and points to checks a person or a coding agent
can run. [The boost after idle time](#redesign-a-the-boost-after-idle-time) shows why even a short pause can
change the next result. [The top step is a choice](#redesign-a-the-top-step-is-a-choice) helps you choose
between a repeatable comparison and a time that reflects a real workload.

This guide is for kernel developers, compiler engineers, and anyone who writes or runs a
benchmark harness. No hardware background is needed. The GEMMs come from the kernels in
[From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html).
[Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
sets out the conditions for measuring peak throughput on one GEMM. Here, we vary the conditions to
show how they change the measured time across four kinds of kernel and which checks expose the
difference.

Figure 1 adds five more methods to those two, each run alone in its own process. The longest time
is 564% above the shortest (6.6 times as long) for the 1 MiB read, against 37% for the 64 MiB read,
29% for the skinny GEMM and 6% for the power-bound GEMM [[a]](#redesign-a-kernel-timing-endnote-a).

```{figure} ./images/figure-1-tools-methods.svg
:align: center
:alt: Cells show the time in microseconds that seven methods report for four kernels on MI355X. The longest time is 564% above the shortest for the 1 MiB read, compared with 37% for the 64 MiB read, 29% for the skinny GEMM, and 6% for the power-bound GEMM.

**Figure 1. The methods disagree most on the 1 MiB read, where the longest time is 564% above the shortest, against 6% for the power-bound GEMM. Cell shading shows how much longer each value is than the shortest time for its kernel, which is outlined; the bottom row compares the longest time with the shortest [[a]](#redesign-a-kernel-timing-endnote-a).**
```
<!-- H10 -->

(redesign-a-part-1-what-did-you-time)=

## Part 1: What did you time?

A timing method *reports* a time; a kernel *runs for* the interval between its own start and end
timestamps. The two can differ for a *launch-bound* kernel, whose duration is shorter than the host
needs to launch it. Here, “X% faster” means X% less time.

### What each tool counts

To read Figure 1, check where each method starts and stops the timer and what it does between
calls. *Our reference* uses graph replay over rotating buffers: separately allocated copies of
each input and output, used in turn. It is a comparison condition, not the true time.

| Method | What it times | Where the time comes from | Inputs and cache |
|---|---|---|---|
| `do_bench` | each call separately | an event pair around each call | one set of inputs; before every call, a separate kernel writes zeros over a 256 MB buffer to flush the cache |
| `do_bench_cudagraph` | *n* calls captured in a graph | an event pair around each replay of the graph, divided by *n* | one set of inputs; no flush |
| `do_bench_proton` | each call separately | the kernels' own start and end timestamps, recorded by the GPU and read through the profiler | the same as `do_bench` |
| Event pair around every kernel | each call separately | an event pair around each call, as in `do_bench` | one set of inputs; no flush |
| One event pair around a plain loop | many calls launched back to back | one event pair around the loop, divided by the calls | one set of inputs; no flush |
| `rocprofv3 --kernel-trace` | each kernel | the kernels' own start and end timestamps, recorded by the GPU | one set of inputs; no flush |
| Graph replay over rotating copies (our reference) | a graph of at least 4 ms of calls, replayed back to back | one event pair around the replays, divided by the calls | separately allocated copies of every input and output tensor, used in turn; no flush |

**Table 1. The methods of Figure 1.**

**If you're autotuning:** Triton uses `do_bench` by default, and `do_bench_cudagraph` when you pass
`use_cuda_graph=True`. The timing method can change which configuration the autotuner selects.

**If you're using Proton:** `do_bench_proton` uses the kernel's own timestamps, excluding the launch
time that `do_bench` includes for short kernels, but keeps the flush and its effect on the measured
time. On AMD GPUs it needs `ROCR_VISIBLE_DEVICES` rather than `HIP_VISIBLE_DEVICES`. It increases
the time of other short kernels in the same process, so time nothing else there. <!-- H8, H9 -->

### When the timer counts host gaps

One event pair around a plain loop reports 9.4 µs per kernel for a 1 MiB read. The kernel itself
runs for 2.95 µs by its own timestamps, and graph replay reports 2.72 µs
[[a]](#redesign-a-kernel-timing-endnote-a). The launch time depends on the launcher and the CPU: we measured
2.5 µs per launch from C++ and 7.2 µs through Triton. Timing each call separately has the same
problem for longer kernels: for the 64 MiB read, a kernel of about 12 µs, `do_bench` reports 23 to
26% more time than our reference with the read and write flushes
[[a]](#redesign-a-kernel-timing-endnote-a). <!-- T1, T2, F1b -->

**Why:** when a kernel runs for less time than the host needs to launch the next one, the GPU is
idle between kernels, and a timer around the loop includes that idle time.

```{figure} ./images/figure-2-loop-vs-graph.svg
:align: center
:alt: On a common 180 microsecond scale, a plain loop shows one host launch for each short GPU kernel, with idle gaps. Graph replay shows two host launches, each driving 16 consecutive GPU kernels.

**Figure 2. The host queues a second graph while the first is running. These are `rocprofv3 --sys-trace` excerpts of the 1 MiB read; tracing lengthens the host calls, and back-to-back kernels appear at the trace’s minimum duration. Use the trace for the launch pattern and the untraced runs for the timings [[a]](#redesign-a-kernel-timing-endnote-a).**
```

**Rule:** replay the kernels as a graph of at least 4 ms of work, with one event pair around the
whole region. Each replay adds 2.4 to 3.3 µs of GPU time; with 4 ms of work per replay, that is
under 0.1% [[a]](#redesign-a-kernel-timing-endnote-a). <!-- T5 -->

**Check (K1):** time an empty kernel with your harness. The reported time should be within 10% of
the back-to-back floor, 1.55 µs on MI355X. Our graph replay reports 1.56 µs; a plain loop reports
9.3 µs and fails [[a]](#redesign-a-kernel-timing-endnote-a).

### When the tool changes the run

A *kernel trace* records each kernel's start and end. *Counter collection* (`rocprofv3 --pmc`)
reads hardware event counts for each kernel. A *thread trace* records the instructions of a few
kernels.

- **Per-kernel events hide idle time.** The event times are close to the kernels' own durations,
  even though the entire run lasts longer. For a 1 GiB read, the per-kernel times give a mean
  bandwidth of 6.99 TB/s, while the bandwidth over the whole run is 6.7 TB/s, against 7.1 TB/s
  without the events. Across four kernels, the loop's wall time is 3 to 43% longer than the sum of
  its per-kernel times, most for the short reads. A kernel trace measures the idle share directly:
  86% of the wall time of a 1 MiB read's plain loop
  [[a]](#redesign-a-kernel-timing-endnote-a). <!-- T3, T8, T9 -->
- **Counters can shorten kernel times while lengthening the run.** With counter collection,
  the reported time for the power-bound GEMM is 8.6 to 10.3% shorter than without the tool, while
  the wall time of the run is 14 to 29% longer [[a]](#redesign-a-kernel-timing-endnote-a). On MI450, the
  reported time is 15 to 16% shorter, and the wall time 1.9 to 3.0 times longer. A thread trace of
  three dispatches, with the kernel trace, lengthens the power-bound GEMM's later dispatches by
  only 0.9% [[b]](#redesign-a-kernel-timing-endnote-b). <!-- P1, P2 -->

**Why:** per-kernel events introduce idle time that per-kernel timestamps don't count. Counter
collection inserts 41 to 78 µs of idle time per dispatch on MI355X. After idle time, a power-bound
kernel can run at a higher clock, so the tool measures a different run from the one you care about
[[a]](#redesign-a-kernel-timing-endnote-a). See [Part 3](#redesign-a-part-3-what-clock-did-it-run-at) and
[the boost section](#redesign-a-the-boost-after-idle-time).

**Rule:** take times from an uninstrumented run. Use the kernel trace for per-kernel times only for
kernels that run longer than about 5 µs, and use counters for counts, never for time.
<!-- T4, P1b -->

**Check (K5):** measure the wall time of the region with and without the tool. The two should agree
within 1%.

```{admonition} Key takeaways, Part 1
- For a short kernel, a plain loop or a per-call timer includes the host's launch time. Replay a graph of at least 4 ms, with one event pair around it.
- Anything that inserts idle time between kernels, including per-kernel events and counter collection, changes the run it measures.
```

(redesign-a-part-2-where-did-the-data-come-from)=

## Part 2: Where did the data come from?

If a harness keeps reusing the same buffers, it can time cache hits where the workload would have
to fetch data from memory. That changes the result for *memory-bound* kernels, whose time is set
by memory traffic, and for kernels limited by other factors. A flush before every call introduces
another problem: it changes what the timed kernel has to do.

### One set of buffers keeps data warm

Replaying one set of buffers instead of rotating through copies reduces the measured time of the
64 MiB read by 9.9%, of the GEMM below the power limit by 9.4%, and of the power-bound GEMM by 5.3%.
Earlier runs measured a 23 to 34% reduction for a skinny GEMM
[[a]](#redesign-a-kernel-timing-endnote-a). <!-- R1, R1a -->

**Why:** from the second call on, the inputs are read from cache instead of memory. The power-bound
GEMM also reads less from memory (139 against 908 GB/s), which lowers its power and raises its
clock (1,718 against 1,681 MHz) [[a]](#redesign-a-kernel-timing-endnote-a).

```{figure} ./images/figure-3-warm-cache.svg
:align: center
:alt: Compared with rotating copies, one set of buffers reduces the reported time by 9.9% for the 64 MiB read, 9.4% for the GEMM below the power limit, and 5.3% for the power-bound GEMM.

**Figure 3. Reusing buffers reduces the reported time for all three workloads shown, including the power-bound GEMM [[a]](#redesign-a-kernel-timing-endnote-a).**
```

**Rule:** rotate through several copies of every tensor the kernel uses, outputs included.

### Size the rotation for cache and allocations

Data stays in cache longer than the cache's size suggests. The rotation has to pass about twice the
size of the GPU's largest cache between two uses of a copy: 512 MiB on MI355X, and 384 MiB on MI450.
The rule transfers; the number does not [[a]](#redesign-a-kernel-timing-endnote-a),
[[b]](#redesign-a-kernel-timing-endnote-b).

Where each copy is allocated also changes the result: copies of identical data measure up to 1.4%
apart for a read and 1.65% for a GEMM. Averaging over 8 copies reduces that to 0.3 to 0.5% and about
0.2%, respectively [[a]](#redesign-a-kernel-timing-endnote-a). <!-- R3, R5, A2 -->

**Rule:** use enough copies to pass twice the largest cache, and at least 8. On MI355X, flush once
after filling them (next section).

**Check (K2, K3):** for a memory-bound kernel, a deliberately warm run should measure less time
than your cold one. No public counter distinguishes a cold run from a warm one on MI355X, so this
is a timing check. Then time again with twice the copies; the result should change by less than
0.5%.

### A per-call flush adds work of its own

**Why:** a flush inserts a kernel of its own and changes what the timed kernel finds in cache.
On GPUs whose largest cache writes some of its changed data back to memory while the next kernel
runs, as on MI355X, a writing flush hands that work to the timed kernel.

- **After filling the rotation:** the first 224 to 256 MiB of reads run slower than the rest
  on MI355X. One 256 MiB read before timing removes the effect
  [[a]](#redesign-a-kernel-timing-endnote-a). <!-- R4 -->
- **Before every timed call:** `do_bench` writes in its flush, repeating the problem. For the
  skinny GEMM it reports 21% more time than our reference; a read flush of the same size reports
  0.9% more and no flush 0.5% more. `do_bench_proton` uses the same writing flush and reports 19%
  more time. For the other kernels, `do_bench`'s error comes from timing each call, not from the
  flush [[a]](#redesign-a-kernel-timing-endnote-a). <!-- F1a, H8, F1b -->
- **When tuning cache modifiers:** loads that keep less data in cache displace less of the
  flush's changed data, so less of the flush's work falls inside the timed kernel. For a
  compute-bound 512×32768×8192 GEMM, `.cg` loads increase the measured time by 3.2% with rotation
  but reduce it by 6.4% under `do_bench`, in each of three processes
  [[a]](#redesign-a-kernel-timing-endnote-a). An autotuner that includes cache modifiers would select `.cg`
  for the wrong reason. <!-- F7 -->
- **On MI450:** on the pre-release hardware we tested, stores of whole cache lines don't allocate
  in L2. `do_bench`'s flush writes whole lines, so it leaves the inputs it times in L2, the same
  as no flush [[b]](#redesign-a-kernel-timing-endnote-b). <!-- F5 -->

**Rule:** rotate instead of flushing before each call. On MI355X, flush once, with a read, after
writing the rotating buffers and before timing. Hardware versions differ in how they handle
changed data; on another GPU, check whether the first dispatches after filling the buffers run
longer than later ones.

### Neither cache extreme substitutes for real neighbors

`do_bench_cudagraph` doesn't flush and reuses one set of inputs, so it reports 10% less time than our
reference for the read and 15% less for a short GEMM. A flush doesn't empty the caches the way a real
workload does, either: flushing the instruction cache increases the time of long straight-line
code by 4 to 5%, while eviction by a real workload increases it by 6 to 23%
[[a]](#redesign-a-kernel-timing-endnote-a). <!-- F1c, F3 -->

On MI450 the instruction-cache flush overstates the cost of cold code instead. A flush before every dispatch
increases the time of the GEMM below the power limit by 10 to 13%; rotating copies of its code, or
running 8 or more different kernels in between, increases it by 1 to 3%. The GPU behaves as if it
remembers the last 5 to 8 programs it ran and skips the launch-time code prefetch for them, and
the flush keeps the GEMM among them [[b]](#redesign-a-kernel-timing-endnote-b). <!-- F6 -->

**Rule:** don't flush the instruction cache. To measure the real cost of cold code, time the
kernel among its real neighbors.

```{admonition} Key takeaways, Part 2
- Rotate through enough copies of every tensor to pass twice the largest cache, and at least 8.
- A flush is a kernel too. On MI355X, `do_bench`'s writing flush increases some measured times by 21%, and it can make one cache modifier measure less time than another when, with rotation, it measures more. On MI450 it leaves the inputs in L2.
```

(redesign-a-part-3-what-clock-did-it-run-at)=

## Part 3: What clock did it run at?

If you've accounted for the timer and the cache but the kernel's own duration still changes,
look at its measured clock. The same work can run at a different clock when power, temperature,
or the GPU's recent activity changes.

(redesign-a-read-time-and-clock-together)=

### Read time and clock together

A kernel's time is its cycles divided by its clock. We don't count cycles directly: a run's cycles
are its measured time multiplied by its measured clock. The instructions a kernel runs, and how long
they wait for data, set the cycles; the GPU's power management sets the clock, for three reasons:

- **Power budget.** A *power-bound* kernel would draw more than the GPU's power budget, so
  the GPU lowers its clock. A kernel *below the power limit* does not reach that budget.
  Inputs with less switching activity, fewer instructions, lighter neighbors, and idle time
  can raise the clock of a power-bound kernel by lowering its power.
- **Heat.** A hotter chip runs at a lower clock, even below the power budget. On MI450, a
  flush or a power-bound neighbor increases the time of a GEMM below the limit by 3.6% and 2.8%,
  respectively, this way [[b]](#redesign-a-kernel-timing-endnote-b). <!-- F2, N2 -->
- **History.** How the GPU's power management responds to idle time differs between GPU
  generations; [the boost section](#redesign-a-the-boost-after-idle-time) shows this.

Below the power limit, the same choices change the time less, but still measurably: the GEMM's
measured time is 3.1% shorter with zeros than with random data [[a]](#redesign-a-kernel-timing-endnote-a).

**Measure the clock.** While the kernel is running, read the clock a few times with
`amd-smi metric -g <gpu> --clock`, from AMD SMI 26.5.0 or later; earlier versions pause the work
running on every GPU of the node. It reports one clock for each of the GPU's eight XCDs
(accelerator complex dies). Use the lowest, as long as the kernel has work on every XCD: a dispatch
ends when its slowest XCD finishes, so the kernel's cycles are its time multiplied by that clock.
Checked against counters read inside the kernel, this reading is within 0.3% below the power limit
and up to 2% high at it [[c]](#redesign-a-kernel-timing-endnote-c). <!-- C5, C6, O1 -->

### Unrealistic input data changes the time

With zero-filled inputs instead of random normal ones, the power-bound GEMM's measured time is 20%
shorter on MI355X and 33% shorter on MI450. The kernel and its instructions are the same: zeros draw
less power, so the GPU runs the kernel at a higher clock. The skinny GEMM's time changes by less
than 0.41% [[a]](#redesign-a-kernel-timing-endnote-a). On MI450, weight-like data (random normal scaled by
0.02) is within 0.8% of random normal, and uniform data between −3 and 3 is 1.4% slower
[[b]](#redesign-a-kernel-timing-endnote-b). <!-- I1, I1b, I2 -->

**Rule:** use data with the statistics of the real workload; random normal is a reasonable default
for activations. With the `trig_float` pattern that the Max-FLOPs post uses, the power-bound GEMM's
time is within 0.83% of random normal, and a short power-bound GEMM's within 1.25%
[[a]](#redesign-a-kernel-timing-endnote-a).

**Check (K4):** report the measured clock with the time, read as in
[Read time and clock together](#redesign-a-read-time-and-clock-together). On MI355X, a zero-filled run
reports a slowest-XCD clock about 590 MHz higher [[a]](#redesign-a-kernel-timing-endnote-a).

### Test whether the GPU has settled

Here, *cold* and *hot* describe the GPU's temperature and power state, not just what's in cache.
Starting from a cold GPU, a 0.5 s warm-up and a 2 s measurement of the power-bound GEMM differ by up
to 1.4% from the run's own late level, the mean of its last minute. Its measured time increases by
0.8 to 0.9% over the first 60 s as the GPU heats, and its clock has a slow cycle of about 33 s, with
an amplitude of 0.06 to 0.21% of the time [[a]](#redesign-a-kernel-timing-endnote-a).

The starting state matters: queued straight behind other heavy work, a short measurement is within
0.13% of the late level, while after 60 s of idle it differs by 0.6 to 0.9%, as much as from cold
[[a]](#redesign-a-kernel-timing-endnote-a). <!-- S1, S2, S3, S6 -->

```{figure} ./images/figure-5-warmup-from-cold.svg
:align: center
:alt: MI355X's mean time per dispatch peaks about 40% above its late level in the first few milliseconds, while one MI450 run stays about 21% below its late level for the first 40 milliseconds. A zoom shows both approaching their late levels over tens of seconds.

**Figure 5. The first milliseconds and the later thermal drift are different effects. The blue curve aggregates three MI355X cold runs; the orange curve is the MI450 cold start that took longest to settle [[a]](#redesign-a-kernel-timing-endnote-a), [[b]](#redesign-a-kernel-timing-endnote-b).**
```

**Rule:** discard a warm-up long enough for your accuracy target, measure over at least one whole
slow cycle, and start every measurement from the same state.

**Check (K7):** two consecutive measurement windows should agree within your accuracy target, for
example 0.25% for a reference number.

MI450 settles sooner and shows no slow cycle. In four cold starts, the power-bound GEMM was within
0.25% of its late level after 16 to 32 s, and within 0.05% after 34 to 136 s; the longest was the
one start whose neighboring GPUs were busy. A 20 s warm-up and a 5 s measurement read 0.17 to 0.27%
less time than the late level in every start. The form of the rule is the same on both GPUs, but
its numbers have to be measured on each [[b]](#redesign-a-kernel-timing-endnote-b). <!-- S3, S4, S5 -->

(redesign-a-will-the-kernel-run-for-real)=

### Before you change the clock, ask whether the kernel will run for real

Holding or capping the clock is common advice for repeatable benchmarks. Whether it helps depends on
one question: will the kernel you are timing, with the data you give it, ever run for real?

- **If it will, leave the clock alone.** The clock the GPU gives it is part of its performance.
  Holding the clock hides that part.
- **If it won't, match the real kernel's clock.** A kernel you built only to study another one, such
  as a kernel with instructions deleted, gets a clock the real kernel never will. Run it at the real
  kernel's clock and compare there.

The next two sections show one example of each.

(redesign-a-a-kernel-you-will-run)=

### A kernel you will run: leave the clock alone

Take the power-bound GEMM with two inputs a model could really give it: random normal data, and the
same data after a ReLU, where the negative half is zero. The instructions are the same.

**At the same clock, the two inputs take the same time.** With random normal data the GEMM runs at
1,348 MHz and a dispatch takes 221.5 µs. We capped the clock for the post-ReLU run so that it reached
1,355 MHz, where a dispatch takes 218.5 µs: the same within 1.3% [[c]](#redesign-a-kernel-timing-endnote-c). <!-- C9 -->

**At their default clocks, post-ReLU data takes 21% less time.** A dispatch takes 174.5 µs. Its zeros
draw less power, so the GPU runs it at 1,725 MHz instead of 1,348 MHz [[c]](#redesign-a-kernel-timing-endnote-c). <!-- C9 -->

```{figure} ./images/figure-4-held-vs-default.svg
:align: center
:alt: Two pairs of horizontal bars of time per dispatch for the power-bound GEMM on MI355X. At the same clock, about 1,350 MHz, random normal data takes 221.5 microseconds and post-ReLU data takes 218.5. At their default clocks, random normal data runs at 1,348 MHz and takes 221.5 microseconds; post-ReLU data runs at 1,725 MHz and takes 174.5, 21% less.

**Figure 4. At the same clock, random normal and post-ReLU data take the same time. At their default clocks, post-ReLU data takes 21% less, because the GPU runs it at a higher clock [[c]](#redesign-a-kernel-timing-endnote-c).**
```

Both inputs are real, so the 21% is real: it is the time you get in use. Holding the clock showed only
that the two inputs need the same cycles.

**The cycles change with the clock too.** At the default clock, with a third input that is 0 or 1 at
random:

| Input | Time | Clock | Cycles (time × clock) |
|---|---|---|---|
| Random normal | 221.5 µs | 1,348 MHz | 298,500 |
| Post-ReLU | 174.5 µs | 1,725 MHz | 301,000 |
| 0 or 1 at random | 153.9 µs | 2,070 MHz | 318,700 |

**Table 2. The higher the clock an input reaches, the more cycles the same instructions take: 0.8% more at 1,725 MHz and 6.8% more at 2,070 MHz [[c]](#redesign-a-kernel-timing-endnote-c).**

With the same cycles as random normal data, the 0-or-1 run would take 298,500 ÷ 2,070 = 144.2 µs. It
takes 153.9 µs. The likely reason is memory: fetching data takes a fixed time whatever the clock, so
at a higher clock the wait lasts more cycles. We have not confirmed this with a trace.
`[TO CONFIRM WITH A THREAD TRACE]` <!-- C9 -->

So a held clock can't be corrected afterwards by dividing by the real clock. Only the run at the
default clock gives the time.

**Rule:** time a kernel you will run at the default clock, with the data it will really get, and
report the clock with the time.

(redesign-a-a-kernel-you-wont-run)=

### A kernel you won't run: match the real kernel's clock

Deleting instructions from a kernel shows what they cost, and a kernel stripped down to its compute
suggests a roofline. The stripped kernel gives wrong results, so it will never run for real. It also
draws less power, so the GPU runs it at a higher clock than the real kernel gets.

We deleted every load from the power-bound GEMM, in two ways:

- **Random operands:** a short fill at the start of the kernel writes random values to shared memory
  (LDS), and the kernel multiplies those. The fill adds 0.7% to the real kernel's time, so this
  stripped kernel is compared with the real kernel carrying the same fill.
- **Stale operands:** nothing fills LDS, so the kernel multiplies whatever the previous kernel left
  there.

A cap doesn't set the clock exactly. So we ran each stripped kernel under a 1,680 MHz cap, read the
clock it reached, and scaled its time to the real kernel's clock [[c]](#redesign-a-kernel-timing-endnote-c): <!-- C9 -->

| Run | Clock | Time |
|---|---|---|
| Real kernel, default clock | 1,352 MHz | 221.6 µs |
| Real kernel with the fill, default clock | 1,355 MHz | 223.0 µs |
| Stripped, random operands, default clock | 1,625 MHz | 181.1 µs |
| Stripped, random operands, capped | 1,332 MHz | 219.3 µs |
| Stripped, random operands, at the real kernel's clock: 219.3 × 1,332 ÷ 1,355 | 1,355 MHz | 215.6 µs |
| Stripped, stale operands, default clock | 1,526 to 2,103 MHz | 139.4 to 191.0 µs |
| Stripped, stale operands, capped | 1,318 MHz | 219.6 µs |
| Stripped, stale operands, at the real kernel's clock: 219.6 × 1,318 ÷ 1,352 | 1,352 MHz | 214.1 µs |

**Table 3. Each stripped kernel at its own clock, under a cap, and scaled to the real kernel's clock [[c]](#redesign-a-kernel-timing-endnote-c).**

Less time than the real kernel:

| Stripped kernel | At its default clock | At the real kernel's clock |
|---|---|---|
| Random operands | 181.1 ÷ 223.0 = 0.812, so 18.8% | 215.6 ÷ 223.0 = 0.967, so 3.3% |
| Stale operands | 139.4 to 191.0 ÷ 221.6 = 0.629 to 0.862, so 14% to 37% | 214.1 ÷ 221.6 = 0.966, so 3.4% |

**Table 4. At their own clocks the two stripped kernels say anything from 14% to 37%. At the real kernel's clock both say the loads cost 3% [[c]](#redesign-a-kernel-timing-endnote-c).**

Matching the clock removes two things at once: the clock gained from the deleted loads, and the clock
gained from unrealistic operands. The stale kernel shows the second most clearly. At its default
clock its time depended on what ran before it: 191.0 µs after a GEMM on random normal data, and
139.4 µs after a GEMM on 0-or-1 data. At the real kernel's clock that no longer matters.

**A roofline needs the same step.** At its own clock the stripped kernel with random operands
reports 1,518 TFLOPS. At the real kernel's clock it takes 215.6 µs, which is 1,275 TFLOPS. The real
kernel's 1,241 TFLOPS is 97% of that [[c]](#redesign-a-kernel-timing-endnote-c).

**The same applies to stand-in data.** If the post-ReLU data in the previous section were only a
stand-in for the real input, that run would also be a kernel you won't run. With the clocks matched,
it took 218.5 µs against 221.5 µs for random normal data: the same work, within 1.3% [[c]](#redesign-a-kernel-timing-endnote-c).

**Check that the cap changed only the compute clock.** On MI355X the fabric and memory clocks stayed
at 1,500 and 2,000 MHz in every run [[c]](#redesign-a-kernel-timing-endnote-c). On MI450 a cap also raises the fabric clock, from 1,389 to
1,727 MHz in our runs, so memory is faster under the cap than the real kernel sees
[[b]](#redesign-a-kernel-timing-endnote-b).

The clock can also move the other way: a stripped kernel that draws more power per cycle than the
real one would run at a lower clock. `[NOT MEASURED]`

**Rule:** don't use a stripped kernel's time or throughput at its own clock. Bring it to the real
kernel's clock with a cap, read the clock it reaches, and compare there.

```{admonition} Key takeaways, Part 3
- Time is cycles divided by clock. A run's cycles are its time multiplied by its measured clock.
- A kernel you will run: time it at the default clock with real data. A held clock hides the clock it gets in use.
- A kernel you won't run, such as a stripped one: bring it to the real kernel's clock before you compare.
```

(redesign-a-the-boost-after-idle-time)=

## The boost after idle time

After a short pause, a power-bound kernel on either GPU can start at a temporarily higher clock.
That's the *boost*. Timing just the first dispatch can give a different answer from timing what
happens over the rest of the burst.

### The first replay and the burst tell different stories

- **MI450:** the boost lasts about 20 ms. After a 20 ms pause, throughput over the next 20 ms
  is 18 to 19% higher than before the pause; after a 5 ms pause, it's about 6% higher; after
  0.5 ms or less, it's unchanged within 1% [[b]](#redesign-a-kernel-timing-endnote-b).
- **MI355X:** the boost lasts about one replay of four dispatches, about 0.75 ms. The clock
  then falls below its steady level for about 20 ms. After the same 5 ms pause, throughput over
  the next 20 ms is about 6% lower than before the pause
  [[a]](#redesign-a-kernel-timing-endnote-a).

After 60 s of idle, MI355X's first replay runs for longer than its steady time instead (349
against about 188 µs per dispatch), while MI450 also boosts from cold
[[a]](#redesign-a-kernel-timing-endnote-a), [[b]](#redesign-a-kernel-timing-endnote-b). <!-- G2, G4, G5, G6 -->

```{figure} ./images/figure-6-boost-after-pause.svg
:align: center
:alt: After a 5 millisecond pause, MI355X's first replay reports less time and the following ones report more, while MI450 reports about 6% less time for about 20 milliseconds. Over the first 20 milliseconds, the estimated dispatch rate is about 6% lower on MI355X and about 6% higher on MI450, each relative to its pre-pause reference. On MI450 the gain grows with the pause, to 18 to 19% after 15 to 20 milliseconds.

**Figure 6. A shorter first replay does not guarantee a higher dispatch rate over the next 20 ms. In the upper panel, the orange curve averages four MI450 runs in 1 ms bins. The lower panel estimates the rate using two time bins for MI355X and ratios of replay medians for MI450; MI450 intervals span test conditions, not individual runs [[a]](#redesign-a-kernel-timing-endnote-a), [[b]](#redesign-a-kernel-timing-endnote-b).**
```

### Match the idle pattern to the measurement

Timing an isolated kernel after each gap captures only the start. On MI355X, in a burst of
4 power-bound GEMMs after a near-idle gap of 100 µs to 1 ms, the time per GEMM is 5.5 to 8% less
than back to back, and 3 to 4.5% less after 5 to 20 ms, each GEMM timed by its own timestamps
[[a]](#redesign-a-kernel-timing-endnote-a). The GEMM below the limit does not benefit: its time is 1.2 to 1.7%
longer after long gaps. A memory-bound read's time is unchanged within 0.6%. A per-call timer around
host gaps reports from 1.8% less to 15.6% more time, because it includes the gaps and the GPU's
wake-up, not only the kernel [[a]](#redesign-a-kernel-timing-endnote-a). <!-- G11, G10, G1 -->

**Rule:** state the idle pattern you measured. Use back-to-back dispatches for a repeatable
number, or reproduce the workload's gaps for a representative one.

**Check (K6):** in a kernel-trace run of the same harness, compare the sum of kernel durations with
the wall time of the region. The idle share should match what you meant to measure: near zero for
back to back, or the workload's own pattern.

### Could a schedule use the boost?

On MI450, a 1 s burst of the power-bound GEMM after 20 ms of idle or light work recovers about 80%
of the cold-start boost: about 17% less time over its first 20 ms. After a GEMM below the power
limit it recovers 77%, and after only 1 to 2 ms, 4 to 17% [[b]](#redesign-a-kernel-timing-endnote-b). On MI355X
the same placement lowers throughput: after 50 ms of a 600 W load, the first replay measures 8.5%
less time (173.5 against 189.6 µs per dispatch), then throughput over the next 5 ms is 11.7% lower
[[a]](#redesign-a-kernel-timing-endnote-a). <!-- G7, G8 -->

So on MI450, a schedule that places power-bound kernels straight after light phases could benefit
from the boost. Whether a scheduler, or a model's kernel order, can plan for it is an open question.
On MI355X, the gain in these tests is limited to short, isolated work.

(redesign-a-the-top-step-is-a-choice)=

## The top step is a choice

The checks above help you repeat a measurement under the same conditions. They don't tell you
which conditions your benchmark should reproduce.

### Repeat comparisons on the same GPU

Timed at different times and in new processes, the power-bound GEMM's result has a standard
deviation of 0.083% between runs from cold, hot and hot-then-idle starts on MI355X, and a mean within-GPU
range of 0.19% across eight GPUs tested in two processes each. On MI450, our rule from a cold GPU gives a result a median of
0.17% from its own hot result [[a]](#redesign-a-kernel-timing-endnote-a), [[b]](#redesign-a-kernel-timing-endnote-b).
<!-- RP1 -->

The rule also ranks a known change the right way. With two fewer K tiles (3.1% less work), seven
MI450 GEMM shapes, each measured in its own process, took 2.8 to 3.3% less time, ranked correctly in
21 of 21 pairs. Single pairs scattered by about ±0.4%, so an improvement of about 0.5% needs several
repeats of each version [[b]](#redesign-a-kernel-timing-endnote-b). <!-- W3 -->

Re-measuring the same memory agrees within the ranges below; a new allocation or another GPU can
change the result.

| Compared | MI355X | MI450 |
|---|---|---|
| Same GPU, same memory, re-measured minutes apart | within 0.08 to 0.09% | within 0.03 to 0.05% |
| Same GPU, same data in a new allocation | single sets up to 1.65% apart for a GEMM (1.4% for a read); an 8-copy rotation about 0.2% | 8-copy rotations 0.15% apart below the limit, no difference when power-bound |
| Another GPU in the same node, at the same time | 2.2% for the power-bound GEMM; 4.2% with `do_bench` | 1.5% for the power-bound GEMM, 3.6% below the limit |

**Table 5. How much the same kernel's measured time differs between memory, allocations and GPUs [[a]](#redesign-a-kernel-timing-endnote-a), [[b]](#redesign-a-kernel-timing-endnote-b).**
<!-- A1, A2, R5, A3, X1, X1b, X2 -->

**Rule:** compare two versions on the same GPU, with many separately allocated copies, and name
the GPU.

**Check (K8):** record the GPU's PCI address with every result; both versions should share it.

### Reproduce the neighbors when timing the workload

Put other kernels around the power-bound GEMM and its measured time changes by up to 9% relative
to running alone. Next to a light kernel, the measured time is 9.0% shorter, because its clock
rises from 1,694 to 2,163 MHz; next to a 64 MiB read, 6.5% shorter; next to another power-bound
GEMM, unchanged within 0.1% [[a]](#redesign-a-kernel-timing-endnote-a). On MI450, straight after a read, the
measured time is 3.7% shorter [[b]](#redesign-a-kernel-timing-endnote-b). <!-- N1, N2 -->

The GPU state in a real model can differ from the isolated benchmark. Running Qwen3-30B-A3B on
MI355X, decode runs at 2,340 to 2,390 MHz with the power limit active 0 to 1.6% of the time, and
prefill at 1,790 to 2,310 MHz with it active 14 to 76% of the time. The GEMM alone, back to back,
runs at 1,660 to 1,750 MHz with the limit active 96 to 100% of the time
[[a]](#redesign-a-kernel-timing-endnote-a). We did not time the same GEMM inside the model. <!-- M1 -->

```{figure} ./images/figure-7-repeatable-vs-realistic.svg
:align: center
:alt: The mean within-GPU range is 0.19% across eight GPUs tested in two fresh processes each. A separate one-process-per-GPU run spans 2.2%. In the neighbor experiment, lighter work reduces the GEMM's time by up to 9% relative to running alone.

**Figure 7. The upper panel compares spreads for the isolated timing recipe. The lower panel compares neighbor conditions with their own no-neighbor baseline. These are separate experiments [[a]](#redesign-a-kernel-timing-endnote-a).**
```

Whether timing a kernel among its neighbors changes which tile size or which optimizations win
is an open question we will investigate in a future post.

### Choose the measurement that fits your goal

Use the table to pick what to hold fixed, then run [the checklist](#redesign-a-the-checklist) on your harness.

| Goal | What to fix | Cost per measurement | Worst offset from cold, MI355X | Median shift from cold to hot, MI450 |
|---|---|---|---|---|
| Quick A/B: is version 2 faster? | graph replay, rotation, back to back, both versions interleaved on one GPU | seconds | up to 1.4% (0.5 s + 2 s) | 0.35% (10 s + 2 s) |
| Tuning sweep over many configurations | the same, and start every candidate from the same state | seconds each | within 0.13% queued behind the previous candidate; 0.6 to 0.9% after 60 s idle | depends on what ran before |
| A repeatable reference number | a warm-up long enough to settle, then stop when two windows agree | tens of seconds to minutes | 0.34% | 0.17% (20 s + 5 s) |
| What the kernel does in the model | time it among its real neighbors, with the workload's own gaps | depends on the model | not comparable | not comparable |

**Table 6. A recipe for each goal. The two GPU columns measure different things, from different runs; don't compare them with each other [[a]](#redesign-a-kernel-timing-endnote-a), [[b]](#redesign-a-kernel-timing-endnote-b).**
<!-- S1, S6, H3, W2 -->

(redesign-a-the-checklist)=

### The checklist

1. **K1, time the GPU:** an empty kernel in your harness reports a time within 10% of the back-to-back floor.
2. **K2, cold data:** for a memory-bound kernel, a deliberately warm run measures less time than yours.
3. **K3, enough copies:** twice the copies changes the result by less than 0.5%.
4. **K4, report the clock:** the slowest XCD's clock, read while the kernel runs back to back, is reported with the time, and versions whose clocks differ by more than 1% are also compared in cycles.
5. **K5, tools don't change the run:** the region's wall time with and without the tool agrees within 1%.
6. **K6, know the idle time:** the idle share of the region matches what you meant to measure.
7. **K7, long enough:** two consecutive windows agree within your accuracy target.
8. **K8, same GPU:** both versions ran on the same PCI address.

## Summary

To diagnose a kernel time, ask what you timed, where the data came from, and what clock the kernel
ran at. For the same kernels, `do_bench` reports 4 to 37% more time than `do_bench_cudagraph`
[[a]](#redesign-a-kernel-timing-endnote-a). For the power-bound GEMM, zero-filled inputs reduce its time by
20% versus random normal, and a light neighbor reduces its measured time by 9% versus running
alone [[a]](#redesign-a-kernel-timing-endnote-a). A 5 ms pause changes throughput over the next 20 ms by about
6% in opposite directions on MI355X and MI450 [[a]](#redesign-a-kernel-timing-endnote-a),
[[b]](#redesign-a-kernel-timing-endnote-b). Report the clock with the time, verify the rules on your own GPU,
and choose whether you need a repeatable number or a realistic one.

| Mistake (against what) | Launch-bound | Memory-bound | Below the power limit | Power-bound |
|---|---|---|---|---|
| A plain loop, or timing each call (against graph replay) | +246% (1 MiB read) | +23 to +26% (64 MiB read, per-call `do_bench` with read or write flush) | within 0.1% for kernels of 12 µs or longer* | within 0.1%* |
| One set of buffers (against rotating copies) | | −9.9% (read); −23 to −34% (skinny GEMM) | −9.4% | −5.3% |
| `do_bench`'s writing flush (against our reference) | | +21% (skinny GEMM) | | −1.6% |
| Zero-filled inputs (against random normal) | | within 0.41% (skinny GEMM) | −3.1% | −20% |
| A 0.5 s + 2 s run from cold (largest error) | | 1.15% (read) | 0.23% | 1.4% |
| Counter collection (against no tool) | | +3.7 to +4.0% (read) | within 0.4% | −8.6 to −10.3% |
| A 1,670 MHz clock cap (against uncapped) | | +6% (read) | +15 to +60% across all tested caps | +18.6–18.7% |
| Removing the main loop's loads (time / cycles) | | | −8.3% / −6.9% | −12.8% / −1.3% |
| Neighboring kernels (against alone) | | within 0.84% (read) | within 0.6% | up to −9.0% |

**Table 7. Change in measured time caused by each mistake on MI355X (+ longer, − shorter); \* measured on MI450 [[a]](#redesign-a-kernel-timing-endnote-a), [[b]](#redesign-a-kernel-timing-endnote-b).**
<!-- the effect matrix in claims_inventory.md, plus N1 -->

Each row is one experiment with one mistake; the effects do not simply add up.

Ready to check your own harness? Run [the checklist](#redesign-a-the-checklist) on the kernel you tune most
and see which results change.

### Try it

`[TRY-IT: NEEDS THE UPGRADED gfx950 TUTORIAL BENCHMARKS]` The benchmarks in
[`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials) implement the recipe:
graph replay of at least 4 ms, a rotating buffer, a flush with a read after filling it, a warm-up,
and a stopping test.

```bash
git clone https://github.com/ROCm/gfx950-gluon-tutorials.git
cd gfx950-gluon-tutorials
# Placeholder: one command per goal in Table 6, with the expected output beside each.
```

### Limitations

These bound what the measurements above support. We measured one node of each GPU, and four kinds
of kernel, each at one shape. The model run used a different software stack, and we did not time
the GEMM inside it. Most MI450 results come from one session per kernel on one GPU, with conditions
interleaved over two or three rounds. On MI450, reads take 0.4 to 0.7% longer (up to 3.4% for a
512 MiB read) when the same data is spread over more separate allocations, and we have not found
why. Translation-cache misses don't explain it: spreading a read's copies over 1 to 256 GiB changes
its time by less than 2%, with no trend. The MI450 hardware and software are pre-release, and its
numbers may change.

## Additional Resources

- [`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials)
- [From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html)
- [Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
- [Using statistical methods to reliably compare algorithm performance with JAX Profiler on AMD GPUs](https://rocm.blogs.amd.com/artificial-intelligence/jax-profiler/README.html)
- [AgentKernelArena: Benchmarking AI Coding Agents for GPU Kernel Optimization on AMD Instinct GPUs](https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html)
- [rocprofv3 documentation](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/)
- [AMD SMI documentation](https://rocm.docs.amd.com/projects/amdsmi/en/latest/)

## Endnotes

(redesign-a-kernel-timing-endnote-a)=

[a] Test Environment, MI355X

Testing conducted by AMD from December 7 to 9, 2026. Kernels: a 1 MiB and a 64 MiB read; a skinny
GEMM (64×65536×8192, FP16); a GEMM below the power limit (2048×2048×8192); a power-bound GEMM
(4096×4096×8192); and for the cache-modifier comparison a 512×32768×8192 GEMM. The GEMMs are
AITER's gfx950 Gluon kernel, a port of the tutorial's v9 kernel. Inputs are random normal unless
stated. Our reference replays a graph of at least 4 ms of dispatches back to back, over separately
allocated copies of every tensor (at least 32, and enough to pass 512 MiB between two uses of a
copy), with one 512 MiB read after allocation, and an event after every replay. Conditions compared
within a process run interleaved in shuffled rounds of 5 s blocks after a warm-up that stops when
two windows agree; conditions compared across processes run one per process, three processes each.
Clocks and power come from the GPU's 1 ms firmware metrics. Server manufacturers may vary
configurations, which can yield different results. Performance may also vary based on the use of
the latest drivers and optimizations.

AMD system configuration:

- 8× AMD Instinct™ MI355X GPU, 288 GB HBM3E each, 1,400 W power cap
- CPU: 2× AMD EPYC™ 9575F 64-Core Processor
- Host OS: Ubuntu 24.04 (container), Linux kernel 5.15
- GPU driver: amdgpu 6.16.6
- Software: ROCm™ 7.14, PyTorch 2.13.0, Triton 3.9.0 (commit `bbe38e5742`)
- The Qwen3-30B-A3B run: vLLM 0.32.1.dev0 on ROCm 10.2

(redesign-a-kernel-timing-endnote-b)=

[b] Test Environment, MI450

Testing conducted by AMD from December 2 to 10, 2026, on one node of four MI450 GPUs, pre-release
hardware and software. Kernels: a 64 MiB read with non-temporal loads on 128 workgroups; a GEMM
below the power limit (2048×2048×8192, FP16), which runs on four of the eight XCDs; and a
power-bound GEMM (4096×4096×8192, FP16). Both GEMMs are our v8 Gluon kernel for gfx1250, not the
AITER kernel of [a]. Other kernels are as stated in the text. Inputs are random normal unless
stated. Our reference is that of [a], except that the rotation uses at least 8 copies and passes
384 MiB of other data between two uses of a copy (1 GiB for tensors read with non-temporal loads),
after one 384 MiB read. Conditions compared within a process run as interleaved 20 to 30 s blocks
over two or three rounds, after a 180 s warm-up. Cold starts are 900 s runs from a cooled GPU, four
per kernel. Clocks and power come from the GPU's 1 ms firmware metrics. Server manufacturers may
vary configurations, which can yield different results. Performance may also vary based on the use
of the latest drivers and optimizations.

AMD system configuration:

- 4× AMD Instinct™ MI450 GPU `[MI450: PRODUCT NAME TO BE CONFIRMED]`, 432 GiB HBM4 each, 2,500 W power cap
- CPU: `[MI450: CPU TO BE CONFIRMED]`
- Host OS: Linux kernel 7.0.0
- GPU driver: amdgpu 7.1.0
- Software: ROCm™ 10.3.0 (pre-release build of October 26, 2026), PyTorch 2.15.0, Triton 3.9.0 (commit `1910cac5e0`), rocprofv3 1.4.2, AMD SMI 27.2.0

(redesign-a-kernel-timing-endnote-c)=

[c] Test Environment, MI355X after the driver and firmware update

Testing conducted by AMD on December 10, 2026, on one MI355X GPU of the system in [a], after a driver
and firmware update: amdgpu 6.19.14, power management firmware 04.86.18.00, AMD SMI 26.5.0, ROCm™ 7.14.
Clock measurement: the power-bound GEMM and the GEMM below the power limit of [a], with every workgroup
reading `s_memtime` and `s_memrealtime` at its start and after its last stores. Each condition ran 60 s back
to back after a warm-up, with the firmware metrics read every 250 µs, the `gpu_metrics` file every
1 ms and `amd-smi metric` every 5 s. On this firmware the power-bound GEMM runs at a lower clock than
in [a] (about 1,440 MHz against 1,666 MHz, both the firmware's mean over the XCDs), so its times are
not comparable with [a]. Whether a
command disturbs running work was tested with a single-thread L2 probe on the same GPU, 10 trials
per command. Inputs and stripped kernels: the power-bound GEMM of [a] on random normal, post-ReLU
(random normal with the negatives set to zero) and random 0-or-1 inputs, and the tutorial's v9 kernel
at the same shape with every load from global memory deleted, at the default clock and under clock
caps of 1,500 and 1,680 MHz set with `amd-smi set -L sclk max`; conditions interleaved as in [a].
Clocks are the slowest XCD's, from the firmware's 1 ms metrics. Server manufacturers may vary configurations, which can yield different results.
Performance may also vary based on the use of the latest drivers and optimizations.

## Disclaimers

Results apply to the measured MI355X and MI450 kernels and workloads described here. Performance
varies with hardware configuration, ROCm and Triton versions, compiler settings, power and thermal
state, and workload. Results may change as the software evolves.

Third-party content is licensed to you directly by the third party that owns the content and is not
licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY
KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL
AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR
ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

The information presented in this document is for informational purposes only and may contain
technical inaccuracies, omissions, and typographical errors. The information contained herein is
subject to change and may be rendered inaccurate for many reasons, including but not limited to
product and roadmap changes, component and motherboard version changes, new model and/or product
releases, product differences between differing manufacturers, software changes, BIOS flashes,
firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that
cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise
correct or revise this information. However, AMD reserves the right to revise this information and
to make changes from time to time to the content hereof without obligation of AMD to notify any
person of such revisions or changes. THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO
REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR
ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY
DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR
PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR
OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS
EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, AMD Instinct, AMD
EPYC, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product
names used in this publication are for identification purposes only and may be trademarks of their
respective companies. © 2027 Advanced Micro Devices, Inc. All rights reserved.
