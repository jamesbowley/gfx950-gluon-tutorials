---
blogpost: true
blog_title: "What Your Kernel Time Depends On: Benchmarking GPU Kernels on AMD Instinct GPUs"
date: "DD Mon 2027"
author: "Author One, Author Two"
thumbnail: 'kernel-timing-thumbnail.png'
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

Triton ships two functions for timing a kernel, `do_bench` and `do_bench_cudagraph`. On an AMD
Instinct™ MI355X GPU, with the same kernels and the same data, the times they report differ by 4%
for a power-bound GEMM, 30% for a skinny, memory-bound GEMM, 33% for a short GEMM and 37% for a
64 MiB read, and `do_bench` reports the longer time in every case [[a]](#kernel-timing-endnote-a).
Which one is right? <!-- H7 -->

Neither is wrong. They measure different things: `do_bench` flushes the cache before every call
and times each call separately, while `do_bench_cudagraph` replays many calls back to back on the
same, already cached, inputs. A kernel time always depends on choices like these, and there is no
single true time. But each choice changes the measured time by an amount you can measure and
explain, and the size of the change depends on the kind of kernel.

In this blog, you will learn what a kernel time silently depends on, in three parts: [what you
timed](#part-1-what-did-you-time), [where the data came from](#part-2-where-did-the-data-come-from)
and [what clock the kernel ran at](#part-3-what-clock-did-it-run-at). Then we show [how idle time
changes the next kernel's clock](#the-boost-after-idle-time), and close on [the one choice no
recipe makes for you](#the-top-step-is-a-choice): whether to time a kernel alone or among the
kernels it runs with in a real workload. Each mistake ends in a rule and a check you can run,
written so that a person or a coding agent can apply it.

The post is for kernel developers, compiler engineers, and anyone who writes or runs a benchmark
harness, including coding agents that tune kernels. You need no hardware background. The kernels
are the Gluon GEMMs from [From Naive to Near-Peak: Building High-Performance GEMM Kernels with
Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html).
[Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
lists the conditions for measuring the peak throughput of one GEMM. This post measures how much
each mistake changes the measured time of four kinds of kernel, shows that some common advice (a
few seconds of warm-up, flushing the cache) is not enough or changes the result, and turns each
mistake into a rule with a check.

A few terms, used throughout. A kernel is *launch-bound* when it runs for less time than the host
needs to launch it, *memory-bound* when its time is set by memory traffic, and *power-bound* when it
would draw more than the GPU's power budget, so the GPU lowers its clock; a kernel *below the power
limit* does not reach that budget. A timing method *reports* a time; a kernel *runs for* its own
duration, measured by its own start and end timestamps. *The reference* is our recipe, described
in Part 1: a condition we compare against, not the true time. "X% faster" means X% less time.
*Cold* and *hot* refer to the GPU's temperature and power state, not only its caches. A *rotating
buffer* is several copies of a kernel's inputs and outputs, used in turn. *Graph replay* records a
sequence of kernel launches once and replays it on the GPU without the host.

```{figure} ./images/figure-tools-methods.png
:align: center
:alt: Four panels, one per kernel, each with seven timing methods as dots against the median of the methods. The reported times for the 1 MiB read differ by up to 564% between methods, for the 64 MiB read 37%, for the skinny GEMM 29% and for the power-bound GEMM 6%, and the order of the methods changes from kernel to kernel.

**Figure 1. The same kernel, timed the ways people do it. The reported times differ between methods, by an amount that depends on the kind of kernel, and the order of the methods changes from kernel to kernel [[a]](#kernel-timing-endnote-a).**
```
<!-- H10 -->

Figure 1 times four kernels with seven methods, each method alone in its own process. For the
1 MiB read, the methods report 1.92 to 12.76 µs. For the 64 MiB read the reported times differ by up
to 37%, for the skinny GEMM 29%, and for the power-bound GEMM 6%. No method in the figure is
"correct", and the rest of this post explains each difference.

## Part 1: What did you time?

For short kernels, a plain loop or a per-call timer includes the host's launch time, not only the
GPU's work. And some tools change the run they measure.

### The tools people reach for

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

Triton's autotuner uses `do_bench` by default, and `do_bench_cudagraph` when you pass
`use_cuda_graph=True`, so these choices also affect which configuration the autotuner selects.

Because `do_bench_proton` reads the kernels' own timestamps, it excludes the launch time that
`do_bench` includes for short kernels, but it keeps the flush and its effect on the measured time.
On AMD GPUs it needs `ROCR_VISIBLE_DEVICES` rather than `HIP_VISIBLE_DEVICES`, and it increases the
time of other short kernels in the same process, so time nothing else there. <!-- H8, H9 -->

### Time the GPU, not the host

Timed with one event pair around a plain loop, a 1 MiB read reports 9.4 µs per kernel. The kernel
itself runs for 2.95 µs, by its own timestamps, and graph replay reports 2.72 µs
[[a]](#kernel-timing-endnote-a). The launch time depends on the launcher and the CPU: we measured
2.5 µs per launch from C++ and 7.2 µs through Triton. Timing each call separately has the same
problem for longer kernels: for the 64 MiB read, a kernel of about 12 µs, `do_bench` reports 23 to
26% more time than our reference with each of the flush settings we tried. <!-- T1, T2, F1b -->

**Why:** when a kernel runs for less time than the host needs to launch the next one, the GPU is
idle between kernels, and a timer around the loop includes that idle time.

```{figure} ./images/figure-loop-vs-graph.png
:align: center
:alt: Two system traces of a 1 MiB read on the same 180 microsecond scale, each with a host lane above a GPU lane. In the plain loop, each kernel starts about 5 microseconds after its own launch call on the host has finished, so the GPU is idle between short kernels. In the graph replay, two launch calls each start a graph of 16 kernels that run back to back; the second launch call is issued while the first graph is still running.

**Figure 2. System traces (`rocprofv3 --sys-trace`) of a 1 MiB read in a plain loop and as a graph replay, with two consecutive launches of 16-kernel graphs; later launches are not drawn. Tracing lengthens the host calls, and back-to-back kernels appear at the trace's minimum duration, so read the figure for the pattern; the times in the text are from untraced runs [[a]](#kernel-timing-endnote-a).**
```

**Rule:** replay the kernels as a graph of at least 4 ms of work, with one event pair around the
whole region. Each replay adds 2.4 to 3.3 µs of GPU time; with 4 ms of work per replay, that is
under 0.1%. <!-- T5 -->

**Check (K1):** time an empty kernel with your harness. The reported time should be within 10% of
the back-to-back floor, 1.55 µs on MI355X. Our graph replay reports 1.56 µs; a plain loop reports
9.3 µs and fails.

### Events around every kernel, and profilers, change the run

Three tools come up here. The *kernel trace* records each kernel's start and end. *Counter
collection* (`rocprofv3 --pmc`) reads hardware event counts for each kernel. A *thread trace*
records the instructions of a few kernels.

With an event pair around every kernel, each per-kernel time is close to the kernel's own duration,
but the run as a whole lasts longer. For a 1 GiB read, the per-kernel times give a mean bandwidth
of 6.99 TB/s, while the bandwidth over the whole run is 6.7 TB/s, against 7.1 TB/s without the
events. The difference is idle time between kernels, which no per-kernel time includes: across four
kernels, the loop's wall time is 3 to 43% longer than the sum of its per-kernel times, most for the
short reads. A kernel trace measures the idle share directly: 86% of the wall time of a 1 MiB
read's plain loop [[a]](#kernel-timing-endnote-a). <!-- T3, T8, T9 -->

Under counter collection, the time reported for the power-bound GEMM is 8.6 to 10.3% *shorter* than
without the tool, while the wall time of the run is 14 to 29% longer. On MI450, the reported time is
15 to 16% shorter, and the wall time 1.9 to 3.0 times longer [[b]](#kernel-timing-endnote-b).
<!-- P1, P2 -->

**Why:** the tool inserts idle time between kernels, 41 to 78 µs per dispatch on MI355X. After idle
time, a power-bound kernel runs at a higher clock (Part 3 and [the boost
section](#the-boost-after-idle-time) explain why), so the tool measures a different run from the one
you care about.

**Rule:** take times from an uninstrumented run. Use the kernel trace for per-kernel times only for
kernels that run longer than about 5 µs, and use counters for counts, never for time.
<!-- T4, P1b -->

**Check (K5):** measure the wall time of the region with and without the tool. The two should agree
within 1%.

```{admonition} Key takeaways, Part 1
- For a short kernel, a plain loop or a per-call timer includes the host's launch time. Replay a graph of at least 4 ms, with one event pair around it.
- Anything that inserts idle time between kernels, including per-kernel events and counter collection, changes the run it measures.
```

## Part 2: Where did the data come from?

A warm cache shortens the measured time of every kind of kernel, and the usual fix, a flush, adds
errors of its own.

### A warm cache shortens the measured time

Replaying one set of buffers instead of rotating through copies reduces the measured time of the
64 MiB read by 9.9%, of the GEMM below the power limit by 9.4%, and of the power-bound GEMM by 5.3%
[[a]](#kernel-timing-endnote-a). Earlier runs measured 23 to 34% for a skinny GEMM. <!-- R1, R1a -->

**Why:** from the second call on, the inputs are read from cache instead of memory. The power-bound
GEMM also reads less from memory (139 against 908 GB/s), which lowers its power and raises its
clock (1,718 against 1,681 MHz).

```{figure} ./images/figure-warm-cache.png
:align: center
:alt: Horizontal bars of the measured time with one set of buffers against rotating copies. The 64 MiB read measures 9.9% less time, the GEMM below the power limit 9.4% less, and the power-bound GEMM 5.3% less.

**Figure 3. Replaying one set of buffers shortens the measured time of every kind of kernel [[a]](#kernel-timing-endnote-a).**
```

**Rule:** rotate through several copies of every tensor the kernel uses, outputs included.

### How many copies to rotate

Data stays in cache longer than the cache's size suggests. The rotation has to pass about twice the
size of the GPU's largest cache between two uses of a copy: 512 MiB on MI355X, and 384 MiB on MI450.
The rule transfers; the number does not [[a]](#kernel-timing-endnote-a),
[[b]](#kernel-timing-endnote-b). Where each copy is allocated also changes the result: copies of
identical data measure up to 1.4% apart for a read and 1.65% for a GEMM, and averaging over 8 copies
reduces that to 0.3 to 0.5% and about 0.2%. <!-- R3, R5, A2 -->

**Rule:** use enough copies to pass twice the largest cache, and at least 8. On MI355X, flush once
after filling them (next section).

**Check (K2, K3):** time again with twice the copies; the result should change by less than 0.5%.
For a memory-bound kernel, a deliberately warm run should measure less time than your cold one. No
public counter distinguishes a cold run from a warm one on MI355X, so this check is a timing check.

### Rotate instead of flushing, and flush once after filling the buffers

On MI355X, part of the work of a write can happen during the next kernel. Filling the rotating
buffers is such a write: after it, the first 224 to 256 MiB of reads run slower than the rest, and
one 256 MiB read before timing removes the effect [[a]](#kernel-timing-endnote-a). <!-- R4 -->

`do_bench` repeats this before every call, because its flush writes. For the skinny GEMM, it
increases the measured time by 21% against our reference; a flush of the same size that reads
instead of writing increases it by 0.9%, and no flush by 0.5%. `do_bench_proton` uses the same flush
and reports 19% more time. For the other kernels, `do_bench`'s error comes from timing each call,
not from the flush [[a]](#kernel-timing-endnote-a). <!-- F1a, H8, F1b -->

The flush can also select the wrong cache modifier. Loads that keep less data in the cache displace
less of the flush's changed data, so less of the flush's work falls inside the timed kernel. For a
compute-bound 512×32768×8192 GEMM, `.cg` loads increase the measured time by 3.2% with rotation, but
reduce it by 6.4% under `do_bench`, in each of three processes [[a]](#kernel-timing-endnote-a). An
autotuner that includes cache modifiers would select `.cg` for the wrong reason. <!-- F7 -->

`do_bench_cudagraph` doesn't flush and reuses one set of inputs, so it reports 10% less time than our
reference for the read and 15% less for a short GEMM. Flushing the instruction cache increases the
time of long straight-line code by 4 to 5%, while code that a real workload has evicted increases it
by 6 to 23%. <!-- F1c, F3 -->

**Why:** a flush inserts a kernel of its own between the kernels you time, and it changes what the
timed kernel finds in the cache. On GPUs whose largest cache writes some of its changed data back to
memory while the next kernel runs, as on MI355X, a writing flush hands that work to the timed
kernel. A flush also doesn't empty the caches the way the neighboring kernels of a real workload do.

**Rule:** rotate instead of flushing before each call. On MI355X, flush once, with a read, after
writing the rotating buffers and before timing. How other GPUs handle changed data differs between
hardware versions, so there is no single recipe: on another GPU, check whether the first dispatches
after filling the buffers run longer than later ones. Don't flush the instruction cache; to measure
the real cost of cold code, time the kernel among its real neighbors.

```{admonition} Key takeaways, Part 2
- Rotate through enough copies of every tensor to pass twice the largest cache, and at least 8.
- A flush is a kernel too. On MI355X, `do_bench`'s writing flush increases some measured times by 21%, and it can make one cache modifier measure less time than another when, with rotation, it measures more.
```

## Part 3: What clock did it run at?

For a power-bound kernel, almost every choice in a benchmark changes the clock, and so the kernel's
own time, not only the overhead around it.

### Why the clock changes

**The power budget.** The GPU has a power budget. A kernel that would draw more than the budget
runs at a lower clock, so anything that lowers its power raises its clock: input data with less
switching activity, fewer instructions, lighter neighboring kernels, idle time.

**Heat.** A hotter chip runs at a lower clock, even below the power budget. On MI450, a flush or a
power-bound neighbor increases the time of a GEMM below the limit by 3.6% and 2.8% this way
[[b]](#kernel-timing-endnote-b). <!-- F2, N2 -->

**History.** How the GPU's power management responds to idle time differs between GPU generations;
[the boost section](#the-boost-after-idle-time) shows this.

Below the power limit, the same choices change the time less, but still measurably: 3.1% for zeros
instead of random data, for example.

```{figure} ./images/figure-time-vs-clock.png
:align: center
:alt: Time per dispatch of the power-bound GEMM against its measured clock. Points for different input data and different clock caps lie close to curves of constant cycles; zeros and ones run at about 2,200 MHz and 150 microseconds, random data at about 1,670 MHz and 187 microseconds, and the capped runs at lower clocks and longer times along the same curve.

**Figure 4. Input data and clock caps change the power-bound GEMM's time through its clock: every point lies near a curve of constant cycles [[a]](#kernel-timing-endnote-a).**
```
<!-- I1, L1, L1b -->

### The input data sets the clock

With zero-filled inputs, the power-bound GEMM measures 20% less time than with random normal
inputs, although it needs 6.5% more cycles, because its clock rises from 1,666 to 2,227 MHz. The
skinny GEMM's time changes by less than 0.41%, and the time of the GEMM below the limit by 3.1%
[[a]](#kernel-timing-endnote-a). On MI450, zeros reduce the power-bound GEMM's time by 33%
[[b]](#kernel-timing-endnote-b). <!-- I1, I1b, I2 -->

**Rule:** use data with the statistics of the real workload; random normal is a reasonable default
for activations. With the `trig_float` pattern that the Max-FLOPs post uses, the power-bound GEMM's
time is within 0.83% of random normal, and a short power-bound GEMM's within 1.25%.

**Check (K4):** report the measured clock with the time (from `amd-smi metric`, sampled at a few
points of a long run). On MI355X, a zero-filled run reports a clock about 560 MHz higher.

### Warm-up needs longer than you think

Starting from a cold GPU, a 0.5 s warm-up and a 2 s measurement of the power-bound GEMM differ by up
to 1.4% from the run's own late level, the mean of its last minute. Its measured time increases by
0.8 to 0.9% over the first 60 s as the GPU heats, and its clock has a slow cycle of about 33 s, with
an amplitude of 0.06 to 0.21% of the time. The starting state matters: queued straight behind other
heavy work, a short measurement is within 0.13% of the late level, while after 60 s of idle it
differs by 0.6 to 0.9%, as much as from cold [[a]](#kernel-timing-endnote-a).
<!-- S1, S2, S3, S6 -->

```{figure} ./images/figure-warmup-from-cold.png
:align: center
:alt: Two panels of the power-bound GEMM's time per dispatch from a cooled MI355X, against the run's own late level, on a log time axis. The first panel shows up to 40% more time in the first milliseconds, reaching the late level by 30 ms; a marker shows MI450 measuring 20% less time over its first 20 ms. The zoomed second panel shows MI355X at about 1% less time after the first second, increasing for about a minute.

**Figure 5. From cold, the power-bound GEMM on MI355X measures up to 40% more time per dispatch in its first 30 ms, then about 1% less than its late level, increasing for a minute as the GPU heats. MI450 measures less time at the start instead [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).**
```
<!-- [MI450: NEEDS UPDATE] M450-1: draw the MI450 curve on the same axes when its raw data is exported. -->

**Rule:** discard a warm-up long enough for your accuracy target, measure over at least one whole
slow cycle, and start every measurement from the same state.

**Check (K7):** two consecutive measurement windows should agree within your accuracy target, for
example 0.25% for a reference number.

On the runs we have, MI450 reaches 0.25% of its late level sooner and shows no slow cycle; we have
one cold run per kernel on MI450 `[MI450: NEEDS UPDATE]`. The form of the rule is the same on both
GPUs, but its numbers have to be measured on each [[b]](#kernel-timing-endnote-b). <!-- S3, S5 -->

### Capping the clock hides the effect

A cap is not a lock: the power-bound GEMM runs at a lower clock than every cap we set. Capped at
1,670 MHz, the clock it reaches uncapped, it runs at about 1,390 MHz and measures 18.6% more time, in
all three runs [[a]](#kernel-timing-endnote-a). <!-- L1 -->

Under a cap, each block of work settles at one of two clock levels, depending on what ran before
it, so a comparison under a cap depends on which level each version reached. The time difference
between zeros and random data is 20% uncapped, 12% at a 1,670 MHz cap, and 0 to 4% at 1,700 MHz
across three runs, while the difference in cycles stays between 0.6 and 1.5%. <!-- L1b -->

**Rule:** time at the default clock, report the measured clock with the time, and compare work in
cycles.

### Rooflines and stripped kernels assume the wrong clock

The power-bound GEMM reaches 58% of the peak throughput computed at the boost clock, and 84% of the
peak at its measured clock [[a]](#kernel-timing-endnote-a). With realistic operands, removing the
loads from its main loop reduces its time by 12.8%: its cycles fall by 2.3% and its clock rises by
12.1%. With stale operands, the clock rises by up to 27%. On MI450 the time falls by 13.5%, of which
4.1% is fewer cycles and the rest an 11% higher clock [[b]](#kernel-timing-endnote-b).
<!-- Q1, D1, D1s, D2 -->

**Why:** a stripped kernel draws less power, so it runs at a higher clock than the real kernel can
reach.

**Rule:** draw the roofline at the measured clock. Compare stripped kernels in cycles at the real
kernel's clock, with realistic operands.

```{admonition} Key takeaways, Part 3
- For a power-bound kernel, input data, warm-up, clock caps and stripped instructions all change the clock, and with it the time.
- Report the measured clock with every time, and compare work in cycles.
```

## The boost after idle time

Idle time before a power-bound kernel changes its clock, and so its time, differently on each GPU.
That is a timing hazard, and possibly an opportunity.

On both GPUs, a power-bound kernel that starts after a short pause runs at a higher clock for a
short time; we call this the *boost*. On MI450 the boost lasts about 20 ms: after a 20 ms pause,
throughput over the next 20 ms is 18 to 19% higher than before the pause, and after a 5 ms pause
about 6% higher [[b]](#kernel-timing-endnote-b). On MI355X it lasts about one replay of four
dispatches, about 0.75 ms; after that the clock falls below its steady level for about 20 ms, so
after a 5 ms pause, throughput over the next 20 ms is about 6% lower
[[a]](#kernel-timing-endnote-a). At the same 5 ms pause, throughput over the next 20 ms changes by
about 6% in opposite directions on the two GPUs. After 60 s of idle, MI355X's first replay runs for
longer than its steady time instead (349 against about 188 µs per dispatch), while MI450 also
boosts from cold. <!-- G2, G4, G5, G6 -->

```{figure} ./images/figure-boost-after-pause.png
:align: center
:alt: Two panels for the power-bound GEMM after a pause in a sustained run. Left, MI355X after a 5 ms pause, time per dispatch against before the pause for 100 ms; the first replay measures about 8% less time, then about 20 ms measure more. Right, throughput over the next 20 ms against pause length; MI355X falls from about plus 1% at 1 ms to about minus 13% at 50 ms and beyond, while MI450 rises from plus 6% at 5 ms to plus 19% at 20 ms.

**Figure 6. After a pause, the power-bound GEMM's clock rises on both GPUs, but on MI355X the boost lasts one replay and is followed by a lower clock, so throughput over the next 20 ms changes in opposite directions on the two GPUs [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).**
```
<!-- [MI450: NEEDS UPDATE] M450-1: the MI450 time series for the left panel. -->

An isolated kernel after each gap measures only the start. On MI355X, a burst of 4 power-bound
GEMMs after a near-idle gap of 100 µs to 1 ms measures 5.5 to 8% less time per GEMM than back to
back, and 3 to 4.5% less after 5 to 20 ms, each GEMM timed by its own timestamps
[[a]](#kernel-timing-endnote-a). The GEMM below the limit does not benefit: its time is 1.2 to 1.7%
longer after long gaps. A memory-bound read's time is unchanged within 0.6%. A per-call timer around
host gaps reports from 1.8% less to 15.6% more time, because it includes the gaps and the GPU's
wake-up, not only the kernel. <!-- G11, G10, G1 -->

**What it means for timing.** A measurement includes the idle pattern it was taken with, so decide
whether it should, and say so. Back to back gives a repeatable number; reproducing the workload's
own gaps gives a realistic one.

**Check (K6):** in a kernel-trace run of the same harness, compare the sum of kernel durations with
the wall time of the region. The idle share should match what you meant to measure: near zero for
back to back, or the workload's own pattern.

**Placing a kernel after a light phase.** On MI450, a 1 s burst of the power-bound GEMM after 20 ms
of idle or light work recovers about 80% of the cold-start boost: about 17% less time over its first
20 ms. After a GEMM below the power limit it recovers 77%, and after only 1 to 2 ms, 4 to 17%
[[b]](#kernel-timing-endnote-b). On MI355X the same placement lowers throughput: after 50 ms of a
600 W load, the first replay measures 8.5% less time (173.5 against 189.6 µs per dispatch), then
throughput over the next 5 ms is 11.7% lower [[a]](#kernel-timing-endnote-a). <!-- G7, G8 -->

So on MI450, a schedule that places power-bound kernels straight after light phases could benefit
from the boost. Whether a scheduler, or a model's kernel order, can plan for it is an open question.
On MI355X, only a short, isolated kernel benefits.

## The top step is a choice

Everything so far makes a kernel time repeatable. This section asks whether repeatable is enough.

**Our method is repeatable.** Timed at different times and in new processes, the power-bound GEMM's
result has a standard deviation of 0.083% between runs from cold, hot and hot-then-idle starts on
MI355X, and a range of 0.19% between processes on one GPU. On MI450, our rule from a cold GPU is a
median 0.17% from its own hot result [[a]](#kernel-timing-endnote-a),
[[b]](#kernel-timing-endnote-b). <!-- RP1 -->

**But the GPU and the memory matter.**

| Compared | MI355X | MI450 |
|---|---|---|
| Same GPU, same memory, re-measured minutes apart | within 0.08 to 0.09% | within 0.03 to 0.05% |
| Same GPU, same data in a new allocation | single sets up to 1.65% apart for a GEMM (1.4% for a read); an 8-copy rotation about 0.2% | 8-copy rotations 0.15% apart below the limit, no difference when power-bound |
| Another GPU in the same node, at the same time | 2.2% for the power-bound GEMM; 4.2% with `do_bench` | 1.5% for the power-bound GEMM, 3.6% below the limit |

**Table 2. How much the same kernel's measured time differs between memory, allocations and GPUs [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).**
<!-- A1, A2, R5, A3, X1, X1b, X2 -->

So compare two versions on the same GPU, with many separately allocated copies, and name the GPU.

**Check (K8):** record the GPU's PCI address with every result; both versions should share it.

**The curve ball.** Put other kernels around the power-bound GEMM, as a real workload does, and its
measured time changes by up to 9%. Next to a light kernel it measures 9.0% less time, because its
clock rises from 1,694 to 2,163 MHz; next to a 64 MiB read, 6.5% less; next to another power-bound
GEMM, the time is unchanged within 0.1% [[a]](#kernel-timing-endnote-a). On MI450, straight after a
read, it measures 3.7% less. <!-- N1, N2 -->

And in a real model, the GPU rarely runs at the clock and power state of the isolated benchmark.
Running Qwen3-30B-A3B on MI355X, decode runs at 2,340 to 2,390 MHz with the power limit active 0 to
1.6% of the time, and prefill at 1,790 to 2,310 MHz with it active 14 to 76% of the time. The GEMM
alone, back to back, runs at 1,660 to 1,750 MHz with the limit active 96 to 100% of the time
[[a]](#kernel-timing-endnote-a). We did not time the same GEMM inside the model. <!-- M1 -->

```{figure} ./images/figure-repeatable-vs-realistic.png
:align: center
:alt: One axis of measured time against our method's result. Repeats of our method in new processes lie within a 0.19% band around zero, the 8 GPUs of one node span about 2.2%, and the same kernel among neighbors measures 4.8% to 9.0% less time, except next to another power-bound GEMM.

**Figure 7. Repeats of our method in new processes lie within a 0.19% range, the 8 GPUs of one node span 2.2%, and among other kernels the same kernel measures 4.8 to 9.0% less time [[a]](#kernel-timing-endnote-a).**
```

**The open question.** Repeatability is one goal; speed in the real workload is another, and they
need different measurements. Whether timing a kernel among its neighbors changes which tile size or
which optimizations win is a question we will investigate in a future post.

Meanwhile, pick the measurement that fits your goal:

| Goal | What to fix | Cost per measurement | Worst offset from cold, MI355X | Median shift from cold to hot, MI450 |
|---|---|---|---|---|
| Quick A/B: is version 2 faster? | graph replay, rotation, back to back, both versions interleaved on one GPU | seconds | up to 1.4% (0.5 s + 2 s) | 0.35% (10 s + 2 s) |
| Tuning sweep over many configurations | the same, and start every candidate from the same state | seconds each | within 0.13% queued behind the previous candidate; 0.6 to 0.9% after 60 s idle | depends on what ran before |
| A repeatable reference number | a warm-up long enough to settle, then stop when two windows agree | tens of seconds to minutes | 0.34% | 0.17% (20 s + 5 s) |
| What the kernel does in the model | time it among its real neighbors, with the workload's own gaps | depends on the model | not comparable | not comparable |

**Table 3. A recipe for each goal. The two GPU columns measure different things, from different runs; don't compare them with each other [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).**
<!-- S1, S6, H3, W2 -->

### The checklist

1. **K1, time the GPU:** an empty kernel in your harness reports a time within 10% of the back-to-back floor.
2. **K2, cold data:** for a memory-bound kernel, a deliberately warm run measures less time than yours.
3. **K3, enough copies:** twice the copies changes the result by less than 0.5%.
4. **K4, report the clock:** the measured clock is reported with the time, and versions whose clocks differ by more than 1% are also compared in cycles.
5. **K5, tools don't change the run:** the region's wall time with and without the tool agrees within 1%.
6. **K6, know the idle time:** the idle share of the region matches what you meant to measure.
7. **K7, long enough:** two consecutive windows agree within your accuracy target.
8. **K8, same GPU:** both versions ran on the same PCI address.

## Summary

In this blog, you learned that a kernel time silently depends on what you timed, where the data
came from, and what clock the kernel ran at. Two standard Triton functions report times that differ
by 4 to 37% for the same kernels; zero-filled inputs reduce a power-bound GEMM's time by 20%; a 5 ms
pause changes the throughput of the next 20 ms by about 6%, in opposite directions on MI355X and
MI450; and the same GEMM measures 9% less time next to a light kernel than alone. The lesson that
transfers: report the clock with the time, measure the rules' numbers on your own GPU, and decide
whether you want a repeatable number or a realistic one.

| Mistake (against what) | Launch-bound | Memory-bound | Below the power limit | Power-bound |
|---|---|---|---|---|
| A plain loop, or timing each call (against graph replay) | +246% (1 MiB read) | +23 to +26% (64 MiB read, one call at a time) | within 0.1% for kernels of 12 µs or longer* | within 0.1%* |
| One set of buffers (against rotating copies) | | −9.9% (read); −23 to −34% (skinny GEMM) | −9.4% | −5.3% |
| `do_bench`'s writing flush (against our reference) | | +21% (skinny GEMM) | | −1.6% |
| Zero-filled inputs (against random normal) | | within 0.41% (skinny GEMM) | −3.1% | −20% |
| A 0.5 s + 2 s run from cold (largest error) | | 1.15% (read) | 0.23% | 1.4% |
| Counter collection (against no tool) | | +3.7 to +4.0% (read) | within 0.4% | −8.6 to −10.3% |
| A 1,670 MHz clock cap (against uncapped) | | +6% (read) | +15 to +60% | +18.6% |
| Removing the main loop's loads (time / cycles) | | | −8.3% / −6.5% | −12.8% / −2.3% |
| Neighboring kernels (against alone) | | within 0.84% (read) | within 0.6% | up to −9.0% |

**Table 4. Change in measured time caused by each mistake on MI355X (+ longer, − shorter); \* measured on MI450 [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).**
<!-- the effect matrix in claims_inventory.md, plus N1 -->

Each row is one experiment with one mistake; the effects do not simply add up.

Ready to check your own harness? Run the checklist above on the kernel you tune most, and see which
results change.

### Try it

`[TRY-IT: NEEDS THE UPGRADED gfx950 TUTORIAL BENCHMARKS]` The benchmarks in
[`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials) implement the recipe:
graph replay of at least 4 ms, a rotating buffer, a flush with a read after filling it, a warm-up,
and a stopping test.

```bash
git clone https://github.com/ROCm/gfx950-gluon-tutorials.git
cd gfx950-gluon-tutorials
# Placeholder: one command per goal in Table 3, with the expected output beside each.
```

### Limitations

These bound what the measurements above support. We measured one node of each GPU, and four kinds
of kernel, each at one shape. The model run used a different software stack, and we did not time
the GEMM inside it. Some MI450 results come from one run per kernel, and two MI450 effects we have
not measured yet: a thread trace over a range of dispatches, and the cost of spreading data over
many allocations `[MI450: NEEDS UPDATE]`. The MI450 hardware and software are pre-release, and its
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

(kernel-timing-endnote-a)=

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

(kernel-timing-endnote-b)=

[b] Test Environment, MI450

`[MI450: NEEDS UPDATE]` Testing conducted by AMD on dates to be confirmed, on one node of four MI450
GPUs (product name to be confirmed), pre-release hardware and software. Same kernels and protocol
as [a] where stated. System configuration to be added.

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
