---
blogpost: true
blog_title: "From a Naive Loop to a Repeatable Kernel Time: A Benchmarking Ladder for AMD Instinct GPUs"
date: "DD Mon 2027"
author: "Author One, Author Two"
thumbnail: 'kernel-timing-thumbnail.png'
tags: "Performance, Benchmarking, Profiling, Optimization, Triton, Hardware"
category: "Software tools & optimizations"
target_audience: "GPU kernel developers, compiler engineers, and anyone writing or running a benchmark harness on AMD Instinct GPUs, including coding agents that tune kernels"
key_value_propositions: "Learn how each fix to a naive kernel benchmark changes the measured time, why, and the rule and check that go with it"
language: English
myst:
    html_meta:
        "author": "Author One, Author Two"
        "description lang=en": "Learn how each fix to a naive GPU kernel benchmark changes the measured time on AMD Instinct GPUs, and which rules make results repeatable."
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

# From a Naive Loop to a Repeatable Kernel Time: A Benchmarking Ladder for AMD Instinct GPUs

<!-- Draft B, "the ladder". Claim IDs in comments refer to outlines/claims_inventory.md. -->

Triton ships two functions for timing a kernel, `do_bench` and `do_bench_cudagraph`. On an AMD
Instinct™ MI355X GPU, with the same kernels and the same data, the times they report differ by 4%
for a power-bound GEMM, 30% for a skinny, memory-bound GEMM, 33% for a short GEMM and 37% for a
64 MiB read [[a]](#kernel-timing-endnote-a). Neither is wrong: they measure different things, and
there is no single true kernel time. <!-- H7 -->

The benchmark many of us write first, a loop with an event pair around each kernel, the same
buffers every time and a hundred iterations, does not even agree with itself: three runs of it
differ by 2 to 31%, depending on the kernel. Five changes later, the same kernels repeat within
0.02 to 1.3% in fresh processes [[a]](#kernel-timing-endnote-a). Each change alters the measured
time for a different reason, and by a different amount for each kind of kernel. <!-- LD0, LD5 -->

In this blog, you will climb that ladder one step at a time: [time the GPU, not the
host](#step-1-time-the-gpu-not-the-host), [give every run cold data](#step-2-give-every-run-cold-data),
[use realistic input data](#step-3-use-realistic-input-data), [warm up long enough, from the same
start](#step-4-warm-up-long-enough-from-the-same-start), and [compare on one GPU, with many
copies](#step-5-compare-on-one-gpu-with-many-copies). Then we cover what does not fit a ladder:
[how idle time changes the next kernel's clock](#the-boost-after-idle-time), [the mistakes that
change how you interpret a result](#detours-interpreting-a-result), and [the one
choice no recipe makes for you](#the-top-step-is-a-choice). Every step ends in a rule and a check
you can run, written so that a person or a coding agent can apply it.

The post is for kernel developers, compiler engineers, and anyone who writes or runs a benchmark
harness, including coding agents that tune kernels. You need no hardware background. The kernels
are the Gluon GEMMs from [From Naive to Near-Peak: Building High-Performance GEMM Kernels with
Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html).
[Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
lists the conditions for measuring the peak throughput of one GEMM; this post measures how much
each fix changes the measured time of three kinds of kernel, and why.

A few terms, used throughout. A kernel is *launch-bound* when it runs for less time than the host
needs to launch it, *memory-bound* when its time is set by memory traffic, and *power-bound* when it
would draw more than the GPU's power budget, so the GPU lowers its clock. A timing method *reports*
a time; a kernel *runs for* its own duration, measured by its own start and end timestamps. A *step*
is one change to the harness. *The reference* is the last step's result: a condition we compare
against, not the true time. "X% faster" means X% less time. *Cold* and *hot* refer to the GPU's
temperature and power state, not only its caches. A *rotating buffer* is several copies of a
kernel's inputs and outputs, used in turn, and *graph replay* records a sequence of launches once
and replays it on the GPU without the host.

**The order of the steps is a choice.** The effects do not add up in a fixed order: input data
changes the time only once the kernel is power-bound, and warm buffers change it only once the host
is no longer in the measurement. We remove the host first, because until then it dominates the
measured time of short kernels. The last step is a choice too, not the true time, and the post ends
on it.

```{figure} ./images/figure-ladder-waterfall.png
:align: center
:alt: Three panels of bars, one per kernel, showing each step's measured time against the last step. The power-bound GEMM measures 20 to 29% less time for steps 0 to 2, 4% more at step 3, and reaches the reference at step 4. The 64 MiB read starts at 62% more time and the 1 MiB read at 699% more; both are within 1% from step 2 on.

**Figure 1. The ladder, every step applied on top of the previous ones. The bars go both ways: some fixes increase the measured time, some reduce it [[a]](#kernel-timing-endnote-a).**
```
<!-- LD0 to LD4 -->

For the power-bound GEMM, steps 0 to 2 measure 20 to 29% less time than the reference, mostly
because of the zero-filled inputs; step 3 measures 4% more, because a short measurement straight
after idle time includes a period of lower clock; step 4 is the settled time. The two reads are
within 1% of their reference from step 2 on.

## The ladder

### Step 0: the naive benchmark

The harness, in full:

```python
import torch

a = torch.empty((4096, 8192), device="cuda", dtype=torch.float16)
b = torch.empty((8192, 4096), device="cuda", dtype=torch.float16)
c = torch.empty((4096, 4096), device="cuda", dtype=torch.float16)
start = [torch.cuda.Event(enable_timing=True) for _ in range(100)]
end = [torch.cuda.Event(enable_timing=True) for _ in range(100)]
for _ in range(10):                      # warm-up
    gemm(a, b, c)                        # the kernel under test, here a Gluon GEMM
for i in range(100):
    start[i].record()
    gemm(a, b, c)
    end[i].record()
torch.cuda.synchronize()
us = sum(s.elapsed_time(e) for s, e in zip(start, end)) * 1e3 / 100
```

It times each kernel with its own event pair, reuses one set of buffers, starts from an idle GPU,
and never fills its inputs. In a fresh process, new `torch.empty` memory was all zeros in every run
we made, so a harness like this may be timing zeros; memory that PyTorch's allocator reuses holds
whatever was there before. `[STEP 0: NEEDS PUBLIC EXAMPLES of harnesses that time unfilled inputs,
or switch step 0 to torch.randn]` <!-- LD0 -->

**Change in measured time, step 0 against step 4:** −27.5% for the power-bound GEMM, at 2,130 MHz;
+62% for the 64 MiB read; +699% for the 1 MiB read. The range between three runs is 2.3%, 23% and
31% [[a]](#kernel-timing-endnote-a).

```{note}
**Where the Triton functions sit on the ladder.** `do_bench` is close to this harness, but adds a
writing flush before every call (on MI355X it increases a skinny GEMM's measured time by 21%; see
step 2), and warms up for 25 ms and measures for 100 ms. `do_bench_cudagraph` already takes step 1,
but not step 2. `do_bench_proton` excludes the launch time but keeps the flush. Triton's autotuner
uses `do_bench` by default, so these choices also affect which configuration it selects.
```
<!-- H6, H7, H8 -->

### Step 1: time the GPU, not the host

- **Change in measured time (ladder):** the 1 MiB read from +699% to −14.9%, and the 64 MiB read from +62% to −10.2%. The power-bound GEMM changes from −27.5% to −29.0%, because it was never launch-bound. The remaining error comes from warm, zero-filled data.
- **Change in measured time (this fix alone):** timed with one event pair around a plain loop, a 1 MiB read reports 9.4 µs per kernel, while the kernel itself runs for 2.95 µs by its own timestamps, and graph replay reports 2.72 µs. We measured a launch time of 2.5 µs from C++ and 7.2 µs through Triton. For kernels of 12 µs and longer, a loop and a graph agree within 0.1%, but timed one call at a time, the 64 MiB read reports 23 to 26% more time than the reference [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).
- **What changed:** replay a graph of at least 4 ms of work, with one event pair around it. Each replay adds 2.4 to 3.3 µs of GPU time; with 4 ms of work per replay, that is under 0.1%.
- **Why:** when a kernel runs for less time than the host needs to launch the next one, the GPU is idle between kernels, and a timer around the loop includes that idle time.
- **Check (K1):** an empty kernel in your harness reports a time within 10% of the back-to-back floor, 1.55 µs on MI355X. Our graph replay reports 1.56 µs; a plain loop reports 9.3 µs and fails.
<!-- LD1, T1, T2, T5, T6, F1b -->

```{figure} ./images/figure-loop-vs-graph.png
:align: center
:alt: Two system traces of a 1 MiB read on the same 180 microsecond scale, each with a host lane above a GPU lane. In the plain loop, each kernel starts about 5 microseconds after its own launch call on the host has finished, so the GPU is idle between short kernels. In the graph replay, two launch calls each start a graph of 16 kernels that run back to back; the second launch call is issued while the first graph is still running.

**Figure 2. System traces (`rocprofv3 --sys-trace`) of a 1 MiB read in a plain loop and as a graph replay, with two consecutive launches of 16-kernel graphs; later launches are not drawn. Tracing lengthens the host calls, and back-to-back kernels appear at the trace's minimum duration, so read the figure for the pattern; the times in the text are from untraced runs [[a]](#kernel-timing-endnote-a).**
```

### Step 2: give every run cold data

- **Change in measured time (ladder):** the 64 MiB read from −10.2% to −0.6% and the 1 MiB read from −14.9% to −0.1%, both now within 1% of their reference. The power-bound GEMM from −29.0% to −19.8%.
- **Change in measured time (this fix alone):** replaying one set of buffers reduces the measured time of the read by 9.9%, of a GEMM below the power limit by 9.4%, and of the power-bound GEMM by 5.3% [[a]](#kernel-timing-endnote-a).
- **What changed:** rotate through copies of every tensor, outputs included: enough to pass twice the size of the GPU's largest cache between two uses of a copy, and at least 8. That is 512 MiB on MI355X and 384 MiB on MI450: the rule transfers, the number does not. On MI355X, flush once with a read after writing the buffers and before timing; otherwise the first 224 to 256 MiB of reads run slower than the rest.
- **Why:** from the second call on, the inputs are read from cache instead of memory. The power-bound GEMM also reads less from memory (139 against 908 GB/s), which lowers its power and raises its clock (1,718 against 1,681 MHz).
- **Check (K2, K3):** time again with twice the copies; the result should change by less than 0.5%. No public counter distinguishes a cold run from a warm one on MI355X, so this is a timing check.
<!-- LD2, R1, R3, R4 -->

**Why rotate, not flush.** A flush inserts a kernel of its own between the kernels you time. On
GPUs whose largest cache writes some of its changed data back to memory while the next kernel runs,
as on MI355X, a writing flush hands that work to the timed kernel. How other GPUs behave differs
between hardware versions, so on another GPU, check whether the first dispatches after filling the
buffers run longer than later ones.

- `do_bench` writes its flush before every call. On MI355X that increases the skinny GEMM's measured time by 21%, against 0.9% for a flush of the same size that reads instead; `do_bench_proton` uses the same flush [[a]](#kernel-timing-endnote-a).
- The flush also penalizes loads that keep less data in the cache less than default loads: for a compute-bound 512×32768×8192 GEMM, `.cg` loads increase the measured time by 3.2% with rotation, but reduce it by 6.4% under `do_bench`. An autotuner that includes cache modifiers would select `.cg` for the wrong reason.
- `do_bench_cudagraph` doesn't flush and reuses one set of inputs, so it reports 10% less time than the reference for the read and 15% less for a short GEMM.
- Flushing the instruction cache increases the time of long straight-line code by 4 to 5%, while code that a real workload has evicted increases it by 6 to 23%. Don't flush it; to measure the real cost of cold code, time the kernel among its real neighbors.
<!-- F1a, H8, F7, F1c, F3 -->

### Step 3: use realistic input data

- **Change in measured time (ladder):** the power-bound GEMM from −19.8% to +4.3%: random data lowers its clock from about 2,000 to 1,477 MHz, and the time exceeds the reference because the measurement is short and starts straight after idle time (step 4 addresses this). The reads do not change.
- **Change in measured time (this fix alone):** with zero-filled inputs, the power-bound GEMM measures 20% less time than with random normal inputs, although it needs 6.5% more cycles, because its clock rises from 1,666 to 2,227 MHz. A memory-bound GEMM's time changes by less than 0.41%, and a GEMM below the limit's by 3.1%. On MI450, zeros reduce the power-bound GEMM's time by 33% [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).
- **What changed:** inputs with the statistics of the real workload; random normal is a reasonable default for activations. With the `trig_float` pattern that the Max-FLOPs post uses, the power-bound GEMM's time is within 0.83% of random normal.
- **Why:** input data with less switching activity draws less power, which for a power-bound kernel means a higher clock (below).
- **Check (K4):** report the measured clock with the time, from `amd-smi metric` sampled at a few points of a long run. On MI355X, a zero-filled run reports a clock about 560 MHz higher.
<!-- LD3, I1, I1b, I2 -->

**Why the clock changes.** The GPU has a power budget. A kernel that would draw more than the
budget runs at a lower clock, so anything that lowers its power raises its clock: input data with
less switching activity, fewer instructions, lighter neighboring kernels, idle time. A hotter chip
also runs at a lower clock, even below the power budget: on MI450, a flush or a power-bound
neighbor increases the time of a GEMM below the limit by 3.6% and 2.8% this way. And how the GPU's
power management responds to idle time differs between GPU generations, as [the boost
section](#the-boost-after-idle-time) shows. Below the power limit, the same choices change the time
less, but still measurably: 3.1% for zeros instead of random data, for example. <!-- F2, N2 -->

```{figure} ./images/figure-time-vs-clock.png
:align: center
:alt: Time per dispatch of the power-bound GEMM against its measured clock. Points for different input data and different clock caps lie close to curves of constant cycles; zeros and ones run at about 2,200 MHz and 150 microseconds, random data at about 1,670 MHz and 187 microseconds, and the capped runs at lower clocks and longer times along the same curve.

**Figure 3. Input data and clock caps change the power-bound GEMM's time through its clock: every point lies near a curve of constant cycles [[a]](#kernel-timing-endnote-a).**
```

### Step 4: warm up long enough, from the same start

- **Change in measured time (ladder):** the power-bound GEMM from +4.3% to its settled 187.05 µs; the reads by less than 0.2%.
- **Change in measured time (this fix alone):** starting from a cold GPU, a 0.5 s warm-up and a 2 s measurement differ by up to 1.4% from the run's own late level, the mean of its last minute. The measured time increases by 0.8 to 0.9% over the first 60 s as the GPU heats, and the clock has a slow cycle of about 33 s, with an amplitude of 0.06 to 0.21% of the time. Queued straight behind other heavy work, a short measurement is within 0.13% of the late level; after 60 s of idle, it differs by 0.6 to 0.9%, as much as from cold [[a]](#kernel-timing-endnote-a).
- **What changed:** a warm-up long enough for your accuracy target, every measurement started from the same state, then a stop when two windows agree within 0.25%.
- **Check (K7):** two consecutive measurement windows agree within your accuracy target.
<!-- LD4, S1, S2, S3, S6, W2 -->

On the runs we have, MI450 reaches 0.25% of its late level sooner and shows no slow cycle; we have
one cold run per kernel on MI450 `[MI450: NEEDS UPDATE]`. The rule is the same; its numbers have to
be measured on each GPU [[b]](#kernel-timing-endnote-b). <!-- S3, S5 -->

```{figure} ./images/figure-warmup-from-cold.png
:align: center
:alt: Two panels of the power-bound GEMM's time per dispatch from a cooled MI355X, against the run's own late level, on a log time axis. The first panel shows up to 40% more time in the first milliseconds, reaching the late level by 30 ms; a marker shows MI450 measuring 20% less time over its first 20 ms. The zoomed second panel shows MI355X at about 1% less time after the first second, increasing for about a minute.

**Figure 4. From cold, the power-bound GEMM on MI355X measures up to 40% more time per dispatch in its first 30 ms, then about 1% less than its late level, increasing for a minute as the GPU heats. MI450 measures less time at the start instead [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).**
```
<!-- [MI450: NEEDS UPDATE] M450-1: draw the MI450 curve on the same axes when its raw data is exported. -->

### Step 5: compare on one GPU, with many copies

- **Change (ladder):** not the mean, but its repeatability. In three fresh processes on one named GPU, step 4 repeats within 0.02% (power-bound GEMM), 0.34% (64 MiB read) and 1.3% (1 MiB read), against step 0's 2.3%, 23% and 31%.
- **Change (other experiments):** the same data in a new allocation changes a GEMM's measured time by up to 1.65% for a single set, and about 0.2% averaged over 8 sets. The 8 GPUs of one node differ by 2.2% for the power-bound GEMM, and by 4.2% when timed with `do_bench` [[a]](#kernel-timing-endnote-a).
- **What changed:** compare versions on one GPU, with many separately allocated copies, and name the GPU.
- **Check (K8):** record the GPU's PCI address with every result; both versions should share it.
<!-- LD5, A2, X1, X1b -->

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

**Figure 5. After a pause, the power-bound GEMM's clock rises on both GPUs, but on MI355X the boost lasts one replay and is followed by a lower clock, so throughput over the next 20 ms changes in opposite directions on the two GPUs [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).**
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

## Detours: interpreting a result

Four mistakes do not change the harness; they change how its result is interpreted.

**Profilers that change the run.** Under counter collection (`rocprofv3 --pmc`), the time reported
for the power-bound GEMM is 8.6 to 10.3% *shorter* than without the tool, while the wall time of the
run is 14 to 29% longer; on MI450, the reported time is 15 to 16% shorter, and the wall time 1.9 to
3.0 times longer. The tool inserts idle time between kernels, and after idle time a power-bound
kernel runs at a higher clock. With an event pair around every kernel, the loop's wall time is 3 to
43% longer than the sum of its per-kernel times. **Rule:** take times from an uninstrumented run;
use the kernel trace for per-kernel times only for kernels that run longer than about 5 µs, and
counters for counts, never for time. **Check (K5):** the region's wall time with and without the
tool agrees within 1% [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).
<!-- P1, P1b, P2, T8 -->

`do_bench_proton` reads the kernels' own timestamps, so it excludes the launch time but keeps the
flush. On AMD GPUs it needs `ROCR_VISIBLE_DEVICES` rather than `HIP_VISIBLE_DEVICES`, and it
increases the time of other short kernels in the same process, so time nothing else there.
<!-- H8, H9 -->

**Capping the clock.** A cap is not a lock: the power-bound GEMM runs at a lower clock than every
cap we set. Capped at 1,670 MHz, the clock it reaches uncapped, it runs at about 1,390 MHz and
measures 18.6% more time, in all three runs. Under a cap, each block of work settles at one of two
clock levels, depending on what ran before it, so the time difference between zeros and random data
is 20% uncapped, 12% at 1,670 MHz, and 0 to 4% at 1,700 MHz across three runs, while the difference
in cycles stays between 0.6 and 1.5%. **Rule:** time at the default clock, report the measured
clock, and compare work in cycles [[a]](#kernel-timing-endnote-a). <!-- L1, L1b -->

**The roofline at the boost clock.** The power-bound GEMM reaches 58% of the peak throughput
computed at the boost clock, and 84% of the peak at its measured clock. **Rule:** draw the roofline
at the measured clock [[a]](#kernel-timing-endnote-a). <!-- Q1 -->

**Deleting instructions to find the bottleneck.** With realistic operands, removing the loads from
the power-bound GEMM's main loop reduces its time by 12.8%: its cycles fall by 2.3% and its clock
rises by 12.1%. On MI450 the time falls by 13.5%, of which 4.1% is fewer cycles. With stale operands,
the clock rises by up to 27%. **Rule:** compare stripped kernels in cycles at the real kernel's
clock, with realistic operands [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).
<!-- D1, D1s, D2 -->

## The top step is a choice

The ladder ends at a repeatable number for a kernel alone. This section asks whether repeatable is enough.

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

**Table 1. How much the same kernel's measured time differs between memory, allocations and GPUs [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).**
<!-- A1, A2, R5, A3, X1, X1b, X2 -->

This is why step 5 compares two versions on the same GPU, with many separately allocated copies.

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

**Figure 6. Repeats of our method in new processes lie within a 0.19% range, the 8 GPUs of one node span 2.2%, and among other kernels the same kernel measures 4.8 to 9.0% less time [[a]](#kernel-timing-endnote-a).**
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

**Table 2. A recipe for each goal. The two GPU columns measure different things, from different runs; don't compare them with each other [[a]](#kernel-timing-endnote-a), [[b]](#kernel-timing-endnote-b).**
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

In this blog, you climbed from the benchmark many of us write first to a repeatable kernel time, one
step at a time. Timing the GPU instead of the host removed a 699% error for a launch-bound read;
rotating copies removed the warm cache's 10 to 15%; random inputs changed a power-bound GEMM's time
by 24 percentage points, from 19.8% below the reference to 4.3% above it; a long enough warm-up
removed the remaining 4.3%; and comparing on one named GPU, with many copies, brought three fresh
processes within 0.02 to 1.3% of each other. Outside the ladder, a 5 ms pause changes the throughput
of the next 20 ms by about 6%, in opposite directions on MI355X and MI450, and the same GEMM
measures 9% less time next to a light kernel than alone. The lesson that transfers: report the clock
with the time, measure the rules' numbers on your own GPU, and decide whether you want a repeatable
number or a realistic one.

Ready to check your own harness? Find the step your benchmark is on, and run the checks from there.

### Try it

`[TRY-IT: NEEDS THE UPGRADED gfx950 TUTORIAL BENCHMARKS]` The benchmarks in
[`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials) implement every step of
the ladder, one flag per step.

```bash
git clone https://github.com/ROCm/gfx950-gluon-tutorials.git
cd gfx950-gluon-tutorials
# Placeholder: the harness at each step, one flag per step, with the expected output beside each.
```

### Limitations

These bound what the measurements above support. The order of the steps is one choice of several,
and in a different order each step would change the measured time by a different amount. We measured one node of each GPU,
and three kinds of kernel on the ladder, each at one shape. The model run used a different software
stack, and we did not time the GEMM inside it. Some MI450 results come from one run per kernel
`[MI450: NEEDS UPDATE]`, and the MI450 hardware and software are pre-release.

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
