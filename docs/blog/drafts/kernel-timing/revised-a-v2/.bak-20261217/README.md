---
blogpost: true
blog_title: "What Your Kernel Time Depends On: Benchmarking GPU Kernels on AMD Instinct GPUs"
date: "DD Mon 2027"
author: "Author One, Author Two"
thumbnail: 'kernel-timing-thumbnail.png'
tags: "Performance, Benchmarking, Profiling, Optimization, Triton, Hardware"
category: "Software tools & optimizations"
target_audience: "GPU kernel developers, compiler engineers, and anyone writing or running a benchmark harness on AMD Instinct GPUs, including coding agents that tune kernels"
key_value_propositions: "Learn which benchmarking conditions change a measured kernel time by tens of percent, why each one does, and a rule and a check for each"
language: English
myst:
    html_meta:
        "author": "Author One, Author Two"
        "description lang=en": "Learn why GPU kernel timings on AMD Instinct GPUs can differ by 3.4x for the same kernel, and how to check the timer, the cache and the clock."
        "keywords": "benchmarking, kernel timing, do_bench, do_bench_cudagraph, graph replay, rotating buffers, cache flush, power limit, clock, warm-up, rocprofv3, amd-smi, Triton, MI355X, MI450, ROCm"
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

On an AMD Instinct™ MI355X GPU, time one kernel with Triton's two timing functions and you get two
answers. `do_bench` reports **10% more time** than `do_bench_cudagraph` for a large, power-bound matrix multiply
(GEMM), but **3.4 times as much** for a 1 MiB read. The kernel, GPU and input data are the same in
each pair [[c]](#kt-a-endnote-c). Which time is right?

Neither, and both. `do_bench` times each call on its own, after flushing the cache.
`do_bench_cudagraph` times many calls back to back, on inputs that are already in cache.
**A benchmark does not measure "the" time of a kernel. It measures the kernel under the conditions
the benchmark creates.** Change the conditions and the time changes, often by more than the
optimization you are trying to measure.

In this blog, you will learn which conditions matter, how much each one moves the result, and how
to check your own harness. To read any kernel time, ask three questions:

1. **[What did the timer count?](#kt-a-part-1)** A timer on the host can count time in which the
   GPU was idle.
2. **[Where did the data come from?](#kt-a-part-2)** Reused buffers are served from cache, and a
   cache flush is a kernel too.
3. **[What clock did the GPU run at?](#kt-a-part-3)** A kernel that reaches the GPU's power limit
   runs at a lower clock, and its inputs, its neighbors and any pause before it all change that
   clock.

[The boost after idle time](#kt-a-boost) then shows why even a short pause changes the next result,
and [the last section](#kt-a-choose) helps you choose between a repeatable number and a
representative one. Every section ends with a rule and a check; [Check your own
harness](#kt-a-checklist) collects the checks in one table.

This post is for kernel developers, compiler engineers, and anyone who writes or runs a benchmark
harness, including coding agents that tune kernels. You need no hardware background. The GEMMs build
on the kernels of
[From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html).
[Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
sets out the conditions for measuring the peak throughput of one GEMM; here we vary the conditions
and measure what each one changes.

## Seven ways to time one kernel

Figure 1 times four kernels with seven methods ([Table 2](#kt-a-methods-table) explains each). Each
cell is the mean of ten fresh processes. Read two numbers. The **spread** is how far the longest
mean is above the shortest. The **coefficient of variation (CV)** is how much one method's result
changes from process to process. A low CV means a result repeats, not that it is right.

```{figure} ./images/figure-1-methods.svg
:align: center
:alt: Seven timing methods on MI355X show spreads of 538% for the 1 MiB read, 36% for the 64 MiB read, 106% for the GLM-5 skinny GEMM and 10% for the power-bound GEMM. The recommended method's highest CV is 0.62%.

**Figure 1. The same kernel gets very different times from different methods. Only graph replay over rotating copies kept CV below 1% on all four kernels [[c]](#kt-a-endnote-c).**
```

The spread runs from 10% for the power-bound GEMM to 538% for the 1 MiB read. A low CV doesn't
settle the question either. For the GLM-5 skinny GEMM, `do_bench_cudagraph` (5.91 µs, CV 0.10%) and our
recommended method (7.39 µs, CV 0.06%) both repeat well, yet are 25% apart: each faithfully repeats
its own conditions.

(kt-a-goal)=

**Our recommendation.** For timing a kernel in isolation on MI355X, use graph replay over rotating
copies of the inputs and outputs:

- at least 4 ms of GPU work per replay, timed with one event pair around the replays
  ([Part 1](#kt-a-part-1));
- enough copies that at least 512 MiB of other data passes before a copy is reused
  ([Part 2](#kt-a-part-2));
- a warm-up from a known state: until two measurement windows agree for a reference number, or a
  fixed 25 s of warm-up and 5 s of measurement if you don't know the GPU's starting state
  ([Part 3](#kt-a-settle)).

We call this **our recommended method** throughout the post, as Figures 1 and 2 do. It is one chosen
set of conditions, not the true time [[a]](#kt-a-endnote-a).

**Do the methods detect a known change?** We gave each method a change whose direction we knew:
the same kernel doing 31/32 of its work. That is a 62 MiB instead of a 64 MiB read, and K cut by
1/32 for both GEMMs. Each method timed both versions in ten pairs of fresh processes (Figure 2).

```{figure} ./images/figure-2-known-change.svg
:align: center
:alt: Seven timing methods each timed three workloads with 3.1% less work, shown as the change in mean time and ten triangles, one per pair of runs. For the smaller read, do_bench and do_bench_proton report 15.5% and 26.8% more time, with pairs pointing both ways, and the kernel trace reports 8.3% less. For the GLM-5 skinny GEMM, do_bench_cudagraph reports 7.6% less time and the kernel trace 5.2% less. For the power-bound GEMM, do_bench and do_bench_proton report 0.8% and 0.5% less, with pairs pointing both ways. Graph replay over rotating copies reports 1.4%, 2.9% and 2.5% less, with every pair pointing the same way.

**Figure 2. With 3.1% less work, the methods disagree on the size of the change, and some on its direction. Blue cells changed by at least 1.5 times the change in work [[c]](#kt-a-endnote-c).**
```

Several methods pointed the right way in every pair yet disagreed on the size: from 1.4% to 8.3%
less time for the read, and from 1.7% to 7.6% for the GLM-5 skinny GEMM. The two Triton helpers that flush
the cache reported *more* time for the smaller read on average, and pointed both ways on the
power-bound GEMM. The 3.1% cut in work is a point of comparison, not a prediction: the time need not
fall by the same amount. **A method that ranks two versions correctly can still misstate the size
of the difference**, so check both before you quote a speedup.

**One property runs through all three parts: does the kernel reach the GPU's power limit?** When it
does, the GPU lowers its clock, and anything that changes the power the kernel draws, such as its
input values, a pause or a neighbor, changes its time. A kernel already running near full clock has
much less to gain. That is why a timing method can look reliable on one kernel and mislead you on
another.

(kt-a-kernels-and-words)=

### The kernels and the words

A GEMM is a matrix multiply, written M×N×K. The figures use the first four kernels of Table 1, except
Figure 5, which uses a model-shaped GEMM described there. The two FP16 GEMMs appear in supporting
results. AITER is AMD's library of optimized kernels for AI workloads, and FlyDSL is a Python language
for writing GPU kernels that some AITER kernels use.

| Kernel | What it is | What limits it | Time per kernel on MI355X |
|---|---|---|---|
| 1 MiB read | reads 1 MiB from memory | *launch-bound*: it finishes before the host can launch the next kernel | about 2 µs |
| 64 MiB read | reads 64 MiB from memory | *memory-bound*: how fast memory delivers data | about 12 µs |
| GLM-5 skinny GEMM | a 64×4096×2048 BF16 GEMM: AITER's tuned FlyDSL kernel for this GLM-5 shape | stays below the power limit when run alone | about 7 µs |
| Power-bound GEMM | a 4096×4096×8192 Gluon GEMM from AITER | *power-bound*: at full clock it would draw more than the GPU's power limit, so the GPU lowers its clock | about 175 µs (BF16), 185 µs (FP16) |
| Large-input skinny GEMM | a 64×65536×8192 FP16 GEMM | *memory-bound*: its inputs are larger than the GPU's cache | about 200 µs |
| Below-limit GEMM | a 2048×2048×8192 FP16 GEMM with a 256×256 tile | only 64 workgroups for 256 compute units, so it stays below the power limit | about 140 µs |

**Table 1. The benchmark kernels [[a]](#kt-a-endnote-a), [[d]](#kt-a-endnote-d).**

“Skinny” describes the matrix shape. It doesn't tell you whether a particular implementation will
reach the power limit on your GPU.

- **Kernel, launch, host.** A kernel is a function that runs on the GPU; one run of it is a launch.
  The host is the CPU program that launches kernels.
- **Event pair.** Two timestamps that the host asks the GPU to record in its queue, one before the
  work and one after. The reported time is their difference.
- **Graph replay.** Record a sequence of launches once, then submit the whole sequence with one
  host call, a replay.
- **Rotating copies.** Several separately allocated copies of every input and output, used in turn,
  so a launch does not find its data in cache from the launch before.
- **Flush.** An extra kernel that reads or writes a large buffer to push other data out of the cache.
- **Clock.** How many cycles the GPU's compute logic runs each second, in MHz. The GPU changes it
  while it runs. MI355X has eight compute dies, each with its own clock; we quote the slowest die's
  unless we say "mean".
- **Power limit.** The GPU's power budget, 1,400 W on our MI355X system. The firmware also reports
  the fraction of time the limit is active, which we call *time at the power limit*.
- **Cold, hot.** A cold GPU has been idle long enough to cool down; a hot one has been working.

Comparisons are written "X% less time than Y" or "X% more".

(kt-a-part-1)=

## Part 1: What did you time?

A timer on the host can count time in which the kernel was not running. For a kernel that finishes
in a few microseconds, that can be most of the reported time.

(kt-a-methods-table)=

### Where each method puts the timer

| Method | Where the timer starts and stops | What it does to the inputs |
|---|---|---|
| `do_bench` | around each call | one set of inputs; before every call, a separate kernel writes zeros over a 256 MiB buffer to flush the cache |
| `do_bench_cudagraph` | around each replay of a graph of *n* calls, divided by *n* | one set of inputs; no flush |
| `do_bench_proton` | each kernel's own start and end timestamps, read through Triton's profiler | the same as `do_bench` |
| Event pair per kernel | around each call | one set of inputs; no flush |
| Event pair per loop | around a plain loop of calls, divided by the number of calls | one set of inputs; no flush |
| `rocprofv3` kernel trace | each kernel's own start and end timestamps, recorded by the GPU, in a plain loop | one set of inputs; no flush |
| Graph + rotating copies (our recommended method) | one event pair around many replays, divided by the number of launches | rotating copies of every tensor of 1 MiB or more; no flush |

**Table 2. The seven methods of Figure 1.**

Triton's autotuner times every configuration with `do_bench` unless you pass another function
through its `do_bench=` argument, so the timing method can change which configuration it selects.

Our recommended method needs only a few lines of PyTorch: capture *n* launches that cycle through the
rotating copies in a `torch.cuda.CUDAGraph`, replay it many times between one pair of
`torch.cuda.Event` records, and divide the elapsed time by the total number of launches.

### A timer around a host loop counts the GPU's idle time

**What we saw.** In Figure 1, one event pair around a plain loop reports 8.46 µs per kernel for the
1 MiB read. A kernel trace of the same loop shows that the kernel itself runs for 2.12 µs, and our
recommended method reports 2.26 µs.

**Why.** When the GPU finishes a kernel, is the next one already queued? Follow the arrows from each
host call to the work it launches in Figure 3.

```{figure} ./images/figure-3-loop-vs-graph.svg
:align: center
:alt: The first 32 reads span 531 microseconds in eager mode, including 445 microseconds of gaps, and 130 microseconds in one graph replay with no gaps between reads. The host queues three more replays before the first finishes. In eager mode the BF16 GEMMs run back to back without gaps.

**Figure 3. In a plain loop the GPU waits for the host between short kernels; in a graph replay it doesn't. The brackets use kernel timestamps from a system trace, which itself changes the timings, so read the gaps here, not a speedup [[c]](#kt-a-endnote-c).**
```

**A. Short kernels leave the GPU idle.** In a plain loop (eager mode), the host submits one read at
a time. A launch through Triton takes about 7 µs of host time [[a]](#kt-a-endnote-a), longer than
the read itself, so the GPU waits between reads (hatched). An event pair around the loop counts
every one of those waits.

**B. Graph replay replaces many host calls with one.** Each replay submits all 32 reads with one
host call, so the GPU runs them back to back. The host queues replays 2–4 before the first finishes.

**C. Longer kernels hide launch overhead.** The host queues the next GEMMs while the first one runs,
so even a plain loop keeps the GPU busy.

**Timing each call doesn't fix it.** An event pair around each call can include the launch delay as
well. In Figure 1 it reports the longest time of all for the 1 MiB read (12.50 µs), and 10% more
than our recommended method for the 64 MiB read.

**How long is long enough?** There is no universal cutoff. How quickly the host can submit kernels
depends on the CPU, the framework, the launcher and any other work between calls. For example, a
plain loop of the GLM-5 skinny GEMM through AITER's Python launcher measured about 57 µs per call for a
kernel that runs for about 7 µs, because of host work between launches [[d]](#kt-a-endnote-d).

**Rule.** For timing a kernel in isolation, use graph replay by default. Then you don't have to check
whether the host keeps up for every kernel and launcher. On MI355X, use at least 4 ms of GPU work per
replay and time the replays with one event pair. At that length, the 2.4 to 3.3 µs of GPU overhead
per replay adds less than 0.1% [[a]](#kt-a-endnote-a).

(kt-a-check-empty)=

**Check: the empty kernel.** Time a kernel that does nothing with your harness. The result should be
within 10% of the back-to-back floor, the smallest time per kernel you can reach by making the graph
longer: 1.55 µs on MI355X. Our graph replay reports 1.56 µs. A plain loop reports 9.3 µs and fails
[[a]](#kt-a-endnote-a).

### A profiler changes the run it measures

`rocprofv3` can record each kernel's start and end (a kernel trace) or read hardware counters for
each kernel (counter collection, `--pmc`). Under counter collection, the FP16 power-bound GEMM
appeared to run 8.6 to 10.3% *faster*, while the below-limit GEMM's reported time stayed within 0.4%
[[a]](#kt-a-endnote-a).

**Why.** Counter collection leaves 41 to 78 µs of idle time after every kernel
[[a]](#kt-a-endnote-a). After idle time, a power-bound kernel can run at a higher clock
([The boost after idle time](#kt-a-boost)), so the tool times a different run from the one you care
about. The below-limit GEMM was already running near full clock, and its reported time barely
changed.

**Rule.** Take times from a run with no profiler attached; use counters for counts, never for time.
The kernel trace also has a floor: in a graph, where kernels run back to back, it reports at least
about 4.2 µs per kernel (Figure 3B shows about 4 µs per read), so use it there only for kernels that
run for longer than about 5 µs. In a plain loop with gaps, as in Figure 1, it can report less
[[a]](#kt-a-endnote-a).

(kt-a-check-tool)=

**Check: with and without the tool.** Measure the wall time of the timed region with the tool and
without it. The two should agree within 1%.

```{note}
`do_bench_proton` reads each kernel's own timestamps, so it drops the launch delays inside
`do_bench`'s event pairs but keeps the flush. It also lengthens other short kernels in its process,
so time nothing else there [[a]](#kt-a-endnote-a).
```

```{admonition} Key takeaways, Part 1
- One event pair around a plain loop counts every wait between kernels. For isolated kernel timing on MI355X, default to graph replay with at least 4 ms of work per replay.
- Anything that puts idle time between kernels changes the run. Take times with no profiler attached.
```

(kt-a-part-2)=

## Part 2: Where did the data come from?

A kernel that finds its inputs in cache can finish sooner than one that fetches them from memory,
and a harness that reuses buffers lets it. Figure 4 compares one reused buffer set with rotating
copies, both timed with graph replay and no flush. Alongside the time, it shows an estimate of how
much data each launch moved to or from high-bandwidth memory (HBM).

```{figure} ./images/figure-4-cache-state.svg
:align: center
:alt: With buffer reuse, estimated HBM traffic per launch fell from 1 MiB and 64 MiB to about 32 KiB for both reads, from 16.5 to 0.49 MiB for the GLM-5 skinny GEMM and from 160 to 25.6 MiB for the power-bound GEMM. For both GEMMs, the remaining traffic is the output being written back. Time fell by 13.2%, 10.1%, 20.7% and 3.3%, respectively.

**Figure 4. Reusing one buffer set keeps the inputs in cache. HBM traffic all but disappears, and time falls most for kernels that wait on data [[d]](#kt-a-endnote-d).**
```

### One set of buffers keeps the data in cache

**What we saw.** With one reused buffer set, estimated HBM traffic fell to about 32 KiB per launch
for both reads, and they took 13.2% and 10.1% less time. The GLM-5 skinny GEMM's traffic fell from 16.5 to
0.49 MiB per launch, and its time fell by 20.7%. For both GEMMs, the traffic that remained is the
output being written back (almost all of it for the GLM-5 skinny GEMM, about 80% for the power-bound
GEMM): the inputs came from cache [[d]](#kt-a-endnote-d).

**Why.** Reuse helps when the inputs fit in cache and the kernel spends time waiting for data. The
power-bound GEMM's traffic fell by 84% but its time by only 3.3%, and that saving came mostly through
the clock. HBM power fell from 117 to 58 W, which left more of the 1,400 W budget for compute: the
slowest die's clock rose by 2.5%, while the estimated cycles fell by less than 1%
[[d]](#kt-a-endnote-d). At the power limit, reusing data is an optimization in its own right: the
memory power it saves becomes clock. At the other extreme, the large-input skinny GEMM's inputs
are larger than the cache: timed on one buffer set, it reports the same time as our recommended
method, within 0.3% [[a]](#kt-a-endnote-a).

**Rule.** Rotate large tensors, including outputs.

### How many copies, and one read before timing

Use enough copies that 512 MiB of other data passes between two uses of the same copy. That is twice
the size of the largest cache on MI355X, because data that has been read more than once stays cached
through about that much other traffic. For a tensor of size \(S\), that is
\(\lceil 512\ \text{MiB} / S \rceil + 1\) copies: 9 copies of a 64 MiB tensor. On MI450 the figure
is 384 MiB.

Use at least 8 copies, even of large tensors. Where each copy lands in memory changes its time:
single buffer sets of identical data report times up to 1.65% apart for a GEMM, and averaging over
8 copies brings that down to about 0.2% [[a]](#kt-a-endnote-a).

After filling the copies, read 256 MiB once before timing. Otherwise the freshly written data is
written back to memory while the first kernels run, and the first 256 MiB of reads take 1.5 to 1.9
times as long as later ones [[a]](#kt-a-endnote-a).

(kt-a-check-cached)=

**Check: a cached run.** Choose a kernel whose inputs fit in cache, and compare one reused buffer
set with rotating copies. A kernel that waits on data should speed up with reuse. A compute- or
power-bound kernel can move much less HBM data without a measurable speedup.

(kt-a-check-copies)=

**Check: twice the copies.** Double the number of copies and time again. The result should change by
less than 0.5%.

### A flush before every call is a kernel too

**What we saw.** `do_bench` writes 256 MiB of zeros before every call. For the large-input skinny
GEMM, it reports 21% more time than our recommended method. Replace that flush with a 512 MiB read and the
excess falls to 0.9%; remove the flush and it is 0.5% [[a]](#kt-a-endnote-a). The writing is the
cause, not the per-call timer.

**Why.** The flush's zeros wait in the cache as changed data. When the timed kernel's own data
pushes them out, the write-back to memory happens inside the timed kernel, which is charged for work
the flush started.

**It can reverse a tuning decision.** Triton's `.cg` cache modifier makes loads keep less of what
they read in the cache. For a 512×32768×8192 GEMM, `.cg` loads take 3.2% *more* time than default
loads with rotating copies, but 6.4% *less* under `do_bench` [[a]](#kt-a-endnote-a). They push out
less of the flush's data, so less of its write-back is charged to them. An autotuner that tries
cache modifiers under `do_bench` would pick `.cg` for the wrong reason.

**It depends on the GPU.** On the MI450 series GPU we tested, the same flush caused no write-back
penalty: data written a whole cache line at a time does not stay in the cache as changed data
[[b]](#kt-a-endnote-b).

**Skipping the flush is not enough.** `do_bench_cudagraph` has no flush but reuses one set of
inputs, and in Figure 1 it reports 10% less time than our recommended method for the 64 MiB read.

**Rule.** Rotate copies instead of flushing before each call. The same goes for the kernel's code: to
measure what it adds when the code is not already cached, time the kernel among its real neighbors,
not after a flush.

```{admonition} Key takeaways, Part 2
- Rotate through enough copies of every large tensor to pass 512 MiB between two uses of a copy on MI355X, and use at least 8.
- A flush is a kernel too. A writing flush before every call added 21% to one kernel's reported time and can reverse a tuning decision.
```

(kt-a-part-3)=

## Part 3: What clock did it run at?

Suppose the timer counts only the kernel and the data is not cached, and the time still changes.
Then look at the clock.

A GPU does not run at one speed. It sets its compute clock from moment to moment, up to about
2,400 MHz on MI355X, so that the chip stays within its power and temperature limits
[[a]](#kt-a-endnote-a). A kernel's time is the number of cycles that elapse while it runs, divided by
the clock. We estimate those cycles as measured time × measured clock; the estimate includes cycles
spent waiting, for example for data. The achieved clock also matters for any ceiling you quote: the
FP16 power-bound GEMM reaches 58% of the peak computed at the maximum clock, but 88% of the peak at
the clock it actually ran at [[a]](#kt-a-endnote-a). Three things change the clock:

- **The power limit.** A *power-bound* kernel would draw more than the limit at full clock, so the
  GPU lowers the clock until it fits. Anything that lowers its power, such as input data in which
  fewer bits change, fewer instructions, a lighter neighbor or an idle gap, lets the GPU raise the
  clock again.
- **Heat.** A hotter chip can run at a lower clock, even below the power limit.
- **History.** What the GPU allows next depends on the power it drew a moment ago.

(kt-a-check-clock)=

**Check: report the clock.** While the kernel runs back to back for a few seconds, run
`amd-smi metric -g <gpu> --clock`. It prints one clock for each of the eight compute dies; use the
lowest, because a kernel ends when its slowest die finishes. This reading was within 2% of the
kernel's own clock when the kernel ran alone, but up to 44% too high when idle gaps or other kernels
fell in the sampling window [[c]](#kt-a-endnote-c). Report the clock with the time, and both clocks
when two versions differ by more than 1%. A low clock is a reason to investigate, not proof that the
kernel is power-bound. With current drivers, polling `amd-smi metric` doesn't disturb running work
[[c]](#kt-a-endnote-c).

### Unrealistic inputs change the clock, not the instructions

**What we saw.** With all-zero inputs, the FP16 power-bound GEMM reports 20% less time than with
random-normal inputs. The below-limit GEMM reports only 3.1% less, and the memory-bound large-input
skinny GEMM changes by at most 0.41% with any fill [[a]](#kt-a-endnote-a).

**Why.** The instructions are identical. With zeros, fewer bits change from one operation to the
next, the kernel draws less power, and the GPU runs it at a higher clock: 2,182 MHz against
1,589 MHz [[a]](#kt-a-endnote-a).

**Rule.** Use input data with the statistics of the real workload. Random normal is a reasonable
default for activations; the `trig_float` pattern of the Max-FLOPs post reports a time within 0.83%
of it for the power-bound GEMM [[a]](#kt-a-endnote-a).

### Before you hold the clock, ask whether the kernel will run for real

Holding or capping the clock is common advice for repeatable benchmarks. Whether it helps depends on
one question: will this kernel, with this data, ever run for real?

- **If it will, leave the clock alone.** The clock the GPU gives the kernel is part of its
  performance.
- **If it won't, as in a diagnostic test that deletes instructions, check whether the clocks
  match.** A cap can bring the two kernels' clocks closer together.

### A kernel you will run: tune it at the clock it will get

Suppose you have 384 rows to compute. Three 128-row tiles cover them exactly. Two 256-row tiles
compute 512 rows, and you throw away the last 128. Which would you pick?

We tried both in a Gluon BF16 GEMM on MI355X, with the shape of one GPU's share of the
[DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)
output projection split across two GPUs. For the larger tile, the discarded rows either copied the
last real row or were filled with zeros (Figure 5).

```{figure} ./images/figure-5-clock-and-inputs.svg
:align: center
:alt: Under a 1,750 MHz cap the 128×256 tile wins at 209.2 microseconds. Without the cap, filling the 256×256 tile's extra rows with zeros raises its clock from 1,582 to 1,678 MHz and cuts its time from 199.1 to 189.9 microseconds, beating the smaller tile's 191.8.

**Figure 5. The 128×256 tile wins under every cap that limits both tiles. With no added cap, the 256×256 tile wins, but only when its extra rows contain zeros [[c]](#kt-a-endnote-c).**
```

**With a 1,750 MHz cap, the smaller tile takes 5.2% less time than the zero-padded larger tile. With
no added cap, it takes 1.0% more.** Tuning under the cap would pick the wrong tile for uncapped
execution [[c]](#kt-a-endnote-c).

**A. The larger tile gains more from a higher clock.** A cap is a ceiling, not the clock the GPU
runs at: under the 1,750 MHz cap both tiles ran near 1,400 MHz and off the power limit, as the table
in Figure 5 shows. Without it, the smaller tile reached the higher clock (1,778 MHz) but saved less time, consistent
with more of its time spent waiting for memory.

**B. The padding changes the clock.** Both versions of the larger tile reach the power limit and do
the same matrix operations. With zeros in the discarded rows, the GPU sustains a 96 MHz higher clock
and the kernel takes **4.6% less time**. Even how you fill rows you throw away can decide which tile
wins.

**Rule.** If the workload runs uncapped, tune without an added cap. Use representative inputs and
report the clock each candidate reached.

### A kernel you won't run: when a clock cap makes a comparison fairer

How well does the power-bound GEMM hide its reads from shared memory behind matrix arithmetic? One
way to find out is to delete those reads from the compiled kernel and time it again, a test called
an *ablation*. We removed the 64 hot-loop instructions that read operands from the Local Data Share
(LDS) into registers. The matrix fused multiply-add instructions (MFMAs) then reuse values already in
the registers, so the stripped kernel no longer computes a correct GEMM.

We made two pairs of kernels, each differing only in the missing reads. In the **uncontrolled** pair
some operand registers have no value set by the kernel. In the **repeated BF16** pair we fill them
with BF16 values from the first input tiles, in both kernels.

```{figure} ./images/figure-6-stripped-kernel.svg
:align: center
:alt: Without a cap, removing LDS reads increases estimated cycles by 2.35% with uncontrolled registers but reduces them by 0.76% with repeated BF16 values. Under a 1,800 MHz cap both stripped kernels take about 1.3% fewer cycles than their respective full kernels.

**Figure 6. With no added cap, the two tests disagree on whether removing LDS reads saves cycles. When the measured clocks are close, both show about 1.3% fewer estimated cycles [[c]](#kt-a-endnote-c).**
```

**A. Why not just compare cycles?** With uncontrolled operands, removing the reads raised the clock
from 1,682 to 1,916 MHz. The stripped kernel took **10.18% less time but 2.35% more estimated
cycles**. With repeated BF16 values the clock rose less, and the stripped kernel took 0.76% fewer
cycles. Counting cycles doesn't remove the clock's effect: the global loads still run, and a memory
wait of the same duration costs more cycles at a higher clock.

**B. Under a cap the tests agree.** Under the same 1,800 MHz cap, the two kernels in each pair ran
within 11 MHz of each other, and both pairs showed about 1.3% fewer cycles. For the repeated BF16
pair, the time saved shrank from 4.27% to 1.24%. The small difference at matched clocks suggests that
this schedule hides much of the read cost; it doesn't predict a speedup for a correct GEMM.

**Rule.** For an ablation, control the operand values first. If removing instructions changes the
clock, use a cap to bring the clocks closer, and verify both readings before comparing cycles. Check
what else the cap changes: in Figure 6 the stripped kernels drew less power at the same clock, and
on MI455X a compute clock cap raised the fabric clock that memory access depends on
[[b]](#kt-a-endnote-b).

(kt-a-settle)=

### Give the GPU time to settle

Waking up the GPU and reaching a steady clock are two different parts of warm-up. Figure 7 starts
the same two BF16 GEMM shapes from cold on both GPUs, each with an optimized implementation for that
GPU: the power-bound GEMM reaches the power limit on both, and
the GLM-5 skinny GEMM stays below it on both. Each line compares a kernel with its own settled time.

```{figure} ./images/figure-7-warmup-from-cold.svg
:align: center
:alt: The first four GLM-5 skinny GEMMs take 167% more time than settled on MI355X and 175% more on MI455X. Both recover quickly. The power-bound GEMM slows again on MI355X but takes 18.1% less time over the first 40 ms on MI455X.

**Figure 7. On both GPUs the GLM-5 skinny GEMM has the larger initial penalty but recovers sooner. The power-bound GEMM takes seconds to settle. The strip in B marks a fixed 25 s warm-up and 5 s measurement [[b]](#kt-a-endnote-b), [[c]](#kt-a-endnote-c).**
```

**What we saw.** The first four GLM-5 skinny GEMMs took 167% (MI355X) and 175% (MI455X) more time than
settled, then recovered within about 2 ms. The power-bound GEMM behaves very differently on the two GPUs.
On MI355X its first launches took 45% more time, and after a brief dip a second slowdown peaked
around 4 ms. On MI455X its first launches took 3.7% less time, and 18.1% less over the first 40 ms.
Panel B shows that neither power-bound GEMM had settled at 100 ms: on MI455X the time dips again by about
5% and takes tens of seconds to return to within 0.25% of settled.

The slow part matters too. In longer FP16 runs on MI355X, the power-bound GEMM slowed by about 1%
over the first minute as the chip heated, and its clock cycles about every 33 s for reasons we have
not identified [[a]](#kt-a-endnote-a).

**Rule.** Start every measurement from the same state. Discard a warm-up, then measure until two
consecutive windows agree within your accuracy target; from cold, that came within 0.34% of the
settled level. If you need a fixed recipe and don't know the starting state, 25 s of warm-up and 5 s
of measurement (the strip in Figure 7B) stayed within 0.87% of settled [[a]](#kt-a-endnote-a).

(kt-a-check-settled)=

**Check: two windows.** Two consecutive measurement windows should agree within your accuracy target,
for example 0.25% for a reference number. The rule has the same form on both GPUs, but its numbers
have to be measured on each.

```{admonition} Key takeaways, Part 3
- Check whether the kernel reaches the power limit. An input change can raise a power-bound kernel's clock without changing its instructions.
- For a kernel you will run, tune under the workload's clock policy. An added cap can reverse the ranking.
- For an ablation, control the operands and check the achieved clocks. A cap can bring them closer.
- Warm up from a known state, and stop when two windows agree.
```

(kt-a-boost)=

## The boost after idle time

After a 5 ms pause on MI355X, the power-bound GEMM took **3.2% less time** in the first millisecond
but **7.0% more time** over the first 20 ms, compared with its time just before the pause. On MI455X
the same pause made it take **5.6% less time** over the first 20 ms. The GLM-5 skinny GEMM barely changed
on either GPU (Figure 8) [[b]](#kt-a-endnote-b), [[c]](#kt-a-endnote-c).

```{figure} ./images/figure-8-boost-after-pause.svg
:align: center
:alt: After a 5 ms pause the MI355X power-bound GEMM's clock rises briefly, then dips. Over the first 20 ms the power-bound GEMM takes 7.0% more time on MI355X and 5.6% less on MI455X. The GLM-5 skinny GEMM takes 0.1% and 0.5% more time, respectively.

**Figure 8. Whether a pause helps or hurts depends on the GPU and on the timing window. Longer pauses push the two power-bound GEMMs further apart, while both GLM-5 skinny GEMMs stay close to their pre-pause time [[b]](#kt-a-endnote-b), [[c]](#kt-a-endnote-c).**
```

**Why the result flips.** After a pause, a power-bound kernel can start at a higher clock than it can
sustain. We call that temporary rise the *boost*. On MI355X the power-bound GEMM's clock jumps right after
restart, then falls below its pre-pause level for several milliseconds (purple line in Figure 8A),
and its time peaks 23.7% above baseline at 3–4 ms. The slowdown more than offsets the initial gain.
On MI455X the boost lasts longer: the power-bound GEMM is faster than before the pause in every 1 ms
interval of panel A. After a 20 ms pause the two GPUs move about 13% and 15% in opposite directions
(Figure 8B).

**Why the GLM-5 skinny GEMMs barely change.** Before the pause, the power-bound GEMM spent almost all its time at
the power limit on both GPUs, and the GLM-5 skinny GEMM less than 0.1%. The GLM-5 skinny GEMM's clock was already
high and changed little after restart, as the
[clock and power traces](./images/bf16-recovery.svg) show. The two kernels also differ in shape and
implementation, so this comparison doesn't isolate power alone [[b]](#kt-a-endnote-b),
[[c]](#kt-a-endnote-c).

**A short burst can finish before the slowdown.** On MI355X, a burst of four FP16 power-bound GEMMs
after a gap of 0.1 to 20 ms fits inside the boost, and each takes 3 to 8% less time than back to back
[[a]](#kt-a-endnote-a). A benchmark that times short, isolated bursts reports the boost; one that
times a sustained run after the same gap reports the dip.

**Rule.** Say which idle pattern you measured. Launch back to back for a repeatable number, or
reproduce the workload's own gaps for a representative one. Report where the timer starts and stops
relative to the pause, which GPU you used and whether the kernel reached the power limit. Test with a
power-bound kernel: a test below the limit can miss the effect.

(kt-a-check-idle)=

**Check: the idle share.** In a kernel trace of your harness (`rocprofv3 --kernel-trace`), add up the
kernels' durations and compare the sum with the wall time of the region. The idle share should be
what you meant to measure: it is under 1% for graph replay, and 86% for a plain loop of the 1 MiB
read [[a]](#kt-a-endnote-a).

(kt-a-choose)=

## Repeatable or representative: choose what to reproduce

The checks in this post make a measurement repeat. They don't decide which conditions it should
reproduce. That is your choice, and it depends on the question you are asking.

### Our recommended method repeats; another GPU may not

In Figure 1, our recommended method repeats across ten fresh processes with a CV of 0.05% for the power-bound
GEMM and at most 0.62% for any kernel. Another GPU of the same node is a bigger change: across eight
MI355X GPUs, the power-bound GEMM's time differed by 2.2%, or by 4.2% with `do_bench`
[[a]](#kt-a-endnote-a).

**Rule.** Compare two versions on the same GPU, each over many separately allocated copies, and name
the GPU. Don't start other GPU processes on the node while you time: on MI355X, a process that opens
the GPU driver and exits pauses running work on every busy GPU of the node for about 0.75 ms
[[a]](#kt-a-endnote-a).

(kt-a-check-same-gpu)=

**Check: the same GPU.** Record the GPU's PCI address with every result. Both versions should have
the same one.

### What runs next to the kernel can matter more than a repeat

**A kernel below the power limit on its own can still share a power-limited GPU.** On MI355X, we
alternated launches of the power-bound GEMM with the GLM-5 skinny GEMM or the 64 MiB read, and timed
each kernel from its own GPU timestamps. With one launch of each GEMM, the power-bound GEMM took
1.0% less time than alone, and the GLM-5 skinny GEMM took **20.2% more** (Figure 9)
[[d]](#kt-a-endnote-d).

```{figure} ./images/figure-9-repeatable-vs-realistic.svg
:align: center
:alt: Bars left of zero show shorter power-bound GEMM launches; bars right of zero show longer partner launches. With one launch each, the GLM-5 skinny GEMM fills 5% of traced time and takes 20.2% more time than alone, while the power-bound GEMM takes 1.0% less. With 26 GLM-5 skinny GEMM launches, filling 53% of the time, the changes are 1.0% more and 5.7% less. With one or 16 reads, the bars again point in opposite directions.

**Figure 9. Sharing the GPU shortens the power-bound GEMM and lengthens its partner. One GLM-5 skinny GEMM per power-bound GEMM fills 5% of the traced time and takes 20.2% longer than alone; 26 fill 53% and take 1.0% longer [[d]](#kt-a-endnote-d).**
```

**Why the mix matters.** One launch each sounds balanced, but the power-bound GEMM filled 95% of the
time, so the GPU stayed at its power limit and the clock stayed close to the power-bound GEMM's own
(Figure 9, right). With 26 GLM-5 skinny GEMMs per power-bound GEMM, they filled about half the time,
power fell and the clock rose. These readings average the whole schedule, so they are consistent with the mix setting
the clock but don't give the clock during an individual launch. A fresh process repeated the pattern
[[d]](#kt-a-endnote-d). The launch counts stand in for time spent on other work; they don't
reproduce a model's kernel sequence.

Without the power-bound GEMM the effect is much smaller: alternating the GLM-5 skinny GEMM with the
64 MiB read, it took only about 1% longer than alone [[d]](#kt-a-endnote-d). The order matters too:
with equal launch counts, switching kernels every four launches instead of every launch made the read
take about 12% longer than alone, but cut the GLM-5 skinny GEMM's penalty from about 17% to 4%
[[d]](#kt-a-endnote-d).

**A real model puts the GPU in a different state.** In a Qwen3-30B-A3B run on MI355X, decode spent at
most 1.6% of its time at the power limit and prefill 14 to 76% [[a]](#kt-a-endnote-a). The
power-bound GEMM alone, in the Figure 1 runs of our recommended method, spent about 98% of its time there
[[c]](#kt-a-endnote-c). We did not time the same GEMM inside the model.
Whether timing a kernel among its neighbors changes which tile or optimization wins is a question
for a future post.

### Pick the measurement for your goal

There is no single warm-up that works for every kernel and starting state. Table 3 matches the
measurement to the question.

| Goal | What to hold fixed | Cost of one measurement | Difference from the settled level, MI355X FP16 power-bound GEMM |
|---|---|---|---|
| A quick A/B: is version 2 faster? | graph replay, rotating copies, back to back, both versions alternating on one GPU | seconds | up to 1.4% from a cold start (0.5 s warm-up, 2 s measured) |
| A tuning sweep over many configurations | the same, and start every candidate from the same state | seconds each | within 0.13% when queued straight behind the previous candidate; 0.6 to 0.9% less after 60 s of idle |
| A reference number to publish | warm up until two windows agree, then measure | tens of seconds to minutes | 0.34% from a cold start |
| What the kernel does in the model | its real neighbors and the workload's own gaps | depends on the model | not comparable |

**Table 3. A measurement for each goal [[a]](#kt-a-endnote-a).**

(kt-a-checklist)=

## Check your own harness

Each rule in this post has a check that a person, a script or a coding agent can run with public
tools. Run them on the kernel you tune most.

| Check | How | Pass |
|---|---|---|
| [The empty kernel](#kt-a-check-empty) | Time a kernel that does nothing with your harness | within 10% of the back-to-back floor: 1.55 µs on MI355X |
| [With and without the tool](#kt-a-check-tool) | Compare the wall time of the timed region with the profiler on and off | within 1% |
| [A cached run](#kt-a-check-cached) | For inputs that fit in cache, compare one reused buffer set with rotating copies | less estimated HBM traffic per launch, or a speedup for a kernel that waits on data |
| [Twice the copies](#kt-a-check-copies) | Double the number of rotating copies and time again | the result changes by less than 0.5% |
| [The clock](#kt-a-check-clock) | Read the lowest of the eight clocks while the kernel runs back to back | reported with the time; both clocks given when two versions differ by more than 1% |
| [Two windows](#kt-a-check-settled) | Compare two consecutive measurement windows | they agree within your accuracy target, for example 0.25% |
| [The idle share](#kt-a-check-idle) | In a kernel trace, compare the sum of kernel durations with the wall time | the idle share is what you meant to measure |
| [The same GPU](#kt-a-check-same-gpu) | Record the GPU's PCI address with every result | both versions have the same address |

**Table 4. The eight checks [[a]](#kt-a-endnote-a).**

### Try it

`[TRY-IT: NEEDS THE UPGRADED gfx950 TUTORIAL BENCHMARKS]` The benchmarks in
[`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials) will implement our
recommended method: graph replay of at least 4 ms, rotating copies, one read pass after filling them, a
warm-up, and the two-window stopping test.

```bash
git clone https://github.com/ROCm/gfx950-gluon-tutorials.git
cd gfx950-gluon-tutorials
# Placeholder: one command per check, with the expected output beside each.
```

## Limitations

These bound what the measurements above support:

- **Scope.** One node of each GPU. The benchmarks cover reads and BF16 and FP16 GEMMs, including
  model-shaped GEMMs on generated inputs. We did not time kernels inside GLM-5 or DeepSeek-V4-Flash.
- **Two data types and two software sets on MI355X.** The figures use BF16 GEMMs and the updated
  driver and firmware of [[c]](#kt-a-endnote-c) and [[d]](#kt-a-endnote-d). Supporting results cited
  to [[a]](#kt-a-endnote-a) use FP16 GEMMs and the earlier driver; Table 1 gives each kernel's type.
- **One process for most supporting effects.** Most supporting comparisons alternated the conditions
  in one process. Effects under about 0.5% from such runs would need one process per condition to
  confirm.
- **Diagnostic kernels.** Figure 5 compares Gluon configurations, not a library's default dispatch.
  Figure 6 uses kernels that compute the wrong result; matching their clocks does not restore the
  missing operands.
- **MI450 series.** The MI455X results come from one pre-release GPU and pre-release software
  [[b]](#kt-a-endnote-b). The GLM-5 kernel there uses a default configuration, not a tuned one.
- **The model run** used a different software stack, and we did not time the GEMM inside it.

## Summary

In this blog, you learned that a benchmark reports the kernel under the conditions the benchmark
creates, and how to read a kernel time by asking three questions:

- **What did the timer count?** In Figure 1, a timer around a plain loop reports 8.46 µs for a 1 MiB
  read that runs for 2.12 µs. Use graph replay with at least 4 ms of work per replay, and take times
  with no profiler attached.
- **Where did the data come from?** Reusing one buffer set cut the GLM-5 skinny GEMM's time by 20.7%
  and, by saving HBM power, raised the power-bound GEMM's clock (Figure 4). `do_bench`'s writing
  flush added 21% to another GEMM [[a]](#kt-a-endnote-a). Rotate enough copies to pass 512 MiB
  between uses of each.
- **What clock did it run at?** Zero-filled inputs cut a power-bound GEMM's time by 20%
  [[a]](#kt-a-endnote-a), a clock cap reversed a tile choice (Figure 5), and a 5 ms pause changed the
  next 20 ms by +7.0% on MI355X and −5.6% on MI455X (Figure 8). Report the clock, and warm up until
  two windows agree.

**Check the power limit before generalizing from one kernel.** A 5 ms pause changed the GLM-5
skinny GEMM's time by 0.5% or less, because it stays below the power limit, yet it took 20% longer
when alternated one launch at a time with a power-bound neighbor (Figure 9). Measure the kernel with the inputs, neighbors and GPU you care about: matrix
dimensions alone don't tell you whether it will reach the power limit.

**Back to the two Triton timers.** Table 5 compares each with our recommended method.

| Kernel | `do_bench` | `do_bench_cudagraph` | What differs |
|---|---|---|---|
| 1 MiB read | 198% more | 13% less | `do_bench` counts waits for the host inside each event pair; `do_bench_cudagraph` reads cached inputs |
| 64 MiB read | 22% more | 10% less | per-call timing; cached inputs |
| GLM-5 skinny GEMM | 64% more | 20% less | `do_bench` times each launch after a flush; `do_bench_cudagraph` reuses one set of weights |
| Power-bound GEMM | 9% more | 1% less | `do_bench` interleaves flushes with the GEMM; graph replay runs GEMMs back to back. The measurement windows differ too |
| Large-input skinny GEMM | 21% more | 7% less | the writing flush; we have not explained the 7% |

**Table 5. The two Triton timing functions against our recommended method. The first four rows are from Figure 1 [[c]](#kt-a-endnote-c); the large-input skinny GEMM is a separate warmed-up FP16 comparison [[a]](#kt-a-endnote-a).**

Ready to check your own harness? Run [the eight checks](#kt-a-checklist) on the kernel you tune most,
report the clock with the time, and decide whether you need a repeatable number or a representative
one.

## Additional Resources

- [`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials)
- [From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html)
- [Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
- [Using statistical methods to reliably compare algorithm performance with JAX Profiler on AMD GPUs](https://rocm.blogs.amd.com/artificial-intelligence/jax-profiler/README.html)
- [AgentKernelArena: Benchmarking AI Coding Agents for GPU Kernel Optimization on AMD Instinct GPUs](https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html)
- [rocprofv3 documentation](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/)
- [AMD SMI documentation](https://rocm.docs.amd.com/projects/amdsmi/en/latest/)

## Endnotes

(kt-a-endnote-a)=

[a] Test Environment, MI355X

Testing conducted by AMD from November 20 to December 9, 2026, on one node of eight MI355X GPUs.

*Kernels.* A 1 MiB and a 64 MiB read, and FP16 GEMMs of 64×65536×8192 (64×256 tile, the large-input
skinny GEMM), 2048×2048×8192 (256×256 tile, the below-limit GEMM) and 4096×4096×8192 (256×256 tile,
power-bound). Other kernels behind single results: an empty kernel; a 16 MiB read (the first reads
after filling the copies); a 512×32768×8192 GEMM (the cache-modifier comparison); a 4096×4096×7168
GEMM and a tiled read (the allocation comparison); and a kernel that spins on one workgroup to model
near-idle gaps. The FP16 GEMMs use AITER's gfx950 Gluon kernel (commit `2273f00f72` for the November
runs, `6350d6f0ca` for the December runs), a port of the final kernel of the Gluon GEMM tutorial. Throughput is
2·M·N·K floating-point operations per GEMM, and the peak is 1,048,576 FP16 operations per clock
cycle, which is 2,517 TFLOPS at 2,400 MHz. Inputs are random normal unless stated.

*Reference.* A graph of at least 4 ms of launches, replayed back to back over separately allocated
copies of every tensor (at least 32, and enough to pass 512 MiB between two uses of a copy), after
one 512 MiB read, with an event after every replay. The rules in the text give the minimum (8
copies, a 256 MiB read, one event pair); the reference used more.

*Protocols.* "Three fresh processes" means one process per condition and three processes for each:
the warmed-up timing-method runs behind the large-input skinny GEMM row of Table 5, the `do_bench`
flush comparisons, and the cache-modifier comparison. Other comparisons ran in one process, with the
conditions alternating in shuffled rounds of 5 s blocks, four rounds, after a warm-up that stops
when two windows agree: one set of buffers against rotating copies, input data and bursts after
gaps. The profiler comparison is one run per tool. The warm-up and starting-state results come from
separate long runs, three or more per condition. The two-window rule used 10 s windows, or 33 s for
a power-bound kernel so that each covers a whole slow clock cycle, and stopped when two agreed within
0.25%. We evaluated the fixed measurement window in nine
separate runs, three per starting state. The worst-case error adds two standard deviations to the
largest absolute bias across those states. The eight-GPU comparison ran two processes per GPU, on
all GPUs at once. Between three fresh processes, the reference's results differ by 0.02% for the
power-bound GEMM, 0.34% for the 64 MiB read and 1.3% for the 1 MiB read.

*Clocks and power* come from the GPU's 1 ms firmware metrics. Clocks are the slowest compute die's,
except where the text says the mean over the eight dies; the model run recorded only the mean.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

AMD system configuration:

- 8× AMD Instinct MI355X GPU, 288 GB HBM3E each, 1,400 W power cap
- CPU: 2× AMD EPYC™ 9575F 64-Core Processor
- Host OS: Ubuntu 24.04 (container), Linux kernel 5.15
- GPU driver: amdgpu 6.16.6
- Software: AMD ROCm™ software 7.14, PyTorch 2.13.0, Triton 3.9.0 (commit `bbe38e5742`), rocprofv3 1.3.2, AMD SMI 26.5.0
- The Qwen3-30B-A3B run: vLLM 0.32.1.dev0 on ROCm 10.2

(kt-a-endnote-b)=

[b] Test Environment, MI450 series

Testing conducted by AMD from December 10 to 16, 2026, on one node of four MI450 series GPUs.
Figures 7 and 8 use MI455X measurements from December 15, and the clock-cap comparison MI455X
measurements from December 16.

*Reference.* That of [a], except that the rotation uses at least 8 copies and passes 384 MiB of other
data between two uses of a copy (1 GiB for tensors read with non-temporal loads), after one 384 MiB
read.

*Clock cap.* On `0001:01:00.0`, our Gluon power-bound GEMM for gfx1250 (4096×4096×8192, BF16, FP32
accumulation) with its hot-loop loads removed ran with no added cap and under a 1,600 MHz cap. Its
mean compute clock was 1,427 and 1,238 MHz, and its fabric clock 1,599 and 1,789 MHz, respectively.

*BF16 kernels on MI455X.* On `0001:01:00.0` (power management firmware 02.125.15.121), we ran our gfx1250
Gluon power-bound GEMM (4096×4096×8192) and AITER's gfx1250 Gluon `gemm_a16w16` (`31f72a4081`), both with BF16 inputs and output.
For GLM-5 we used the default 64×32×256 tile (128 workgroups) because AITER had no tuned entry for
this shape.

*Figure 7, both GPUs.* We cooled each GPU until the socket temperature fell less than 0.3 °C over
30 s, with a 300 s cap. On MI355X we also waited for the mean compute clock to stay below 1,800 MHz
for 1 s. On MI455X we used temperature alone. The idle clocks just before launch were about 1,410 and
2,235 MHz, respectively. For each of three cooled starts we queued four-launch graphs for 2 s, longer
graphs for 300 s, then four-launch graphs for 2 s. Long graphs contained 32 and 576 launches on
MI355X (power-bound and skinny), 48 and 744 on MI455X. We compared short graphs with the final short phase
and longer graphs with their final minute. After 100 ms we grouped replays by midpoint into 40
intervals per decade, weighting by launch count.

*Figure 8, both GPUs.* The host queued long graphs for 29 s, then short graphs for 1 s as the
reference. For nonzero pauses we drained the queue and the host slept. At 0 ms the next graph was
already queued. We used the same graph size before and after each pause: four launches for the
power-bound GEMM and 64 on MI355X or 96 on MI455X for GLM-5. We assigned replays by midpoint and divided
total replay time by total launches. Panel A uses 1 ms timing windows; panel B uses a single 20 ms
window from restart. We report the mean and range of changes from each trial's reference, with six
trials per pause from 2 to 5 ms and three elsewhere. The clock traces in A show MI355X only, averaged
over the eight compute dies in 2 ms windows, then across trials.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

AMD system configuration:

- 4× AMD Instinct MI450 series GPUs, 432 GiB HBM4 each, 2,500 W power cap (MI455X, IFWI 113-M4500001-000B)
- CPU: AMD engineering sample (100-000001046-04)
- Host OS: Linux kernel 7.0.0
- GPU driver: amdgpu 7.1.0
- Software: ROCm 10.3.0 (October 26, 2026 build), PyTorch 2.15.0 (the ROCm 10.2 wheel), Triton 3.9.0 (commit `1910cac5e0`), rocprofv3 1.4.2, AMD SMI 27.2.0

(kt-a-endnote-c)=

[c] Test Environment, MI355X after a driver and firmware update

Testing conducted by AMD on December 10, 11, 15 and 16, 2026, on MI355X GPUs of the system in [a],
after a driver and firmware update: amdgpu 6.19.14, power management firmware 04.86.18.00, AMD SMI
26.5.0, ROCm 7.14, PyTorch 2.13.0, and Triton 3.9.0. Unless stated, the power-bound GEMM is the
4096×4096×8192 Gluon GEMM with BF16 inputs and output (AITER `6350d6f0ca`), and the GLM-5 skinny GEMM is the
FlyDSL kernel of [d].

*Figure 1 and Table 5 (December 15).* Each kernel ran on one GPU: the 1 MiB read on `0000:85:00.0`,
the 64 MiB read on `0000:e5:00.0`, the GLM-5 skinny GEMM on `0000:f5:00.0` and the power-bound GEMM on
`0000:95:00.0` (VBIOS build `00193069`, 1,400 W power limit, FlyDSL 0.4.1). We shuffled the method
order and ran ten fresh processes per method and kernel, each after 60 s of idle time. Each cell
reports the mean of the ten process results and their sample standard deviation as a percentage of
that mean. We called each Triton helper once with `return_mode="all"` and averaged all returned
samples, matching its default statistic. The event and trace methods timed one loop of about
100 ms after one untimed launch: 44,841, 8,514, 13,534 and 540 launches, respectively. For
`rocprofv3 --kernel-trace` we averaged the target kernel's dispatch durations in that loop. For
GLM-5 we prepared the compiled FlyDSL dispatch and arguments before timing so that the Python
wrapper did not run between launches. Our reference used events at replay boundaries, discarding
25 s and averaging the next 5 s. Each replay lasted at least 4 ms on average. We rotated 1,024 copies
of the 1 MiB input, 32 of the 64 MiB input, 64 of the GLM-5 weights and 32 of each power-bound GEMM
tensor. Tensors below 1 MiB stayed fixed.

*Figure 2 (December 16).* Each kernel ran on its Figure 1 GPU with the Figure 1 protocol and loop
sizes. The reduced versions used the same compiled kernel and grid: K = 1984 and 7936 are whole
numbers of K tiles, and the 62 MiB read keeps its workgroup count. As a control, the 1 MiB read was
timed against itself; every method's control interval contained zero. In each of ten repeats we
shuffled the methods and timed the full and reduced versions in back-to-back fresh processes,
alternating their order. We report the change in the mean of the ten process results and the
direction of each same-repeat pair.

*Figure 3 (December 15).* On `0000:85:00.0`, we traced three loops on one stream with `rocprofv3`
1.3.2 (`--sys-trace --selected-regions`). After an untimed pass, one event pair bracketed 32 eager
reads, four replays of 32 reads each on the same 1 MiB input, or three eager calls of the BF16
power-bound GEMM. Each panel shows 750 µs from the start of the first host launch call. For the
brackets in A and B, we subtracted the first kernel's start timestamp from the 32nd kernel's end
timestamp in the trace. In B this selects only the first replay.

*Clock accuracy (December 10).* The FP16 power-bound and below-limit GEMMs of [a], with every
workgroup reading the GPU's cycle and time counters (`s_memtime`, `s_memrealtime`) at its start and
after its last stores. Each condition ran for 60 s back to back after a warm-up, with the firmware
metrics every 1 ms and `amd-smi metric` every 5 s. Whether a command disturbs running work was tested
with a single-thread cache probe on the same GPU, 10 trials per command: with the older driver of [a]
(amdgpu 6.16.6), `amd-smi metric` paused running work on every busy GPU of the node; with amdgpu
6.19.14 it disturbed none of 10 trials.

*Clock experiments (Figures 5 and 6).* Both used the gfx950 Gluon kernel in our AITER checkout
(`6350d6f0ca`) on MI355X `0000:65:00.0`, VBIOS build `00193069`, with a 1,400 W power limit. We timed
graph replays with rotating buffers of random-normal inputs. Each clock setting ran in a separate
process. After warm-up we interleaved four rounds of shuffled 5 s blocks, excluding the first second
of each block. We set caps with `amd-smi set -L sclk max` and read the slowest compute die's clock
from the firmware's 1 ms samples.

*Figure 5 (December 16).* We used the BF16 384×64640×4096 shape in
[AITER's tuning table](https://github.com/ROCm/aiter/blob/9a9140a38afe74e1b54e11a67c60b527129d932f/aiter/configs/model_configs/dsv4_bf16_tuned_gemm.csv#L851),
which corresponds to the output projection (LM head) at tensor parallelism 2. The table selects
Torch. We explicitly ran two Gluon tiles, each with the original row clamp and an experimental mask
on loads of the left operand, which fills the discarded rows with zeros. Both tiles handle the last
columns identically. At 128 rows the mask compiles away. The outputs matched exactly on the first
buffer set we checked. Each replay used 256 launches over 256 input, four weight and 16 output
buffers. Panel A includes no added cap and caps of 1,500, 1,650, 1,700, 1,750, 1,800 and 2,080 MHz.
The last two did not constrain both tiles. For the smaller tile relative to the zero-padded larger
tile, the paired 95% confidence intervals across rounds were −5.15% ± 0.17 percentage points under
the 1,750 MHz cap and +1.03% ± 0.24 points with no added cap.

*Figure 6 (December 16).* We used the BF16 4096×4096×8192 GEMM with a 256×256 tile. The prologue
fills 64 of the 128 operand registers used by the loop. For the repeated BF16 pair only, we inserted
one wait and 128 bitwise AND instructions with an all-ones mask before the loop in both kernels.
These preserve the contents of the first 64 operand registers and copy them into the remaining
registers. We checked the disassembly: within each pair only the 64 hot-loop `ds_read_b128`
instructions were removed. Warm-up settled after 110 s at each setting. Each graph replay used 32
launches over 32 sets of buffers. Within each round we estimated cycles as time in µs × slowest-die
clock in MHz, then calculated the percentage change from the corresponding full kernel. The bars
show the mean change and the whiskers show paired 95% Student t confidence intervals over four
rounds.

*BF16 cold starts and pauses (Figures 7 and 8, December 15).* We ran both kernels on `0000:85:00.0`
for cold starts and on `0000:65:00.0` for pauses, with the same rotating buffers throughout each
sweep and the windows of [b]. For cold starts we timed four launches together to resolve the first
few launches, and compared three cold starts per kernel with each run's final four-launch phase. In
one power-bound GEMM run the longer graphs slowed down between the two measurement windows and recovered
before the reference phase. We kept that start in Figure 7A and used a separate repeat for the
settling curve in Figure 7B; using the repeat in A too would change the first 40 ms result from
+7.6% to +7.9%. For pauses we included all 36 trials per kernel. We timed the GLM-5 skinny GEMM's pauses
with 64 launches per graph, because timing just four changed the load. The supporting recovery plot
assigns replays and 1 ms firmware samples to the same 2 ms intervals and computes socket power from
energy differences.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

(kt-a-endnote-d)=

[d] Test Environment, model-shaped GEMM, buffer reuse and neighbor comparisons on MI355X

Testing conducted by AMD on December 11, 14, 15 and 16, 2026, on the MI355X system and updated
software of [c], with FlyDSL 0.4.1. The GPUs used their default compute-clock policy and a 1,400 W
power limit.

*Kernel.* The `64×4096×2048` BF16 GEMM uses the gfx950 configuration from AITER's
`glm5_bf16_tuned_gemm.csv` at `6350d6f0ca`: a `32×32×64` tile, eight pipeline stages, four waves per
workgroup, and no split-K. The two tiles along M and 128 along N give 256 workgroups. The harness
calls AITER's FlyDSL launcher with preallocated contiguous tensors and seeded random-normal inputs.
We checked its output against FP32 matrix multiplication. This is a microbenchmark of a model-tuned
kernel, not an inference run.

*Launch path (December 11).* Through AITER's public FlyDSL launcher, one event pair around a plain
loop measured 57.56 µs per call, the mean of three fresh processes, with median gaps of 54 to 58 µs
between dispatches in a kernel trace. In a separate check on `0000:65:00.0`, preparing the compiled
dispatch and its arguments once reduced the loop time from 57.36 to 6.18 µs per call (median of five
loops of 4,000 calls).

*Buffer reuse (Figure 4, December 15).* All four kernels ran on the same MI355X (`0000:95:00.0`). We
compared one buffer set with 1,024 rotating copies of the 1 MiB input, 32 of the 64 MiB input, 64 of
the GLM-5 weights or 32 copies each of A, B and C for the BF16 power-bound GEMM. We used GPU events
at graph replay boundaries, without a profiler or per-call flush. Warm-up settled after 20 s for both
reads and the GLM-5 skinny GEMM and 80 s for the power-bound GEMM. We shuffled the two 5 s blocks in each of
four paired rounds, excluded the first second of each block and averaged the four percentage changes
in time relative to rotation. The paired 95% confidence intervals for these changes were at most
±0.16 percentage points. For each condition, we multiplied the mean GPU-wide HBM bandwidth from the
1 ms firmware metrics (`DramBandwidthAcc`) by the mean time per launch. These estimates include all
HBM traffic during the measurement windows, reads and writes; they are not cache hit rates. To
attribute the remaining traffic (December 16), we repeated both GEMMs with only the output rotating:
the traffic per launch then matched the output's size, 32 MiB for the power-bound GEMM and 0.5 MiB
for GLM-5.

*Launch counts (Figure 9 and the equal-count comparison, December 15).* A ratio sweep (Figure 9) and
an equal-count grouping sweep (1:1 to 4:4) ran on `0000:65:00.0` in separate processes, with the
BF16 power-bound GEMM of [c]. Each kernel used the same buffer
rotation alone and in a mix, on one stream. We warmed up by replaying the shuffled schedules until
two consecutive windows agreed within 0.25%: 189 s for the ratio sweep and 72 s for the grouping
sweep. This tests the mix, not thermal equilibrium for each schedule. We then ran five shuffled
rounds of 3 s blocks, tracing 0.25 s of graph submissions in each measured block with
`rocprofv3 --kernel-trace`. Each kernel's time is the mean of its own dispatch durations, compared
with its solo mean in the same round. The share of traced time is the sum of a kernel's dispatch
durations divided by the span from the first dispatch's start to the last dispatch's end. Socket
power and the mean clock across the eight compute dies are averaged over each block after its first
second, then across rounds; they are not readings for an individual dispatch. As a control, we
replayed the identical power-bound GEMM graph on the same buffers under a second label: its mean
change was −0.09% (−0.44% to +0.16% over five rounds). Repeating both sweeps in fresh processes on
the same GPU gave a GLM-5 skinny GEMM change of +19.0% at 1:1 and +1.2% at 1:26, and a control change of
−0.03%. In the grouping sweep, the read took 0.6% longer than alone at 1:1 and 12.4% at 4:4 (0.9%
and 12.3% in the repeat), and the GLM-5 skinny GEMM 16.6% and 4.4% (21.2% and 4.3%).

*Below-limit pair (December 14).* On the same GPU, two fresh processes used the same single-stream
graph, buffer rotation and trace protocol, each warming up on its own schedules for 48 s before five
measured rounds. Neither process launched the power-bound GEMM. Each included both solo graphs, an
identical repeat of each, and 1:1, 2:1, 1:2 and 4:4 sequences (GLM-5 skinny GEMM launches : reads). At 1:1
the GLM-5 skinny GEMM took 1.03% and 0.95% longer than alone in the two processes, and the read changed by
+0.28% and −0.01%. The power limit was active about 1.3% of the time, against at least 99.9% in the
two-GEMM pairs. Across all four schedules, the GLM-5 skinny GEMM took 0.86 to 1.08% longer and the read
stayed within 0.3% of its solo time.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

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
