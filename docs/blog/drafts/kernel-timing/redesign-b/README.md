---
blogpost: true
blog_title: "From a Naive Loop to a Repeatable Kernel Time: A Benchmarking Ladder for AMD Instinct GPUs"
date: "DD Mon 2027"
author: "Author One, Author Two"
thumbnail: 'kernel-timing-b-thumbnail.png'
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

<!-- Draft B, "the ladder". Claim IDs in comments refer to ../outlines/claims_inventory.md. -->

On an AMD Instinct™ MI355X GPU, Triton's `do_bench` reports 4% more time than
`do_bench_cudagraph` for a power-bound GEMM, 30% more for a skinny, memory-bound GEMM, 33% more
for a short GEMM, and 37% more for a 64 MiB read, with the same kernels and data
[[a]](#redesign-b-kernel-timing-endnote-a). Neither tool is wrong: each measures a different set of
conditions. There is no single true kernel time. <!-- H7 -->

Even a benchmark that never changes can disagree with itself. Three runs of a simple event-timed
loop spanned 2 to 31%, depending on the kernel. The settled protocol at step 4 narrowed that
range to 0.02 to 1.3% in three fresh processes
[[a]](#redesign-b-kernel-timing-endnote-a). Here is what changed on the way to that reference.
<!-- LD0, LD5 -->

```{figure} ./images/figure-1-ladder-results.svg
:align: center
:alt: Five successive harness conditions are compared with Step 4. The naive loop reports 699% more time for the 1 MiB read, 62% more for the 64 MiB read, and 27.5% less for the power-bound GEMM. The two reads are within 1% of their reference from Step 2 onward.

**Figure 1. Changing the harness can raise or lower the reported time. Each panel starts its bars at the Step 4 reference and uses its own horizontal scale. Step 5 summarizes the spread of the Step 4 trials [[a]](#redesign-b-kernel-timing-endnote-a).**
```
<!-- LD0 to LD4 -->

For the 1 MiB read, the spread across three processes dropped from 31% at step 0 to 1.3% at
step 4. The bars show changes in mean time, not changes in spread [[a]](#redesign-b-kernel-timing-endnote-a).

Follow the sequence to diagnose your own benchmark:

0. [Start with the event-timed loop](#redesign-b-step-0-the-naive-benchmark).
1. [Time the GPU, not the host](#redesign-b-step-1-time-the-gpu-not-the-host).
2. [Give every run cold data](#redesign-b-step-2-give-every-run-cold-data).
3. [Use realistic input data](#redesign-b-step-3-use-realistic-input-data).
4. [Warm up from the same start](#redesign-b-step-4-warm-up-long-enough-from-the-same-start) to establish the reference.
5. [Check repeatability and compare on one GPU](#redesign-b-step-5-compare-on-one-gpu-with-many-copies).

After the ladder, see what [idle time](#redesign-b-the-boost-after-idle-time) does to the next dispatch, how
to avoid [misreading a result](#redesign-b-detours-interpreting-a-result), and when to choose
[a repeatable or a workload-realistic measurement](#redesign-b-the-top-step-is-a-choice).

This post is for kernel developers, compiler engineers, and anyone writing or running a benchmark
harness, including coding agents that tune kernels. No hardware background is required. We use
GEMMs based on the [Gluon GEMM tutorial](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html).
[Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
sets out the conditions for measuring peak GEMM throughput; here, we measure how each change to
the benchmark affects three kernels.

## The ladder

A kernel is *launch-bound* when it runs for less time than the host needs to launch the next one,
*memory-bound* when memory traffic sets its time, and *power-bound* when the GPU lowers its clock
to stay within its power budget. A timing method *reports* a time; when we say a kernel *runs for*
a duration, we mean the interval between its own start and end timestamps. “X% faster” means X%
less time. *Cold data* describes cache state; a *cold* or *hot GPU* describes the state the device
starts in.

**How to read the results.** *Ladder result* compares the cumulative steps with step 4; minus
means less measured time and plus means more. *Separate experiment* means a different run, with
its own baseline. The effects are not additive: we remove host delays first because they can
obscure cache effects for short kernels, and the effect of input values is strongest once a
kernel is power-bound. Step 4 is a reference condition, not a claim about the true time.

(redesign-b-step-0-the-naive-benchmark)=

### Step 0: the naive benchmark

**Ladder result.** Against step 4, the loop reports −27.5% for the power-bound GEMM (at
2,130 MHz), +62% for the 64 MiB read, and +699% for the 1 MiB read. Across three runs, the
respective ranges are 2.3%, 23%, and 31% [[a]](#redesign-b-kernel-timing-endnote-a).

**Method.** Start from an idle GPU, warm up for 10 launches, then time 100 launches with one
event pair per kernel. Reuse the same buffers and leave the inputs unfilled in this example.
The measured ladder uses zeros to represent that starting condition.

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

**Why.** The harness mixes several effects in one number. Per-call timing can include launch
delays, reusing buffers can warm the cache, and the inputs and starting state can alter the
GPU's clock. Those effects need not push the reported time in the same direction.

**Allocation check.** Fresh `torch.empty` allocations were almost entirely zero-filled in the
Step 0 processes [[a]](#redesign-b-kernel-timing-endnote-a). That is not a guarantee: a reused allocation can hold
data left behind by a previous tensor.
`[STEP 0: NEEDS PUBLIC EXAMPLES of harnesses that time unfilled inputs, or switch step 0 to torch.randn]`
<!-- LD0 -->

**Rule.** Use this loop as a baseline for diagnosing the harness. Record the event placement,
buffer reuse, input initialization, and GPU starting state before drawing a conclusion.

**Check.** Repeat the baseline in fresh processes and report the spread, so you can tell
whether a change to the harness improves repeatability.

```{note}
**Where the Triton functions sit on the ladder.** `do_bench` is close to this harness, but warms
up for 25 ms, measures for 100 ms, and adds a writing flush before every call. On MI355X, it
reports 21% more time than the reference for a skinny GEMM, largely because of that flush
[[a]](#redesign-b-kernel-timing-endnote-a). `do_bench_cudagraph` already takes step 1, but not step 2.
`do_bench_proton` excludes launch delays from the reported time but keeps the flush. Triton's
autotuner uses `do_bench` by default, so these choices can also change which configuration it
selects.
```
<!-- H6, H7, H8 -->

(redesign-b-step-1-time-the-gpu-not-the-host)=

### Step 1: time the GPU, not the host

**Ladder result.** The 1 MiB read goes from +699% to −14.9% relative to step 4, and the 64 MiB
read from +62% to −10.2%. The power-bound GEMM, which was not launch-bound, moves from −27.5%
to −29.0%. The buffers are still reused and zero-filled [[a]](#redesign-b-kernel-timing-endnote-a).

**Method.** Capture at least 4 ms of launches in a graph. Replay it once to warm up, then put
one event pair around enough replays for at least 100 launches. This changes both batching and
where the harness records its events.

**Why.** When a kernel finishes before the host can launch the next one, a timer around the loop
includes the idle gap. Graph replay lets the GPU run the recorded sequence back to back.

**Separate experiment.** With one event pair around a plain loop on MI355X, the timer reports
9.4 µs per dispatch for the 1 MiB read. The kernel runs for 2.95 µs by its own timestamps, and graph
replay reports 2.72 µs per dispatch. We measured host launch times of 2.5 µs from C++ and 7.2 µs
through Triton. In the MI450 loop-versus-graph test, the methods agreed within 0.1% for kernels of
12 µs and longer. That does not make per-call timing equivalent: on MI355X, the per-call
`do_bench` runs of the 64 MiB read with a read or write flush report 23 to 26% more time than the reference
[[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b).

**Rule.** Put at least 4 ms of work in each graph. On MI355X, a replay adds 2.4 to 3.3 µs of GPU
time, less than 0.1% of a 4 ms graph [[a]](#redesign-b-kernel-timing-endnote-a).

**Check (K1).** Time an empty kernel with your harness. It should report within 10% of the
back-to-back floor: 1.55 µs on MI355X. Our graph reports 1.56 µs; the plain loop reports 9.3 µs
and fails [[a]](#redesign-b-kernel-timing-endnote-a).
<!-- LD1, T1, T2, T5, T6, F1b -->

```{figure} ./images/figure-2-loop-vs-graph.svg
:align: center
:alt: On a common 180 microsecond scale, a plain loop shows one host launch for each short GPU kernel, with idle gaps. Graph replay shows two host launches, each driving 16 consecutive GPU kernels.

**Figure 2. The host queues a second graph while the first is running. These are `rocprofv3 --sys-trace` excerpts of the 1 MiB read; tracing lengthens the host calls, and back-to-back kernels appear at the trace’s minimum duration. Use the trace for the launch pattern and the untraced runs for the timings [[a]](#redesign-b-kernel-timing-endnote-a).**
```

(redesign-b-step-2-give-every-run-cold-data)=

### Step 2: give every run cold data

**Ladder result.** The 64 MiB read goes from −10.2% to −0.6% relative to step 4 and the 1 MiB
read from −14.9% to −0.1%. Both are now within 1% of the reference. The power-bound GEMM goes
from −29.0% to −19.8% [[a]](#redesign-b-kernel-timing-endnote-a).

**Method.** Rotate through copies of every tensor, outputs included, so successive calls use
different buffers. Read 512 MiB once after initializing the rotation, before timing it. The
input values are still zeros at this step.

**Why.** Repeated calls on one set of buffers can read data from cache instead of memory. For a
power-bound kernel, the reduced memory traffic can also lower power draw and raise the clock.

**Separate experiment.** Relative to rotation, replaying one set of buffers reports 9.9% less
time for the 64 MiB read, 9.4% less for a GEMM below the power limit, and 5.3% less for the
power-bound GEMM. For that last GEMM, memory traffic drops from 908 to 139 GB/s and the clock
rises from 1,681 to 1,718 MHz [[a]](#redesign-b-kernel-timing-endnote-a).

**Rule.** Rotate rather than flush between calls. Use at least eight copies and pass twice the
size of the GPU's largest cache between uses of the same copy: 512 MiB on MI355X and 384 MiB
on MI450. On MI355X, make one read pass after writing the buffers and before timing. Without it,
the first 224 to 256 MiB of reads measure longer than later ones. On another GPU, check whether
its first dispatches after filling the buffers also report more time
[[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b).

**Checks (K2, K3).** For a memory-bound kernel, a deliberately warm run should measure less time
than your cold run. Double the copies and time again: the result should change by less than
0.5%. On MI355X, no public counter distinguishes cold and warm runs, so check by timing.
<!-- LD2, R1, R3, R4 -->

#### Why not flush every time?

A flush inserts a kernel between the kernels you intend to time. On MI355X, some of the data a
writing flush changes is written back while the timed kernel runs. A one-time read pass after
initialization prepares the rotating buffers without inserting work between timed calls.

- **A writing flush can inflate time.** For the skinny GEMM on MI355X, `do_bench` reports 21% more
  time than the reference; using a same-size read flush instead reports 0.9% more.
  `do_bench_proton` uses the same writing flush as `do_bench`.
- **It can reverse a tuning decision.** For a compute-bound 512×32768×8192 GEMM, `.cg` loads
  measure 3.2% more time than default loads with rotation, but 6.4% less under `do_bench`.
  The writing flush favors loads that keep less data in cache, so an autotuner testing these
  modifiers could choose `.cg` for the wrong reason.
- **What a flush does depends on the GPU.** On the pre-release MI450 we tested, stores of whole
  cache lines don't allocate in L2. `do_bench`'s flush writes whole lines, so it leaves the inputs
  it times in L2, the same as no flush.
- **Skipping the flush is not enough.** `do_bench_cudagraph` also reuses one set of inputs. It
  reports 10% less time than the reference for the 64 MiB read and 15% less for a short GEMM.
- **Cold instructions are a different test.** On MI355X, flushing the instruction cache increases
  the measured time of long straight-line code by 4 to 5%, while evicting code with real work
  increases it by 6 to 23%, both relative to warm code. On MI450, an instruction-cache flush before every dispatch
  increases the time of the GEMM below the power limit by 10 to 13%, against 1 to 3% for rotating
  copies of its code or 8 or more different kernels in between: the GPU skips its launch-time code
  prefetch for a kernel among the last 5 to 8 programs it ran, and the flush keeps the GEMM there.
  To measure the cost of cold code, time the kernel among its real neighbors.

These are separate comparisons, not changes to the cumulative ladder
[[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b).
<!-- F1a, F5, H8, F7, F1c, F3, F6 -->

(redesign-b-step-3-use-realistic-input-data)=

### Step 3: use realistic input data

**Ladder result.** The power-bound GEMM goes from −19.8% to +4.3% relative to step 4. Random data
lowers its clock from about 2,000 to 1,477 MHz; the short measurement starts straight after idle
and includes a period of lower clock than the settled run. The reads remain within 1% of the
reference [[a]](#redesign-b-kernel-timing-endnote-a).

**Method.** Replace zero-filled inputs with random normal inputs.

**Why.** Data with less switching activity draws less power. For a power-bound kernel, that
lets the GPU raise its clock. A higher clock can reduce time even when the kernel uses more
cycles.

**Separate experiment.** On MI355X, zeros make the power-bound GEMM measure 20% less time than
random normal inputs even though it needs 6.5% more cycles: its clock rises from 1,666 to
2,227 MHz. The memory-bound GEMM's time varies by less than 0.41% across fills; zeros change the
time of the GEMM below the power limit by 3.1%. The power-bound GEMM with the `trig_float` pattern
from the Max-FLOPs post measures within 0.83% of random normal. On MI450, zeros reduce the
power-bound GEMM's measured time by 33% relative to random normal
[[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b).

**Rule.** Use inputs with the statistics of the workload. Random normal is a reasonable default
for activations.

**Check (K4).** Report the measured clock with the time. Sample `amd-smi metric` at a few
points in a separate long run, away from a short timed region. The zero-filled power-bound GEMM
on MI355X reported a clock about 560 MHz higher than with random data
[[a]](#redesign-b-kernel-timing-endnote-a).
<!-- LD3, I1, I1b, I2 -->

Input values are only one way to change the clock. Fewer instructions, lighter neighbors, and
idle time can also reduce power draw. Heat can lower the clock even below the power limit: on
MI450, a flush or a power-bound neighbor increases the measured time of a GEMM below the limit by
3.6% and 2.8%, respectively, versus running alone. The effect of idle time depends on the GPU,
as [the boost section](#redesign-b-the-boost-after-idle-time) shows [[b]](#redesign-b-kernel-timing-endnote-b).
<!-- F2, N2 -->

```{figure} ./images/figure-3-time-vs-clock.svg
:align: center
:alt: A scatter plot shows dispatch time against measured clock for a power-bound GEMM. Random normal inputs report about 187 microseconds; zeros report about 149 at a higher clock. Uncapped conditions and capped runs are shown alongside guides for constant cycle counts.

**Figure 3. For this power-bound GEMM, zeros reach a higher clock than random normal inputs and report less time despite using more cycles. The guides show what time would be at the same cycle count [[a]](#redesign-b-kernel-timing-endnote-a).**
```

(redesign-b-step-4-warm-up-long-enough-from-the-same-start)=

### Step 4: warm up long enough, from the same start

**Ladder result.** This step establishes the measured reference. The power-bound GEMM settles
at 187.05 µs per dispatch, compared with 195.1 µs at step 3 (+4.3%). The 64 MiB and 1 MiB reads
settle at 11.78 and 2.25 µs, respectively, within about 0.2% of step 3
[[a]](#redesign-b-kernel-timing-endnote-a).

**Method.** Keep the graph replay, rotation, and realistic inputs. Warm up before timing and
use a stopping test based on consecutive measurement windows. Then time eight blocks of 5 s
each instead of the short measurement at step 3.

**Why.** Running straight after idle and running behind heavy work start the GPU in different
clock and thermal states. A short measurement can reflect that starting state more than the
settled run.

**Separate experiment.** From a cold MI355X, the result of a 2 s measurement after a 0.5 s warm-up
differs by up to 1.4% from the run's late level (the mean of its last minute). Measured time rises
by 0.8 to 0.9% over the first 60 s as the GPU heats. The clock also oscillates with a period of
about 33 s and an amplitude of 0.06 to 0.21% in measured time. In a separate starting-state comparison, a short measurement
queued directly behind heavy work was within 0.13% of its late level. After 60 s of idle, it
differed by 0.6 to 0.9%, comparable to the cold start [[a]](#redesign-b-kernel-timing-endnote-a).

**Rule.** Start comparisons from the same state and warm up long enough for the accuracy you
need. For the MI355X reference, we stop when two consecutive windows agree within 0.25%
[[a]](#redesign-b-kernel-timing-endnote-a).

**Check (K7).** Verify that two consecutive measurement windows agree within your accuracy
target. Measure the warm-up required on your GPU.
<!-- LD4, S1, S2, S3, S6, W2 -->

MI450 settled sooner and did not show the slow cycle. In four cold starts, the power-bound GEMM
was within 0.25% of its late level after 16 to 32 s, and within 0.05% after 34 to 136 s; the
longest was the one start whose neighboring GPUs were busy. A 20 s warm-up and a 5 s measurement
read 0.17 to 0.27% less time than the late level in every start
[[b]](#redesign-b-kernel-timing-endnote-b). <!-- S3, S4, S5 -->

```{figure} ./images/figure-4-warmup-from-cold.svg
:align: center
:alt: MI355X's mean time per dispatch peaks about 40% above its late level in the first few milliseconds, while one MI450 run stays about 21% below its late level for the first 40 milliseconds. A zoom shows both approaching their late levels over tens of seconds.

**Figure 4. The first milliseconds and the later thermal drift are different effects. The blue curve aggregates three MI355X cold runs; the orange curve is the MI450 cold start that took longest to settle [[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b).**
```

(redesign-b-step-5-compare-on-one-gpu-with-many-copies)=

## Step 5: compare on one GPU, with many copies

Step 4 ends the timing ladder. Step 5 checks how much those same trials varied across fresh
processes and asks which conditions must stay fixed when you compare versions. It introduces
neither a new run nor a new reference time.

**Repeatability result.** In three fresh processes on one named GPU, step 4's ranges were
0.02% for the power-bound GEMM, 0.34% for the 64 MiB read, and 1.3% for the 1 MiB read. Step 0's
ranges were 2.3%, 23%, and 31%, respectively [[a]](#redesign-b-kernel-timing-endnote-a).

**Method.** Compute the range across the three step 4 trials on the same GPU. Each trial
already used a fresh process and separately allocated rotating copies.

**Why.** Repetition on one GPU measures the spread of the method itself. It does not tell you
what would happen if the two versions used different devices or if each were represented by
only one allocation.

**Separate experiments.** Keeping the GPU and data fixed but changing the allocation changes
a GEMM's measured time by up to 1.65% with one set of buffers, versus about 0.2% with an
eight-set rotation. Across the eight GPUs of one node, the power-bound GEMM's measured time
differs by 2.2% under our protocol and by 4.2% with `do_bench`
[[a]](#redesign-b-kernel-timing-endnote-a).

**Rule.** Compare versions on one named GPU and use many separately allocated copies.

**Checks (K3, K8).** Confirm that doubling the copies changes the result by less than 0.5%.
Record the GPU's PCI address with every result and confirm it is the same for both versions.
<!-- LD5, A2, X1, X1b -->

(redesign-b-the-boost-after-idle-time)=

## The boost after idle time

A short pause before a power-bound kernel can temporarily raise its clock. We call that rise the
*boost*. The useful question is how long it lasts, and what happens after it.

### The first replay and the next 20 ms

On MI450, the boost lasts about 20 ms. Relative to the run before the pause, throughput over the
next 20 ms is 18 to 19% higher after a 20 ms pause, about 6% higher after a 5 ms pause, and
unchanged within 1% after 0.5 ms or less [[b]](#redesign-b-kernel-timing-endnote-b). On MI355X, the boost lasts about one replay of four dispatches
(about 0.75 ms), then the clock falls below its steady level for about 20 ms. After the same
5 ms pause, throughput over the next 20 ms is about 6% lower than before the pause. After 60 s
of idle, the first MI355X replay runs longer than steady state instead: 349 versus about
188 µs per dispatch. MI450 also boosts from cold
[[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b).
<!-- G2, G4, G5, G6 -->

```{figure} ./images/figure-5-boost-after-pause.svg
:align: center
:alt: After a 5 millisecond pause, MI355X's first replay reports less time and the following ones report more, while MI450 reports about 6% less time for about 20 milliseconds. Over the first 20 milliseconds, the estimated dispatch rate is about 6% lower on MI355X and about 6% higher on MI450, each relative to its pre-pause reference. On MI450 the gain grows with the pause, to 18 to 19% after 15 to 20 milliseconds.

**Figure 5. A shorter first replay does not guarantee a higher dispatch rate over the next 20 ms. In the upper panel, the orange curve averages four MI450 runs in 1 ms bins. The lower panel estimates the rate using two time bins for MI355X and ratios of replay medians for MI450; MI450 intervals span test conditions, not individual runs [[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b).**
```

### Decide whether to include the gaps

In a separate MI355X test, we timed each GEMM in a four-dispatch burst by its own timestamps.
Relative to back-to-back execution, the burst measures 5.5 to 8% less time per power-bound
GEMM after a near-idle gap of 100 µs to 1 ms, and 3 to 4.5% less after 5 to 20 ms. In contrast,
the GEMM below the limit measures 1.2 to 1.7% more time after long gaps. A separate burst test
of a memory-bound read found no change within 0.6% [[a]](#redesign-b-kernel-timing-endnote-a).

With host gaps and per-call events, the timer reports anywhere from 1.8% less to 15.6% more
time for the power-bound GEMM than back to back. That timer can include gaps and GPU
wake-up [[a]](#redesign-b-kernel-timing-endnote-a).
<!-- G11, G10, G1 -->

**Rule.** Specify the idle pattern. Back-to-back dispatches give you a repeatable comparison;
the workload's own gaps can give you a result closer to what it sees.

**Check (K6).** In a kernel trace of the same harness, compare the sum of kernel durations with
the region's wall time. The idle share should match what you meant to measure: near zero for
back-to-back dispatches, or the workload's own pattern.

### Can scheduling use the boost?

On MI450, a 1 s burst of the power-bound GEMM after 20 ms of idle or light work recovers about
80% of its cold-start boost: about 17% less time over the first 20 ms than at steady state.
After a GEMM below the power limit it recovers 77%; after only 1 to 2 ms it recovers 4 to 17%
[[b]](#redesign-b-kernel-timing-endnote-b). On MI355X, after 50 ms of a 600 W load, the first replay
measures 8.5% less time (173.5 versus 189.6 µs per dispatch with no gap), yet throughput over the
next 5 ms is 11.7% lower [[a]](#redesign-b-kernel-timing-endnote-a). <!-- G7, G8 -->

Putting a power-bound kernel after light work could help on MI450. Whether a scheduler or a
model's kernel order can plan for that boost remains open. On MI355X, the benefit in this
comparison is confined to the first replay.

(redesign-b-detours-interpreting-a-result)=

## Detours: interpreting a result

The ladder gives you a baseline. Four other choices can make you draw the wrong conclusion from
a timing result, even if you have fixed the harness.

### Profilers that change the run

**Evidence.** On MI355X, `rocprofv3 --pmc` reports 8.6 to 10.3% less time for the power-bound
GEMM than the uninstrumented run, while the run's wall time is 14 to 29% longer. On MI450,
the reported time is 15 to 16% shorter and wall time is 1.9 to 3.0 times as long, while a thread
trace of three dispatches, with the kernel trace, lengthens the power-bound GEMM's later
dispatches by only 0.9%. Counter collection inserts idle time, which can raise the clock for
individual power-bound dispatches.
In a separate test, with one event pair per kernel, the loop's wall time is 3 to 43% longer
than the sum of its per-kernel times [[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b).
<!-- P1, P1b, P2, T8 -->

**Rule.** Take benchmark times from an uninstrumented run. Use the kernel trace for
per-kernel times only for kernels that run longer than about 5 µs, and use counters for counts,
not for time [[a]](#redesign-b-kernel-timing-endnote-a).

**Check (K5).** Compare the timed region's wall time with and without the tool; it should agree
within 1%.

`do_bench_proton` uses the kernels' own timestamps, so its reported times exclude launch delays
but still reflect the flush. On AMD GPUs it needs `ROCR_VISIBLE_DEVICES` rather than
`HIP_VISIBLE_DEVICES`. It increases the time of other short kernels in the same process, so
measure those kernels in a separate process. <!-- H8, H9 -->

### Capping the clock

**Evidence.** A cap is not a lock. Capped at 1,670 MHz, the clock the power-bound GEMM reaches
uncapped, it runs at about 1,390 MHz and measures 18.6–18.7% more time than uncapped across
three runs (see [Figure 3](#redesign-b-step-3-use-realistic-input-data)). Under a cap, blocks of work settle
at one of two clock levels depending on what ran
before. Zeros reduce measured time relative to random data by 20% uncapped, 12% at a 1,670 MHz
cap, and 0 to 4% at 1,700 MHz across three runs. With a cap, the difference in cycles stays
between 0.6 and 1.5% [[a]](#redesign-b-kernel-timing-endnote-a). <!-- L1, L1b -->

**Rule.** Time at the default clock, report the measured clock, and compare work in cycles.

### The roofline at the boost clock

**Evidence.** The power-bound GEMM reaches 58% of peak throughput when you compute the peak at
the boost clock, versus 84% when you use its measured clock [[a]](#redesign-b-kernel-timing-endnote-a).
<!-- Q1 -->

**Rule.** Draw the roofline at the measured clock.

### Deleting instructions to find the bottleneck

**Evidence.** With realistic operands, removing main-loop loads from the power-bound GEMM
reduces measured time by 12.8% on MI355X versus the original kernel: cycles fall by 2.3% and
clock rises by 12.1%. On MI450 the measured time falls by 13.5%, with 4.1% fewer cycles. With
stale operands, the clock rises by up to 27% [[a]](#redesign-b-kernel-timing-endnote-a),
[[b]](#redesign-b-kernel-timing-endnote-b). <!-- D1, D1s, D2 -->

**Rule.** Compare stripped kernels in cycles at the real kernel's clock, with realistic
operands.

(redesign-b-the-top-step-is-a-choice)=

## The top step is a choice

The ladder ends at a repeatable number for a kernel alone. Whether you should use that number
depends on the decision you need to make.

**The isolated measurement repeats.** In a separate repeatability study from the ladder,
MI355X's power-bound GEMM had a standard deviation of 0.083% across cold, hot, and hot-then-idle
starts, and a mean within-GPU range of 0.19% across eight GPUs tested in two processes each. On MI450, the cold-start protocol
measured a median 0.17% from its own hot result
[[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b). <!-- RP1 -->

**It also ranks a known change the right way.** With two fewer K tiles (3.1% less work), seven
MI450 GEMM shapes, each measured in its own process, took 2.8 to 3.3% less time, ranked correctly in
21 of 21 pairs. Single pairs scattered by about ±0.4%, so an improvement of about 0.5% needs several
repeats of each version [[b]](#redesign-b-kernel-timing-endnote-b). <!-- W3 -->

**Changing the allocation or GPU can matter more than repeating the run.**

| Compared | MI355X | MI450 |
|---|---|---|
| Same GPU, same memory, re-measured minutes apart | within 0.08 to 0.09% | within 0.03 to 0.05% |
| Same GPU, same data in a new allocation | single sets up to 1.65% apart for a GEMM (1.4% for a read); an 8-copy rotation about 0.2% | 8-copy rotations 0.15% apart below the limit, no difference when power-bound |
| Another GPU in the same node, at the same time | 2.2% for the power-bound GEMM; 4.2% with `do_bench` | 1.5% for the power-bound GEMM, 3.6% below the limit |

**Table 1. How much the same kernel's measured time differs between memory, allocations and GPUs [[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b).**
<!-- A1, A2, R5, A3, X1, X1b, X2 -->

This is why step 5 compares two versions on the same GPU, with many separately allocated copies.

**The neighboring kernels can change the answer.** On MI355X, the power-bound GEMM measures
9.0% less time next to a light kernel than it does alone, as its clock rises from 1,694 to
2,163 MHz. Next to a 64 MiB read it measures 6.5% less time; next to another power-bound GEMM it
is unchanged within 0.1%. On MI450, straight after a read, it measures 3.7% less time than alone
[[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b). <!-- N1, N2 -->

The isolated benchmark also puts the GPU in a different state from a real model. In
Qwen3-30B-A3B on MI355X, decode runs at 2,340 to 2,390 MHz with the power limit active 0 to
1.6% of the time; prefill runs at 1,790 to 2,310 MHz with the limit active 14 to 76% of the
time. The GEMM alone, back to back, runs at 1,660 to 1,750 MHz with the limit active 96 to
100% of the time. We did not time the same GEMM inside the model
[[a]](#redesign-b-kernel-timing-endnote-a). <!-- M1 -->

```{figure} ./images/figure-6-repeatable-vs-realistic.svg
:align: center
:alt: The mean within-GPU range is 0.19% across eight GPUs tested in two fresh processes each. A separate one-process-per-GPU run spans 2.2%. In the neighbor experiment, lighter work reduces the GEMM's time by up to 9% relative to running alone.

**Figure 6. The upper panel compares spreads for the isolated timing recipe. The lower panel compares neighbor conditions with their own no-neighbor baseline. These are separate experiments [[a]](#redesign-b-kernel-timing-endnote-a).**
```

**The open question.** Does timing a kernel among its neighbors change which tile size or
optimizations win? We will investigate that in a future post. For now, pick the measurement
that fits your goal:

| Goal | What to fix | Cost per measurement | Worst offset from cold, MI355X | Median shift from cold to hot, MI450 |
|---|---|---|---|---|
| Quick A/B: is version 2 faster? | graph replay, rotation, back to back, both versions interleaved on one GPU | seconds | up to 1.4% (0.5 s + 2 s) | 0.35% (10 s + 2 s) |
| Tuning sweep over many configurations | the same, and start every candidate from the same state | seconds each | within 0.13% queued behind the previous candidate; 0.6 to 0.9% after 60 s idle | depends on what ran before |
| A repeatable reference number | a warm-up long enough to settle, then stop when two windows agree | tens of seconds to minutes | 0.34% | 0.17% (20 s + 5 s) |
| What the kernel does in the model | time it among its real neighbors, with the workload's own gaps | depends on the model | not comparable | not comparable |

**Table 2. A recipe for each goal. The two GPU columns measure different things, from different runs; don't compare them with each other [[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b).**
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

The naive loop reported 699% more time than the reference for the launch-bound read. Graph
replay removed the host from that measurement, and rotating buffers brought both reads within
1% of the reference. For the power-bound GEMM, realistic inputs shifted the result by about
24 percentage points, from 19.8% below the reference to 4.3% above it; settling the GPU in step 4
established the reference. Step 5 verified that the same protocol repeated within 0.02 to 1.3%
across three fresh processes on one GPU [[a]](#redesign-b-kernel-timing-endnote-a).

Repeatable is not the same as representative. A 5 ms pause changed throughput over the next
20 ms by about 6% in opposite directions on MI355X and MI450, and the same MI355X GEMM
measured 9% less time next to a light kernel than alone
[[a]](#redesign-b-kernel-timing-endnote-a), [[b]](#redesign-b-kernel-timing-endnote-b). Use the checklist to diagnose
your harness, report the clock with the time, and choose a baseline that answers your question.

### Try it

`[TRY-IT: NEEDS THE UPGRADED gfx950 TUTORIAL BENCHMARKS]` The planned tutorial benchmarks in
[`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials) will expose the
timing changes and the repeatability check.

```bash
git clone https://github.com/ROCm/gfx950-gluon-tutorials.git
cd gfx950-gluon-tutorials
# Placeholder: the harness at each step, one flag per step, with the expected output beside each.
```

### Limitations

The size of each change depends on the order in which you apply it. We measured one node of
each GPU, and the ladder covers three kernels, each at one shape. The model run used a
different software stack, and we did not time the GEMM inside it. Most MI450 results come from
one session per kernel on one GPU, with conditions interleaved over two or three rounds. On MI450,
reads take 0.4 to 0.7% longer (up to 3.4% for a 512 MiB read) when the same data is spread over
more separate allocations, and we have not found why. Translation-cache misses don't explain it:
spreading a read's copies over 1 to 256 GiB changes its time by less than 2%, with no trend. The
MI450 hardware and software are pre-release, and its numbers may change.

## Additional Resources

- [`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials)
- [From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html)
- [Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
- [Using statistical methods to reliably compare algorithm performance with JAX Profiler on AMD GPUs](https://rocm.blogs.amd.com/artificial-intelligence/jax-profiler/README.html)
- [AgentKernelArena: Benchmarking AI Coding Agents for GPU Kernel Optimization on AMD Instinct GPUs](https://rocm.blogs.amd.com/software-tools-optimization/agent-kernel-arena/README.html)
- [rocprofv3 documentation](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/)
- [AMD SMI documentation](https://rocm.docs.amd.com/projects/amdsmi/en/latest/)

## Endnotes

(redesign-b-kernel-timing-endnote-a)=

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

(redesign-b-kernel-timing-endnote-b)=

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
