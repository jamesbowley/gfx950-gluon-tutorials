---
blogpost: true
blog_title: "Kernel Benchmarking Pitfalls on AMD Instinct MI355X and MI450 GPUs"
date: "DD Mon 2027"
author: "Author One, Author Two"
thumbnail: 'kernel-timing-c-thumbnail.png'
tags: "Performance, Benchmarking, Profiling, Optimization, Triton, Hardware"
category: "Software tools & optimizations"
target_audience: "GPU kernel developers, compiler engineers, and anyone writing or running a benchmark harness on AMD Instinct GPUs, including coding agents that tune kernels"
key_value_propositions: "Learn which benchmarking choices change a measured kernel time by tens of percent, why each one does, and a rule and a check for each"
language: English
myst:
    html_meta:
        "author": "Author One, Author Two"
        "description lang=en": "Learn the common GPU kernel benchmarking mistakes, how much each changes the measured time on AMD Instinct GPUs, and a rule and check for each."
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

# Kernel Benchmarking Pitfalls on AMD Instinct MI355X and MI450 GPUs

<!-- Redesign C, the field guide. Claim IDs in comments refer to outlines/claims_inventory.md. -->

On the same AMD Instinct™ MI355X GPU, with the same kernels and data, Triton's `do_bench` reports
more time than `do_bench_cudagraph`: 4% for a power-bound GEMM, 30% for a skinny, memory-bound GEMM,
33% for a short GEMM, and 37% for a 64 MiB read [[a]](#redesign-c-kernel-timing-endnote-a). Which time should
you use? <!-- H7 -->

There is no single true kernel time; the right measurement depends on what you want to learn.
We tested common timing mistakes on MI355X and MI450. If you write or run a benchmark harness,
start with the symptom below. Each pitfall leads with what to change and how to check it, then
explains the measured effect. The checks are also written for scripts and coding agents.

(redesign-c-kernel-timing-triage)=

**Start with your symptom**

- **A host loop or per-call timer reports more time for a short kernel.** Check [what the
  timer includes](#redesign-c-kernel-timing-host).
- **The result changes when you reuse buffers or flush the cache.** Check [buffer
  rotation](#redesign-c-kernel-timing-buffers) and [the flush](#redesign-c-kernel-timing-flush).
- **The numbers drift between inputs or runs.** Check [input data](#redesign-c-kernel-timing-inputs),
  [warm-up](#redesign-c-kernel-timing-warmup), and [which GPU and allocations you used](#redesign-c-kernel-timing-gpu).
- **Profiling or spacing out launches changes the result.** Check [profiler
  overhead](#redesign-c-kernel-timing-profiler) and [the boost after idle time](#redesign-c-kernel-timing-idle).
- **A clock setting or a simplified kernel changes your conclusion.** Check [clock
  caps](#redesign-c-kernel-timing-cap), [the roofline](#redesign-c-kernel-timing-roofline), and [instruction
  removal](#redesign-c-kernel-timing-ablation).
- **The benchmark repeats, but the model runs at different clocks.** Decide whether you need a
  [repeatable reference or a workload measurement](#redesign-c-kernel-timing-choice).

[Part 1: Run the benchmark](#redesign-c-kernel-timing-run) ·
[Part 2: Interpret the result](#redesign-c-kernel-timing-interpret) ·
[Checklist](#redesign-c-kernel-timing-checklist)

```{figure} ./images/figure-1-triage.svg
:align: center
:alt: A symptom map routes high times for short kernels to host timing and profiling; buffer-sensitive times to cache reuse and flushes; early and late disagreement to inputs, warm-up, and allocation or GPU changes; and failed predictions to clock caps, rooflines, and stripped kernels.

**Figure 1. Four common symptoms and the numbered pitfalls to check first.**
```

**Terms and scope.** Launch-bound kernels run for less time than it takes the host to launch them;
memory-bound kernels are limited by memory traffic; power-bound kernels draw enough power that the
GPU lowers its clock. A kernel *below the power limit* does not reach that budget. *Cold* and
*hot* describe the GPU's temperature and power state, not just its caches. A harness *reports* a
time; the kernel's own duration comes from its start and end timestamps. "X% faster" means X% less
time. Our *reference* is graph replay of at least 4 ms over rotating copies of every tensor, a
comparison condition, not the true time [[a]](#redesign-c-kernel-timing-endnote-a).

The GEMMs build on [From Naive to Near-Peak: Building High-Performance GEMM Kernels with
Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html).
[Measuring Max-Achievable FLOPs – Part 2](https://rocm.blogs.amd.com/software-tools-optimization/measuring-max-achievable-flops-part2/README.html)
sets out the conditions for measuring peak throughput on one GEMM; this guide compares timing
choices across four kinds of kernel. No hardware background is required.

Figure 2 is a separate sweep, with seven timing methods and one method per process. Its
launch-bound workload is a 1 MiB read, not the short GEMM in the opening comparison.

```{figure} ./images/figure-2-tools-methods.svg
:align: center
:alt: Cells show the time in microseconds that seven methods report for four kernels on MI355X. The longest time is 564% above the shortest for the 1 MiB read, compared with 37% for the 64 MiB read, 29% for the skinny GEMM, and 6% for the power-bound GEMM.

**Figure 2. The methods disagree most on the 1 MiB read: 1.92 to 12.76 µs, versus a 6% spread for the power-bound GEMM. Cell shading shows how much longer each value is than the shortest time for its kernel, which is outlined; the bottom row compares the longest time with the shortest [[a]](#redesign-c-kernel-timing-endnote-a).**
```
<!-- H10 -->

(redesign-c-kernel-timing-clock)=

## Why so many mistakes come down to the clock

- **Power budget.** When a kernel would exceed the GPU's power budget, the GPU lowers its clock.
  Input values with less switching activity, fewer instructions, lighter neighbors, or an idle
  gap can change that clock. Below the limit, the effect can be smaller: zero-filled rather than
  random normal inputs reduce one GEMM's time by 3.1% [[a]](#redesign-c-kernel-timing-endnote-a).
- **Heat.** A hotter chip can run at a lower clock even below the power limit. On MI450, a flush
  increases the time of a GEMM below that limit by 3.6% and a power-bound neighbor increases it by
  2.8%, compared with running without the flush or neighbor, respectively
  [[b]](#redesign-c-kernel-timing-endnote-b). <!-- F2, N2 -->
- **History.** The effect of idle time differs between generations. See [the boost after idle
  time](#redesign-c-kernel-timing-idle).

```{figure} ./images/figure-3-time-vs-clock.svg
:align: center
:alt: A scatter plot shows dispatch time against measured clock for a power-bound GEMM. Random normal inputs report about 187 microseconds; zeros report about 149 at a higher clock. Uncapped conditions and capped runs are shown alongside guides for constant cycle counts.

**Figure 3. For this power-bound GEMM, zeros reach a higher clock than random normal inputs and report less time despite using more cycles. The guides show what time would be at the same cycle count [[a]](#redesign-c-kernel-timing-endnote-a).**
```
<!-- I1, L1, L1b -->

(redesign-c-kernel-timing-run)=

## Part 1: Mistakes in how you run the benchmark

(redesign-c-kernel-timing-buffers)=

### 1. Timing on the same buffers

- **Mistake:** Replaying one set of buffers so later calls find their inputs in cache.
- **Do this:** Rotate through separately allocated copies of every tensor, including outputs. Use at least 8 copies and enough to pass twice the size of the GPU's largest cache between uses of a copy.
- **Check (K2, K3):** Double the copies. The reported time should change by less than 0.5%. For a memory-bound kernel, a deliberately warm run should report less time than your cold run.
- **Why:** Reuse serves inputs from cache. That reduces memory traffic and can also raise the clock of a power-bound kernel.
- **Evidence:** Compared with rotating copies, one set reports 9.9% less time for the 64 MiB read, 9.4% less for a GEMM below the power limit, and 5.3% less for the power-bound GEMM. For the last GEMM, memory traffic falls from 908 to 139 GB/s and the clock rises from 1,681 to 1,718 MHz. An earlier run reported 23 to 34% less time for a skinny GEMM [[a]](#redesign-c-kernel-timing-endnote-a).
- **On MI450:** Twice the largest cache is 384 MiB, versus 512 MiB on MI355X [[b]](#redesign-c-kernel-timing-endnote-b).
<!-- R1, R1a, R3 -->

(redesign-c-kernel-timing-host)=

### 2. Timing on the host: a plain loop, or each call on its own

- **Mistake:** Timing short kernels in a plain host loop or putting an event pair around each call.
- **Do this:** Replay a graph with at least 4 ms of work, using one event pair around the whole timed region.
- **Check (K1):** Time an empty kernel. Its reported time should be within 10% of the back-to-back floor: 1.55 µs on MI355X. Our graph replay reports 1.56 µs; a plain loop reports 9.3 µs and fails [[a]](#redesign-c-kernel-timing-endnote-a).
- **Why:** When the host cannot launch the next kernel before the current one finishes, a timer around the loop includes idle time between kernels. A per-kernel timer can miss that idle time.
- **Evidence:**
  - For a 1 MiB read, one event pair around a plain loop reports 9.4 µs per kernel; the kernel runs for 2.95 µs by its own timestamps, and graph replay reports 2.72 µs. Launching from C++ took 2.5 µs per kernel, versus 7.2 µs through Triton.
  - For a 64 MiB read, per-call `do_bench` with a read or write flush reports 23 to 26% more time than the reference. In a separate event-per-call test, per-kernel timings can be close to the kernels' own durations even though the loop's wall time is 3 to 43% longer than their sum.
  - Each graph replay adds 2.4 to 3.3 µs of GPU time. With 4 ms of work per replay, that is under 0.1% [[a]](#redesign-c-kernel-timing-endnote-a).
<!-- T1, T2, F1b, T8, T5 -->

Use the table to check what your timer includes and what it does to the inputs.

| Method | What it times | Where the time comes from | Inputs and cache |
|---|---|---|---|
| `do_bench` | each call separately | an event pair around each call | one set of inputs; before every call, a separate kernel writes zeros over a 256 MB buffer to flush the cache |
| `do_bench_cudagraph` | *n* calls captured in a graph | an event pair around each replay of the graph, divided by *n* | one set of inputs; no flush |
| `do_bench_proton` | each call separately | the kernels' own start and end timestamps, recorded by the GPU and read through the profiler | the same as `do_bench` |
| Event pair around every kernel | each call separately | an event pair around each call, as in `do_bench` | one set of inputs; no flush |
| One event pair around a plain loop | many calls launched back to back | one event pair around the loop, divided by the calls | one set of inputs; no flush |
| `rocprofv3 --kernel-trace` | each kernel | the kernels' own start and end timestamps, recorded by the GPU | one set of inputs; no flush |
| Graph replay over rotating copies (our reference) | a graph of at least 4 ms of calls, replayed back to back | one event pair around the replays, divided by the calls | separately allocated copies of every input and output tensor, used in turn; no flush |

**Table 1. The methods of Figure 2. Triton's autotuner uses `do_bench` by default, so these choices also affect which configuration it selects.**

`do_bench_proton` excludes the launch time that `do_bench` includes for short kernels, but keeps
[the writing flush](#redesign-c-kernel-timing-flush). On AMD GPUs it needs `ROCR_VISIBLE_DEVICES` rather than
`HIP_VISIBLE_DEVICES`. It increases the time of other short kernels in the same process, so time
nothing else in that process. <!-- H8, H9 -->

(redesign-c-kernel-timing-inputs)=

### 3. Unrealistic input data

- **Mistake:** Timing on zeros, ones, or unfilled buffers when the workload uses different values.
- **Do this:** Use data with the workload's statistics. Random normal is a reasonable default for activations.
- **Check (K4):** Report the measured clock next to the time. Sample with `amd-smi metric` at a few points of a long run, outside the timed region. On MI355X, the power-bound GEMM's clock is about 560 MHz higher with zeros than with random normal inputs [[a]](#redesign-c-kernel-timing-endnote-a).
- **Why:** Values with less switching activity draw less power and can [raise the clock](#redesign-c-kernel-timing-clock) of a power-bound kernel.
- **Evidence:** Against random normal inputs, zeros reduce the measured time of the power-bound GEMM by 20% despite needing 6.5% more cycles: the clock rises from 1,666 to 2,227 MHz. The memory-bound GEMM changes by less than 0.41%; the GEMM below the power limit reports 3.1% less time. The Max-FLOPs post's `trig_float` pattern reports a time within 0.83% of random normal for the power-bound GEMM [[a]](#redesign-c-kernel-timing-endnote-a).
- **On MI450:** Zeros reduce the power-bound GEMM's time by 33% versus random normal [[b]](#redesign-c-kernel-timing-endnote-b).
<!-- I1, I1b, I2 -->

(redesign-c-kernel-timing-flush)=

### 4. Flushing the caches with a kernel

- **Mistake:** Flushing before every call instead of rotating copies.
- **Do this:** Rotate without a per-call flush. On MI355X, flush once with a read after writing the rotating buffers. Don't flush the instruction cache; to measure the cost of cold code, run the kernel among its real neighbors.
- **Check (K2):** On another GPU, compare the first dispatches after filling the buffers with later ones before adopting the one-time read. For a memory-bound kernel, verify that a deliberately warm run reports less time than the cold run.
- **Why:** A flush inserts a kernel of its own. On MI355X the largest cache can write some changed data back to memory while the next kernel runs, so a writing flush hands work to the timed kernel.
- **Evidence:**
  - Against the reference on MI355X, `do_bench`'s writing flush increases the skinny GEMM's measured time by 21%, versus 0.9% for a read flush of the same size. `do_bench_proton` uses the same writing flush.
  - The writing flush can favor loads that leave less data in the cache. Against default loads for a compute-bound 512×32768×8192 GEMM, `.cg` loads increase the measured time by 3.2% with rotation but reduce it by 6.4% under `do_bench`. The harness can reverse the tuning decision.
  - After filling the rotating buffers, the first 224 to 256 MiB of reads run longer than later reads. One 256 MiB read before timing removes the effect.
  - `do_bench_cudagraph` goes the other way: it doesn't flush and it reuses inputs. It reports 10% less time than the reference for a read and 15% less for a short GEMM.
  - For long straight-line code, an instruction-cache flush increases the measured time by 4 to 5%, while eviction by other code increases it by 6 to 23%, relative to warm code [[a]](#redesign-c-kernel-timing-endnote-a).
- **On MI450:**
  - On the pre-release hardware we tested, stores of whole cache lines don't allocate in L2. `do_bench`'s flush writes whole lines, so it leaves the inputs it times in L2, the same as no flush.
  - An instruction-cache flush before every dispatch increases the time of the GEMM below the power limit by 10 to 13%; rotating copies of its code, or 8 or more different kernels in between, increase it by 1 to 3%. The GPU skips its launch-time code prefetch for a kernel among the last 5 to 8 programs it ran, and the flush keeps the GEMM there, so the flush overstates the cost of cold code [[b]](#redesign-c-kernel-timing-endnote-b).
<!-- F1a, H8, F7, R4, F1c, F3, F5, F6 -->

(redesign-c-kernel-timing-warmup)=

### 5. Timing before steady state, from an unknown start

- **Mistake:** Using a short warm-up without controlling the GPU's starting state.
- **Do this:** Start each measurement from the same state, discard a warm-up, and stop when consecutive timing windows agree.
- **Check (K7):** Two consecutive measurement windows should agree within your accuracy target, for example 0.25% for a reference number.
- **Why:** The GPU [heats up and responds to what ran before](#redesign-c-kernel-timing-clock).
- **Evidence:**
  - From cold, a 0.5 s warm-up followed by a 2 s measurement of the power-bound GEMM differs by up to 1.4% from the mean of its last minute.
  - The measured time increases by 0.8 to 0.9% over the first 60 s as the GPU heats. The clock cycles about every 33 s, with an amplitude in measured time of 0.06 to 0.21%.
  - A short measurement queued behind heavy work is within 0.13% of its late level. After 60 s idle, it differs by 0.6 to 0.9%, comparable to the difference from a cold start in the same experiment [[a]](#redesign-c-kernel-timing-endnote-a).
- **On MI450:** It settles sooner than MI355X and shows no slow cycle. In four cold starts, the power-bound GEMM was within 0.25% of its late level after 16 to 32 s, and within 0.05% after 34 to 136 s; the longest was the one start whose neighboring GPUs were busy. A 20 s warm-up and a 5 s measurement read 0.17 to 0.27% less time than the late level in every start. Use the same check, but measure the window lengths on your own GPU [[b]](#redesign-c-kernel-timing-endnote-b).
<!-- S1, S2, S3, S6, S4, S5 -->

```{figure} ./images/figure-4-warmup-from-cold.svg
:align: center
:alt: MI355X's mean time per dispatch peaks about 40% above its late level in the first few milliseconds, while one MI450 run stays about 21% below its late level for the first 40 milliseconds. A zoom shows both approaching their late levels over tens of seconds.

**Figure 4. The first milliseconds and the later thermal drift are different effects. The blue curve aggregates three MI355X cold runs; the orange curve is the MI450 cold start that took longest to settle [[a]](#redesign-c-kernel-timing-endnote-a), [[b]](#redesign-c-kernel-timing-endnote-b).**
```

```{admonition} Key takeaways, Part 1
- Replay a graph of at least 4 ms over rotating copies of every tensor, with realistic data. On MI355X, use one read after filling the copies.
- Check the empty-kernel floor, buffer count, and warm-up before trusting small differences between versions.
```

(redesign-c-kernel-timing-interpret)=

## Part 2: Mistakes in how you interpret the result

(redesign-c-kernel-timing-profiler)=

### 6. Profiling while timing

- **Mistake:** Using a profiler's kernel times from a run that collects counters.
- **Do this:** Get timings from an uninstrumented run. Use counters for counts, never for time. Use the kernel trace for per-kernel times only when the kernels run for longer than about 5 µs.
- **Check (K5):** Measure the region's wall time with and without the tool; it should agree within 1%.
- **Why:** Counter collection inserts idle time, and power-bound kernels can [boost after a gap](#redesign-c-kernel-timing-idle).
- **Evidence:** Compared with the uninstrumented run, `rocprofv3 --pmc` reports 8.6 to 10.3% less time for the power-bound GEMM, even though the run's wall time increases by 14 to 29%. For the GEMM below the limit, the reported time is within 0.4%; for the 64 MiB read it is 3.7 to 4.0% longer [[a]](#redesign-c-kernel-timing-endnote-a).
- **On MI450:** With counter collection, the power-bound GEMM's reported time is 15 to 16% shorter and the run's wall time is 1.9 to 3.0 times the uninstrumented wall time. A thread trace of three dispatches, with the kernel trace, lengthens its later dispatches by only 0.9% [[b]](#redesign-c-kernel-timing-endnote-b).
<!-- P1, P1b, P2 -->

(redesign-c-kernel-timing-gpu)=

### 7. Comparing on different GPUs or allocations

- **Mistake:** Comparing versions measured on different GPUs, or using a single separately allocated set of buffers for each version.
- **Do this:** Compare versions on one GPU with many separately allocated copies and name the GPU in the result.
- **Check (K3, K8):** Double the copies to check that the result changes by less than 0.5%. Record the GPU's PCI address for both versions; it should match.
- **Why:** Where the memory was allocated can change the measured time, as can each GPU's own power and temperature.
- **Evidence:** Re-measuring on the same memory agrees within 0.08%. Reallocating the same data changes a GEMM's measured time by up to 1.65%, or about 0.2% with 8 copies, and a read's by up to 1.4%. Between GPUs in one node, the power-bound GEMM's time differs by up to 2.2% using the reference, or 4.2% using `do_bench` [[a]](#redesign-c-kernel-timing-endnote-a).
- **On MI450:** The GEMM below the power limit differs by 3.6% between GPUs, compared with 1.5% for the power-bound GEMM [[b]](#redesign-c-kernel-timing-endnote-b).
<!-- A1, A2, R5, X1, X1b, X2 -->

(redesign-c-kernel-timing-cap)=

### 8. Capping or locking the clock

- **Mistake:** Assuming a clock cap fixes the clock and makes results more repeatable.
- **Do this:** Time at the default clock, report the measured clock, and compare the work in cycles when clocks differ.
- **Check (K4):** Record the measured clocks, not the caps. If the measured clocks differ by more than 1%, compare the versions in cycles as well.
- **Why:** A cap is an upper bound. [Power and heat](#redesign-c-kernel-timing-clock) can push the clock below it depending on what ran before.
- **Evidence:** With a 1,670 MHz cap, its uncapped clock, the power-bound GEMM runs at about 1,390 MHz ([Figure 3](#redesign-c-kernel-timing-clock)); the benchmark reports 18.6–18.7% more time than uncapped across three runs. With a cap, each block settles at one of two clock levels depending on what ran before. Against random normal inputs, zeros reduce the time by 20% uncapped, 12% at 1,670 MHz, and 0 to 4% at 1,700 MHz across three runs. Under a cap, the difference in cycles stays between 0.6 and 1.5% [[a]](#redesign-c-kernel-timing-endnote-a).
<!-- L1, L1b -->

(redesign-c-kernel-timing-roofline)=

### 9. Drawing the roofline at the boost clock

- **Mistake:** Judging efficiency against the throughput ceiling at the GPU's advertised boost clock.
- **Do this:** Compute the roofline ceiling at the clock the kernel actually ran at.
- **Check (K4):** Report the measured clock with the time and confirm that the roofline uses that clock.
- **Why:** A power-bound kernel generally runs below the advertised boost clock.
- **Evidence:** The power-bound GEMM reaches 58% of peak computed at the boost clock versus 84% of peak at its measured clock [[a]](#redesign-c-kernel-timing-endnote-a).
<!-- Q1 -->

(redesign-c-kernel-timing-ablation)=

### 10. Deleting instructions to find the bottleneck

- **Mistake:** Removing loads or other instructions and treating the reduction in time as their cost.
- **Do this:** Keep realistic operands, compare in cycles, and use the real kernel's clock to express the cycle difference as time.
- **Check (K4):** Record both measured clocks. Check that the conclusion holds in cycles, not just elapsed time.
- **Why:** A stripped kernel can draw less power and [run at a higher clock](#redesign-c-kernel-timing-clock) than the original.
- **Evidence:** With realistic operands, removing the power-bound GEMM's main-loop loads reduces its measured time by 12.8% versus the original; cycles fall by 2.3% and the clock rises by 12.1%. With stale operands, the clock rises by up to 27% [[a]](#redesign-c-kernel-timing-endnote-a).
<!-- D1, D1s, D2 -->

```{admonition} Key takeaways, Part 2
- Take timings without counter collection. Compare versions on the same GPU, and check cycles as well as time when their clocks differ.
- Use the measured clock for a throughput ceiling and the original kernel's clock when translating an instruction-removal experiment back to time.
```

(redesign-c-kernel-timing-idle)=

## The boost after idle time

**Decide whether the gaps belong in the measurement.** Back-to-back launches give a repeatable
number; reproducing the workload's own gaps answers what happens in that workload. A *boost* here
is a temporary rise in clock after idle time.

**Check (K6):** In a kernel-trace run of the same harness, subtract the sum of kernel durations
from the wall time of the region, then divide by the wall time to get the idle share. It should
be near zero for back-to-back work or match the workload's own idle pattern.

**Over a burst.** On MI450 the power-bound GEMM boosts for about 20 ms. Over the next 20 ms,
throughput is 18 to 19% higher after a 20 ms pause, about 6% higher after a 5 ms pause, and
unchanged within 1% after 0.5 ms or less, against before the pause
[[b]](#redesign-c-kernel-timing-endnote-b). On MI355X the boost lasts about one replay of
four dispatches, about 0.75 ms, then the clock drops below its steady level for about 20 ms.
After the same 5 ms pause, throughput over the next 20 ms is about 6% lower than before it:
the two GPUs change by about 6% in opposite directions. After 60 s idle, the first MI355X replay
reports 349 versus about 188 µs per dispatch at steady state [[a]](#redesign-c-kernel-timing-endnote-a).
MI450 also boosts from cold [[b]](#redesign-c-kernel-timing-endnote-b). <!-- G2, G4, G5, G6 -->

```{figure} ./images/figure-5-boost-after-pause.svg
:align: center
:alt: After a 5 millisecond pause, MI355X's first replay reports less time and the following ones report more, while MI450 reports about 6% less time for about 20 milliseconds. Over the first 20 milliseconds, the estimated dispatch rate is about 6% lower on MI355X and about 6% higher on MI450, each relative to its pre-pause reference. On MI450 the gain grows with the pause, to 18 to 19% after 15 to 20 milliseconds.

**Figure 5. A shorter first replay does not guarantee a higher dispatch rate over the next 20 ms. In the upper panel, the orange curve averages four MI450 runs in 1 ms bins. The lower panel estimates the rate using two time bins for MI355X and ratios of replay medians for MI450; MI450 intervals span test conditions, not individual runs [[a]](#redesign-c-kernel-timing-endnote-a), [[b]](#redesign-c-kernel-timing-endnote-b).**
```

**At the start of a burst.** On MI355X, a burst of 4 power-bound GEMMs after a near-idle gap of
100 µs to 1 ms reports 5.5 to 8% less time per GEMM than back to back, or 3 to 4.5% less after a gap
of 5 to 20 ms. Each GEMM is timed by its own timestamps. For long gaps, the GEMM below the limit
runs for 1.2 to 1.7% longer; the memory-bound read's duration stays within 0.6% of back to back.
In a separate host-gap test, a per-call event timer reports from 1.8% less to 15.6% more time for
the power-bound GEMM than back to back because its timing includes host gaps and GPU wake-up
[[a]](#redesign-c-kernel-timing-endnote-a). <!-- G11, G10, G1 -->

**After a light phase.** On MI450, a 1 s burst of the power-bound GEMM after 20 ms of idle or
light work recovers about 80% of the cold-start boost: about 17% less time over its first 20 ms
than at steady state. After a GEMM below the power limit it recovers 77% of that boost, and after
only 1 to 2 ms of filler it recovers 4 to 17% [[b]](#redesign-c-kernel-timing-endnote-b). On MI355X, after
50 ms of a 600 W load the first replay reports 8.5% less time than without the gap (173.5 against
189.6 µs per dispatch), but throughput over the next 5 ms is 11.7% lower
[[a]](#redesign-c-kernel-timing-endnote-a). <!-- G7, G8 -->

Whether a scheduler or a model's kernel order can use MI450's boost by placing power-bound work
after a light phase is an open question. On MI355X, the benefit is confined to the start.

(redesign-c-kernel-timing-choice)=

## The top step is a choice

**For a repeatable reference, control the inputs, the GPU, and what runs around the kernel.**
On MI355X, the power-bound GEMM's result has a standard deviation of 0.083% between runs from
cold, hot, and hot-then-idle starts and a mean within-GPU range of 0.19% across eight GPUs tested in two processes each. On MI450
the median gap between our method's cold-start result and its own hot result is 0.17%
[[a]](#redesign-c-kernel-timing-endnote-a), [[b]](#redesign-c-kernel-timing-endnote-b). <!-- RP1 -->

**Check that the method ranks a known change the right way.** With two fewer K tiles (3.1% less
work), seven MI450 GEMM shapes, each measured in its own process, took 2.8 to 3.3% less time, ranked
correctly in 21 of 21 pairs. Single pairs scattered by about ±0.4%, so an improvement of about 0.5%
needs several repeats of each version [[b]](#redesign-c-kernel-timing-endnote-b). <!-- W3 -->

**Don't confuse repeatability with agreement across GPUs or allocations.** Another GPU in the
same node changes the power-bound GEMM's measured time by up to 2.2%; a new allocation of the same
data changes a GEMM's time by up to 1.65% ([pitfall 7](#redesign-c-kernel-timing-gpu)).

**For a workload measurement, preserve the surrounding work.** Compared with running alone on
MI355X, the power-bound GEMM reports 9.0% less time next to a light kernel, with its clock rising
from 1,694 to 2,163 MHz; it reports 6.5% less time next to a 64 MiB read, and is unchanged within
0.1% next to another power-bound GEMM [[a]](#redesign-c-kernel-timing-endnote-a). On MI450 it reports 3.7%
less time straight after a read than without the read [[b]](#redesign-c-kernel-timing-endnote-b). <!-- N1, N2 -->

Qwen3-30B-A3B on MI355X illustrates why the distinction matters. Decode runs at 2,340 to
2,390 MHz with the power limit active 0 to 1.6% of the time; prefill runs at 1,790 to 2,310 MHz
with it active 14 to 76% of the time. By comparison, the GEMM alone, back to back, runs at 1,660 to
1,750 MHz with the limit active 96 to 100% of the time [[a]](#redesign-c-kernel-timing-endnote-a). We did not
time the same GEMM inside the model. <!-- M1 -->

```{figure} ./images/figure-6-repeatable-vs-realistic.svg
:align: center
:alt: The mean within-GPU range is 0.19% across eight GPUs tested in two fresh processes each. A separate one-process-per-GPU run spans 2.2%. In the neighbor experiment, lighter work reduces the GEMM's time by up to 9% relative to running alone.

**Figure 6. The upper panel compares spreads for the isolated timing recipe. The lower panel compares neighbor conditions with their own no-neighbor baseline. These are separate experiments [[a]](#redesign-c-kernel-timing-endnote-a).**
```

Whether timing among neighbors changes which tile sizes or optimizations win is a question for a
future post. For now, pick the setup that fits your goal:

| Goal | What to fix | Cost per measurement | Worst offset from cold, MI355X | Median shift from cold to hot, MI450 |
|---|---|---|---|---|
| Quick A/B: is version 2 faster? | graph replay, rotation, back to back, both versions interleaved on one GPU | seconds | up to 1.4% (0.5 s + 2 s) | 0.35% (10 s + 2 s) |
| Tuning sweep over many configurations | the same, and start every candidate from the same state | seconds each | within 0.13% queued behind the previous candidate; 0.6 to 0.9% after 60 s idle | depends on what ran before |
| A repeatable reference number | a warm-up long enough to settle, then stop when two windows agree | tens of seconds to minutes | 0.34% | 0.17% (20 s + 5 s) |
| What the kernel does in the model | time it among its real neighbors, with the workload's own gaps | depends on the model | not comparable | not comparable |

**Table 2. A recipe for each goal. The two GPU columns measure different things, from different runs; don't compare them with each other [[a]](#redesign-c-kernel-timing-endnote-a), [[b]](#redesign-c-kernel-timing-endnote-b).**
<!-- S1, S6, H3, W2 -->

(redesign-c-kernel-timing-checklist)=

### The checklist

1. **K1, [time the GPU](#redesign-c-kernel-timing-host):** An empty kernel in your harness reports a time within 10% of the back-to-back floor.
2. **K2, [cold data](#redesign-c-kernel-timing-buffers):** For a memory-bound kernel, a deliberately warm run reports less time than your cold run.
3. **K3, [enough copies](#redesign-c-kernel-timing-buffers):** Doubling the number of copies changes the reported time by less than 0.5%.
4. **K4, [report the clock](#redesign-c-kernel-timing-inputs):** Report the measured clock with the time. If the measured clocks differ by more than 1%, compare the versions in cycles as well.
5. **K5, [tools don't change the run](#redesign-c-kernel-timing-profiler):** The region's wall time agrees within 1% with and without the tool.
6. **K6, [know the idle time](#redesign-c-kernel-timing-idle):** The idle share of the region matches the launch pattern you meant to measure.
7. **K7, [run long enough](#redesign-c-kernel-timing-warmup):** Two consecutive timing windows agree within your accuracy target.
8. **K8, [same GPU](#redesign-c-kernel-timing-gpu):** Both versions ran on the same PCI address.

[Back to symptom triage](#redesign-c-kernel-timing-triage)

## Summary

Two standard Triton timers disagree by 4 to 37% on the same kernels. Against random normal
inputs, zeros reduce a power-bound GEMM's measured time by 20%; against the reference,
`do_bench`'s writing flush increases a skinny GEMM's measured time by 21% on MI355X and can
reverse a cache-modifier choice. Next to a light kernel the power-bound GEMM reports 9% less
time than alone [[a]](#redesign-c-kernel-timing-endnote-a). A 5 ms pause changes throughput over the next
20 ms by about 6% from before the pause, in opposite directions on MI355X and MI450
[[a]](#redesign-c-kernel-timing-endnote-a), [[b]](#redesign-c-kernel-timing-endnote-b).

Start with the symptom, run the matching check, and report the clock with the time. Before you
compare numbers, decide whether you're measuring a repeatable reference or the kernel in its
workload.

| Mistake (against what) | Launch-bound | Memory-bound | Below the power limit | Power-bound |
|---|---|---|---|---|
| [A plain loop, or timing each call](#redesign-c-kernel-timing-host) (against graph replay) | +246% (1 MiB read) | +23 to +26% (64 MiB read, per-call `do_bench` with read or write flush) | within 0.1% for kernels of 12 µs or longer* | within 0.1%* |
| [One set of buffers](#redesign-c-kernel-timing-buffers) (against rotating copies) | | −9.9% (read); −23 to −34% (skinny GEMM) | −9.4% | −5.3% |
| [`do_bench`'s writing flush](#redesign-c-kernel-timing-flush) (against our reference) | | +21% (skinny GEMM) | | −1.6% |
| [Zero-filled inputs](#redesign-c-kernel-timing-inputs) (against random normal) | | within 0.41% (skinny GEMM) | −3.1% | −20% |
| [A 0.5 s + 2 s run from cold](#redesign-c-kernel-timing-warmup) (largest error) | | 1.15% (read) | 0.23% | 1.4% |
| [Counter collection](#redesign-c-kernel-timing-profiler) (against no tool) | | +3.7 to +4.0% (read) | within 0.4% | −8.6 to −10.3% |
| [A 1,670 MHz clock cap](#redesign-c-kernel-timing-cap) (against uncapped) | | +6% (read) | +15 to +60% across all tested caps | +18.6–18.7% |
| [Removing the main loop's loads](#redesign-c-kernel-timing-ablation) (time / cycles) | | | −8.3% / −6.5% | −12.8% / −2.3% |
| [Neighboring kernels](#redesign-c-kernel-timing-choice) (against alone) | | within 0.84% (read) | within 0.6% | up to −9.0% |

**Table 3. Change in measured time caused by each mistake on MI355X (+ longer, − shorter); \* measured on MI450 [[a]](#redesign-c-kernel-timing-endnote-a), [[b]](#redesign-c-kernel-timing-endnote-b).**
<!-- the effect matrix in claims_inventory.md, plus N1 -->

These are separate experiments; don't add the changes together. Run the
[checklist](#redesign-c-kernel-timing-checklist) on the kernel you tune most and see which results change.

### Try it

`[TRY-IT: NEEDS THE UPGRADED gfx950 TUTORIAL BENCHMARKS]` The benchmarks in
[`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials) implement the recipe,
and can reproduce each mistake on purpose.

```bash
git clone https://github.com/ROCm/gfx950-gluon-tutorials.git
cd gfx950-gluon-tutorials
# Placeholder: one command per mistake, with the expected output beside each.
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

(redesign-c-kernel-timing-endnote-a)=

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

(redesign-c-kernel-timing-endnote-b)=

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
