# Experiments to run

These are short runs, a few minutes on one idle GPU each, and none of them needs the long power
runs. Setup, and the runs that reproduce the existing results, are in the "Reproducing" section of
[kernel_timing.md](kernel_timing.md). Run those first, starting with the power check, on the same
GPU as these.

Run from `mre/` with `HIP_VISIBLE_DEVICES=<gpu>`. Use a result in `kernel_timing.md` only if it
changes or supports a statement there. Anything else goes in [timing_notes.md](timing_notes.md).

## Ready to run

1. **The 1 GiB read as a graph** (1 min). This is step 3 of the reproducing table.
   ```bash
   python opening.py --n 1000 --launch graph
   ```
   - Question: does the recommended method give the long-kernel answer?
   - Compare the one-pair and trace means in `results/opening/n1000_graph/opening.csv` with the
     plain-loop one pair (`n1000/`).
   - Result: if all three agree within 0.5% (the spread between runs), add one sentence to
     "The method". If they don't, the recommendation needs revisiting.

2. **Where the trace becomes accurate** (1 min per size, about 10 min).
   ```bash
   for m in 36 40 44 48 52 56 60; do python opening.py --n 1000 --mib $m --launch graph --grid-fit; done
   ```
   - Question: between 32 MiB (real 3.3 us, trace 4.4 us) and 64 MiB (8.5 us, agree), where does
     the trace start to agree with the real time, and is it exact above that point?
   - For each size, read `results/opening/<m>mib_n1000_graph_gridfit/opening.csv`:
     - the real time is the one pair `mean_us`;
     - the trace is the `rocprofv3 kernel trace, no events` `mean_us`;
     - the profiled replay's host time is that row's `host_ms`.
   - Result:
     - If the trace equals max(real time, about 4.3 us), the floor is all there is. "Valid above
       about 4.4 us" becomes an exact rule.
     - If it stays above the real time beyond the floor, report how far above, and change the rule
       to "add x us".
     - Add the new points to the sweep chart in either case.

## Need a small script change first

3. **Graph size.**
   - Question: does the time per kernel depend on how many kernels are in one graph?
   - Change: `opening.py` captures `--n` launches and replays them once, so `--n 10` would time
     only 10 kernels. Add a `--replays R` option that replays the graph R times inside the one
     event pair (and inside the trace window).
   - Runs: graphs of 10, 100 and 1000 kernels, with the total held at 10,000 kernels. Do this for
     the empty kernel and the 1 MiB read.
     ```bash
     python opening.py --kernel empty --launch graph --n 10 --replays 1000   # and 100 x 100, 1000 x 10
     ```
   - Result: if the time per kernel differs by more than 1% across graph sizes, state a minimum
     graph size in "The method". Otherwise, add one sentence saying the size does not matter.

4. **Launcher overhead** (optional).
   - Question: is the 10 us launch overhead the Triton Python launcher or the GPU?
   - Change: add a launch option to `opening.py` with less host work per launch. Either call
     Triton's compiled kernel directly, or use a small HIP C++ loop for the empty kernel.
   - Run: the 1 MiB read in a plain loop with each launcher, under the trace. Read the gaps
     between kernels from the trace.
   - Result: if the gap shrinks a lot, say in "Short kernels" that the overhead depends on the
     launcher. This is a note rather than a change to the method: the graph removes the overhead
     either way.

## No GPU needed

5. **Drop the first event pair from the statistics** in `opening.py`. In plain-loop runs the
   first pair reads 186 to 400 us. Then redraw each plain-loop run with `--replot`. In the 1 GiB
   figure, event standard deviation goes from 6.9 to about 2.6 us.
6. **Report the same statistic for every method** in `opening.csv`. The one-pair row is the
   median of the 3 processes, while the other rows are means.
7. **Draw the graph-only size sweep as a PNG**: the graph mode and the plain-loop trace from
   `sweep.csv`, plus the points from experiment 2. It replaces the Mermaid chart in
   `kernel_timing.md`.

## Deferred to the power study

- When to start timing a power-bound kernel. The GEMM numbers in `kernel_timing.md` are
  1000-iteration (21 to 34 ms) runs, inside the period in which the clock is still settling.
- Whether a kernel launched on its own after idle is slower than back to back, and why
  ([timing_notes.md](timing_notes.md), "Isolated against back-to-back").
