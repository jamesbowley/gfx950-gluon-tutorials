# Figure 1: GLM-5 direct-launch preview

[Figure 1 (SVG)](figure-1-glm5-direct.svg) · [PNG](figure-1-glm5-direct.png) · [Seven-method run data](../../../../../../projects/benchmarking/mre/results/blog/glm5_direct_fig1_dec11/tools/summary.json)

The three existing columns are unchanged. The additional column is AITER's tuned BF16
64×4096×2048 GEMM on MI355X. Its FlyDSL arguments are prepared before timing. The
rotating-graph row replays 64 weight buffers with fixed input and output buffers;
the six other methods use the same buffers on every launch.

For GLM-5 the seven methods span 66%, but methods that place events in the same
way give similar means. `do_bench` reports 9.62 µs versus 9.80 µs for an event pair
per launch (+1.8%); Triton's helper also flushes the cache before the start event,
whereas the manual loop does not. `do_bench_cudagraph` reports 5.90 µs versus
6.04 µs for an event pair around the eager loop (+2.4%). Both amortize one event
pair over many launches, but only the eager loop can leave gaps while the host
submits the next launch. For the launch-bound 1 MiB read, that pair reports
1.92 versus 8.93 µs. Its 564% spread across all seven methods is the largest
in the figure, so its column is highlighted.

The `rocprofv3` row uses GPU start/end timestamps from individual eager launches.
The event-pair-per-loop row instead divides elapsed time by the number of launches,
including any gaps. `do_bench_cudagraph` is Triton's shipped helper; it is not the
custom graph used in the [earlier kernel-only check](../../../../../../projects/benchmarking/mre/results/blog/glm5_kernel_only_dec11/summary.json).

To reproduce, from `projects/benchmarking/mre`, with the AITER checkout on `PYTHONPATH`:

```bash
OUT=results/blog/glm5_direct_fig1_dec11/tools
for pair in 0:0 1:1 3:2; do
    ROCR_VISIBLE_DEVICES="${pair%:*}" python3 blog_tools.py --groups glm5_direct \
        --full --reps 1 --rep-start "${pair#*:}" --run-only --out "$OUT" || exit 1
done
python3 blog_tools.py --summary --out "$OUT"
```

From the repository root, render just this preview with
`python3 docs/blog/drafts/kernel-timing/make_revised_figures.py --glm5-direct-preview`.
