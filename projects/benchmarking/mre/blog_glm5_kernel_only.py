"""Time only GLM-5 GPU dispatches in a warmed loop or graph (MI355X).

ROCR_VISIBLE_DEVICES=2 PYTHONPATH=/home/jbowley/repos/aiter \
    python3 blog_glm5_kernel_only.py --out results/blog/glm5_kernel_only_dec11

The reported kernel time is the mean of rocprofv3 End_Timestamp - Start_Timestamp.
Separately, run the same launches with no profiler and one event pair around a batch.
The latter is a throughput cross-check, not an individual kernel timer.
"""

import argparse
import csv
from functools import partial
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

N = 1024
REPLAYS = 8
BLOCKS = 5


def measure(cache, mode, tracing):
    import torch
    import blog_common as bc
    import stop_common as sc
    from timing_common import rotation
    from timing_common.pm_sampler import bdf_of_current_device

    fs, info = rotation.build(bc.kernel_spec("glm5_m64"), seed=0)
    sc.flush_read()
    if cache == "reused":
        fs = fs[:1]
    assert N % len(fs) == 0
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        # Ask the public wrapper for each compiled dispatcher and its exact args
        # once, on this stream. Keep fs alive to own the underlying tensors.
        gfx = importlib.import_module("aiter.ops.flydsl.kernels.gemm_a16w16_gfx950")
        original = gfx.run_cached
        bound = []

        def bind(*args, **kwargs):
            compiled = original(*args, **kwargs)
            bound.append(partial(compiled, *kwargs["dispatch_args"]))
            return compiled

        with patch.object(gfx, "run_cached", bind):
            for f in fs:
                f()
        assert len(bound) == len(fs)

        def launch_batch():
            for _ in range(N // len(bound)):
                for f in bound:
                    f()

        batch = launch_batch
        if mode == "graph":
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                launch_batch()
            batch = g.replay
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        tracer = bc.Tracer()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            for _ in range(REPLAYS):
                batch()
            stream.synchronize()
        spans = []
        if tracing:
            tracer.resume()
        try:
            for _ in range(BLOCKS):
                start.record()
                for _ in range(REPLAYS):
                    batch()
                end.record()
                end.synchronize()
                spans.append(1000 * start.elapsed_time(end) / (N * REPLAYS))
        finally:
            if tracing:
                tracer.pause()
    return dict(cache=cache, mode=mode, kernel=info["name"], grid=info["grid"], bdf=bdf_of_current_device(),
                batch_launches=N, batches=REPLAYS, blocks=BLOCKS, warmup_seconds=15,
                copies=info["copies"] if cache == "rotating" else dict.fromkeys(info["copies"], 1),
                event_us_per_dispatch=spans, torch=str(torch.__version__))


def analyze(path, meta):
    traces = list(path.rglob("*kernel_trace.csv"))
    if len(traces) != 1:
        raise ValueError(f"Expected one kernel trace, found {traces}")
    samples = []
    with traces[0].open() as f:
        for r in csv.DictReader(f):
            if not r["Kernel_Name"].startswith(meta["kernel"]):
                raise ValueError(f"Unexpected kernel in timed region: {r['Kernel_Name']}")
            assert int(r["Grid_Size_X"]) == int(r["Workgroup_Size_X"]) * meta["grid"]
            assert meta["grid"] == 256
            start = int(r["Start_Timestamp"])
            ns = int(r["End_Timestamp"]) - start
            assert ns > 0
            samples.append((start, ns / 1000))
    # CSV delivery can be out of order. Restore queue order before splitting into blocks.
    durations = [us for _, us in sorted(samples)]
    block_size = meta["batch_launches"] * meta["batches"]
    expected = block_size * meta["blocks"]
    assert len(durations) == expected, (len(durations), expected)
    return dict(dispatches=len(durations), mean_kernel_us=statistics.mean(durations),
                median_kernel_us=statistics.median(durations), block_mean_kernel_us=[
                    statistics.mean(durations[i:i + block_size])
                    for i in range(0, len(durations), block_size)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", choices=["rotating", "reused"])
    parser.add_argument("--mode", choices=["eager", "graph"], default="graph")
    parser.add_argument("--tracing", action="store_true")
    parser.add_argument("--summarize-only", action="store_true", help="reprocess an existing run")
    args = parser.parse_args()
    if args.worker:
        meta = measure(args.worker, args.mode, args.tracing)
        (args.out / "measurement.json").write_text(json.dumps(meta, indent=2) + "\n")
        return
    summary = {}
    for mode, cache in (("eager", "reused"), ("graph", "reused"), ("graph", "rotating")):
        key = f"{mode}_{cache}"
        summary[key] = {}
        for tracing in (False, True):
            marker = "traced" if tracing else "unprofiled"
            work = args.out.resolve() / key / marker
            cmd = [sys.executable, str(Path(__file__).resolve()), "--out", str(work),
                   "--worker", cache, "--mode", mode]
            env = dict(os.environ, BLOG_TRACE="1" if tracing else "0")
            if tracing:
                cmd = ["rocprofv3", "--kernel-trace", "--selected-regions", "--output-format", "csv",
                       "-d", str(work), "-o", "glm5", "--", *cmd, "--tracing"]
            if not args.summarize_only:
                work.mkdir(parents=True, exist_ok=False)
                with (work / "run.log").open("w") as log:
                    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
            meta = json.loads((work / "measurement.json").read_text())
            result = analyze(work, meta) if tracing else {
                "mean_event_us": statistics.mean(meta["event_us_per_dispatch"])}
            summary[key][marker] = dict(bdf=meta["bdf"], **result)
            print(key, marker, summary[key][marker], flush=True)
    assert len({r["bdf"] for pair in summary.values() for r in pair.values()}) == 1
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
