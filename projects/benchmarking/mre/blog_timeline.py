"""Figure 2: HIP submissions and GPU execution, with one event pair per loop.

Run from projects/benchmarking/mre, selecting an idle MI355X:

    ROCR_VISIBLE_DEVICES=5 BLOG_TRACE=1 rocprofv3 --sys-trace --selected-regions \
        --output-format csv -d /tmp/timeline -o trace -- python3 blog_timeline.py /tmp/timeline
    python3 blog_timeline.py /tmp/timeline ../../../docs/blog/drafts/kernel-timing/timeline.csv

Each loop starts at the host's first event-record call. The event pair gives
duration, not absolute GPU timestamps. Keep the measured duration separately.
"""

import csv
import json
import sys
from pathlib import Path

PER_REPLAY = 32
# Timed calls, then further submissions after the stop marker on the same stream.
LOOPS = {"read": (32, 32), "graph": (4, 16), "gemm": (3, 48)}


def capture(directory):
    import torch
    import blog_common as bc
    from blog_naive import inputs
    from timing_common import graph_time

    read, _ = inputs("read1m")
    gemm, _ = inputs("gemm_pb_bf16")
    read()
    gemm()
    graph = graph_time._graph([read], PER_REPLAY)
    tracer = bc.Tracer()
    durations = {}
    for name, launch in [("read", read), ("graph", graph.replay), ("gemm", gemm)]:
        count, extra = LOOPS[name]
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        stop.record()
        tracer.resume()
        for _ in range(count + extra):
            launch()
        torch.cuda.synchronize()
        start.record()
        for _ in range(count):
            launch()
        stop.record()
        for _ in range(extra):
            launch()
        torch.cuda.synchronize()
        tracer.pause()
        durations[name] = round(start.elapsed_time(stop) * 1e6)
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "elapsed_ns.json").write_text(json.dumps(durations))
    print("Event durations (ns):", durations)


def extract(directory, output):
    def rows(kind):
        with (directory / f"trace_{kind}_trace.csv").open() as f:
            return sorted(csv.DictReader(f), key=lambda row: int(row["Start_Timestamp"]))

    hip = rows("hip_api")
    events = [r for r in hip if r["Function"].startswith("hipEventRecord")]
    dispatches = rows("kernel")
    durations = json.loads((directory / "elapsed_ns.json").read_text())
    if len(events) != 2 * len(LOOPS):
        raise ValueError("Expected one event pair per loop")
    by_call = {}
    for kernel in dispatches:
        by_call.setdefault(kernel["Correlation_Id"], []).append(kernel)

    data = []
    for i, (name, (count, extra)) in enumerate(LOOPS.items()):
        batch = PER_REPLAY if name == "graph" else 1
        start, stop = events[2 * i:2 * i + 2]
        zero = int(start["Start_Timestamp"])
        sync = next(r for r in hip if r["Function"] == "hipDeviceSynchronize"
                    and int(r["Start_Timestamp"]) > int(stop["End_Timestamp"]))
        api = "hipGraphLaunch" if batch > 1 else "hipModuleLaunchKernel"
        calls = [r for r in hip if r["Function"] == api and
                 zero <= int(r["Start_Timestamp"]) < int(sync["Start_Timestamp"])]
        if len(calls) != count + extra or sum(int(c["Start_Timestamp"]) < int(stop["Start_Timestamp"])
                                              for c in calls) != count:
            raise ValueError(f"Expected {count} timed and {extra} subsequent {api} calls for {name}")
        for number, call in enumerate(calls, 1):
            kernels = by_call[call["Correlation_Id"]]
            if len(kernels) != batch:
                raise ValueError(f"{name} call {number}: expected {batch} dispatches")
            for row in [call, *kernels]:
                lane = "host" if row is call else "gpu"
                data.append((name, lane, number, int(row["Start_Timestamp"]) - zero,
                             int(row["End_Timestamp"]) - zero, durations[name] if number <= count else ""))

    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("loop", "lane", "call", "start_ns", "end_ns", "loop_elapsed_ns"))
        writer.writerows(data)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        capture(Path(sys.argv[1]))
    else:
        extract(*map(Path, sys.argv[1:]))
