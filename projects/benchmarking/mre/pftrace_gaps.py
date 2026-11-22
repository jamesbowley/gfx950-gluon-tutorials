"""Append derived tracks to a rocprofv3 .pftrace:

  "GPU: idle between kernels"          one slice per gap between consecutive dispatches of a
                                       kernel, named "gap 10.1 us"
  "launch call end -> kernel start"    (--sys-trace runs only) one slice per dispatch, from its
                                       hipModuleLaunchKernel call returning to the kernel starting,
                                       named "launch -> start 5.0 us"; for a graph replay, one
                                       slice from the hipGraphLaunch call starting to its first
                                       kernel starting

A Perfetto trace is a sequence of TracePacket messages, so new packets can be appended to the
file without touching the original tracks. The slices come from the CSVs of the same run; their
timestamps are on the trace's clock (BOOTTIME), so they are used unchanged.

    python pftrace_gaps.py <prefix> [--kernel read_nt_kernel] [--last N]
      reads <prefix>_kernel_trace.csv, <prefix>_hip_api_trace.csv (if present) and
      <prefix>_results.pftrace, writes <prefix>_results_gaps.pftrace
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "timing_common", "perfetto_proto"))
import perfetto_trace_pb2 as pb  # noqa: E402  (compiled from Perfetto's perfetto_trace.proto)

BOOTTIME = 6
TRACK_UUID = 0x6761702D747261  # arbitrary, unique within the trace; further tracks count up from here
SEQUENCE_ID = 0x6761


def _dispatches(path, kernel, last=0):
    d = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Correlation_Id"])
               for r in csv.DictReader(open(path)) if r["Kernel_Name"] == kernel)
    return d[-last:] if last else d


def gaps_from_csv(path, kernel, last=0):
    d = _dispatches(path, kernel, last)
    return [(d[i - 1][1], d[i][0]) for i in range(1, len(d)) if d[i][0] > d[i - 1][1]]


def launch_latency_from_csv(kernel_csv, hip_csv, kernel, last=0):
    """(launch call end, kernel start) per dispatch, matched on Correlation_Id."""
    d = _dispatches(kernel_csv, kernel, last)
    want = {c for _, _, c in d}
    end = {r["Correlation_Id"]: int(r["End_Timestamp"]) for r in csv.DictReader(open(hip_csv))
           if r["Function"] == "hipModuleLaunchKernel" and r["Correlation_Id"] in want}
    return [(end[c], s) for s, _, c in d if c in end and s > end[c]]


def graph_launch_from_csv(kernel_csv, hip_csv, kernel, last=0):
    """(hipGraphLaunch call start, its first kernel's start) per graph launch: every kernel of a
    replay carries the Correlation_Id of the one hipGraphLaunch, and the first one starts before
    the call returns."""
    first = {}
    for s, _, c in _dispatches(kernel_csv, kernel, last):
        first.setdefault(c, s)
    calls = {r["Correlation_Id"]: int(r["Start_Timestamp"]) for r in csv.DictReader(open(hip_csv))
             if r["Function"] == "hipGraphLaunch" and r["Correlation_Id"] in first}
    return [(calls[c], s) for c, s in first.items() if c in calls]


def add_tracks(pftrace_in, tracks, out):
    """tracks: [(track name, [(start_ns, end_ns, slice name), ...]), ...]"""
    t = pb.Trace()
    for k, (track, slices) in enumerate(tracks):
        uuid = TRACK_UUID + k
        p = t.packet.add()
        p.trusted_packet_sequence_id = SEQUENCE_ID
        if k == 0:
            p.sequence_flags = pb.TracePacket.SEQ_INCREMENTAL_STATE_CLEARED
        p.track_descriptor.uuid = uuid
        p.track_descriptor.name = track
        for s, e, name in slices:
            for ts, kind in ((s, pb.TrackEvent.TYPE_SLICE_BEGIN), (e, pb.TrackEvent.TYPE_SLICE_END)):
                p = t.packet.add()
                p.trusted_packet_sequence_id = SEQUENCE_ID
                p.timestamp = ts
                p.timestamp_clock_id = BOOTTIME
                p.track_event.type = kind
                p.track_event.track_uuid = uuid
                if kind == pb.TrackEvent.TYPE_SLICE_BEGIN:
                    p.track_event.name = name
    with open(pftrace_in, "rb") as f, open(out, "wb") as g:
        g.write(f.read())
        g.write(t.SerializeToString())


def add_gap_track(pftrace_in, gaps, out):
    add_tracks(pftrace_in, [("GPU: idle between kernels", [(s, e, f"gap {(e - s) / 1e3:.1f} us") for s, e in gaps])],
               out)
    return len(gaps)


def annotate(prefix, kernel="read_nt_kernel", last=0):
    """Gap track, plus the launch-latency track when the run has a HIP API trace."""
    kcsv = prefix + "_kernel_trace.csv"
    gaps = gaps_from_csv(kcsv, kernel, last)
    tracks = [("GPU: idle between kernels", [(s, e, f"gap {(e - s) / 1e3:.1f} us") for s, e in gaps])]
    lat = []
    if os.path.exists(prefix + "_hip_api_trace.csv"):
        lat = launch_latency_from_csv(kcsv, prefix + "_hip_api_trace.csv", kernel, last)
        if lat:
            tracks.append(("launch call end -> kernel start",
                           [(s, e, f"launch -> start {(e - s) / 1e3:.1f} us") for s, e in lat]))
        else:
            lat = graph_launch_from_csv(kcsv, prefix + "_hip_api_trace.csv", kernel, last)
            tracks.append(("hipGraphLaunch start -> first kernel start",
                           [(s, e, f"graph launch -> first kernel {(e - s) / 1e3:.1f} us") for s, e in lat]))
    out = prefix + "_results_gaps.pftrace"
    add_tracks(prefix + "_results.pftrace", tracks, out)
    return out, gaps, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--kernel", default="read_nt_kernel")
    ap.add_argument("--last", type=int, default=0)
    a = ap.parse_args()
    out, gaps, lat = annotate(a.prefix, a.kernel, a.last)
    print(f"{out}: {len(gaps)} gaps, {len(lat)} launch latencies")


if __name__ == "__main__":
    main()
