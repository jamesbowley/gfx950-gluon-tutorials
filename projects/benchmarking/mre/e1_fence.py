"""Is there a memory fence between consecutive kernels, and what does it cost?

By default HIP gives every kernel dispatch packet the barrier bit and agent-scope acquire and
release fences (AMD_OPT_FLUSH=1, "use device-scope fence operations when possible"); with
AMD_OPT_FLUSH=0 they are system scope. The command processor performs the acquire before the
first wave and the release after the last one, so neither is inside the kernel's own run time.

For a write kernel (leaves its output dirty in the caches) and a read kernel (leaves nothing
dirty) of increasing size, each with per-workgroup timestamps, this measures:
  span       in-kernel: last wave end - first wave start (the kernel itself)
  per_disp   graph of N back-to-back dispatches, events around the replay / N (everything)
  idle       per_disp - span: what the GPU spends between kernels (dispatch + fences)
  isolated   N dispatches each followed by a synchronize: in-kernel span and, under
             rocprofv3 --kernel-trace, the trace duration of an isolated dispatch
Run once per AMD_OPT_FLUSH setting (the variable is read at process start):

    python e1_fence.py --out results/e1/fence          # spawns the four processes
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES_MIB = [0.25, 1, 4, 8, 16, 32, 64, 256]


def worker(args):
    from timing_common import kernels

    rows = []
    for kind in ("write", "read"):
        for mib in SIZES_MIB:
            n = args.n
            launch, info = kernels.make_stamped(kind, int(mib * 2**20), n)
            stamps = info["stamps"]
            for s in range(n):
                launch(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            st = torch.cuda.Stream()
            with torch.cuda.stream(st), torch.cuda.graph(g):
                for s in range(n):
                    launch(s)
            torch.cuda.synchronize()
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(args.replays)]
            for a, z in ev:
                a.record()
                g.replay()
                z.record()
            torch.cuda.synchronize()
            per_disp = float(np.median([a.elapsed_time(z) * 1e3 for a, z in ev])) / n
            sc = stamps.cpu().numpy() * 0.01
            span_graph = float(np.median(sc[:, :, 1].max(1) - sc[:, :, 0].min(1)))
            gap_graph = float(np.median(sc[1:, :, 0].min(1) - sc[:-1, :, 1].max(1)))
            for s in range(n):  # isolated dispatches
                launch(s)
                torch.cuda.synchronize()
            sc = stamps.cpu().numpy() * 0.01
            span_iso = float(np.median(sc[:, :, 1].max(1) - sc[:, :, 0].min(1)))
            r = dict(kind=kind, mib=mib, bytes=info["bytes"], per_disp_us=per_disp,
                     span_graph_us=span_graph, stamp_gap_graph_us=gap_graph,
                     idle_us=per_disp - span_graph, span_isolated_us=span_iso)
            rows.append(r)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    json.dump(dict(opt_flush=os.environ.get("AMD_OPT_FLUSH", "default(1)"), n=args.n, rows=rows),
              open(args.json, "w"), indent=1)


def attach_trace(json_path, trace_csv, n):
    """Isolated-dispatch trace durations: the last n dispatches of each (kind, size) block."""
    import csv
    res = json.load(open(json_path))
    by = {}
    for r in csv.DictReader(open(trace_csv)):
        if r["Kernel_Name"] in ("write_stamped_kernel", "read_stamped_kernel"):
            by.setdefault(r["Kernel_Name"], []).append((int(r["Start_Timestamp"]), int(r["End_Timestamp"])))
    for name in by:
        by[name].sort()
    # per (kind, size): n warm-up + n graph capture-free? -> warm-up n, graph replays (n * replays), isolated n
    per_block = None
    for kind, name in (("write", "write_stamped_kernel"), ("read", "read_stamped_kernel")):
        d = by.get(name, [])
        rows = [r for r in res["rows"] if r["kind"] == kind]
        per_block = len(d) // len(rows) if rows else 0
        for i, r in enumerate(rows):
            blk = d[i * per_block:(i + 1) * per_block]
            iso = blk[-n:]
            r["trace_isolated_us"] = float(np.median([(e - s) / 1e3 for s, e in iso]))
    json.dump(res, open(json_path, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e1/fence")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--replays", type=int, default=10)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    os.makedirs(a.out, exist_ok=True)
    for flush in ("1", "0"):
        for traced in (False, True):
            tag = f"opt_flush{flush}_{'trace' if traced else 'plain'}"
            js = os.path.join(a.out, tag + ".json")
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--json", js, "--n", str(a.n),
                   "--replays", str(a.replays)]
            if traced:
                cmd = ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d",
                       os.path.join(a.out, "traces"), "-o", tag, "--"] + cmd
            env = dict(os.environ, AMD_OPT_FLUSH=flush)
            print(f"== {tag}", flush=True)
            p = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
            if p.returncode:
                print(p.stdout[-3000:], p.stderr[-3000:])
                raise SystemExit(tag + " failed")
            print("\n".join(l for l in p.stdout.splitlines() if l.startswith("{")))
            if traced:
                attach_trace(js, os.path.join(a.out, "traces", tag + "_kernel_trace.csv"), a.n)


if __name__ == "__main__":
    main()
