"""Read rocprofv3 --kernel-trace CSV output."""

import csv
import glob
import os


def find_kernel_trace(trace_dir, name):
    hits = glob.glob(os.path.join(trace_dir, "**", f"{name}_kernel_trace.csv"), recursive=True)
    if not hits:
        hits = glob.glob(os.path.join(trace_dir, "**", "*kernel_trace.csv"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"no kernel_trace.csv under {trace_dir}")
    return hits[0]


def dispatches(path, kernel_name):
    """All dispatches of ``kernel_name`` in start order: list of (start_ns, end_ns)."""
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["Kernel_Name"] == kernel_name or r["Kernel_Name"].startswith(kernel_name + "("):
                rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"])))
    rows.sort()
    return rows


def last_n(path, kernel_name, n):
    """The last n dispatches of the kernel (the timed loop; earlier ones are JIT and checks),
    as (start_ns, end_ns, duration_us, gap_us_before) with gap = start_i - end_{i-1}."""
    d = dispatches(path, kernel_name)
    if len(d) < n:
        raise ValueError(f"{len(d)} dispatches of {kernel_name} in {path}, expected >= {n}")
    d = d[-n:]
    out = []
    for i, (s, e) in enumerate(d):
        gap = (s - d[i - 1][1]) / 1e3 if i else float("nan")
        out.append((s, e, (e - s) / 1e3, gap))
    return out
