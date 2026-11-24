"""Does rocprofv3 --pmc leave cache state alone between the dispatches it counts?

Each test dispatches a kernel 20 times back to back and keeps every dispatch's counters:
  icache  the straight-line kernel (16 and 64 KB of code): SQC instruction cache misses and hits
  l2      a 1 MiB read, once and twice per dispatch (the second pass inside a dispatch must hit
          L2, which shows the counters see reuse): L2 hits, misses and reads past L2
If the counted state persisted, dispatch 1 would miss and dispatches 2 to 20 would hit; if every
dispatch shows dispatch 1's counts, the profiler resets the caches between dispatches.

    HIP_VISIBLE_DEVICES=0 python pmc_reset_check.py --out results/pmc_reset
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import triton
import triton.language as tl

from icache import _clean, _env

HERE = os.path.dirname(os.path.abspath(__file__))
N = 20
TESTS = dict(
    icache="SQC_ICACHE_REQ SQC_ICACHE_HITS SQC_ICACHE_MISSES SQC_TC_INST_REQ",
    l2="TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum TCC_REQ_sum",
)


@triton.jit
def passes_kernel(x_ptr, out_ptr, n_elem, PASSES: tl.constexpr, BLOCK: tl.constexpr, NPROG: tl.constexpr):
    """Pass p reads the chunks of program (pid + 8 p) mod NPROG: workgroups go round-robin over the
    8 XCDs, so a later pass reads data that another CU of the same XCD loaded, past this CU's L1
    and in the same L2."""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for p in tl.static_range(PASSES):
        q = (pid + 8 * p) % NPROG
        for start in range(q * BLOCK, n_elem, NPROG * BLOCK):
            acc += tl.load(x_ptr + start + offs)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def worker(test, path):
    import torch
    from timing_common import kernels
    names = []
    if test == "icache":
        for kb in (16, 64):
            launch, check, _ = kernels.make_straight(kb)
            check()
            torch.cuda.synchronize()
            for _ in range(N):
                launch()
            names.append(f"straight {kb} KB")
    else:
        x = torch.randn(2**18, device="cuda")
        out = torch.empty(256, device="cuda")
        for passes in (1, 2):
            passes_kernel[(256,)](x, out, x.numel(), PASSES=passes, BLOCK=1024, NPROG=256, num_warps=4)
            torch.cuda.synchronize()
            for _ in range(N):
                passes_kernel[(256,)](x, out, x.numel(), PASSES=passes, BLOCK=1024, NPROG=256, num_warps=4)
            names.append(f"1 MiB read, {passes} pass(es)")
    torch.cuda.synchronize()
    json.dump(dict(names=names), open(path, "w"))


def run(test, out):
    meta = os.path.join(out, test + ".json")
    cmd = ["rocprofv3", "--pmc", *TESTS[test].split(), "--output-format", "csv", "-d", out, "-o", test, "--",
           sys.executable, os.path.abspath(__file__), "--worker", test, meta]
    pr = subprocess.run(cmd, cwd=HERE, env=_env(), capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(test + " failed")
    m = json.load(open(meta))
    os.remove(meta)
    csvp = glob.glob(os.path.join(out, "**", f"{test}_counter_collection.csv"), recursive=True)[0]
    kern = "straight_kernel" if test == "icache" else "passes_kernel"
    per = {}
    for r in csv.DictReader(open(csvp)):
        if r["Kernel_Name"].startswith(kern):
            per.setdefault(int(r["Dispatch_Id"]), {})[r["Counter_Name"]] = float(r["Counter_Value"])
    _clean(out, test)
    ids = sorted(per)
    assert len(ids) == len(m["names"]) * (N + 1), len(ids)
    # per series: one check dispatch of the kernel, then the N dispatches kept
    return [dict(name=name, dispatches=[per[i] for i in ids[k * (N + 1) + 1:(k + 1) * (N + 1)]])
            for k, name in enumerate(m["names"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pmc_reset")
    ap.add_argument("--worker", nargs=2)
    a = ap.parse_args()
    if a.worker:
        return worker(*a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    res = {t: run(t, out) for t in TESTS}
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    L = ["Counters of each of 20 back-to-back dispatches under rocprofv3 --pmc (dispatch 1, 2, 3 and the "
         "median of 4 to 20).", "", "| kernel | counter | dispatch 1 | dispatch 2 | dispatch 3 | median 4 to 20 |",
         "|---|---|---|---|---|---|"]
    for t, series in res.items():
        for s in series:
            for c in TESTS[t].split():
                v = [d.get(c, float("nan")) for d in s["dispatches"]]
                med = sorted(v[3:])[len(v[3:]) // 2]
                L.append(f"| {s['name']} | {c} | {v[0]:.0f} | {v[1]:.0f} | {v[2]:.0f} | {med:.0f} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
