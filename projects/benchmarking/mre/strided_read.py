"""A GEMM-like strided read without the math: L2 channel use and bandwidth against the row stride.

A (R, 8192 + pad) fp16 matrix, R = 65536 (1 GiB). Each program takes ROWS = 128 rows (one 128 x 128
tile's A rows) and walks K like the GEMM: step s loads the 128 x 64 block at columns [64 s, 64 s + 64),
one 128-byte segment per row.

--map:    one dispatch per probe address, each reading one 128-byte line, under rocprofv3 --pmc
          with TCC_REQ per (XCD, channel): which L2 channel each address offset goes to.
--counts: TCC_REQ and TCC_EA0_RDREQ per (XCD, channel) for the full walk and for the first 1 and
          16 steps (one step: every program reads the same column of its rows, i.e. one moment).
--time:   graph_time of the full walk for each pad (no profiler).

    HIP_VISIBLE_DEVICES=4 python strided_read.py --map --counts --time --out results/mi350x/strided_read
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R, K, ROWS, BK = 65536, 8192, 128, 64
NX, NC = 8, 16
PADS_B = [0, 16, 64, 128, 256, 384, 512, 1024]


def kernels_():
    import triton
    import triton.language as tl

    @triton.jit
    def walk_kernel(x_ptr, out_ptr, stride, STEPS: tl.constexpr, ROWS: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BK)
        base = x_ptr + rows[:, None].to(tl.int64) * stride + cols[None, :]
        acc = tl.zeros([ROWS, BK], dtype=tl.float32)
        for s in range(STEPS):
            acc += tl.load(base + s * BK).to(tl.float32)
        tl.store(out_ptr + pid, tl.sum(acc))

    @triton.jit
    def l2_walk_kernel(x_ptr, out_ptr, stride, NBLK: tl.constexpr, STEPS: tl.constexpr, REPS: tl.constexpr,
                       ROWS: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        rows = (pid % NBLK) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BK)
        base = x_ptr + rows[:, None].to(tl.int64) * stride + cols[None, :]
        acc = tl.zeros([ROWS, BK], dtype=tl.float32)
        for r in range(REPS):
            for s in range(STEPS):
                acc += tl.load(base + s * BK).to(tl.float32)
        tl.store(out_ptr + pid, tl.sum(acc))

    @triton.jit
    def line_kernel(x_ptr, out_ptr, off):
        s = 0.0
        for _ in range(64):
            v = tl.load(x_ptr + off + tl.arange(0, 64), volatile=True)
            s += tl.sum(v.to(tl.float32))
        if s == 12345.0:
            tl.store(out_ptr, s)

    return walk_kernel, line_kernel, l2_walk_kernel


L2_ROWS, L2_STEPS, L2_REPS, L2_PROGS = 1024, 16, 8, 2048


def run_l2(pads_b):
    """L2-resident walk: 2048 programs share 1024 rows (8 blocks of 128) and read the first 2 KiB of each
    row 8 times, so the TCP misses (256 KiB per program) but L2 (2 MiB of lines) serves everything."""
    import torch
    from timing_common import graph_time
    _, _, l2_walk_kernel = kernels_()
    rows = []
    for pad in pads_b:
        ld = K + pad // 2
        x = torch.randn((L2_ROWS, ld), device="cuda", dtype=torch.float16)
        out = torch.empty(L2_PROGS, device="cuda")
        launch = lambda: l2_walk_kernel[(L2_PROGS,)](x, out, ld, NBLK=L2_ROWS // ROWS, STEPS=L2_STEPS, REPS=L2_REPS,
                                                    ROWS=ROWS, BK=BK, num_warps=4)
        launch()
        torch.cuda.synchronize()
        r = graph_time.graph_time([launch], warmup_ms=300.0, min_graph_ms=4.0, seconds=0.7)
        nbytes = L2_PROGS * ROWS * L2_STEPS * BK * 2 * L2_REPS
        rows.append(dict(pad_b=pad, us=r["us"], tbps=nbytes / (r["us"] * 1e-6) / 1e12))
        print(f"L2 walk pad {pad} B: {r['us']:.1f} us, {rows[-1]['tbps']:.1f} TB/s", flush=True)
        del x
    L = ["| pad (B) | us | TB/s from L2 | / unpadded |", "|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['pad_b']} | {r['us']:.1f} | {r['tbps']:.1f} | {r['us'] / rows[0]['us']:.3f} |")
    print("\n".join(L))
    return L


def make_walk(pad_b, steps):
    import torch
    walk_kernel, _, _ = kernels_()
    ld = K + pad_b // 2
    x = torch.randn((R, ld), device="cuda", dtype=torch.float16)
    out = torch.empty(R // ROWS, device="cuda")
    return lambda: walk_kernel[(R // ROWS,)](x, out, ld, STEPS=steps, ROWS=ROWS, BK=BK, num_warps=4), x


def map_offsets():
    return list(range(0, 65536, 128)) + [1 << b for b in range(16, 31)]


def worker(spec):
    import torch
    p = json.loads(spec)
    if p["mode"] == "map":
        _, line_kernel, _ = kernels_()
        x = torch.zeros(2**30 // 2 + 64, device="cuda", dtype=torch.float16)
        out = torch.empty(1, device="cuda")
        for off in map_offsets():
            line_kernel[(256,)](x, out, off // 2, num_warps=1)
        torch.cuda.synchronize()
        return
    launch, _ = make_walk(p["pad_b"], p["steps"])
    for _ in range(6):
        launch()
    torch.cuda.synchronize()


def write_yaml(path):
    L = ["rocprofiler-sdk:", "  counters-schema-version: 1", "  counters:"]
    for b, base in (("REQ", "TCC_REQ"), ("RD", "TCC_EA0_RDREQ")):
        for j in range(NX):
            for k in range(NC):
                L += [f"    - name: {b}_X{j}C{k}", f"      description: {base} XCC {j} channel {k}",
                      "      properties: []", "      definitions:", "        - architectures:", "            - gfx950",
                      f"          expression: reduce(select({base},[DIMENSION_XCC=[{j}],DIMENSION_INSTANCE=[{k}]]),sum)"]
    open(path, "w").write("\n".join(L) + "\n")


def profile(p, out, yaml, base):
    ns = [f"{base}_X{j}C{k}" for j in range(NX) for k in range(NC)]
    tag = "_".join(str(v) for v in p.values()) + "_" + base
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROCPROFILER_REGISTER")}
    cmd = ["rocprofv3", "-E", yaml, "--pmc", *ns, "--output-format", "csv", "-d", out, "-o", tag, "--",
           sys.executable, os.path.abspath(__file__), "--worker", json.dumps(p)]
    pr = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    if pr.returncode:
        print(pr.stderr[-3000:])
        raise SystemExit(tag + " failed")
    path = glob.glob(os.path.join(out, "**", f"{tag}_counter_collection.csv"), recursive=True)[0]
    per = {}
    for r in csv.DictReader(open(path)):
        if "line_kernel" in r["Kernel_Name"] or "walk_kernel" in r["Kernel_Name"]:
            per.setdefault(int(r["Dispatch_Id"]), {})[r["Counter_Name"]] = float(r["Counter_Value"])
    for f in glob.glob(os.path.join(out, "**", f"{tag}_*"), recursive=True):
        os.remove(f)
    return [np.array([[per[i][f"{base}_X{j}C{k}"] for k in range(NC)] for j in range(NX)]) for i in sorted(per)]


def run_map(out, yaml):
    arrs = profile(dict(mode="map"), out, yaml, "REQ")
    offs = map_offsets()
    assert len(arrs) == len(offs), (len(arrs), len(offs))
    res = []
    for off, a in zip(offs, arrs):
        per_x = a.argmax(axis=1)
        res.append(dict(offset=off, channel_per_xcd=per_x.tolist(), channel=int(np.bincount(per_x).argmax()),
                        share=float((a.max(axis=1) / a.sum(axis=1)).mean())))
    json.dump(res, open(os.path.join(out, "map.json"), "w"), indent=0)
    ch = [r["channel"] for r in res[:512]]
    agree = np.mean([len(set(r["channel_per_xcd"])) == 1 for r in res])
    L = [f"Channel of each 128-byte line at offset 128 i from the buffer start (one line per dispatch, read by 256 "
         f"workgroups). All 8 XCDs agree for {agree:.0%} of offsets; mean share of the XCD's requests in its top "
         f"channel {np.mean([r['share'] for r in res]):.2f}.", ""]
    for row in range(0, 512, 32):
        L.append(f"{row * 128:6d} B: " + " ".join(f"{c:2d}" for c in ch[row:row + 32]))
    L += ["", "Power-of-two offsets: " + ", ".join(f"{r['offset']}: {r['channel']}" for r in res[512:])]
    print("\n".join(L))
    return L


def run_fit(out):
    """Fit channel(address) as XOR of per-bit vectors from map.json and predict one K step's spread."""
    m = json.load(open(os.path.join(out, "map.json")))
    ch = {r["offset"]: r["channel_per_xcd"][0] for r in m}
    c0 = ch[0]
    v = {b: ch[1 << b] ^ c0 for b in range(7, 31) if (1 << b) in ch}

    def chan(a):
        c = c0
        for b, x in v.items():
            if a >> b & 1:
                c ^= x
        return c

    bad = sum(chan(o) != c for o, c in ch.items())
    flips = sorted({r["channel_per_xcd"][j] ^ r["channel_per_xcd"][0] for r in m for j in range(NX)})
    L = [f"channel = c0 XOR (XOR of v[b] over the set address bits b), c0 = {c0}; mismatches against the map: {bad} "
         f"of {len(ch)}. Per-XCD XOR against XCD 0: {flips}.", "",
         "| bit | " + " | ".join(str(b) for b in sorted(v)) + " |", "|---|" + "---|" * len(v),
         "| v[b] | " + " | ".join(str(v[b]) for b in sorted(v)) + " |", "",
         "Predicted spread of one K step of the walk (512 programs x 128 rows, program p on XCD p % 8):", "",
         "| pad (B) | max/mean | min/mean | cv |", "|---|---|---|---|"]
    for pad in PADS_B:
        a = np.zeros((NX, NC))
        for p in range(R // ROWS):
            x = p % NX
            flip = m[0]["channel_per_xcd"][x] ^ m[0]["channel_per_xcd"][0]
            for i in range(ROWS):
                a[x, chan((p * ROWS + i) * (2 * K + pad)) ^ flip] += 1
        n = a / a.mean()
        L.append(f"| {pad} | {n.max():.3f} | {n.min():.3f} | {a.std() / a.mean():.3f} |")
    print("\n".join(L))
    return L


def run_counts(out, yaml):
    rows = []
    for steps in (1, 16, K // BK):
        for pad in PADS_B:
            r = dict(steps=steps, pad_b=pad)
            for base in ("REQ", "RD"):
                arrs = profile(dict(mode="walk", pad_b=pad, steps=steps), out, yaml, base)
                a = np.median(np.stack(arrs[2:]), axis=0)
                r[base] = a.tolist()
                m = a / a.mean()
                r[base + "_max"], r[base + "_min"], r[base + "_cv"] = float(m.max()), float(m.min()), float(a.std() / a.mean())
                r[base + "_total"] = float(a.sum())
            rows.append(r)
            print(f"steps {steps} pad {pad} B: requests {r['REQ_total']:.4g} max/mean {r['REQ_max']:.3f} min {r['REQ_min']:.3f}; "
                  f"memory reads max {r['RD_max']:.3f} min {r['RD_min']:.3f}", flush=True)
    json.dump(rows, open(os.path.join(out, "counts.json"), "w"))
    L = ["| K steps | pad (B) | requests | req max/mean | req min/mean | req cv | memory reads | rd max/mean | rd min/mean | rd cv |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['steps']} | {r['pad_b']} | {r['REQ_total']:.4g} | {r['REQ_max']:.3f} | {r['REQ_min']:.3f} | "
                 f"{r['REQ_cv']:.3f} | {r['RD_total']:.4g} | {r['RD_max']:.3f} | {r['RD_min']:.3f} | {r['RD_cv']:.3f} |")
    print("\n".join(L))
    return L


def run_time():
    import torch
    from timing_common import graph_time
    rows = []
    for pad in PADS_B:
        launch, x = make_walk(pad, K // BK)
        launch()
        torch.cuda.synchronize()
        r = graph_time.graph_time([launch], warmup_ms=500.0, min_graph_ms=4.0, seconds=1.0)
        tbps = R * K * 2 / (r["us"] * 1e-6) / 1e12
        rows.append(dict(pad_b=pad, us=r["us"], tbps=tbps))
        print(f"pad {pad} B: {r['us']:.1f} us, {tbps:.2f} TB/s", flush=True)
        del x
    L = ["| pad (B) | us | TB/s | / unpadded |", "|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['pad_b']} | {r['us']:.1f} | {r['tbps']:.2f} | {r['us'] / rows[0]['us']:.3f} |")
    print("\n".join(L))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/strided_read")
    ap.add_argument("--map", action="store_true")
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--fit", action="store_true", help="fit the channel hash from map.json (run --map first)")
    ap.add_argument("--l2", action="store_true", help="L2-resident walk over 33 strides (+0 to +4 KiB)")
    ap.add_argument("--worker")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    yaml = os.path.join(out, "xcd_channel_counters.yaml")
    write_yaml(yaml)
    L = []
    if a.time:
        L += ["## Time, full walk", ""] + run_time() + [""]
    if a.map:
        L += ["## Address to channel", ""] + run_map(out, yaml) + [""]
    if a.counts:
        L += ["## Requests per (XCD, channel), rocprofv3 --pmc", ""] + run_counts(out, yaml) + [""]
    if a.fit:
        L += ["## Linear fit of the channel hash", ""] + run_fit(out) + [""]
    if a.l2:
        L += ["## L2-resident walk", ""] + run_l2([128 * i for i in range(33)]) + [""]
    open(os.path.join(out, "summary_" + "_".join(k for k in ("time", "map", "counts", "fit", "l2") if getattr(a, k)) + ".md"),
         "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
