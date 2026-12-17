"""Thread trace (ATT) and the compute clock: what a trace's cycle counts mean when the clock moves.

One process per run, under rocprofv3 --att --selected-regions. The kernel's 4 ms graph replays untraced for
--warm-s; then, --reps times: an optional idle pause (--idle-s), one graph of --n dispatches with the region
open around it only, and --gap-s of untraced replays. The clock mode is whatever was set by hand; name the
run with --tag.

    HIP_VISIBLE_DEVICES=4 python3 blog_att_clock.py --tag full_steady --variant full
    HIP_VISIBLE_DEVICES=4 python3 blog_att_clock.py --tag full_idle --variant full --idle-s 1
    HIP_VISIBLE_DEVICES=4 python3 blog_att_clock.py --tag full_allse --variant full --se-mask 0xffffffff
    python3 blog_att_clock.py --summary

Summary, per traced dispatch: the clock from the trace's endpoints (shader-clock cycles over the 100 MHz
reference clock), and per instruction class the decoder's latency, stall and idle cycles per traced wave.
"""

import argparse
import collections
import glob
import gzip
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "blog", "att_clock")
RT_MHZ = 100.0
CLASSES = ("v_mfma", "wait_vm", "wait_lgkm", "s_barrier", "buffer_load", "ds_read", "ds_write", "other")


def worker(a):
    import torch

    import blog_common as bc
    variants = () if a.variant == "full" else (a.variant,)
    cond, info = bc.kernel_cond(a.variant, a.kernel, seed=a.seed, variants=variants)
    launchers = cond.keep if a.variant == "full" else info["variant_launchers"][a.variant]
    from timing_common import graph_time
    g = cond.graph if a.variant == "full" else graph_time._graph(launchers, cond.n)
    probe = graph_time._graph(launchers, a.n)
    tracer = bc.Tracer()

    def replay_for(s):
        t = time.monotonic() + s
        while time.monotonic() < t:
            for _ in range(8):
                g.replay()
            torch.cuda.synchronize()

    replay_for(a.warm_s)
    for r in range(a.reps):
        if a.idle_s:
            time.sleep(a.idle_s)
        tracer.resume()
        if a.eager:
            for i in range(a.n):
                launchers[i % len(launchers)]()
        else:
            probe.replay()
        torch.cuda.synchronize()
        tracer.pause()
        replay_for(a.gap_s)
    print(json.dumps(dict(done=True, kernel_name=info["name"])), flush=True)


def run(a):
    tdir = os.path.join(a.out, a.tag)
    os.makedirs(tdir, exist_ok=True)
    att = ["--att", "--att-target-cu", str(a.target_cu), "--att-buffer-size", hex(a.buffer_mib << 20)]
    if a.se_mask:
        att += ["--att-shader-engine-mask", a.se_mask]
    if a.dispatch_range:
        att += ["--kernel-include-regex", a.kernel_regex, "--kernel-iteration-range", a.dispatch_range]
    else:
        att += ["--selected-regions"]
    cmd = ["rocprofv3", *att, "--kernel-trace", "--output-format", "csv", "-d", tdir,
           "-o", a.tag, "--", sys.executable, os.path.abspath(__file__), "--worker"] + sys.argv[1:]
    env = dict(os.environ, BLOG_TRACE="1")
    with open(os.path.join(a.out, f"{a.tag}.log"), "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT, env=env)
    json.dump(dict(vars(a), returncode=p.returncode, bdf=_bdf()), open(os.path.join(a.out, f"{a.tag}.json"), "w"),
              indent=1)
    print(f"{a.tag}: exit {p.returncode}")


def _bdf():
    import stop_common as sc
    return sc.visible_bdf()


def _cls(isa):
    op = isa.split()[0] if isa else ""
    if op == "s_waitcnt":
        return "wait_vm" if "vmcnt" in isa else "wait_lgkm"
    for c in ("v_mfma", "s_barrier", "buffer_load", "ds_read", "ds_write"):
        if op.startswith(c):
            return c
    return "other"


def _json(path):
    return json.load(gzip.open(path + ".gz") if os.path.exists(path + ".gz") else open(path))


def kernel_trace(tdir):
    """{dispatch id: (start ns, end ns)} of every dispatch in the run's kernel trace."""
    import csv
    f = glob.glob(os.path.join(tdir, "**", "*kernel_trace.csv*"), recursive=True)
    if not f:
        return {}
    fh = gzip.open(f[0], "rt") if f[0].endswith(".gz") else open(f[0])
    return {int(r["Dispatch_Id"]): (int(r["Start_Timestamp"]), int(r["End_Timestamp"])) for r in csv.DictReader(fh)}


def neighbours(kt, did, k=20):
    """The traced dispatch's duration and the idle time before it, and the median duration of the k
    untraced dispatches on each side (us)."""
    if did not in kt:
        return {}
    s, e = kt[did]
    prev = kt.get(did - 1)
    near = [kt[i][1] - kt[i][0] for i in list(range(did - k - 4, did - 4)) + list(range(did + 5, did + k + 5))
            if i in kt]
    return dict(us=(e - s) / 1e3, gap_before_us=(s - prev[1]) / 1e3 if prev else None,
                neighbour_us=float(np.median(near)) / 1e3 if near else None)


def dispatch_rows(tdir):
    rows = []
    kt = kernel_trace(tdir)
    for d in sorted(glob.glob(os.path.join(tdir, "**", "ui_output_agent_*_dispatch_*"), recursive=True)):
        rt = _json(os.path.join(d, "realtime.json"))
        code = _json(os.path.join(d, "code.json"))["code"] or []
        clocks = []
        for se, pts in rt.items():
            if se == "metadata" or len(pts) < 2:
                continue
            (g0, r0), (g1, r1) = pts[0], pts[-1]
            if r1 > r0:
                clocks.append(dict(se=se, gfx_cycles=g1 - g0, us=(r1 - r0) / RT_MHZ, mhz=(g1 - g0) / (r1 - r0) * RT_MHZ))
        sums = {c: collections.Counter() for c in CLASSES}
        waves = 0
        for ent in code:
            isa, hit, lat, stall, idle = ent[0], ent[6], ent[7], ent[8], ent[9]
            c = _cls(isa)
            sums[c].update(dict(hit=hit, latency=lat, stall=stall, idle=idle))
            if isa.startswith("s_endpgm"):
                waves += hit
        did = int(d.rsplit("_", 1)[1])
        rows.append(dict(dispatch=os.path.basename(d), clocks=clocks, waves=waves, **neighbours(kt, did),
                         per_wave={c: {k: v / waves for k, v in s.items()} for c, s in sums.items()} if waves else {}))
    return rows


def sc_table(hdr, rows):
    import stop_common as sc
    return sc.md_table(hdr, rows)


def summary(out):
    L = ["# Thread trace and the compute clock (MI355X)", "",
         "Per run: the mean over traced dispatches. Clock: shader-clock cycles over the 100 MHz reference clock "
         "between the trace's endpoints (the slowest of the traced shader engines). Cycles: the decoder's per-"
         "instruction latency (stall + issue) and idle, summed per class, per traced wave.", ""]
    res = {}
    for meta in sorted(glob.glob(os.path.join(out, "*.json"))):
        m = json.load(open(meta))
        if "tag" not in m:
            continue
        by = collections.defaultdict(list)   # one directory per traced shader engine (one per XCD by default)
        for r in dispatch_rows(os.path.join(out, m["tag"])):
            by[r["dispatch"].rsplit("_", 1)[1]].append(r)
        disp = []
        for did, rs in sorted(by.items()):
            clk = [c["mhz"] for r in rs for c in r["clocks"]]
            w = sum(r["waves"] for r in rs)
            pw = {c: {k: sum(r["per_wave"][c].get(k, 0) * r["waves"] for r in rs if r["waves"]) / w
                      for k in ("latency", "stall", "idle", "hit")} for c in CLASSES} if w else {}
            disp.append(dict(dispatch=int(did), mhz_slowest=min(clk) if clk else None,
                             mhz_mean=float(np.mean(clk)) if clk else None, waves=w, per_wave=pw,
                             wave_cycles=sum(v["latency"] + v["idle"] for v in pw.values()) if w else None,
                             us=rs[0].get("us"), gap_before_us=rs[0].get("gap_before_us"),
                             neighbour_us=rs[0].get("neighbour_us")))
        dec = [d for d in disp if d["waves"]]
        mean = lambda k, ds=disp: float(np.mean([d[k] for d in ds if d.get(k) is not None])) if any(
            d.get(k) is not None for d in ds) else None
        res[m["tag"]] = dict(meta=m, dispatches=disp, n=len(disp), n_decoded=len(dec),
                             mhz_slowest=mean("mhz_slowest"), mhz_mean=mean("mhz_mean"), us=mean("us"),
                             gap_before_us=mean("gap_before_us"), neighbour_us=mean("neighbour_us"),
                             wave_cycles=mean("wave_cycles", dec),
                             per_wave={c: {k: float(np.mean([d["per_wave"][c][k] for d in dec]))
                                           for k in ("latency", "stall", "idle", "hit")} for c in CLASSES} if dec else {})
    f = lambda v, p=0: "" if v is None else f"{v:.{p}f}"
    hdr = ["run", "variant", "mode", "SE mask", "dispatches (decoded)", "clock MHz slowest / mean XCD",
           "traced us", "idle before us", "untraced neighbours us"]
    L += sc_table(hdr, [[t, d["meta"]["variant"], "dispatch" if d["meta"]["dispatch_range"] else "region",
                         d["meta"]["se_mask"] or "0x1", f"{d['n']} ({d['n_decoded']})",
                         f"{f(d['mhz_slowest'])} / {f(d['mhz_mean'])}", f(d["us"], 1), f(d["gap_before_us"], 1),
                         f(d["neighbour_us"], 1)] for t, d in res.items()])
    L += ["", "Cycles per traced wave (decoder latency = stall + issue; idle counted separately):", ""]
    hdr = ["run", "wave cycles", "MFMA latency", "vmcnt wait latency", "lgkmcnt wait latency", "barrier latency",
           "everything else"]
    rows = []
    for t, d in res.items():
        if not d["n_decoded"]:
            continue
        p = d["per_wave"]
        main = sum(p[c]["latency"] for c in ("v_mfma", "wait_vm", "wait_lgkm", "s_barrier"))
        rows.append([t, f(d["wave_cycles"]), f(p["v_mfma"]["latency"]), f(p["wait_vm"]["latency"]),
                     f(p["wait_lgkm"]["latency"]), f(p["s_barrier"]["latency"]), f(d["wave_cycles"] - main)])
    L += sc_table(hdr, rows)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--tag")
    ap.add_argument("--kernel", default="gemm_pb")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--warm-s", type=float, default=60.0)
    ap.add_argument("--idle-s", type=float, default=0.0)
    ap.add_argument("--gap-s", type=float, default=5.0)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--n", type=int, default=4, help="dispatches per traced graph")
    ap.add_argument("--eager", action="store_true", help="launch the traced dispatches directly, not as a graph")
    ap.add_argument("--dispatch-range", default="",
                    help="dispatch mode instead of --selected-regions: rocprofv3's iteration range, e.g. [20000-20003]")
    ap.add_argument("--kernel-regex", default="gemm_a16w16")
    ap.add_argument("--target-cu", type=int, default=1)
    ap.add_argument("--buffer-mib", type=int, default=256)
    ap.add_argument("--se-mask", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.worker:
        worker(a)
    elif a.summary:
        summary(a.out)
    else:
        assert a.tag, "--tag names the run"
        run(a)


if __name__ == "__main__":
    main()
