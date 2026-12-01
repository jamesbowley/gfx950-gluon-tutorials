"""The SD of one recipe result over a span longer than the level shifts, and a new process against the same
allocation measured at the same spacing.

Per kernel, SLOTS slots of about SLOT_S each, on one GPU. Two kinds of measurement alternate:
- ref: one long-lived process holding one ring of up to 100 separately allocated sets (stop_recipe.build), the
  same allocation all along. In each slot it replays the recipe's fixed measurement (0.5 s untimed, 2 s timed),
  then keeps the kernel running for HOLD_S (so the GPU stays at the kernel's own temperature, and the hold is a
  continuous record of the drift), then pauses.
- new: in the pause, one recipe run in a fresh process (stop_recipe.py's worker, fixed mode: a new allocation of
  up to 100 sets, 0.5 s + 2 s), as in chain 12.
Before ref resumes, the GPU idles for as long as the last new run took to build its sets, so both kinds start
their 0.5 s + 2 s after about the same idle gap. The first slot starts with WARM_S of the kernel (a session
warm-up, as chain 12).

What it separates (SD of the slot values, %, over SLOTS x SLOT_S):
- ref: drift and level shifts of one allocation, with the recipe's protocol;
- new: the same plus a new allocation and process each time;
- new^2 - ref^2: what a new allocation (of up to 100 sets) and process add.

    HIP_VISIBLE_DEVICES=1 python3 stop_span.py --kernels gemm_pb,gemm_lp,read64,skinny64_nt   # -> results/stop/span, ~2.2 h
    HIP_VISIBLE_DEVICES=1 python3 stop_span.py --kernels read64 --slots 2 --scale 0.05 --out /tmp/span   # dry run
    python3 stop_span.py --summary
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "span")
SLOTS = 12
HOLD_S = 140.0
WARM_S = 60.0
FIX_WARM_S = 0.5
FIX_MEASURE_S = 2.0
MAX_SETS = 100
MEM_GIB = 64.0


# ---------------------------------------------------------------------------------------
# the long-lived process (commands on stdin, one line per slot; replies on stdout)
# ---------------------------------------------------------------------------------------
def ref_worker(spec):
    import torch
    from timing_common import boundary
    import stop_recipe as sr
    out, tag, k = spec["out"], spec["tag"], spec["scale"]
    wall_proc = time.time()
    launchers, info = sr.build(spec["kernel"], MAX_SETS, MEM_GIB)
    g, n, _ = sc.graph(launchers)
    torch.cuda.synchronize()
    slots = []
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        print("READY", flush=True)
        for line in sys.stdin:
            cmd = line.split()
            if not cmd or cmd[0] == "QUIT":
                break
            i, idle_s = int(cmd[1]), float(cmd[2])
            time.sleep(idle_s)
            segs = ([(g, WARM_S * k)] if i == 0 else []) + [(g, FIX_WARM_S * k), (g, FIX_MEASURE_S * k), (g, HOLD_S * k)]
            wall = time.time()
            r = boundary.run_chain(segs)
            off = 1 if i == 0 else 0
            sc.save_replays(out, f"{tag}_s{i}", r, rec.t_ref_ns)
            us = r["us"] / n
            slots.append(dict(slot=i, wall_start=wall, idle_s=idle_s, us=float(us[r["seg"] == off + 1].mean()),
                              hold_us=float(us[r["seg"] == off + 2].mean()), replays=int(r["replays"])))
            sc.save_json(os.path.join(out, tag + ".json.part"), dict(spec, slots=slots))
            print(f"DONE {i} {slots[-1]['us']:.4f}", flush=True)
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, n=n, sets=info["sets"], set_bytes=info["set_bytes"], ptrs=info["ptrs"], slots=slots,
                      wall_proc=wall_proc, env=sc.environment()))
    if os.path.exists(os.path.join(out, tag + ".json.part")):
        os.remove(os.path.join(out, tag + ".json.part"))


def new_run(out, tag, kernel, bdf, scale):
    """One recipe run in a fresh process (stop_recipe.py's worker); returns its metadata."""
    spec = dict(tag=tag, name=tag.rsplit("_r", 1)[0], kernel=kernel, mode="fixed", warm_s=FIX_WARM_S,
                measure_s=FIX_MEASURE_S, x=0.25, max_sets=MAX_SETS, mem_gib=MEM_GIB, n_fixed=0, extra=0, scale=scale,
                out=out, bdf=bdf)
    sc.clean(out, tag)
    p = subprocess.run([sys.executable, os.path.join(sc.HERE, "stop_recipe.py"), "--worker", json.dumps(spec)], cwd=sc.HERE)
    path = os.path.join(out, tag + ".json")
    if p.returncode or not os.path.exists(path):
        subprocess.run(["pkill", "-INT", "-f", os.path.join(os.path.abspath(out), tag + "_pmraw.npz")])
        raise SystemExit(f"{tag} failed (exit {p.returncode})")
    return json.load(open(path))


def run_kernel(kernel, out, slots, scale):
    bdf = sc.visible_bdf()
    bus = bdf.split(":")[1]
    rtag = f"{kernel}_b{bus}_ref"
    if os.path.exists(os.path.join(out, rtag + ".json")):
        print(f"{kernel}: done, skipped", flush=True)
        return
    for f in glob.glob(os.path.join(out, f"{kernel}_b{bus}_*")):
        os.remove(f)
    spec = dict(tag=rtag, kernel=kernel, scale=scale, out=out, bdf=bdf, slots=slots)
    ref = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--ref-worker", json.dumps(spec)], cwd=sc.HERE,
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def expect(word):
        while True:
            ln = ref.stdout.readline()
            if not ln:
                raise SystemExit(f"{rtag}: the long-lived process ended (exit {ref.wait()})")
            if ln.startswith(word):
                return ln
            sys.stdout.write("  ref: " + ln)

    expect("READY")
    idle = 0.0
    t0 = time.time()
    for i in range(slots):
        ref.stdin.write(f"RUN {i} {idle:.3f}\n")
        ref.stdin.flush()
        d = expect("DONE").split()
        m = new_run(out, f"{kernel}_b{bus}_new_r{i}", kernel, bdf, scale)
        idle = float(m["build_s"])
        print(f"[{kernel} {i + 1}/{slots}] ref {float(d[2]):.4f} us, new {m['us']:.4f} us ({m['sets']} sets, built in "
              f"{idle:.0f} s), {time.time() - t0:.0f} s", flush=True)
    ref.stdin.write("QUIT\n")
    ref.stdin.flush()
    ref.wait()
    if ref.returncode or not os.path.exists(os.path.join(out, rtag + ".json")):
        raise SystemExit(f"{rtag} failed (exit {ref.returncode})")


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def sd_ci(x):
    from scipy import stats
    x = np.asarray(x, float)
    p = 100 * (x / x.mean() - 1)
    sd = float(p.std(ddof=1))
    df = len(p) - 1
    return p, sd, sd * np.sqrt(df / stats.chi2.ppf(0.975, df)), sd * np.sqrt(df / stats.chi2.ppf(0.025, df))


def summary(out):
    L = ["# The SD of one recipe result over half an hour: one allocation against a new process each time", "",
         f"`stop_span.py`: per kernel, {SLOTS} slots of about {HOLD_S + 10:.0f} s. ref: one long-lived process on one "
         f"allocation, {FIX_WARM_S:g} s + {FIX_MEASURE_S:g} s at the start of every slot, then {HOLD_S:g} s of the "
         f"kernel. new: a fresh process (new allocation of up to {MAX_SETS} sets) in every pause, "
         f"{FIX_WARM_S:g} s + {FIX_MEASURE_S:g} s, as chain 12. SD % of the slot values, 95% interval (chi-square).", ""]
    rows, extra = [], []
    for p in sorted(glob.glob(os.path.join(out, "*_ref.json"))):
        m = json.load(open(p))
        k = m["kernel"]
        bus = m["bdf"].split(":")[1]
        sl = m["slots"]
        new = [json.load(open(q)) for q in sorted(glob.glob(os.path.join(out, f"{k}_b{bus}_new_r*.json")),
                                                  key=lambda q: int(q.rsplit("_r", 1)[1][:-5]))]
        ref_us = np.array([s["us"] for s in sl])
        hold_us = np.array([s["hold_us"] for s in sl])
        new_us = np.array([x["us"] for x in new])
        _, s_ref, lo_r, hi_r = sd_ci(ref_us)
        _, s_hold, lo_h, hi_h = sd_ci(hold_us)
        _, s_new, lo_n, hi_n = sd_ci(new_us)
        add = float(np.sqrt(max(0.0, s_new ** 2 - s_ref ** 2)))
        span = (sl[-1]["wall_start"] - sl[0]["wall_start"]) / 60
        off = 100 * (new_us.mean() / ref_us.mean() - 1)
        rows.append([k, len(sl), f"{span:.0f}", f"{s_ref:.3f} ({lo_r:.3f} to {hi_r:.3f})",
                     f"{s_hold:.3f} ({lo_h:.3f} to {hi_h:.3f})", f"{s_new:.3f} ({lo_n:.3f} to {hi_n:.3f})", f"{add:.3f}",
                     f"{off:+.3f}", f"{np.mean([x['build_s'] for x in new]):.0f}", m["sets"]])
        extra.append(f"- **{k}:** ref " + ", ".join(f"{v:.3f}" for v in ref_us) + " us; new "
                     + ", ".join(f"{v:.3f}" for v in new_us) + " us")
    L += sc.md_table(["kernel", "slots", "span min", "ref: one allocation, 0.5 s + 2 s", f"ref: {HOLD_S:g} s hold means",
                      "new: a new process each", "sqrt(new^2 - ref^2)", "new - ref mean %", "new build s", "ref sets"], rows)
    L += ["", "Slot values:", ""] + extra
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    print(txt)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--ref-worker":
        return ref_worker(json.loads(sys.argv[2]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="gemm_pb,gemm_lp,read64,skinny64_nt")
    ap.add_argument("--slots", type=int, default=SLOTS)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies every duration")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    os.makedirs(a.out, exist_ok=True)
    for k in a.kernels.split(","):
        assert k in sc.KERNELS, k
        run_kernel(k, a.out, a.slots, a.scale)
    summary(a.out)


if __name__ == "__main__":
    main()
