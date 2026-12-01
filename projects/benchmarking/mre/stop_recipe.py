"""The benchmarking recipe of stopping_method.md: one measurement of one kernel.

One measurement is one process. Inputs: a ring of up to MAX_SETS separately allocated input sets
(at least stop_common's rule, at most what fits in --mem-gib), then a 512 MiB flush read; more sets
average out more of the allocation's effect. Then, by --mode:
- fixed (default): replay the kernel's graph for --warm-s untimed (the first replays after the
  build's idle run slow), then --measure-s timed. The result is the mean over the timed part.
  Run once per session after a warm-up (--warm-s 60 for the first run), so that every measurement
  starts warm.
- stop: replay until the mean of the last W s agrees with the W s before within --x (W = 10 s, or
  40 s once the firmware shows the kernel at the power limit), or CAP_S; the result is the last W s.

What a result can't show from the inside: its allocation and process, and session-level shifts.
The summary measures how much results of the same kernel scatter between runs (sigma, %), and
judges a change between two groups of runs with Welch's t (3 or more runs each) or with sigma:
    changed:            |B - A| > 1.96 sqrt(sigma_A^2 / k_A + sigma_B^2 / k_B)
    no change above d:  |B - A| + 1.645 sqrt(...) < d
    otherwise:          undetermined (measure more runs of each).
Each group's mean is also set against the GPU's long-run value where one exists (results/stop/nested
grand mean, else the mean late level of results/stop/repeat).

Known change (--n-fixed N --extra k): the graph holds N + k dispatches and the time is divided by N,
so the result is exactly k / N more work than with --extra 0.

    HIP_VISIBLE_DEVICES=1 python3 stop_recipe.py --kernel gemm_pb --runs 1 --warm-s 60 --name warmup   # session warm-up
    HIP_VISIBLE_DEVICES=1 python3 stop_recipe.py --kernel gemm_pb --runs 8 --name cal_gemm_pb
    HIP_VISIBLE_DEVICES=1 python3 stop_recipe.py --kernel gemm_pb --n-fixed 128 --extra 1 --runs 4
    python3 stop_recipe.py --summary          # -> results/stop/recipe/summary.md, calibration.json
"""

import argparse
import glob
import json
import math
import os
import time

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "recipe")
MAX_SETS = 100
MEM_GIB = 64.0
WARM_S = 0.5
MEASURE_S = 2.0
X_PCT = 0.25
W_SHORT_S = 10.0
W_LONG_S = 40.0
PPT_POWER_BOUND = 0.5
PPT_FROM_S = 2.0
CAP_S = 300.0


def build(kernel, max_sets=MAX_SETS, mem_gib=MEM_GIB, seed=0):
    """A ring of separately allocated sets: max(rule, min(max_sets, what fits in mem_gib)); (launchers, info)."""
    import torch
    from timing_common import kernels
    spec = sc.KERNELS[kernel]
    launchers, sets, ptrs, s = [], None, [], 0
    while sets is None or s < sets:
        torch.manual_seed(1000 * seed + s)
        if spec["kind"] == "gemm":
            launch, check, inf = kernels.make_skinny(spec["K"], M=spec["M"], N=spec["N"], tile=spec["tile"],
                                                     hints=spec.get("hints"))
        else:
            launch, check, inf = kernels.make_read(spec["nbytes"])
        if s == 0:
            check()
            fit = int(mem_gib * 2 ** 30 // max(1, inf["bytes"]))
            sets = max(sc.n_sets(inf["bytes"]), min(max_sets, fit))
            nbytes = inf["bytes"]
        ptrs.append(int(inf["tensors"][0].data_ptr()))
        launchers.append(launch)
        s += 1
    torch.cuda.synchronize()
    sc.flush_read()
    return launchers, dict(sets=sets, set_bytes=nbytes, ptrs=ptrs)


class Stopper:
    """The stopping test, called by boundary.run_chain before every replay with the spans so far."""

    def __init__(self, bdf, x=X_PCT, cap_s=CAP_S, scale=1.0):
        from timing_common import pm_sampler as pm
        self.pm, self.path = pm, f"/sys/bus/pci/devices/{bdf}/pm_metrics"
        self.x, self.cap, self.scale = x, cap_s * scale, scale
        self.ends, self.sums = [0.0], [0.0]
        self.k, self.next_check = 0, 1.0
        self.ppt0, self.ppt, self.W = None, 0.0, W_SHORT_S * scale
        self.checks, self.result = [], None

    def _ppt(self):
        d = self.pm.decode(open(self.path, "rb").read(self.pm.READ_BYTES))
        return float(d["PptResidencyAcc"]), float(d["AccumulationCounter"])

    def window(self, a, b):
        e = np.asarray(self.ends)
        s = np.asarray(self.sums)
        i, j = np.searchsorted(e, a, "right"), np.searchsorted(e, b, "right") - 1
        return (s[j] - s[i - 1]) / (j - i + 1) if j >= i else float("nan")

    def __call__(self, us):
        while self.k < len(us):
            self.ends.append(self.ends[-1] + us[self.k] / 1e6)
            self.sums.append(self.sums[-1] + us[self.k])
            self.k += 1
        T = self.ends[-1]
        if T < self.next_check * self.scale:
            return False
        self.next_check += 1
        if T >= PPT_FROM_S * self.scale:
            acc = self._ppt()
            if self.ppt0 is None:
                self.ppt0 = acc
            elif acc[1] > self.ppt0[1]:
                self.ppt = (acc[0] - self.ppt0[0]) / (acc[1] - self.ppt0[1])
                self.W = (W_LONG_S if self.ppt > PPT_POWER_BOUND else W_SHORT_S) * self.scale
        W = self.W
        if T < 2 * W:
            return False
        a, b = self.window(T - W, T), self.window(T - 2 * W, T - W)
        d = 100 * abs(a / b - 1)
        self.checks.append((T, W, d))
        if d < self.x or T >= self.cap:
            self.result = dict(settled=bool(d < self.x), t_s=T, W_s=W, diff_pct=d, ppt=self.ppt, mean_span_us=a)
            return True
        return False


def worker(spec):
    import torch
    from timing_common import boundary, graph_time
    out, tag, k = spec["out"], spec["tag"], spec["scale"]
    wall_proc = time.time()
    launchers, info = build(spec["kernel"], spec["max_sets"], spec["mem_gib"])
    if spec.get("n_fixed"):
        g, n = graph_time._graph(launchers, spec["n_fixed"] + spec.get("extra", 0)), spec["n_fixed"]
    else:
        g, n, _ = sc.graph(launchers)
    torch.cuda.synchronize()
    st = Stopper(spec["bdf"], spec["x"], scale=k) if spec["mode"] == "stop" else None
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        wall_start = time.time()
        if st:
            r = boundary.run_chain([(g, CAP_S * k + 60)], stop=st)
        else:
            r = boundary.run_chain([(g, spec["warm_s"] * k), (g, spec["measure_s"] * k)])
        wall_end = time.time()
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    if st:
        res = st.result or dict(settled=False, t_s=st.ends[-1], W_s=st.W, diff_pct=float("nan"), ppt=st.ppt,
                                mean_span_us=float(np.mean(r["us"])))
        res["checks"] = st.checks
    else:
        res = dict(mean_span_us=float(r["us"][r["seg"] == 1].mean()), timed_replays=int((r["seg"] == 1).sum()))
    pm = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    sc.save_json(os.path.join(out, tag + ".json"),
                 dict(spec, **res, us=res["mean_span_us"] / n, n=n, sets=info["sets"], set_bytes=info["set_bytes"],
                      ptrs=info["ptrs"], pm=sc.pm_between(pm, 0, 1e9, busy=50), wall_proc=wall_proc,
                      wall_start=wall_start, wall_end=wall_end, build_s=wall_start - wall_proc, env=sc.environment()))


def describe(m):
    head = f"{m['kernel']}{'+' + str(m['extra']) + '/' + str(m['n_fixed']) if m.get('extra') else ''}: {m['us']:.3f} us, {m['sets']} sets"
    if m["mode"] == "stop":
        return (head + f", {'settled' if m['settled'] else 'NOT settled'} at {m['t_s']:.0f} s (W {m['W_s']:.0f} s, "
                f"diff {m['diff_pct']:.3f}%, PPT {m['ppt']:.2f}), built in {m['build_s']:.0f} s")
    return head + f", {m['warm_s']:g} s untimed + {m['measure_s']:g} s timed, built in {m['build_s']:.0f} s"


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def welch(xa, xb, conf):
    from scipy import stats
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    va, vb = xa.var(ddof=1) / len(xa), xb.var(ddof=1) / len(xb)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(xa) - 1) + vb ** 2 / (len(xb) - 1)) if se > 0 else len(xa) + len(xb) - 2
    return float(stats.t.ppf(0.5 + conf / 2, df)) * se


def compare(a_us, b_us, d=0.5, sigma_a=None, sigma_b=None):
    """B against A from lists of run results (us). sigma_*: calibrated run SDs (%), used when a
    side has fewer than 3 runs."""
    ref = float(np.mean(a_us))
    xa, xb = 100 * (np.asarray(a_us) / ref - 1), 100 * (np.asarray(b_us) / ref - 1)
    diff = float(xb.mean() - xa.mean())
    if len(xa) >= 3 and len(xb) >= 3:
        h95, h90, how = welch(xa, xb, 0.95), welch(xa, xb, 0.90), "Welch"
    else:
        se = math.sqrt(sigma_a ** 2 / len(xa) + sigma_b ** 2 / len(xb))
        h95, h90, how = 1.96 * se, 1.645 * se, "calibrated"
    changed, same = abs(diff) > h95, abs(diff) + h90 < d
    v = ("changed by less than d" if changed and same else "changed" if changed
         else "no change above d" if same else "undetermined")
    return dict(diff_pct=diff, ci95=[diff - h95, diff + h95], verdict=v, how=how, d=d)


def load_runs(out):
    runs = []
    for p in sorted(glob.glob(os.path.join(out, "*.json"))):
        m = json.load(open(p))
        if "mean_span_us" in m:
            runs.append(m)
    return runs


def long_run_values():
    """{kernel: (us, source)}: the GPU's long-run value per kernel, from stop_nested (grand mean over
    processes and rings) or else stop_repeat (mean late level of the repeats of one allocation)."""
    import stop_common as sc_
    res = {}
    p = os.path.join(sc_.RESULTS, "nested", "summary.json")
    if os.path.exists(p):
        for k, v in json.load(open(p)).items():
            res[k] = (v["grand_us"], "nested")
    rep = os.path.join(sc_.RESULTS, "repeat")
    for f in sorted(glob.glob(os.path.join(rep, "*_p0_r*.json"))):
        m = json.load(open(f))
        k = m["kernel"]
        if k in res and res[k][1] == "nested":
            continue
        _, r = sc_.load_replays(rep, os.path.basename(f)[:-5])
        T = sc_.duration(r)
        res.setdefault(k, ([], "repeat"))[0].append(sc_.mean_between(r, T - 60, T))
    return {k: (float(np.mean(v)) if isinstance(v, list) else v, src) for k, (v, src) in res.items()}


def summary(out):
    runs = load_runs(out)
    groups = {}
    for m in runs:
        groups.setdefault(m["name"], []).append(m)
    ref = long_run_values()
    L = ["# The benchmarking recipe, tested", "",
         "One run: one process, a ring of separately allocated input sets (up to 100, within a memory budget). "
         "fixed: a short untimed warm-up, then a fixed timed part. stop: replay until consecutive windows agree. "
         "Long-run value: the GPU's mean for the kernel from stop_nested (or the repeats of stop_repeat).", "", "## Runs", ""]
    rows = []
    for name, ms in groups.items():
        us = np.array([m["us"] for m in ms])
        k = ms[0]["kernel"]
        lr = ref.get(k) if not ms[0].get("n_fixed") else None
        mode = ms[0]["mode"]
        how = (f"{ms[0]['warm_s']:g} s + {ms[0]['measure_s']:g} s" if mode == "fixed" else
               f"stop at {np.median([m['t_s'] for m in ms]):.0f} s ({min(m['t_s'] for m in ms):.0f} to {max(m['t_s'] for m in ms):.0f}), "
               f"{sum(m['settled'] for m in ms)} / {len(ms)} settled")
        rows.append([name, k + (f" +{ms[0]['extra']}/{ms[0]['n_fixed']}" if ms[0].get("extra") else ""), mode, how, len(ms),
                     ms[0]["sets"], f"{us.mean():.3f}", f"{100 * us.std(ddof=1) / us.mean():.3f}" if len(ms) > 1 else "",
                     f"{100 * np.ptp(us) / us.mean():.3f}" if len(ms) > 1 else "",
                     f"{100 * (us.mean() / lr[0] - 1):+.3f} ({lr[1]})" if lr else "",
                     f"{100 * np.max(np.abs(us / lr[0] - 1)):.3f}" if lr else "",
                     f"{np.mean([m['build_s'] for m in ms]):.0f}"])
    L += sc.md_table(["runs of", "kernel", "mode", "timing", "runs", "sets", "mean us", "SD between runs %", "max - min %",
                      "mean vs long-run value %", "worst run vs long-run value %", "build s"], rows)
    cal = {}
    for name, ms in groups.items():
        if len(ms) > 1 and not ms[0].get("extra") and name != "warmup":
            us = np.array([m["us"] for m in ms])
            cal.setdefault((ms[0]["kernel"], ms[0]["mode"]), []).append((float(((100 * (us / us.mean() - 1)) ** 2).sum()), len(us) - 1))
    sig = {k: math.sqrt(sum(s for s, _ in v) / sum(df for _, df in v)) for k, v in cal.items()}
    json.dump({f"{k}|{mode}": v for (k, mode), v in sig.items()}, open(os.path.join(out, "calibration.json"), "w"), indent=1)
    L += ["", "## Calibration: SD of one result between runs (pooled over groups of the same kernel and mode)", ""]
    L += sc.md_table(["kernel", "mode", "sigma %", "one run each finds (2.8 sigma)", "4 runs each find (2.8 sigma / 2)"],
                     [[k, mode, f"{s:.3f}", f"{2.8 * s:.2f}%", f"{1.4 * s:.2f}%"] for (k, mode), s in sig.items()])
    L += ["", "## Known changes", ""]
    for name, bs in groups.items():
        b0 = bs[0]
        if not b0.get("extra"):
            continue
        true = 100 * b0["extra"] / b0["n_fixed"]
        for aname, as_ in groups.items():
            a0 = as_[0]
            if a0["kernel"] != b0["kernel"] or a0.get("n_fixed") != b0["n_fixed"] or a0.get("extra") or a0["mode"] != b0["mode"]:
                continue
            s = sig.get((b0["kernel"], b0["mode"]))
            c = compare([m["us"] for m in as_], [m["us"] for m in bs], sigma_a=s, sigma_b=s)
            L.append(f"- {name} ({len(bs)} runs) against {aname} ({len(as_)} runs), all runs: {c['diff_pct']:+.3f}% "
                     f"(95% {c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f}, {c['how']}), true {true:+.3f}%: {c['verdict']}")
            if s:
                singles = [compare([a["us"]], [b["us"]], sigma_a=s, sigma_b=s) for a, b in zip(as_, bs)]
                L.append(f"  - one run each ({len(singles)} pairs, sigma {s:.3f}%): "
                         + ", ".join(f"{c['diff_pct']:+.2f}% {c['verdict']}" for c in singles))
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    print(txt)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel")
    ap.add_argument("--name", help="a group of runs (default: the kernel and version)")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--run0", type=int, default=0)
    ap.add_argument("--x", type=float, default=X_PCT, help="stop when consecutive windows agree within x %%")
    ap.add_argument("--mode", choices=["fixed", "stop"], default="fixed")
    ap.add_argument("--warm-s", type=float, default=WARM_S, help="fixed: untimed seconds first")
    ap.add_argument("--measure-s", type=float, default=MEASURE_S, help="fixed: timed seconds")
    ap.add_argument("--max-sets", type=int, default=MAX_SETS)
    ap.add_argument("--mem-gib", type=float, default=MEM_GIB, help="memory budget for the input sets")
    ap.add_argument("--n-fixed", type=int, default=0)
    ap.add_argument("--extra", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies every duration")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    assert a.kernel in sc.KERNELS, a.kernel
    assert not a.extra or a.n_fixed, "--extra needs --n-fixed"
    name = a.name or (a.kernel + (f"_n{a.n_fixed}x{a.extra}" if a.n_fixed else ""))
    specs = [dict(tag=f"{name}_r{i}", name=name, kernel=a.kernel, mode=a.mode, warm_s=a.warm_s, measure_s=a.measure_s,
                  x=a.x, max_sets=a.max_sets, mem_gib=a.mem_gib, n_fixed=a.n_fixed, extra=a.extra, scale=a.scale)
             for i in range(a.run0, a.run0 + a.runs)]
    sc.run_specs(__file__, specs, a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
