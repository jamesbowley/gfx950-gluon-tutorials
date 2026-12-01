"""Phase 2 of the stopping-time study: a hot GPU after an idle gap, cooling curves, kernel switches.

Runs (one process each, 9 per rep, shuffled within a rep; the 1 ms sampler throughout):
  gap_<g>   gemm_pb for HEAT_S (heats the GPU), idle for g s (synchronized: the GPU has nothing
            queued), then gemm_pb again for REENTRY_S. g = 0: the re-entry is queued straight
            behind the heating replays (no idle)
  cooling   gemm_pb for HEAT_S, then COOL_S idle: temperature time constants
  switch    gemm_pb, read1g, gemm_pb back to back with no idle between them (SWITCH)
Every duration (gaps included) is multiplied by --scale (dry runs).

    HIP_VISIBLE_DEVICES=4 python3 stop_cooldown.py --reps 2      # ~1.8 h -> results/stop/cooldown/
    python3 stop_cooldown.py --summary

Re-entry offsets are against the last REF_S of the heating segment before the gap (the hot level).
"""

import argparse
import glob
import json
import os
import random
import time

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "cooldown")
HEAT_S = 120.0
REENTRY_S = 60.0
GAPS = [0.0, 0.05, 0.25, 1.0, 5.0, 15.0, 60.0]
COOL_S = 600.0
SWITCH = [("gemm_pb", 120.0), ("read1g", 60.0), ("gemm_pb", 60.0)]
REF_S = 10.0
IDLE_S = 1.0
REENTRY_WINDOWS = [(0.0, 0.05), (0.05, 1.0), (1.0, 10.0)]
RAMP_TOL = 0.25


def _part(r, k):
    s = r["seg"] == k
    return dict(us=r["us"][s], end_s=r["end_s"][s], seg=r["seg"][s], t0_ns=r["t0_ns"],
                host_ns=r["host_ns"][s], replays=int(s.sum()))


def worker(spec):
    import torch
    from timing_common import boundary
    out, tag, sc_ = spec["out"], spec["tag"], spec["scale"]
    kind = spec["kind"]
    meta = dict(spec)
    names = [k for k, _ in SWITCH] if kind == "switch" else ["gemm_pb"]
    graphs = {}
    for k in dict.fromkeys(names):
        launchers, info = sc.build(k)
        g, n, t = sc.graph(launchers)
        graphs[k] = (g, n, launchers)  # the launchers hold the tensors the graph uses
        meta.setdefault("info", {})[k] = info
    torch.cuda.synchronize()
    g, n, _ = graphs["gemm_pb"]
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(IDLE_S)
        if kind == "gap":
            gap = spec["gap"] * sc_
            if gap == 0:
                r = boundary.run_chain([(g, HEAT_S * sc_), (g, REENTRY_S * sc_)])
                heat, re = _part(r, 0), _part(r, 1)
            else:
                heat = boundary.run(g, HEAT_S * sc_)
                time.sleep(gap)
                re = boundary.run(g, REENTRY_S * sc_)
            meta.update(n=n, gap_s=gap, replays=heat["replays"] + re["replays"])
        elif kind == "cooling":
            heat = boundary.run(g, HEAT_S * sc_)
            meta["idle_from_s"] = (time.monotonic_ns() - rec.t_ref_ns) / 1e9
            time.sleep(COOL_S * sc_)
            meta.update(n=n, replays=heat["replays"])
        else:
            segs = [(graphs[k][0], s * sc_) for k, s in SWITCH]
            sw = boundary.run_chain(segs)
            meta.update(n=[graphs[k][1] for k, _ in SWITCH], kernels=[k for k, _ in SWITCH], replays=sw["replays"])
        time.sleep(IDLE_S)
    if kind == "gap":
        sc.save_replays(out, tag, heat, rec.t_ref_ns, name="heat")
        sc.save_replays(out, tag, re, rec.t_ref_ns, name="reentry")
    elif kind == "cooling":
        sc.save_replays(out, tag, heat, rec.t_ref_ns, name="heat")
    else:
        sc.save_replays(out, tag, sw, rec.t_ref_ns, name="switch")
    meta["env"] = sc.environment()
    sc.save_json(os.path.join(out, tag + ".json"), meta)


def describe(m):
    return f"{m['kind']}{'' if m['kind'] != 'gap' else ' ' + format(m['gap_s'], 'g') + ' s'}: {m['replays']} replays"


def specs_for(reps, scale):
    specs = []
    for rep in range(reps):
        block = [dict(tag=f"gap{g:g}_r{rep}", kind="gap", gap=g, rep=rep, scale=scale) for g in GAPS]
        block += [dict(tag=f"cooling_r{rep}", kind="cooling", rep=rep, scale=scale),
                  dict(tag=f"switch_r{rep}", kind="switch", rep=rep, scale=scale)]
        random.Random(4321 + rep).shuffle(block)
        specs += block
    return specs


# ---------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------
def _mean_rel(r, a, b, ref):
    return 100 * (sc.mean_between(r, a, b) / ref - 1)


def reentry_rows(out, tags):
    rows = []
    for tag in tags:
        m, h = sc.load_replays(out, tag, "heat")
        _, r = sc.load_replays(out, tag, "reentry")
        T = sc.duration(h)
        ref_s = min(REF_S, T / 4)
        ref = sc.mean_between(h, T - ref_s, T)
        idle = float(r["start_s"][0] - h["end_s"][-1])
        x, y = sc.binned(r["end_s"] - r["start_s"][0], r["us"], 1.0)
        bad = (y / ref - 1) * 100 > RAMP_TOL
        rd = sc.duration(r)
        rows.append(dict(tag=tag, gap=m["gap_s"], idle=idle, ref=ref,
                         first=100 * (r["us"][0] / ref - 1),
                         win=[_mean_rel(r, a, b, ref) for a, b in REENTRY_WINDOWS],
                         late=_mean_rel(r, rd / 2, rd, ref),
                         ramp=float(x[bad][-1] + 0.5) if bad.any() else 0.0, scale=m["scale"]))
    return rows


def _fit_exp(t, y):
    from scipy.optimize import curve_fit
    s = np.isfinite(y)
    t, y = t[s], y[s]
    if len(t) < 20 or np.ptp(y) < 0.5:
        return dict(tau1=float("nan"))
    f1 = lambda t, a, tau, c: a * np.exp(-t / tau) + c
    out = {}
    try:
        p, _ = curve_fit(f1, t, y, p0=(y[0] - y[-1], max(t[-1] / 5, 1.0), y[-1]), maxfev=20000)
        out.update(tau1=float(p[1]), inf1=float(p[2]))
    except Exception:
        out.update(tau1=float("nan"))
    f2 = lambda t, a, ta, b, tb, c: a * np.exp(-t / ta) + b * np.exp(-t / tb) + c
    try:
        p, _ = curve_fit(f2, t, y, p0=((y[0] - y[-1]) / 2, 2.0, (y[0] - y[-1]) / 2, max(t[-1] / 4, 5.0), y[-1]),
                         maxfev=40000)
        ta, tb = sorted([p[1], p[3]])
        out.update(tau_fast=float(ta), tau_slow=float(tb))
    except Exception:
        out.update(tau_fast=float("nan"), tau_slow=float("nan"))
    return out


def cooling_rows(out, tags):
    rows = []
    for tag in tags:
        m = json.load(open(os.path.join(out, tag + ".json")))
        p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
        ta = p["t_s"] - m["idle_from_s"]
        s = ta >= 0
        t = ta[s]
        with np.errstate(all="ignore"):
            series = dict(socket=p["socket_c"], xcd=np.nanmax(p["xcd_c"], axis=1),
                          hbm=np.nanmax(p["hbm_c"], axis=1), aid=np.nanmax(p["aid_c"], axis=1))
        # 100 ms means: the fits do not need 1 ms resolution
        for name, y_all in series.items():
            y = y_all[s]
            x, yy = sc.binned(t, np.nan_to_num(y, nan=np.nanmean(y)), 0.1)
            fit = _fit_exp(x, yy)
            hot = (ta >= -0.5) & (ta < 0)  # the last 0.5 s of heating: the dies cool within a second
            rows.append(dict(tag=tag, sensor=name, start=float(np.nanmean(y_all[hot])),
                             end=float(np.nanmean(y[t > t[-1] - 5])), **fit))
    return rows


def switch_rows(out, tags):
    rows = []
    for tag in tags:
        m, r = sc.load_replays(out, tag, "switch")
        refs = {}
        for k in range(len(m["kernels"])):
            s = r["seg"] == k
            sub = {key: v[s] for key, v in r.items()}
            T = sc.duration(sub)
            ref_s = min(REF_S, T / 4)
            refs[k] = (sub, sc.mean_between(sub, T - ref_s, T))
        for k in range(1, len(m["kernels"])):
            sub, ref = refs[k]
            row = dict(tag=tag, frm=m["kernels"][k - 1], to=m["kernels"][k], ref=ref, first=100 * (sub["us"][0] / ref - 1),
                       win=[_mean_rel(sub, a, b, ref) for a, b in REENTRY_WINDOWS])
            prev = [j for j in range(k) if m["kernels"][j] == m["kernels"][k]]
            row["vs_before"] = 100 * (ref / refs[prev[-1]][1] - 1) if prev else float("nan")
            rows.append(row)
    return rows


def summary(out):
    f = sc.fmt
    tags = lambda pat: sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(out, pat + ".json")))
    L = ["# Hot GPU: re-entry after idle, cooling, kernel switches", ""]
    re = reentry_rows(out, tags("gap*_r*"))
    L += ["## Re-entry after an idle gap", "",
          f"gemm_pb for {HEAT_S:g} s, an idle gap, then gemm_pb for {REENTRY_S:g} s (durations x scale). Offsets: time "
          f"per dispatch against the last {REF_S:g} s before the gap. after 50 ms: the mean over 50 ms-1 s. Ramp: end of "
          f"the last 1 s bin more than {RAMP_TOL}% slower than before the gap. Late: the second half of the re-entry. "
          "Mean over reps (each rep in brackets for the 50 ms column).", ""]
    tab = []
    for g in sorted({x["gap"] for x in re}):
        xs = [x for x in re if x["gap"] == g]
        mn = lambda fn: float(np.nanmean([fn(x) for x in xs]))
        tab.append([f(g, "g"), f(mn(lambda x: x["idle"]), ".3f"), f(mn(lambda x: x["first"]), "+.2f"),
                    f(mn(lambda x: x["win"][0]), "+.2f"), f(mn(lambda x: x["win"][1]), "+.2f")
                    + " (" + ", ".join(f(x["win"][1], "+.2f") for x in xs) + ")",
                    f(mn(lambda x: x["win"][2]), "+.2f"), f(mn(lambda x: x["late"]), "+.2f"),
                    f(mn(lambda x: x["ramp"]), ".0f"), len(xs)])
    L += sc.md_table(["gap s", "measured idle s", "first replay %", "0-50 ms %", "after 50 ms %", "1-10 s %", "late %",
                      "ramp s", "runs"], tab)
    co = cooling_rows(out, tags("cooling_r*"))
    L += ["", "## Cooling", "",
          f"After {HEAT_S:g} s of gemm_pb, idle for {COOL_S:g} s (x scale). Start: the last 0.5 s of heating; end: the "
          "last 5 s. Fits to the 100 ms means of each sensor from the start of idle (hottest die where there are "
          "several): one exponential (tau), and two (fast, slow).", ""]
    tab = [[x["tag"], x["sensor"], f(x["start"], ".1f"), f(x["end"], ".1f"), f(x.get("tau1"), ".1f"),
            f(x.get("inf1"), ".1f"), f(x.get("tau_fast"), ".1f"), f(x.get("tau_slow"), ".1f")] for x in co]
    L += sc.md_table(["run", "sensor", "start C", "end C", "tau s", "fit floor C", "fast tau s", "slow tau s"], tab)
    sw = switch_rows(out, tags("switch_r*"))
    L += ["", "## Kernel switches", "",
          " then ".join(f"{k} {s:g} s" for k, s in SWITCH) + " (x scale), no idle between them. Offsets against the "
          f"last {REF_S:g} s of the same segment; vs before: that level against the same kernel's earlier segment.", ""]
    tab = [[x["tag"], f"{x['frm']} -> {x['to']}", f(x["ref"], ".3f"), f(x["first"], "+.2f")]
           + [f(w, "+.2f") for w in x["win"]] + [f(x["vs_before"], "+.2f")] for x in sw]
    L += sc.md_table(["run", "switch", "level us", "first replay %", "0-50 ms %", "50 ms-1 s %", "1-10 s %",
                      "vs before %"], tab)
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(dict(reentry=re, cooling=co, switch=sw), open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(txt)
    plot(out, tags)


def plot(out, tags):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    gaps = {}
    for tag in tags("gap*_r*"):
        m, h = sc.load_replays(out, tag, "heat")
        _, r = sc.load_replays(out, tag, "reentry")
        T = sc.duration(h)
        ref = sc.mean_between(h, T - min(REF_S, T / 4), T)
        t = r["end_s"] - r["start_s"][0]
        edges = np.geomspace(max(t[0], 1e-3), max(t[-1], 2e-3), 80)
        idx = np.digitize(t, edges)
        cnt = np.bincount(idx, minlength=len(edges) + 1)
        sm = np.bincount(idx, weights=r["us"], minlength=len(edges) + 1)
        ok = cnt > 0
        xs = np.concatenate([[t[0]], edges])[ok]
        i = sorted(GAPS).index(m["gap"]) if m["gap"] in GAPS else 0
        axs[0].semilogx(xs, 100 * (sm[ok] / cnt[ok] / ref - 1), "-", color=f"C{i}", lw=0.9,
                        label=f"gap {m['gap_s']:g} s" if m["gap"] not in gaps else None)
        gaps[m["gap"]] = 1
    axs[0].axhline(0, color="k", lw=0.5)
    axs[0].set(xlabel="time since re-entry (s)", ylabel="time per dispatch vs before the gap (%)",
               title="re-entry after an idle gap (gemm_pb)")
    axs[0].legend(fontsize=7)
    for j, tag in enumerate(tags("cooling_r*")):
        m = json.load(open(os.path.join(out, tag + ".json")))
        p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
        for k, (name, y) in enumerate([("socket", p["socket_c"]), ("hottest XCD", np.nanmax(p["xcd_c"], axis=1)),
                                       ("hottest HBM", np.nanmax(p["hbm_c"], axis=1))]):
            x, yy = sc.binned(p["t_s"] - p["t_s"][0], np.nan_to_num(y, nan=np.nanmean(y)), 0.5)
            axs[1].plot(x + p["t_s"][0] - m["idle_from_s"], yy, color=f"C{k}", lw=0.9, ls="-" if j == 0 else "--",
                        label=f"{name} ({tag})")
    axs[1].axvline(0, color="k", lw=0.5)
    axs[1].set(xlabel="time since idle (s)", ylabel="temperature (C)", title="heating, then cooling")
    axs[1].legend(fontsize=7)
    for j, tag in enumerate(tags("switch_r*")):
        m, r = sc.load_replays(out, tag, "switch")
        for k in range(len(m["kernels"])):
            s = r["seg"] == k
            x, y = sc.binned(r["end_s"][s] - r["start_s"][0], r["us"][s], 0.5)
            ref = y[-max(1, len(y) // 6):].mean()
            axs[2].plot(x, 100 * (y / ref - 1), color=f"C{k}",
                        ls="-" if j == 0 else "--", lw=0.9, label=f"{m['kernels'][k]} ({tag})")
    axs[2].axhline(0, color="k", lw=0.5)
    axs[2].set(xlabel="time (s)", ylabel="vs the end of the segment (%)", title="kernel switches, 0.5 s means")
    axs[2].legend(fontsize=7)
    for ax in axs:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cooldown.png"), dpi=110)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    sc.run_specs(__file__, specs_for(a.reps, a.scale), a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
