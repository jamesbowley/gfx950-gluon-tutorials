"""Figures and summary of the rotating-buffer sweeps.

    python rot_plot.py ring results/rotating/read     # rows_*.jsonl of rot_read.py
    python rot_plot.py gemm results/rotating/skinny   # rows_*.jsonl of rot_gemm.py

Per point the median over repeats. Two x axes: F/L (footprint over the 256 MiB Infinity Cache;
an order that repeats exactly needs F > L) and (F - D)/L (what passes through the cache between
two visits of the same data; any order is safe when it is >= 1). y: HBM bytes per dispatch / D
(the firmware's DRAM traffic, 1 = cold) and time / time at the largest footprint.
"""

import argparse
import collections
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

L = 256.0
COLD = 0.95  # hbm/D at or above this counts as cold


def load(d):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "rows_*.jsonl"))):
        rows += [json.loads(l) for l in open(p) if l.strip()]
    return rows


def median_rows(rows, key):
    g = collections.defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    out = []
    for k, rs in g.items():
        m = dict(rs[0])
        for f in ("us", "hbm_over_d", "socket_w", "clk_mean_mhz", "kernel_gbps", "tflops", "ppt_frac"):
            v = [r[f] for r in rs if f in r and r[f] is not None]
            if v:
                m[f] = float(np.median(v))
                m[f + "_lo"], m[f + "_hi"] = float(np.min(v)), float(np.max(v))
        m["n_rep"] = len(rs)
        out.append(m)
    return out


def random_miss(x):
    """Miss fraction of a cyclic footprint x * L under random replacement (h = exp(-(1-h) x))."""
    if x <= 1:
        return 0.0
    h = 0.0
    for _ in range(500):
        h = math.exp(-(1 - h) * x)
    return 1 - h


def decorate(ax, axis, ylabel=None):
    xs = np.linspace(0, 8, 400)
    if axis == "F":
        ax.plot(xs, [random_miss(x) for x in xs], color="0.6", lw=1, ls=":", label="random replacement")
        ax.axvline(1, color="0.4", lw=0.8, ls="--")
        ax.axvline(2, color="0.75", lw=0.8, ls="-.")
    else:
        ax.axvline(1, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel("footprint / L" if axis == "F" else "(footprint - D) / L")
    ax.axhline(1, color="0.85", lw=0.6)
    if ylabel:
        ax.set_ylabel(ylabel)


PLATEAU_TOL = dict(hbm_over_d=0.005, us=0.003)  # within 0.5% (HBM/D) or 0.3% (time) of the plateau


def first_cold(pts, fx="r"):
    """Smallest x from which every larger point has HBM/D >= COLD (the loose criterion)."""
    pts = sorted(pts, key=lambda p: p[fx])
    best = None
    for p in reversed(pts):
        if p.get("hbm_over_d", 0) >= COLD:
            best = p[fx]
        else:
            break
    return best


def plateau_from(pts, fx="r", f="hbm_over_d"):
    """(plateau value, smallest x from which every larger point is within PLATEAU_TOL of it).
    The plateau is the value at the largest x; kernels whose cold traffic is not 1.0 x D (non-
    temporal loads, re-reads that do not fit) are judged against their own plateau."""
    pts = sorted([p for p in pts if p.get(f) is not None], key=lambda p: p[fx])
    if not pts:
        return None, None
    ref = pts[-1][f]
    best = pts[-1][fx]
    for p in reversed(pts):
        if abs(p[f] / ref - 1) <= PLATEAU_TOL[f]:
            best = p[fx]
        else:
            break
    return ref, best


def ring(d):
    rows = median_rows(load(d), lambda r: (r["kind"], r["d_mib"], r["r"], r["order"], r["lhint"], r["shint"]))
    kinds = sorted({r["kind"] for r in rows})
    summary = []
    for kind in kinds:
        kr = [r for r in rows if r["kind"] == kind]
        hints = sorted({(r["lhint"], r["shint"]) for r in kr})
        orders = [o for o in ("fwd", "alt") if any(r["order"] == o for r in kr)]
        ds = sorted({r["d_mib"] for r in kr})
        cmap = plt.get_cmap("viridis")
        col = {dm: cmap(i / max(1, len(ds) - 1)) for i, dm in enumerate(ds)}
        for metric, ylab in (("hbm_over_d", "HBM bytes per dispatch / D"), ("time", "time / time at largest footprint")):
            fig, axs = plt.subplots(2 * len(orders), len(hints), figsize=(4.2 * len(hints), 3.4 * 2 * len(orders)),
                                    squeeze=False, sharey=True)
            for oi, order in enumerate(orders):
                for hi, hp in enumerate(hints):
                    for ai, axis in enumerate(("F", "FmD")):
                        ax = axs[2 * oi + ai][hi]
                        for dm in ds:
                            pts = sorted([r for r in kr if r["order"] == order and (r["lhint"], r["shint"]) == hp
                                          and r["d_mib"] == dm], key=lambda r: r["r"])
                            if not pts:
                                continue
                            x = [p["r"] * dm / L if axis == "F" else (p["r"] - 1) * dm / L for p in pts]
                            if metric == "time":
                                y = [p["us"] / pts[-1]["us"] for p in pts]
                            else:
                                y = [p.get("hbm_over_d", np.nan) for p in pts]
                            ax.plot(x, y, "o-", ms=3, lw=1, color=col[dm], label=f"D={dm:.0f} MiB")
                        if metric == "hbm_over_d":
                            decorate(ax, axis, ylab if hi == 0 else None)
                        else:
                            ax.axvline(1, color="0.4", lw=0.8, ls="--")
                            ax.set_xlabel("footprint / L" if axis == "F" else "(footprint - D) / L")
                            if hi == 0:
                                ax.set_ylabel(ylab)
                        ax.set_xlim(0, 6)
                        ax.set_title(f"{order}, load {hp[0]}" + (f", store {hp[1]}" if kind != "read" else ""), fontsize=9)
            axs[0][-1].legend(fontsize=7, loc="lower right")
            fig.suptitle(f"{kind} kernel on a ring buffer, L = 256 MiB", fontsize=11)
            fig.tight_layout()
            name = os.path.join(d, f"{kind}_{metric}.png")
            fig.savefig(name, dpi=110)
            plt.close(fig)
            print("wrote", name)
        for order in orders:
            for hp in hints:
                for dm in ds:
                    pts = [r for r in kr if r["order"] == order and (r["lhint"], r["shint"]) == hp and r["d_mib"] == dm]
                    if not pts:
                        continue
                    pts.sort(key=lambda r: r["r"])
                    rc = first_cold(pts)
                    plat, rp = plateau_from(pts)
                    _, rt = plateau_from(pts, f="us")
                    summary.append(dict(kind=kind, order=order, lhint=hp[0], shint=hp[1], d_mib=round(dm, 1),
                                        r_cold=rc, footprint_cold_mib=rc * dm if rc else None,
                                        plateau_hbm_over_d=round(plat, 3), r_plateau=rp, r_time_plateau=rt,
                                        hbm_over_d_at_r1=round(pts[0].get("hbm_over_d", np.nan), 3),
                                        us_r1=round(pts[0]["us"], 2), us_cold=round(pts[-1]["us"], 2),
                                        rule_repeated_order_r=math.floor(L / dm) + 1 if dm < L else 1,
                                        rule_any_order_r=1 + L / dm, rule_any_order_sets=math.ceil(L / dm) + 1,
                                        rule_twice_llc_r=2 * L / dm,
                                        curve=[(p["r"], round(p.get("hbm_over_d", np.nan), 3), round(p["us"], 2))
                                               for p in pts]))
    json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=1)
    write_md(d, summary, ring=True)


def gemm(d):
    rows = median_rows(load(d), lambda r: (r["kernel"], r["M"], r["N"], r["K"], r["sets"], r["lhint"], r["shint"]))
    shapes = sorted({(r["kernel"], r["M"], r["N"]) for r in rows})
    summary = []
    for kernel, M, N in shapes:
        sr = [r for r in rows if (r["kernel"], r["M"], r["N"]) == (kernel, M, N)]
        hints = sorted({(r["lhint"], r["shint"]) for r in sr})
        ks = sorted({r["K"] for r in sr})
        cmap = plt.get_cmap("viridis")
        col = {k: cmap(i / max(1, len(ks) - 1)) for i, k in enumerate(ks)}
        panels = [("hbm_over_d", "F"), ("hbm_over_d", "FmD"), ("time", "F"), ("socket_w", "F"), ("clk_mean_mhz", "F")]
        fig, axs = plt.subplots(len(hints), len(panels), figsize=(4.0 * len(panels), 3.3 * len(hints)), squeeze=False)
        for hi, hp in enumerate(hints):
            for pi, (metric, axis) in enumerate(panels):
                ax = axs[hi][pi]
                for k in ks:
                    pts = sorted([r for r in sr if r["K"] == k and (r["lhint"], r["shint"]) == hp], key=lambda r: r["sets"])
                    if not pts:
                        continue
                    dm = pts[0]["d_mib"]
                    x = [p["sets"] * dm / L if axis == "F" else (p["sets"] - 1) * dm / L for p in pts]
                    if metric == "time":
                        y = [p["us"] / pts[-1]["us"] for p in pts]
                    else:
                        y = [p.get(metric, np.nan) for p in pts]
                    ax.plot(x, y, "o-", ms=3, lw=1, color=col[k], label=f"K={k} (D={dm:.0f} MiB)")
                if metric == "hbm_over_d":
                    decorate(ax, axis, "HBM bytes / D" if pi == 0 else None)
                else:
                    ax.axvline(1, color="0.4", lw=0.8, ls="--")
                    ax.set_xlabel("footprint / L")
                    ax.set_ylabel(dict(time="time / time at most sets", socket_w="socket power (W)",
                                       clk_mean_mhz="GFX clock (MHz)")[metric])
                ax.set_xlim(0, 8)
                ax.set_title(f"load {hp[0]}, store {hp[1]}", fontsize=9)
            axs[hi][0].legend(fontsize=6, loc="lower right")
        fig.suptitle(f"{kernel} GEMM M={M} N={N}: N whole sets of (A, B, C), L = 256 MiB", fontsize=11)
        fig.tight_layout()
        name = os.path.join(d, f"{kernel}_m{M}_n{N}.png")
        fig.savefig(name, dpi=100)
        plt.close(fig)
        print("wrote", name)
        for hp in hints:
            for k in ks:
                pts = sorted([r for r in sr if r["K"] == k and (r["lhint"], r["shint"]) == hp], key=lambda r: r["sets"])
                if not pts:
                    continue
                dm = pts[0]["d_mib"]
                sc = first_cold(pts, "sets")
                plat, sp = plateau_from(pts, "sets")
                _, st = plateau_from(pts, "sets", "us")
                summary.append(dict(kernel=kernel, M=M, N=N, K=k, lhint=hp[0], shint=hp[1], d_mib=round(dm, 1),
                                    sets_cold=sc, plateau_hbm_over_d=round(plat, 3), sets_plateau=sp,
                                    sets_time_plateau=st, rule_repeated_order=pts[0]["repeated_order"],
                                    rule_any_order=pts[0]["any_order"], rule_twice_llc=pts[0]["twice_llc"],
                                    hbm_over_d_1set=round(pts[0].get("hbm_over_d", np.nan), 3),
                                    hot_over_cold=round(pts[0]["us"] / pts[-1]["us"], 4),
                                    curve=[(p["sets"], round(p.get("hbm_over_d", np.nan), 3), round(p["us"], 2),
                                            round(p.get("socket_w", np.nan)), round(p.get("clk_mean_mhz", np.nan)))
                                           for p in pts]))
    json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=1)
    write_md(d, summary, ring=False)


def write_md(d, summary, ring):
    lines = []
    if ring:
        lines.append("Cold from (>= 0.95): every larger r has HBM/D >= 0.95. Plateau: every larger r within 0.5% of "
                     "the HBM/D at the largest r (time: within 0.3%).")
        lines.append("")
        lines.append("| kind | order | load | store | D (MiB) | cold from (>= 0.95) | plateau HBM/D | HBM/D at plateau from | time at plateau from | any-order rule r | 2L rule r | HBM/D at r=1 | time r=1 / cold |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        dash = lambda v: "-" if v is None else v
        for s in summary:
            lines.append(f"| {s['kind']} | {s['order']} | {s['lhint']} | {s['shint']} | {s['d_mib']:g} | "
                         f"{dash(s['r_cold'])} | {s['plateau_hbm_over_d']} | {dash(s['r_plateau'])} | "
                         f"{dash(s['r_time_plateau'])} | {s['rule_any_order_r']:.2f} | "
                         f"{s['rule_twice_llc_r']:.2f} | {s['hbm_over_d_at_r1']} | {s['us_r1'] / s['us_cold']:.3f} |")
    else:
        lines.append("Cold from (>= 0.95): every larger N has HBM/D >= 0.95. Plateau: every larger N within 0.5% of "
                     "the HBM/D at the most sets (time: within 0.3%).")
        lines.append("")
        lines.append("| kernel | M | N | K | load | store | D (MiB) | cold from sets (>= 0.95) | plateau HBM/D | HBM/D at plateau from | time at plateau from | repeated-order | any-order | 2L | HBM/D 1 set | time 1 set / most |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        dash = lambda v: "-" if v is None else v
        for s in summary:
            lines.append(f"| {s['kernel']} | {s['M']} | {s['N']} | {s['K']} | {s['lhint']} | {s['shint']} | {s['d_mib']:g} | "
                         f"{dash(s['sets_cold'])} | {s['plateau_hbm_over_d']} | {dash(s['sets_plateau'])} | "
                         f"{dash(s['sets_time_plateau'])} | {s['rule_repeated_order']} | "
                         f"{s['rule_any_order']} | {s['rule_twice_llc']} | {s['hbm_over_d_1set']} | {s['hot_over_cold']} |")
    open(os.path.join(d, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def pmc(d):
    rows = [json.loads(l) for l in open(os.path.join(d, "rows.jsonl")) if l.strip()]
    rows.sort(key=lambda r: r["idx"])
    cols = ["l2_hit", "ea_read_bytes_over_d", "ea_write_bytes_over_d", "ea_read_latency_cyc",
            "ea_write_latency_cyc", "tcp_l2_read_latency_cyc", "streaming_frac"]
    lines = ["| point | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for r in rows:
        if r["src"] == "ring":
            name = f"{r['kind']} D={r['d_mib']} r={r['r']} {r['order']} {r['lhint'] or 'default'}/{r['shint'] or 'default'}"
        else:
            name = f"{r['kernel']} K={r['K']} sets={r['sets']}"
        lines.append(f"| {name} | " + " | ".join(f"{r.get(c, float('nan')):.3g}" for c in cols) + " |")
    open(os.path.join(d, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for order, mk in (("fwd", "o-"), ("alt", "s--")):
        pts = sorted([r for r in rows if r["src"] == "ring" and r["kind"] == "read" and r["order"] == order
                      and not r["lhint"]], key=lambda r: r["r"])
        if pts:
            x = [p["r"] for p in pts]
            axs[0].plot(x, [p["ea_read_latency_cyc"] for p in pts], mk, label=f"read D=100, {order}")
            axs[1].plot(x, [p["l2_hit"] for p in pts], mk, label=f"read D=100, {order}")
    axs[0].set(xlabel="r (footprint / D)", ylabel="L2 -> fabric read latency (cycles)", title="ring read, default hint")
    axs[1].set(xlabel="r (footprint / D)", ylabel="L2 hit rate", title="ring read, default hint")
    for kern, mk in (("skinny", "o-"), ("square", "s-")):
        pts = sorted([r for r in rows if r["src"] == "gemm" and r["kernel"] == kern], key=lambda r: r["sets"])
        if pts:
            axs[2].plot([p["sets"] for p in pts], [p["ea_read_latency_cyc"] for p in pts], mk,
                        label=f"{kern} K={pts[0]['K']}")
    axs[2].set(xlabel="sets", ylabel="L2 -> fabric read latency (cycles)", title="GEMMs, default hints")
    for ax in axs:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "pmc.png"), dpi=110)
    print("wrote", os.path.join(d, "pmc.png"))


def init(d):
    rows = [json.loads(l) for l in open(os.path.join(d, "rows.jsonl")) if l.strip()]
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["config"], r["init"], r["order"], r["flush"], r["mode"])].append(r)
    summary = []
    for (config, ini, order, flush, mode), rs in sorted(g.items()):
        P = rs[0]["period"]
        if mode == "trace":
            first = np.median([r["first"][:P] for r in rs], axis=0)
            steady = np.median([np.median(np.reshape(r["steady"][:len(r["steady"]) // P * P], (-1, P)), axis=0)
                                for r in rs], axis=0)
            second = np.median([r["first"][P:2 * P] for r in rs], axis=0)
            summary.append(dict(config=config, init=ini, order=order, flush=flush, metric="time_us",
                                first_period=[round(x, 2) for x in first], second_period=[round(x, 2) for x in second],
                                steady=[round(x, 2) for x in steady],
                                first_over_steady=[round(a / b, 3) for a, b in zip(first, steady)]))
        else:
            first = np.median([r["first_ea_lat"][:P] for r in rs], axis=0)
            steady = np.median([np.median(np.reshape(r["steady_ea_lat"][:len(r["steady_ea_lat"]) // P * P], (-1, P)), axis=0)
                                for r in rs], axis=0)
            summary.append(dict(config=config, init=ini, order=order, flush=flush, metric="ea_read_latency_cyc",
                                first_period=[round(x) for x in first], steady=[round(x) for x in steady],
                                first_over_steady=[round(a / b, 3) for a, b in zip(first, steady)]))
    json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=1)
    lines = ["| config | init | init order | flush | metric | first period / steady, per set |", "|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['config']} | {s['init']} | {s['order']} | {s['flush']} | {s['metric']} | "
                     f"{' '.join(f'{x:.2f}' for x in s['first_over_steady'])} |")
    open(os.path.join(d, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    configs = sorted({s["config"] for s in summary})
    fig, axs = plt.subplots(2, len(configs), figsize=(4.2 * len(configs), 7), squeeze=False)
    for ci, config in enumerate(configs):
        for mi, metric in enumerate(("time_us", "ea_read_latency_cyc")):
            ax = axs[mi][ci]
            ss = [s for s in summary if s["config"] == config and s["metric"] == metric]
            for s in ss:
                ax.plot(range(len(s["first_over_steady"])), s["first_over_steady"], "o-", ms=3, lw=1,
                        label=f"{s['init']} {s['order']} {s['flush']}")
            ax.axhline(1, color="0.6", lw=0.8)
            ax.set(xlabel="set (in dispatch order)", title=f"{config}",
                   ylabel="first visit / steady " + ("time" if metric == "time_us" else "EA read latency"))
            if ci == len(configs) - 1:
                ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "init.png"), dpi=110)
    print("wrote", os.path.join(d, "init.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ring", "gemm", "pmc", "init"])
    ap.add_argument("dir")
    a = ap.parse_args()
    dict(ring=ring, gemm=gemm, pmc=pmc, init=init)[a.what](a.dir)


if __name__ == "__main__":
    main()
