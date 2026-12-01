"""Figures for the progress report (../progress_update.md), drawn from results already on disk.

    python progress_plots.py        # -> ../progress_update_figures/

New single-panel figures from the saved data, plus copies of three existing figures, so the report
takes every image from one folder. Needs no GPU.
"""

import json
import math
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "..", "progress_update_figures")
L_MIB = 256

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.grid": True, "grid.alpha": 0.3,
                     "legend.fontsize": 11, "figure.dpi": 150})


def load_json(*p):
    return json.load(open(os.path.join(RES, *p)))


def load_jsonl(*p):
    return [json.loads(line) for line in open(os.path.join(RES, *p))]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def fig_read_power():
    rows = load_json("mi350x", "bw_power", "rows.json")
    part = [r for r in rows if r["name"].startswith("read") and "programs" in r["name"]]
    full = [r for r in rows if r not in part]
    x = np.array([r["kernel_tbps"] for r in part])
    y = np.array([r["socket_w"] for r in part])
    slope, icpt = np.polyfit(x, y, 1)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    xs = np.linspace(0, 8, 50)
    ax.plot(xs, icpt + slope * xs, "--", color="0.5",
            label=f"trend: {icpt:.0f} W + {slope:.0f} W per TB/s")
    ax.plot(x, y, "o", ms=8, color="tab:blue", label="read with fewer workgroups (below the limit)")
    ax.plot([r["kernel_tbps"] for r in full], [r["socket_w"] for r in full], "s", ms=8, color="tab:red",
            label="read with a full grid (at the limit)")
    ax.axhline(1000, color="tab:red", lw=1.5)
    ax.text(0.2, 1015, "1,000 W power limit", color="tab:red")
    ax.set(xlim=(0, 8), ylim=(300, 1300), xlabel="read bandwidth (TB/s)", ylabel="board power (W)",
           title="MI350X: a full-speed memory read hits the power limit")
    ax.legend(loc="lower right")
    save(fig, "01_fig0_read_power_mi350x.png")


def fig_warm_cache():
    read = {r["d_mib"]: r for r in load_json("rotating", "read", "summary.json")
            if r["order"] == "alt" and r["lhint"] == "default" and r["shint"] == "default"}
    skinny = {r["K"]: r for r in load_json("rotating", "skinny", "summary.json")}
    v9 = {s["method"]: s["whole_us_mean"] for s in load_json("v9_hot", "summary.json")["stats"]}
    bars = []
    for d in (64, 100, 128, 256):
        r = read[float(d)]
        bars.append((f"memory read, {d} MiB", 100 * (1 - r["us_r1"] / r["us_cold"]), "tab:blue"))
    for k in (256, 512, 1024, 2048):
        bars.append((f"skinny GEMM 64 x 65536, K = {k}", 100 * (1 - skinny[k]["hot_over_cold"]), "tab:orange"))
    bars.append(("square GEMM 4096 x 4096 x 8192", 100 * (1 - v9["v9_1set"] / v9["v9_3sets"]), "tab:green"))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ys = np.arange(len(bars))[::-1]
    ax.barh(ys, [b[1] for b in bars], color=[b[2] for b in bars])
    for yy, b in zip(ys, bars):
        ax.text(b[1] + 0.4, yy, f"{b[1]:.0f}%", va="center")
    ax.set_yticks(ys, [b[0] for b in bars])
    ax.set(xlim=(0, 40), xlabel="how much faster it looks when its data is still in cache (%)")
    fig.suptitle("MI355X: reusing the same buffers flatters every kernel", fontsize=13)
    ax.grid(axis="y", visible=False)
    save(fig, "10_fig3_warm_cache.png")


def fig_sets():
    read = {r["d_mib"]: r for r in load_json("rotating", "read", "summary.json")
            if r["order"] == "alt" and r["lhint"] == "default" and r["shint"] == "default"}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for d, c in zip((32, 64, 100, 192), ("tab:green", "tab:blue", "tab:orange", "tab:purple")):
        pts = [(p[0], p[1]) for p in read[float(d)]["curve"] if p[0] == int(p[0])]
        n_rec = math.ceil(L_MIB / d) + 2
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, ms=6, label=f"{d} MiB per set")
        y_rec = dict(pts).get(float(n_rec))
        if y_rec is not None:
            ax.plot(n_rec, y_rec, "*", ms=20, color=c, mec="black", mew=0.8, zorder=5)
    ax.plot([], [], "*", ms=14, color="white", mec="black", label="recommended: ceil(256 MiB / set) + 2")
    ax.set(xlim=(0.5, 12.5), ylim=(-0.05, 1.1), xlabel="number of buffer sets in the rotation",
           ylabel="share of each set read from memory\n(0 = all from cache, 1 = cold)",
           title="MI355X: how many rotating sets it takes to be cold")
    ax.set_xticks(range(1, 13))
    ax.legend(loc="lower right")
    save(fig, "11_fig4_rotating_sets.png")


def fig_dirty_lines():
    rows = [r for r in load_jsonl("rotating", "init2", "rows.jsonl")
            if r.get("config") == "drain16" and r["mode"] == "trace"]
    n = 34
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for flush, lab, c in (("write512", "after writing 512 MiB", "tab:red"),
                          ("write512_read512", "after writing 512 MiB, then one 512 MiB read", "tab:blue")):
        first = np.median([r["first"][:n] for r in rows if r["flush"] == flush], axis=0)
        ax.plot(np.arange(1, n + 1), first, "o-", ms=5, color=c, label=lab)
    steady = np.median([np.median(r["steady"]) for r in rows])
    ax.axhline(steady, color="0.4", ls="--", lw=1)
    ax.text(n, steady + 0.25, "normal time", color="0.3", ha="right")
    ax.axvspan(0.5, 16.5, color="tab:red", alpha=0.08)
    ax.text(8.5, 9.4, "16 x 16 MiB = 256 MiB of reads\npay for the leftover writes", ha="center", color="tab:red")
    ax.set(xlim=(0.5, n + 0.5), ylim=(0, 10.5), xlabel="dispatch number of a 16 MiB read",
           ylabel="time per dispatch (us)", title="MI355X: leftover writes slow down whatever runs next")
    ax.legend(loc="lower right")
    save(fig, "12_fig5_dirty_writes.png")


def sets_curve(us, rng, ns=(1, 2, 4, 8, 16)):
    mu = us.mean()
    return {n: float(np.percentile(np.abs(np.array([rng.choice(us, n, replace=False).mean()
                                                    for _ in range(5000)]) / mu - 1), 95)) for n in ns}


def fig_set_variation():
    rows = [r for r in load_json("mi355x", "per_set", "rows.json") if r["kern"] == "tile_read" and r["stride"] == 16512]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for proc, mk, c in ((0, "o", "tab:blue"), (1, "s", "tab:orange")):
        us = np.array([r["us"] for r in sorted((r for r in rows if r["proc"] == proc), key=lambda r: r["set"])])
        cv = sets_curve(us, rng)
        ax.plot(list(cv), [100 * v for v in cv.values()], mk + "-", ms=8, color=c,
                label=f"allocation {proc + 1} (new process)")
    ax.axvline(8, color="tab:green", lw=1.5, ls="--")
    ax.text(8.4, 0.62, "8 sets", color="tab:green")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set(ylim=(0, 1.5), xlabel="number of sets in the rotation",
           ylabel="error of the measured mean (%)\n(95th percentile)",
           title="MI355X: each set's memory placement shifts its time;\nmore sets average it out (128 x 128 tiled read)")
    ax.legend(loc="lower left")
    save(fig, "13_fig6_set_placement.png")


def fig_icache():
    rows = [r for r in load_json("icache", "summary.json") if r["kernel"] == "straight" and r["wps"] == 1]
    sizes = sorted({r["code_kb"] for r in rows})
    v = {(r["code_kb"], r["cond"]): 100 * (r["us_vs_warm"] - 1) for r in rows}
    conds = (("flush", "instruction-cache flush kernel", "tab:gray"),
             ("copies_mall", "code evicted to the Infinity Cache", "tab:orange"),
             ("copies_hbm", "code evicted to HBM (memory)", "tab:red"))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    w = 0.27
    for i, (cond, lab, c) in enumerate(conds):
        xs = np.arange(len(sizes)) + (i - 1) * w
        ys = [max(v[(s, cond)], 0) for s in sizes]
        ax.bar(xs, ys, w, color=c, label=lab)
        for xx, yy in zip(xs, ys):
            ax.text(xx, yy + 0.4, f"{yy:.0f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(sizes)), [f"{s} KB" for s in sizes])
    ax.set(ylim=(0, 27), xlabel="kernel code size", ylabel="slower than with warm instruction cache (%)",
           title="MI355X: a flush only captures the smallest part of cold code")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save(fig, "14_fig7_icache.png")


def copy_existing():
    for src, dst in ((("opening", "n1000", "opening.png"), "02_fig1_methods_1gib.png"),
                     (("opening", "1mib_n1000", "opening.png"), "03_fig2a_plain_loop_1mib.png"),
                     (("launcher", "launch_latency.png"), "05_fig2b_launch_cost.png"),
                     (("opening", "1mib_n1000_graph", "opening.png"), "06_fig2c_graph_1mib.png"),
                     (("opening", "sweep_n1000", "sweep_graph.png"), "08_fig2d_timing_floor.png"),
                     (("graph_size", "graph_overhead_1mib.png"), "09_fig2e_graph_overhead.png")):
        shutil.copyfile(os.path.join(RES, *src), os.path.join(OUT, dst))
        print("copied", dst)


def main():
    os.makedirs(OUT, exist_ok=True)
    fig_read_power()
    fig_warm_cache()
    fig_sets()
    fig_dirty_lines()
    fig_set_variation()
    fig_icache()
    copy_existing()


if __name__ == "__main__":
    main()
