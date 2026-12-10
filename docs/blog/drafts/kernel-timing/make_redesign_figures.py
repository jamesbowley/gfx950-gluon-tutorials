"""Rebuild the redesigns' figures and Markdown previews from checked-in data.

Run: python docs/blog/drafts/kernel-timing/make_redesign_figures.py
Requires matplotlib and numpy. Original figures, data and drafts are read-only.
"""

import json
import re
import tempfile
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from make_preview import preview

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[3] / "projects/benchmarking/mre/results/blog"
PAPER, WHITE, INK, SLATE = "#f4f7fb", "#ffffff", "#17273e", "#42546c"
GRID, EDGE = "#e3eaf2", "#c5d2e0"
BLUE, RUST, TEAL = "#2058a4", "#a83b14", "#116a61"
PALE_BLUE, PALE_RUST, PALE_TEAL = "#dce9fa", "#fbe4d9", "#dceee9"
WIDTH = 9

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.facecolor": WHITE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": EDGE,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "legend.edgecolor": EDGE,
    "svg.hashsalt": "kernel-timing-redesign",
})


def load(name):
    return json.loads((RESULTS / name / "summary.json").read_text())


def cached(name):
    return json.loads((HERE / "figure_data.json").read_text())[name]


def mi450(name):
    """Binned MI450 curves from gfx12-gluon-tutorials mres/results/blog_curves_mi450.json."""
    return json.loads((HERE / "mi450_curves.json").read_text())[name]


def series(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def plate(kicker, title, deck, height, accent=BLUE):
    """Keep typography and margins at the same physical size on every plate."""
    fig = plt.figure(figsize=(WIDTH, height), facecolor=PAPER)
    fig.text(.055, 1 - .24 / height, kicker, color=accent, fontsize=11, weight="bold", va="top")
    fig.text(.055, 1 - .53 / height, title, fontsize=23, weight="bold", va="top")
    fig.text(.055, 1 - .97 / height, deck, fontsize=12, color=SLATE, va="top", linespacing=1.30)
    return fig


def footer(fig, text):
    h = fig.get_figheight()
    fig.text(.055, .24 / h, text, fontsize=10.4, color=SLATE, va="bottom", linespacing=1.33)


def label(ax, x, y, text, *, size=11, color=INK, weight="normal", **kwargs):
    return ax.text(x, y, text, fontsize=size, color=color, weight=weight, **kwargs)


def card(ax, x, y, w, h, color=WHITE, radius=.025, edge="none", lw=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=color, edgecolor=edge, lw=lw, mutation_aspect=.8))


def blank(fig, rect):
    ax = fig.add_axes(rect, xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    return ax


def percent(x, _=None):
    return f"{x:+g}%" if x else "0%"


def style_axis(ax, *, grid="y"):
    ax.grid(axis=grid)
    ax.tick_params(length=0, pad=6, labelsize=10.5)


METHODS = (
    ("dobench", "do_bench"),
    ("cudagraph", "do_bench_cudagraph"),
    ("proton", "do_bench_proton"),
    ("events_each", "Event pair per kernel"),
    ("events_loop", "Event pair per loop"),
    ("trace", "rocprofv3 kernel trace"),
    ("graph", "Graph + rotating buffers"),
)


def methods():
    full = load("tools")["full"]
    kernels = (
        ("read1m", "1 MiB\nread"),
        ("read64", "64 MiB\nread"),
        ("skinny64", "Skinny\nGEMM"),
        ("gemm_pb", "Power-bound\nGEMM"),
    )
    fig = plate("MEASUREMENT  /  METHODS", "Timing protocols report different results",
                "Per-dispatch time reported by each method on MI355X, in µs.", 5.85)
    shades = ((2, WHITE, "Under 2% longer"), (10, PALE_RUST, "2 to 10%"),
              (50, "#f3cbb7", "10 to 50%"), (np.inf, "#e6a487", "50% or more"))
    ax = blank(fig, [.055, .18, .89, .595])
    for j, (kernel, title) in enumerate(kernels):
        x = .35 + j * .163
        label(ax, x + .077, 1, title, ha="center", va="top", weight="bold")
        shortest = min(full[kernel][method]["us"] for method, _ in METHODS)
        for i, (method, name) in enumerate(METHODS):
            y = .765 - i * .105
            us = full[kernel][method]["us"]
            longer = 100 * (us / shortest - 1)
            bg = next(color for limit, color, _ in shades if longer < limit)
            edge = dict(edge=BLUE, lw=1.6) if us == shortest else {}
            card(ax, x, y - .044, .154, .086, bg, radius=.012, **edge)
            label(ax, x + .077, y, f"{us:.2f}", ha="center", va="center", weight="bold")
            if j == 0:
                label(ax, 0, y, name, size=11.2, va="center",
                      family="monospace" if i < 3 else None)
        spread = full[kernel]["_spread_pct"]
        label(ax, x + .077, .035, f"{spread:.0f}%", size=15, ha="center", weight="bold", color=BLUE)
    label(ax, 0, .035, "Longest vs. shortest", size=11.2, weight="bold", color=BLUE)
    key = blank(fig, [.055, .107, .89, .04])
    key.add_patch(Rectangle((0, .1), .024, .75, facecolor=WHITE, edgecolor=BLUE, lw=1.6))
    label(key, .032, .47, "Shortest", size=10, va="center")
    for x, (_, bg, text) in zip((.16, .40, .59, .78), shades):
        key.add_patch(Rectangle((x, .1), .024, .75, facecolor=bg, edgecolor=EDGE, lw=.5))
        label(key, x + .032, .47, text, size=10, va="center")
    footer(fig, "Cell shading: how much longer each time is than the shortest time for that kernel.\n"
           "Each value is the mean of three fresh processes, with one method per process.")
    return fig


def ladder():
    data = load("ladder")
    stages = ("Naive loop", "Graph replay", "Rotate + read once", "Fill with random data", "Settle + measure")
    steps = ("naive", "graph", "cold", "data", "settled")
    tracks = (
        ("gemm_pb", "Power-bound\nGEMM", (-36, 10), [-30, 0]),
        ("read64", "64 MiB\nread", (-24, 80), [0, 60]),
        ("read1m", "1 MiB\nread", (-120, 800), [0, 700]),
    )
    fig = plate("BENCHMARKING  /  THE LADDER", "One harness, three trajectories",
                "The protocol changes accumulate. Each time is compared with Step 4 on MI355X.", 5.62, TEAL)
    rail = blank(fig, [.055, .24, .234, .45])
    for i, stage in enumerate(stages):
        y = 1 - (i + .5) / len(stages)
        label(rail, 0, y, str(i), color=TEAL, weight="bold", va="center")
        label(rail, .18, y, stage, size=11.1, weight="bold" if i == 4 else "normal", va="center")

    for j, (kernel, name, lim, ticks) in enumerate(tracks):
        left = .30 + j * .216
        ax = fig.add_axes([left, .24, .126, .45], ylim=(-.5, 4.5), xlim=lim)
        ax.set_title(name, loc="left", fontsize=12, weight="bold", pad=10)
        vals = [data[kernel][step]["vs_settled_pct"] for step in steps]
        ax.barh(range(4, -1, -1), vals, height=.51,
                color=[RUST if v >= 0 else BLUE for v in vals], zorder=2)
        ax.axvline(0, color=INK, linewidth=1.1)
        ax.scatter(0, 0, color=TEAL, marker="D", s=28, zorder=3)
        for y, val in enumerate(reversed(vals)):
            text = "0%" if y == 0 else "≈0%" if abs(val) < .5 else f"{val:+.1f}%"
            label(ax, 1.05, y, text, size=10.5, transform=ax.get_yaxis_transform(), va="center",
                  weight="bold" if y == 0 else "normal")
        ax.set(yticks=[], xticks=ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(percent))
        ax.spines["left"].set_visible(False)
        style_axis(ax, grid="x")
    footer(fig, "Each panel has its own horizontal scale. Bars show the mean of three fresh processes.\n"
           "Step 5 summarizes repeatability across the same three trials shown at Step 4.")
    return fig


def timeline():
    d = cached("timeline")
    fig = plate("MEASUREMENT  /  HOST VS. GPU", "A graph changes the launch pattern",
                "A 1 MiB read on MI355X. Both trace excerpts share the same 180 µs scale.", 5.52)
    axes = [fig.add_axes([.16, y, .785, .19]) for y in (.52, .22)]
    for i, (ax, title) in enumerate(zip(axes, ("A   Plain loop · one call per kernel",
                                             "B   Graph replay · one call per 16 kernels"))):
        ax.set(xlim=(0, 180), ylim=(-.62, 1.62), xticks=np.arange(0, 181, 30),
               yticks=[0, 1], yticklabels=["GPU", "Host"])
        ax.set_title(title, fontsize=13, weight="bold", loc="left", pad=9)
        ax.spines["left"].set_visible(False)
        ax.get_xaxis().set_visible(i == 1)
        style_axis(ax, grid="x")
        # Keep identical vertical guides even where the top panel has no labels.
        ax.vlines(np.arange(0, 181, 30), -.62, 1.62, color=GRID, lw=.85, zorder=0)

    def bar(ax, start, end, lane, color, edge="none"):
        ax.broken_barh([(start, end - start)], (lane - .21, .42), color=color,
                       edgecolor=edge, linewidth=.45, zorder=2)

    def connect(ax, e, ks):
        ax.annotate("", (ks, .25), (e, .75),
                    arrowprops=dict(arrowstyle="-|>", color=SLATE, linewidth=.85,
                                    mutation_scale=8, shrinkA=0, shrinkB=0))

    host = "#8aacd6"
    for s, e, ks, ke in d["loop"]:
        bar(axes[0], s, e, 1, host)
        bar(axes[0], ks, ke, 0, BLUE)
        connect(axes[0], e, ks)
    for (s, e, kernels), shade in zip(d["graphs"], (BLUE, "#4776b6")):
        bar(axes[1], s, e, 1, host)
        for ks, ke in kernels:
            bar(axes[1], ks, ke, 0, shade, edge=WHITE)
        connect(axes[1], e, kernels[0][0])
    axes[1].set_xlabel("Time since first launch shown (µs)", labelpad=7)
    footer(fig, "Arrows link host calls to their first GPU kernel. Blank space on the GPU lane is idle time.\n"
           "System tracing affects the timings; use these traces to compare patterns, not durations.")
    return fig


def warm_cache():
    data = load("warm")
    vals = [data[key][key]["one_set"]["us_vs_base_pct"] for key in ("read64", "gemm_lp", "gemm_pb")]
    fig = plate("INPUTS  /  CACHE STATE", "Reusing buffers shortens the time",
                "Same workload and GPU; one set of buffers versus a rotation of copies.", 3.64, TEAL)
    ax = fig.add_axes([.36, .28, .58, .34], xlim=(-12, 0))
    ax.barh([2, 1, 0], vals, height=.55, color=TEAL, zorder=2)
    for y, val in zip([2, 1, 0], vals):
        label(ax, val + .24, y, f"{val:.1f}%", size=11, weight="bold", color=WHITE, va="center")
    ax.axvline(0, color=INK, lw=1.1)
    ax.set(yticks=[2, 1, 0], yticklabels=["64 MiB read", "GEMM below the power limit", "Power-bound GEMM"],
           xticks=[-12, -9, -6, -3, 0])
    ax.xaxis.set_major_formatter(FuncFormatter(percent))
    ax.spines["left"].set_visible(False)
    style_axis(ax, grid="x")
    footer(fig, "MI355X · Change in measured time. Zero is the rotating-buffer result for each workload.")
    return fig


def clock():
    fills = load("fills")["gemm_pb"]["gemm_pb"]
    runs = load("lock")["runs"]
    fig = plate("GPU STATE  /  INPUT DATA & CLOCK CAPS", "Less time does not mean fewer cycles",
                "Same power-bound GEMM on MI355X. Input values and clock caps change the measured clock.", 5.62)
    ax = fig.add_axes([.115, .22, .82, .49], xlim=(1000, 2400), ylim=(0, 340))
    clk = np.linspace(1030, 2360)
    for key, color, ls in (("randn", BLUE, "-"), ("zeros", RUST, "--")):
        ax.plot(clk, fills[key]["cycles"] / clk, color=color, alpha=.68, lw=1.25, ls=ls)
    for run_name, run in runs.items():
        if not run_name.removeprefix("lock_").startswith("sclk"):
            continue
        marker = "^" if run_name.startswith("lock_sclk1700") else "s"
        for cond, col in (("gemm_pb", BLUE), ("gemm_pb_zeros", RUST)):
            if (d := run["res"].get(cond)) is not None:
                ax.scatter(d["clk_mhz"], d["us"], marker=marker, facecolors="none", edgecolors=col, s=39, zorder=3)
    for name, d in fills.items():
        col = RUST if name in {"zeros", "ones"} else BLUE
        ax.scatter(d["clk_mhz"], d["us"], color=col, s=33, edgecolors=WHITE, linewidths=.6, zorder=4)
    for key, name, dx, dy, align, color in (
        ("randn", "Random normal", -10, -20, "right", BLUE),
        ("zeros", "Zeros", 2, 27, "center", RUST),
    ):
        d = fills[key]
        ax.annotate(f"{name} · {d['us']:.0f} µs", (d["clk_mhz"], d["us"]),
                    xytext=(dx, dy), textcoords="offset points", ha=align, color=color,
                    weight="bold", fontsize=11,
                    arrowprops=dict(arrowstyle="-", color=color, lw=.9, shrinkB=4))
    capped = runs["lock_sclk1670"]["res"]["gemm_pb"]
    ax.annotate("1,670 MHz cap", (capped["clk_mhz"], capped["us"]), xytext=(3, 35),
                textcoords="offset points", ha="center", color=BLUE, fontsize=10.6,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=.9, shrinkB=4))
    ax.set(xticks=[1000, 1300, 1600, 1900, 2200, 2400],
           xlabel="Measured mean clock (MHz)", ylabel="Time per dispatch (µs)")
    style_axis(ax)
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=SLATE, label="Uncapped"),
        Line2D([], [], marker="s", markerfacecolor="none", linestyle="none", color=SLATE, label="Other caps"),
        Line2D([], [], marker="^", markerfacecolor="none", linestyle="none", color=SLATE, label="1,700 MHz cap"),
        Line2D([], [], linestyle="--", color=SLATE, label="Constant-cycle guides"),
    ]
    ax.legend(handles=handles, ncols=4, loc="lower left", frameon=False, handlelength=1.4, fontsize=10.3)
    footer(fig, "Blue: random-like inputs. Orange: zeros or ones. Guides use the uncapped cycle counts for\n"
           "random normal and zeros; they are not fitted curves.")
    return fig


def ablation_split():
    d = cached("mi450_ablation")
    rows = d["variants"]
    fig = plate("CODE CHANGES  /  WORK AND CLOCK", "A speed-up mixes less work and more clock",
                "Power-bound GEMM on MI450 with instructions deleted: less time than the full kernel, in two parts.",
                5.2, TEAL)
    ax = fig.add_axes([.3, .3, .6, .42], xlim=(0, 70), ylim=(-.6, len(rows) - .4))
    parts = (("total_pct", SLATE, "Measured speed-up"), ("work_pct", TEAL, "Less work (at the full kernel’s clock)"),
             ("clock_pct", RUST, "Higher clock (less power)"))
    h = .26
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        for j, (key, color, _) in enumerate(parts):
            yy = y + (1 - j) * h
            ax.barh(yy, r[key], height=h * .9, color=color, zorder=2)
            label(ax, r[key] + .8, yy, f"{r[key]:.1f}%", size=10, color=color, weight="bold", va="center")
    ax.set(yticks=range(len(rows)), yticklabels=[r["label"] for r in reversed(rows)], xticks=[0, 20, 40, 60])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    ax.spines["left"].set_visible(False)
    style_axis(ax, grid="x")
    handles = [Rectangle((0, 0), 1, 1, color=c, label=t) for _, c, t in parts]
    fig.legend(handles=handles, ncols=3, loc="lower left", bbox_to_anchor=(.05, .145), frameon=False, fontsize=10)
    footer(fig, "The two parts multiply to the total: for no loop loads, 0.959 × 0.902 = 0.865.\n"
           "Pre-release MI450 hardware and software.")
    return fig


def held_vs_default():
    runs = load("strip")["runs"]
    free, cap = runs["strip_free"]["res"], runs["strip_sclk1680"]["res"]
    rn, relu, relu_cap = free["gemm_pb"], free["gemm_pb_relu"], cap["gemm_pb_relu"]
    groups = (
        ("Same clock", f"Both inputs at about 1,350 MHz: the same time, within {100 * (1 - relu_cap['us'] / rn['us']):.1f}%",
         rn["us"], relu_cap["us"]),
        ("Default clocks", f"Random normal at {rn['clk_slowest_mhz']:,.0f} MHz, post-ReLU at {relu['clk_slowest_mhz']:,.0f} MHz: "
         f"{100 * (1 - relu['us'] / rn['us']):.0f}% less time", rn["us"], relu["us"]),
    )
    fig = plate("GPU STATE  /  SAME AND DEFAULT CLOCK", "A held clock hides the difference",
                "Power-bound GEMM on MI355X, same instructions, two inputs. Time per dispatch.", 5.0)
    ax = fig.add_axes([.2, .25, .72, .47], xlim=(0, 262), ylim=(-.62, 2.02))
    h = .3
    for i, (_, note, a, b) in enumerate(groups):
        y = 1.15 - 1.15 * i
        for yy, us, color, name in ((y + h / 2, a, BLUE, "Random normal"), (y - h / 2, b, RUST, "Post-ReLU")):
            ax.barh(yy, us, height=h * .92, color=color, zorder=2)
            label(ax, 4, yy, name, size=10.2, color=WHITE, weight="bold", va="center")
            label(ax, us + 3, yy, f"{us:.1f} µs", size=11, color=color, weight="bold", va="center")
        label(ax, 0, y + h + .16, note, size=10.6, color=INK, weight="bold", va="center")
    ax.set(yticks=[1.15, 0], yticklabels=[g[0] for g in groups], xticks=[0, 50, 100, 150, 200, 250])
    ax.set_xlabel("Time per dispatch (µs)", labelpad=6)
    ax.spines["left"].set_visible(False)
    style_axis(ax, grid="x")
    footer(fig, "Clocks are the slowest XCD's. Same clock: the post-ReLU run under a 1,680 MHz cap, where it reached 1,355 MHz.")
    return fig


def zeros_estimates():
    pred = load("cycles_clock")["predictions"]["zeros_to_randn"]["cycles_slowest"]
    cap = [c for c in pred["zeros_capped_cycles_at_randn_clock_us"] if c["run"] == "lock_sclk1700"][0]
    ref = pred["measured_randn_us"]
    rows = (
        ("Random normal, measured", ref, BLUE),
        ("Zeros, measured", pred["zeros_uncapped_us"], RUST),
        ("Zeros, scaled to random\nnormal's clock", pred["zeros_own_cycles_at_randn_clock_us"], RUST),
        ("Zeros' cycles from a capped run,\nat random normal's clock", cap["us"], TEAL),
    )
    fig = plate("INPUTS  /  CLOCK AND CYCLES", "Scaling by the clock doesn’t fix a zeros run",
                "Power-bound GEMM on MI355X: the random-normal time, and three ways to estimate it from zeros.", 4.7)
    ax = fig.add_axes([.38, .27, .5, .44], xlim=(0, 260), ylim=(-.6, 3.6))
    for i, (_, us, color) in enumerate(rows):
        y = 3 - i
        ax.barh(y, us, height=.56, color=color, zorder=2)
        text = f"{us:.0f} µs" if i == 0 else f"{us:.0f} µs  ({100 * (us / ref - 1):+.0f}%)".replace("-", "−")
        label(ax, us + 3, y, text, size=11, weight="bold", color=color, va="center")
    ax.axvline(ref, color=INK, lw=1, ls="--", zorder=3)
    ax.set(yticks=[3, 2, 1, 0], yticklabels=[r[0] for r in rows], xticks=[0, 50, 100, 150, 200])
    ax.set_xlabel("Time per dispatch (µs)", labelpad=6)
    ax.spines["left"].set_visible(False)
    style_axis(ax, grid="x")
    footer(fig, f"Slowest XCD's clock: random normal {pred['randn_clock_mhz']:,.0f} MHz, zeros 2,182 MHz uncapped and "
           f"{cap['clk']:,.0f} MHz under a 1,700 MHz cap.\nThe scaled and capped estimates are the zeros run's cycles "
           "divided by random normal's clock.")
    return fig


def warmup():
    d = cached("warmup")
    mid, lo, hi, mean = (np.array(d[k], dtype=float) for k in ("mid", "lo", "hi", "mean"))
    m = mi450("warmup")
    t450 = np.sqrt(np.array(m["t_lo_s"], dtype=float).clip(1e-4) * np.array(m["t_hi_s"], dtype=float))
    p450 = series(m["pct"])
    keep = ~np.isnan(p450)
    fig = plate("GPU STATE  /  COLD START", "Warm-up has two time scales",
                "Power-bound GEMM. Time per dispatch relative to each run’s late level (its last minute).", 6.92)
    first = fig.add_axes([.13, .52, .80, .24])
    zoom = fig.add_axes([.13, .205, .80, .19])
    for ax, title, lim, ylim, ticks, yticks in (
        (first, "A   Entire run", (.001, 900), (-25, 48),
         [.001, .01, .1, 1, 10, 100], [-20, 0, 20, 40]),
        (zoom, "B   Detail · magnified time differences", (.1, 900), (-5.6, 1),
         [.1, 1, 10, 100], [-4, -2, 0]),
    ):
        ax.fill_between(mid, lo, hi, color=PALE_BLUE, linewidth=0)
        ax.plot(mid, mean, color=BLUE, lw=1.8)
        ax.plot(t450[keep], p450[keep], color=RUST, lw=1.4)
        ax.axhline(0, color=SLATE, lw=1)
        ax.set(xscale="log", xlim=lim, ylim=ylim, yticks=yticks)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(percent))
        ax.set_title(title, loc="left", fontsize=12.8, weight="bold", pad=9)
        style_axis(ax)
    label(first, .97, .87, "MI355X · mean of three runs", size=11, color=BLUE, weight="bold",
          va="top", ha="right", transform=first.transAxes)
    label(first, .97, .69, "MI450 · one run", size=11, color=RUST, weight="bold",
          va="top", ha="right", transform=first.transAxes)
    zoom.set_xlabel("Seconds since first dispatch (log scale)", labelpad=8)
    footer(fig, "Blue band: minimum to maximum of the MI355X runs. Orange: one 900 s MI450 run, the slowest\n"
           "to settle of four cold starts. Pre-release MI450 hardware and software.")
    return fig


def boost():
    d = cached("boost")
    # MI450 speed-up over the first 20 ms: min and max over the four pause conditions (host or GPU pause,
    # after 1 s or 30 s) in gfx12-gluon-tutorials mres/results/long/boost_short/summary.md.
    g = np.array([.2, .5, 1, 2, 3, 5, 7.5, 10, 15, 20])
    lo = np.array([-.2, -.4, .5, 1.6, 3.4, 6.1, 9.0, 12.7, 17.5, 18.1])
    hi = np.array([.4, .7, 2.7, 2.2, 3.7, 6.6, 9.9, 14.3, 18.4, 19.2])
    pause = mi450("pause")
    after5 = pause["by_pause_s"]["0.005"]["post"]
    t5 = (np.array(pause["post_t_lo_s"]) + pause["bin_s"] / 2) * 1e3
    fig = plate("GPU STATE  /  IDLE GAPS", "The boost can reverse after a pause",
                "Power-bound GEMM. Both panels compare with the steady run immediately before the pause.", 7.28)
    first = fig.add_axes([.13, .55, .81, .22], xlim=(0, 50), ylim=(-14, 34))
    first.axvspan(0, 20, color=PALE_BLUE, zorder=0)
    for run in d["runs"]:
        first.plot(run["t"], run["pct"], color=BLUE, lw=1.15, alpha=.85)
    first.plot(t5, series(after5), color=RUST, lw=1.6)
    first.axhline(0, color=SLATE, lw=1)
    first.set(xlabel="Milliseconds since the end of the pause", ylabel="Time per dispatch",
              yticks=[-10, 0, 10, 20, 30])
    first.set_title("A   Replays after a 5 ms pause", loc="left", fontsize=13, weight="bold", pad=8)
    label(first, 21, 23, "Shading: first 20 ms", color=BLUE, size=10.5)
    label(first, 30, 9, "MI355X · three runs", color=BLUE, size=10.5, weight="bold")
    label(first, 30, -10.5, "MI450 · mean of four runs", color=RUST, size=10.5, weight="bold")
    first.annotate("First replay", (d["runs"][0]["t"][0], d["runs"][0]["pct"][0]), (5, -8),
                   fontsize=10, color=BLUE, va="center",
                   arrowprops=dict(arrowstyle="-", linewidth=.9, color=BLUE))

    second = fig.add_axes([.13, .18, .81, .22], xlim=(.15, 1240), ylim=(-16, 23))
    second.plot(d["gaps_ms"], d["first20"], "o-", color=BLUE, ms=4.5, lw=1.6, label="MI355X")
    second.errorbar(g, (lo + hi) / 2, yerr=(hi - lo) / 2, fmt="none", color=RUST, capsize=4, lw=1.6,
                    label="MI450 · range across test conditions")
    second.axhline(0, color=SLATE, lw=1)
    second.set(xscale="log", xlabel="Pause length (ms, log scale)", ylabel="Dispatch rate",
               yticks=[-10, 0, 10, 20])
    second.xaxis.set_major_locator(FixedLocator([.2, .5, 1, 2, 5, 10, 20, 50, 100, 1000]))
    second.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    second.xaxis.set_minor_locator(NullLocator())
    second.set_title("B   Change in dispatch rate over the first 20 ms", loc="left",
                     fontsize=13, weight="bold", pad=8)
    second.legend(loc="lower left", fontsize=10.3, frameon=False)
    for ax in (first, second):
        ax.yaxis.set_major_formatter(FuncFormatter(percent))
        style_axis(ax)
    footer(fig, "More time in A means a slower replay; a higher dispatch rate in B means more dispatches per second.\n"
           "MI450 in A: 1 ms bins. In B, MI355X is estimated from two time bins; MI450 uses ratios of replay medians.")
    return fig


def context():
    parts = load("parts")
    process_range = parts["gemm_pb"]["within_pct"]
    gpu_range = parts["gemm_pb (recipe, one process)"]["between_pct"]
    neighbours = load("neighbours")["gemm_pb"]
    fig = plate("INTERPRETATION  /  CONTEXT", "Repeatable is not the same as realistic",
                "One power-bound GEMM on MI355X, three ways to change the comparison.", 5.72, TEAL)
    a = fig.add_axes([.39, .55, .54, .17], xlim=(0, 2.65))
    a.set_title("A   Spread in measured time", fontsize=13, weight="bold", loc="left", pad=8)
    a.barh([1, 0], [process_range, gpu_range], height=.54, color=BLUE, zorder=2)
    for y, v, text in ((1, process_range, f"{process_range:.2f}%"), (0, gpu_range, f"{gpu_range:.1f}%")):
        label(a, v + .04, y, text, weight="bold", va="center")
    a.set(yticks=[1, 0], ylim=(-.55, 1.55),
          yticklabels=["Mean within-GPU range\n(two processes per GPU)", "Across eight GPUs\n(one process per GPU)"],
          xticks=[0, 1, 2])
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    style_axis(a, grid="x")
    b = fig.add_axes([.39, .20, .54, .23], xlim=(-10, 1.6))
    b.set_title("B   Change from the GEMM alone", fontsize=13, weight="bold", loc="left", pad=8)
    cases = (
        ("spin50", "Light kernel, ~50% of time"),
        ("read50", "64 MiB read, ~50% of time"),
        ("spin90", "Light neighbor, 10% of time"),
        ("v9_50", "Power-bound GEMM, ~50% of time"),
    )
    for y, (key, _) in zip(range(3, -1, -1), cases):
        v = neighbours[key]["us_vs_base_pct"]
        b.hlines(y, 0, v, color=TEAL, lw=2)
        b.scatter(v, y, color=TEAL, s=34, zorder=3)
        label(b, v + .18, y + .17, f"{v:+.1f}%" if abs(v) >= .15 else "≈0%", weight="bold", va="bottom")
    b.axvline(0, color=INK, lw=1)
    b.set(ylim=(-.57, 3.9), yticks=[3, 2, 1, 0], yticklabels=[name for _, name in cases],
          xticks=[-10, -8, -6, -4, -2, 0])
    b.xaxis.set_major_formatter(FuncFormatter(percent))
    style_axis(b, grid="x")
    footer(fig, "A shows unsigned ranges across repeated measurements. B shows signed changes in time\n"
           "against the no-neighbor run; negative values mean less time per dispatch.")
    return fig


def triage():
    fig = plate("FIELD GUIDE  /  TRIAGE", "Start with what looks wrong",
                "Match the symptom to the numbered pitfalls in the article.", 4.5, TEAL)
    ax = blank(fig, [.055, .13, .89, .555])
    for x, y, color, pale, title, text, route in (
        (0, .53, BLUE, PALE_BLUE, "Short-kernel times seem high",
         "Is the timer including host work?", "02 · Host timing    06 · Profiling"),
        (.51, .53, TEAL, PALE_TEAL, "Reusing buffers changes the time",
         "Is the cache state part of the test?", "01 · Same buffers    04 · Flushes"),
        (0, 0, RUST, PALE_RUST, "Early and late runs disagree",
         "Did inputs or the GPU’s state change?", "03 · Inputs    05 · Warm-up    07 · GPU / memory"),
        (.51, 0, BLUE, PALE_BLUE, "A prediction fails to match the run",
         "Is the assumed clock realistic?", "08 · Caps    09 · Roofline    10 · Stripping"),
    ):
        card(ax, x, y, .49, .47, pale)
        label(ax, x + .022, y + .33, title, size=13, weight="bold", va="center")
        label(ax, x + .022, y + .217, text, size=10.5, va="center")
        label(ax, x + .022, y + .094, route, size=9.6, color=color, weight="bold", va="center")
    footer(fig, "Several symptoms can have more than one cause. Use the checks to isolate one change at a time.")
    return fig


COVERS = {
    "a": ("DIAGNOSTIC FEATURE", "What changes\na kernel time?", "Timing boundary · Data · GPU state"),
    "b": ("METHOD WALKTHROUGH", "The benchmark\nladder", "From a naive loop to a repeatable result"),
    "c": ("TROUBLESHOOTING GUIDE", "Kernel timing\nfield guide", "Ten pitfalls, with checks you can run"),
}


def cover(letter):
    kicker, title, sub = COVERS[letter]
    fig = plt.figure(figsize=(8, 4.5), facecolor="#102239")
    ax = blank(fig, [0, 0, 1, 1])
    accent = {"a": "#b2d8ff", "b": "#9ae5d2", "c": "#ffbd9d"}[letter]
    soft = {"a": "#294a75", "b": "#235350", "c": "#66453f"}[letter]
    ax.add_patch(Rectangle((0, .98), 1, .02, facecolor=accent))
    label(ax, .061, .85, kicker, size=12, weight="bold", color=accent, va="center")
    label(ax, .057, .665, title, size=34, weight="bold", color=WHITE, va="top", linespacing=1.03)
    label(ax, .061, .27, sub, size=11.3, color="#e0e9f4", va="center")
    ax.hlines(.15, .06, .94, color="#42546c", lw=1)
    label(ax, .061, .09, "GPU BENCHMARKING", size=9.5, color="#d3dfed", weight="bold", va="center")
    if letter == "a":
        for i, y in enumerate((.37, .49, .61, .73)):
            ax.hlines(y, .65, .93, color=soft, lw=6)
            for dx in (0, .025, .09):
                ax.scatter(.68 + i * .035 + dx, y, s=38, color=accent if dx == .025 else "#7597bc")
    elif letter == "b":
        for i in range(5):
            y = .27 + i * .088
            ax.hlines(y, .62 + i * .055, .94, color=soft, lw=9)
            ax.scatter(.63 + i * .055, y, color=accent, s=39, marker="s")
    else:
        for i in range(4):
            y = .68 - i * .128
            card(ax, .689, y, .237, .09, soft, radius=.013)
            ax.plot([.707, .721, .741], [y + .044, y + .028, y + .063], color=accent, lw=2)
            ax.hlines(y + .05, .762, .9, color=accent, lw=1)
    return fig


FIGURES = {
    "tools-methods": methods,
    "ladder-results": ladder,
    "loop-vs-graph": timeline,
    "warm-cache": warm_cache,
    "time-vs-clock": clock,
    "zeros-estimates": zeros_estimates,
    "work-vs-clock": ablation_split,
    "held-vs-default": held_vs_default,
    "warmup-from-cold": warmup,
    "boost-after-pause": boost,
    "repeatable-vs-realistic": context,
    "triage": triage,
}


def save(fig, path):
    metadata = {"Date": None} if path.suffix == ".svg" else None
    fig.savefig(path, dpi=144, metadata=metadata)
    plt.close(fig)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        for letter in COVERS:
            draft = HERE / f"redesign-{letter}" / "README.md"
            images = draft.parent / "images"
            images.mkdir(parents=True, exist_ok=True)
            names = re.findall(r"^```\{figure\} \./images/(figure-\d+-([\w-]+)\.svg)$",
                               draft.read_text(), re.M)
            if not names:
                raise ValueError(f"No redesigned figures referenced by {draft}")
            for filename, key in names:
                source = cache / f"{key}.svg"
                if not source.exists():
                    save(FIGURES[key](), source)
                copyfile(source, images / filename)
            save(cover(letter), images / f"kernel-timing-{letter}-thumbnail.png")
            preview(draft)


if __name__ == "__main__":
    main()
