"""Figures, thumbnails and Markdown previews for the revised drafts (revised-a, revised-b, revised-c).

    python docs/blog/drafts/kernel-timing/make_revised_figures.py            # rebuild every draft's images
    python docs/blog/drafts/kernel-timing/make_revised_figures.py --draft a-figure-1  # rebuild the figure-review draft
    python docs/blog/drafts/kernel-timing/make_revised_figures.py --glm5-direct-preview  # separate Figure 1 alternative
    python docs/blog/drafts/kernel-timing/make_revised_figures.py --known-change-preview  # Figure 1 companion
    python docs/blog/drafts/kernel-timing/make_revised_figures.py --all DIR  # every figure as SVG and PNG, for review

Requires matplotlib and numpy (and cairosvg for --all). Reads the checked-in result summaries; runs nothing
on a GPU. The redesigns' script (make_redesign_figures.py) and its outputs are left untouched.

One visual system for every figure:
  - the title states the finding, the subtitle says what is plotted, the footnote says how it was measured;
  - blue is MI355X and orange is MI450, wherever both appear;
  - teal means "reports less time than the baseline", rose means "reports more time";
  - values are labelled on the marks, value axes start at zero, and minus signs are U+2212.
"""

import argparse
import csv
import json
import math
import re
import tempfile
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from make_preview import preview
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[3] / "projects/benchmarking/mre/results/blog"
MODEL_RESULTS = RESULTS / "model64_dec11"
MODEL_KERNEL = "glm5_m64"
MODEL_LABEL = "GLM-5 skinny GEMM"

# --- the visual system ------------------------------------------------------------------
for _font in sorted(Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf")):
    font_manager.fontManager.addfont(str(_font))
SANS = "Inter" if any(f.name == "Inter" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
MONO = "DejaVu Sans Mono"

BG = "#ffffff"
INK, TEXT2, MUTED = "#16202e", "#4a5667", "#667085"
GRID, RULE, FILL = "#e7ebf0", "#c6ced9", "#f2f4f7"
ACCENT = "#205aa2"
BLUE, BLUE_M, BLUE_L = "#2b6cc4", "#8fb4e6", "#dde9f8"          # MI355X
ORANGE, ORANGE_L = "#dd7418", "#fbe3cc"                          # MI450
TEAL, TEAL_M, TEAL_L = "#0f857d", "#8fcfc9", "#d9efec"           # reports less time than the baseline
ROSE, ROSE_M, ROSE_L = "#c2473f", "#e6a39e", "#f8dedb"           # reports more time than the baseline
SLATE = "#5d6b7e"

W = 9.0            # every figure is 9 in wide, so type has the same size in every figure
ML = 0.42          # left and right page margin, in inches
T_TITLE, T_SUB, T_BODY, T_SMALL, T_FOOT = 17.5, 11.2, 10.6, 9.6, 9.3

plt.rcParams.update({
    "font.family": SANS,
    "font.size": T_BODY,
    "text.color": INK,
    "axes.labelcolor": TEXT2,
    "axes.facecolor": BG,
    "axes.edgecolor": RULE,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.9,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "xtick.labelsize": T_SMALL,
    "ytick.labelsize": T_BODY,
    "svg.hashsalt": "kernel-timing-revised",
    "hatch.linewidth": 0.6,
})


def load(name):
    return json.loads((RESULTS / name / "summary.json").read_text())


def load_model_run(name):
    return json.loads((MODEL_RESULTS / name / "summary.json").read_text())


def cached(name):
    return json.loads((HERE / "figure_data.json").read_text())[name]


def mi450(name):
    """Binned MI450 curves from gfx12-gluon-tutorials mres/results/blog_curves_mi450.json."""
    return json.loads((HERE / "mi450_curves.json").read_text())[name]


def series(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def minus(text):
    return text.replace("-", "\u2212")


def pct(v, digits=1, plus=True):
    return minus(f"{v:+.{digits}f}%" if plus else f"{v:.{digits}f}%")


def pct_tick(x, _=None):
    return "0%" if abs(x) < 1e-9 else minus(f"{x:+g}%")


def plate(title, subtitle, body, foot=2):
    """A white page whose title states the finding. `body` is the height of the content in inches; the page
    grows to fit the title, the subtitle and `foot` lines of footnote. Content is placed from the body's top."""
    title_end = 0.30 + 0.30 * (title.count("\n") + 1)
    head = title_end + (0.10 + 0.205 * (subtitle.count("\n") + 1) if subtitle else 0) + 0.17
    tail = 0.17 + 0.176 * foot + 0.20
    height = head + body + tail
    fig = plt.figure(figsize=(W, height), facecolor=BG)
    fig.text(ML / W, (height - 0.30) / height, title, fontsize=T_TITLE, weight="bold", va="top", linespacing=1.2)
    if subtitle:
        y = height - title_end - 0.10
        fig.text(ML / W, y / height, subtitle, fontsize=T_SUB, color=TEXT2, va="top", linespacing=1.32)
    fig.head = head
    return fig


def footer(fig, text, bottom=0.20):
    h = fig.get_figheight()
    fig.text(ML / W, bottom / h, text, fontsize=T_FOOT, color=MUTED, va="bottom", linespacing=1.36)


def right_of(artist, pad=0.0):
    """The x coordinate, in the artist's axes' data units, just right of a drawn text."""
    ax = artist.axes
    box_ = artist.get_window_extent(ax.figure.canvas.get_renderer())
    return ax.transData.inverted().transform((box_.x1, box_.y0))[0] + pad


def leader(ax, xy, to, color=SLATE):
    ax.annotate("", xy, to, arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=0, shrinkB=5))


def axes(fig, left, top, width, height, **kw):
    """Axes placed in inches: left edge, distance of its top from the top of the body, width, height."""
    h = fig.get_figheight()
    return fig.add_axes([left / W, (h - fig.head - top - height) / h, width / W, height / h], **kw)


def blank(fig, left, top, width, height):
    ax = axes(fig, left, top, width, height, xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    return ax


def clean(ax, grid=None, keep=("bottom",)):
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(side in keep)
    ax.tick_params(length=0, pad=5)
    if grid:
        ax.grid(axis=grid)


def panel_title(ax, text, sub=None, pad=9):
    ax.set_title(text, loc="left", fontsize=11.8, weight="bold", pad=pad)
    if sub:
        ax.text(1, 1, sub, transform=ax.transAxes, ha="right", va="bottom", fontsize=T_SMALL, color=MUTED)


def box(ax, x, y, w, h, color, radius=0.06, edge="none", lw=0.0, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=color,
                                edgecolor=edge, linewidth=lw, zorder=z))


# --- Figures: seven methods, four kernels -------------------------------------------------
METHODS = (
    ("dobench", "do_bench", True, 0.0),
    ("cudagraph", "do_bench_cudagraph", True, 1.0),
    ("proton", "do_bench_proton", True, 2.0),
    ("events_each", "Event pair per kernel", False, 3.45),
    ("events_loop", "Event pair per loop", False, 4.45),
    ("trace", "rocprofv3 kernel trace", False, 5.9),
    ("graph", "Graph replay over rotating\ncopies (our reference)", False, 7.35),
)
METHOD_KERNELS = (("read1m", "1 MiB read"), ("read64", "64 MiB read"), ("skinny64", "Skinny GEMM"),
                  ("gemm_pb", "Power-bound GEMM"))


REPEATABILITY_KERNELS = (("read1m", "1 MiB read"), ("read64", "64 MiB read"),
                         ("glm5_direct", "GLM-5 skinny GEMM"), ("gemm_pb", "Power-bound GEMM"))
TIMING_EXAMPLES = {
    "events_each": "AITER run_perftest (events)",
    "events_loop": "hipblaslt-bench --use_gpu_timer",
    "trace": "torch.profiler, AITER BF16 tuner",
}
TIMING_NOTE = "≈ Similar timing pattern only. The framework benchmarks can differ in cache policy, warm-up and filtering."
METHOD_LABEL_WIDTH = 2.32
METHOD_HIGHLIGHT = "#d5e5f7"


def repeatability_data():
    data = load("naive10")["full"]
    data["gemm_pb"] = load("naive10_bf16")["full"]["gemm_pb_bf16"]
    for group, _ in REPEATABILITY_KERNELS:
        for method, *_ in METHODS:
            row = data[group][method]
            times = np.asarray(row["process_us"])
            if (row["runs"] != 10 or times.shape != (10,) or not np.all(times > 0)
                    or not np.all(np.isfinite(times)) or not np.isclose(row["us"], times.mean())
                    or not np.isclose(row["cv_pct"], 100 * times.std(ddof=1) / times.mean())):
                raise ValueError(f"Need ten valid process means for {group}/{method}")
    return data


def method_rows(ax, width, *, examples=True, recommendation=None):
    """Draw Figure 1's label column and rules; return the row centers for the measurements."""
    ax.text(0, 3.93, "Timing method", fontsize=10.5, weight="bold", va="center")
    ax.hlines(3.76, 0, width, color=RULE, lw=.8)
    ax.text(0, 3.56, "Triton timing helpers", fontsize=10.2, weight="semibold", color=MUTED, va="center")
    ys = [3.2 - i * .48 for i in range(len(METHODS))]
    for i, ((method, label, triton_helper, _), y) in enumerate(zip(METHODS, ys)):
        sub = "≈ " + TIMING_EXAMPLES[method] if examples and method in TIMING_EXAMPLES else None
        recommended = recommendation is not None and method == "graph"
        if recommended:
            label = "Our recommended method"
            sub = recommendation
        elif method == "graph":
            label = "Graph + rotating copies"
            sub = "Recommended default on MI355X"
        ax.text(.13 if triton_helper else 0, y + (.092 if sub else 0), label,
                family=SANS, fontsize=10.4, weight="bold" if recommended else "normal", va="center")
        if sub:
            ax.text(0, y - .103, sub, fontsize=8.5, color=ACCENT if method == "graph" else MUTED,
                    weight="semibold" if method == "graph" else "normal", va="center")
        if i < len(METHODS) - 1:
            ax.hlines(y - .24, 0, width, color=RULE if i in (2, 5) else GRID, lw=.75)
    return ys


def methods_repeatability(data, examples=True, *, recommendation_first=False):
    if recommendation_first and any(data[g]["graph"]["cv_pct"] >= 1 for g, _ in REPEATABILITY_KERNELS):
        raise ValueError("Figure 1's below-1% CV claim no longer holds for every kernel")
    methods = [m for m, *_ in METHODS]
    means = np.array([[data[g][m]["us"] for g, _ in REPEATABILITY_KERNELS] for m in methods])
    runs = np.array([[data[g][m]["process_us"] for g, _ in REPEATABILITY_KERNELS] for m in methods])
    n = runs.shape[-1]
    deviations = 100 * (runs / means[:, :, None] - 1)
    limit = max(5, math.ceil(np.abs(deviations).max() / 5) * 5)
    spread = 100 * (means.max(axis=0) / means.min(axis=0) - 1)
    focus = int(spread.argmax())
    width, left, height = W - 2 * ML, METHOD_LABEL_WIDTH, 5.21
    col = (width - left) / len(REPEATABILITY_KERNELS)
    fig = plate("Same kernel, different reported times",
                f"MI355X · Mean time per isolated kernel in µs · {n} fresh processes per cell, each after 60 s idle",
                height, foot=5 if recommendation_first else 4)
    ax = blank(fig, ML, 0, width, height)
    box(ax, left + focus * col + .025, .04, col - .05, height - .09, "#f1f6fc", z=0)
    ax.text(0, 4.67, "Spread across\nmethods", fontsize=11, color=TEXT2, va="center")
    ys = method_rows(ax, width, examples=examples,
                     recommendation="CV below 1% on all four kernels" if recommendation_first else None)
    for j, (group, name) in enumerate(REPEATABILITY_KERNELS):
        x = left + (j + .5) * col
        ax.text(x, 4.67, f"{spread[j]:.0f}%", ha="center", va="center", weight="bold",
                fontsize=27 if j == focus else 23, color=ACCENT if j == focus else INK)
        ax.text(x, 4.16, name, ha="center", va="center", fontsize=9.3, weight="bold")
        if examples:
            ax.text(x - .22, 3.93, "µs", ha="center", va="center", fontsize=9, color=MUTED)
            ax.text(x + .375, 3.93, "CV %", ha="center", va="center", fontsize=9, color=MUTED)
        else:
            ax.text(x, 3.93, f"−{limit}%     mean     +{limit}%", ha="center", va="center",
                    fontsize=8.3, color=MUTED)
        for i, (method, y) in enumerate(zip(methods, ys)):
            t = means[i, j]
            high = t >= 1.2 * means[:, j].min()
            if high:
                box(ax, x - col / 2 + .065, y - .196, col - .13, .392, METHOD_HIGHLIGHT, radius=.034)
            ax.text(x - .22 if examples else x, y if examples else y + .064, f"{t:.2f}",
                    ha="center", va="center", fontsize=11.1, color=INK if high else TEXT2,
                    weight="bold" if high else "normal")
            if examples:
                cv = data[group][method]["cv_pct"]
                ax.text(x + .375, y, f"{cv:.2f}", fontsize=9.2, color=MUTED,
                        va="center", ha="center")
            else:
                # All 28 strips share a single relative scale. Do not clip outliers.
                yy = y - .102
                ax.hlines(yy, x - .52, x + .52, color="#b8c6d8", lw=.65)
                ax.vlines(x, yy - .05, yy + .05, color="#8795a8", lw=.8)
                ax.scatter(x + .52 * deviations[i, j] / limit, [yy] * n, s=11,
                           color="#245782", alpha=.58, edgecolors="none", zorder=3)
    recipe = "Recommended: ≥4 ms per replay, ≥512 MiB between uses of a rotated copy, 25 s warm-up, 5 s timed.\n"
    footer(fig, ("Both GEMMs use BF16 inputs and output; the reads use FP32.\n" if recommendation_first else recipe)
           + "Spread = (max − min) / min across methods. Blue cells are at least 20% above the minimum.\n"
           + ("CV = sample standard deviation of the process means divided by their mean, in percent.\n" + TIMING_NOTE
              if examples else
              "Each dot is one process result relative to that cell’s mean. Tighter clusters mean less variation.\n"
              "Dots can overlap. All strips use the same scale, centered on the mean of that cell."),
           bottom=.35 if recommendation_first else .20)
    return fig


def known_change():
    """For the three reduced workloads, show the ratio of means and the sign of each paired change."""
    data = json.loads((RESULTS / "known_change_dec16/summary_known.json").read_text())["results"]
    columns = (
        ("read64", "Read", "64 → 62 MiB"),
        ("glm5_direct", "GLM-5 skinny GEMM", "K: 2,048 → 1,984"),
        ("gemm_pb_bf16", "Power-bound GEMM", "K: 8,192 → 7,936"),
    )
    width, left, height = W - 2 * ML, METHOD_LABEL_WIDTH, 4.93
    col = (width - left) / len(columns)
    work_pct = 100 / 32  # Each smaller workload does 31/32 of the original work.
    fig = plate("3.1% less work, seven different answers",
                "MI355X · Change in mean time for the smaller workload, relative to each method’s original time",
                height, foot=4)
    ax = blank(fig, ML, 0, width, height)
    ax.text(0, 4.72, "Each mark is one pair of runs:", va="center", color=TEXT2)
    for x, sign, label, color in ((2.34, "v", "Less time", TEAL), (3.49, "^", "More time", ROSE)):
        ax.plot(x, 4.72, sign, color=color, ms=6)
        ax.text(x + .13, 4.72, label, color=color, va="center", weight="semibold")

    ys = method_rows(ax, width, recommendation="Graph replay over rotating copies")
    for j, (key, title, change) in enumerate(columns):
        x = left + j * col
        ax.text(x + col / 2, 4.16, title, fontsize=9.9, weight="bold", ha="center", va="center")
        ax.text(x + col / 2, 3.93, change, color=MUTED, fontsize=9, ha="center", va="center")
        for (method, *_), y in zip(METHODS, ys):
            cell = data[key][method]
            a, b = (np.asarray(cell[f"{name}_us_runs"]) for name in ("base", "partner"))
            if any(t.shape != (10,) or not np.all(np.isfinite(t) & (t > 0)) for t in (a, b)):
                raise ValueError(f"Need ten valid pairs for {key}/{method}")
            delta = 100 * (b.mean() / a.mean() - 1)
            if not np.isclose(delta, cell["pct"]) or not np.isclose(np.mean(b < a), cell["right_share"]):
                raise ValueError(f"Inconsistent pair summary for {key}/{method}")
            high = abs(delta) >= 1.5 * work_pct
            if high:
                box(ax, x + .065, y - .196, col - .13, .392, METHOD_HIGHLIGHT, radius=.034)
            ax.text(x + .73, y, pct(delta), color=ROSE if delta > 0 else INK if high else TEXT2,
                    fontsize=11.1, weight="bold" if high else "normal", va="center", ha="right")
            marks = np.linspace(x + .86, x + col - .16, len(a))
            ax.hlines(y, marks[0] - .05, marks[-1] + .05, color=SLATE if high else RULE, lw=.75)
            for mask, marker, offset, color in ((b < a, "v", -.068, TEAL), (b > a, "^", .068, ROSE),
                                                (b == a, "_", 0, SLATE)):
                if mask.any():
                    ax.plot(marks[mask], np.full(mask.sum(), y + offset), marker, ms=5.6,
                            mew=1.2 if marker == "_" else 0, color=color)
    footer(fig, "Each method timed both sizes in ten pairs of fresh processes. Marks show direction only, in repeat order.\n"
                "Blue cells: mean time changed by at least 1.5× the 3.125% change in work, in either direction.\n"
                "The change in work is a comparison point, not a prediction of the change in time.\n" + TIMING_NOTE)
    return fig


def methods_hero():
    full = load("tools")["full"]
    fig = plate("Same kernel, different reported times",
                "Seven timing methods on MI355X · time per kernel in µs", 3.78, foot=1)
    width = W - 2 * ML
    ax = blank(fig, ML, 0, width, 3.78)
    left = 2.14
    col = (width - left) / len(METHOD_KERNELS)
    accent = "#205aa2"

    # One accent draws the eye to the largest spread; no color scale to decode.
    box(ax, left + 0.035, 0.10, col - 0.07, 3.59, "#eef4fb", radius=0.07)
    ax.text(0, 3.06, "Longest time\nabove shortest", fontsize=10.6, color=TEXT2, va="center", linespacing=1.2)
    ax.text(0, 2.52, "Timing method", fontsize=10.6, weight="bold", va="center")
    ax.hlines(2.31, 0, width, color=RULE, linewidth=0.8)
    for i, (method, label, mono, _) in enumerate(METHODS):
        y = 2.14 - i * 0.325
        ax.text(0, y, "Graph + rotating copies" if method == "graph" else label,
                fontsize=9.6 if mono else 10.6, family=MONO if mono else SANS, va="center")
        if i < len(METHODS) - 1:
            ax.hlines(y - 0.163, 0, width, color=GRID, linewidth=0.6)

    for j, (kernel, name) in enumerate(METHOD_KERNELS):
        x = left + (j + 0.5) * col
        values = [full[kernel][method]["us"] for method, *_ in METHODS]
        lo, hi = min(values), max(values)
        spread = 100 * (hi / lo - 1)
        ax.text(x, 3.06, f"{spread:.0f}%", ha="center", va="center",
                fontsize=32 if j == 0 else 25, weight="bold", color=accent if j == 0 else INK)
        ax.text(x, 2.52, name, ha="center", va="center", fontsize=11, weight="bold")
        for i, value in enumerate(values):
            focal_endpoint = j == 0 and value in (lo, hi)
            ax.text(x, 2.14 - i * 0.325, f"{value:.2f}", ha="center", va="center",
                    fontsize=11.2, weight="bold" if focal_endpoint else "normal",
                    color=accent if focal_endpoint else TEXT2)

    footer(fig, "Each time is the mean of three runs, each in a fresh process.")
    return fig


def methods_hero_grouped(model=None, source="naive"):
    full = load(source)["full"]
    kernels = [(key, name) for key, name in METHOD_KERNELS if key != "skinny64"]
    title = "Same kernel, different reported times"
    if model:
        if model == "direct":
            key = "glm5_direct"
            added = load("glm5_direct_fig1_dec11/tools")["full"][key]
            note = "\nGLM-5: direct FlyDSL dispatch, BF16 64×4096×2048. Its runs use newer firmware."
        elif model == "wrapper":
            key = MODEL_KERNEL
            added = load_model_run("tools")["full"][key]
            note = "\nThe GLM-5 loop timings include the FlyDSL host launcher. Its runs use updated firmware."
        else:
            raise ValueError(f"Unknown GLM-5 launch path: {model}")
        if any(added.get(method, {}).get("runs") != 3 or not (0 < added[method]["us"] < np.inf)
               for method, *_ in METHODS):
            raise ValueError(f"{key} needs three valid runs of every timing method")
        full = {**full, key: added}
        kernels.insert(-1, (key, "GLM-5 GEMM"))
    height, width = 4.23, W - 2 * ML
    fig = plate(title, "Seven timing methods on MI355X · time per kernel in µs", height, foot=3)
    ax = blank(fig, ML, 0, width, height)
    left = 2.14
    col = (width - left) / len(kernels)
    rows = (2.43, 2.105, 1.78, 1.325, 1.0, 0.675, 0.35)
    accent = ACCENT
    highlight_min_ratio = 1.20

    focus = max(range(len(kernels)), key=lambda j: full[kernels[j][0]]["_spread_pct"])
    box(ax, left + focus * col + 0.035, 0.165, col - 0.07, 3.99, "#f1f6fc", radius=0.07, z=0)
    ax.text(0, 3.57, "Relative timing\nspread", fontsize=11.2, color=TEXT2, va="center", linespacing=1.2)
    ax.text(0, 3.03, "Timing method", fontsize=10.6, weight="bold", va="center")
    ax.hlines(2.82, 0, width, color=RULE, linewidth=0.8)
    ax.text(0, 2.67, "Triton timing helpers", fontsize=10.2, weight="semibold", color=MUTED, va="center")

    for i, ((method, label, mono, _), y) in enumerate(zip(METHODS, rows)):
        if method == "graph":
            label = "Graph + rotating copies"
        ax.text(0.13 if mono else 0, y, label, fontsize=9.6 if mono else 10.6,
                family=MONO if mono else SANS, va="center")
        if i < len(rows) - 1:
            divider = method == "proton"
            ax.hlines((y + rows[i + 1]) / 2, 0, width, color=RULE if divider else GRID,
                      linewidth=0.8 if divider else 0.6)

    for j, (kernel, name) in enumerate(kernels):
        x = left + (j + 0.5) * col
        times = [full[kernel][method]["us"] for method, *_ in METHODS]
        minimum = min(times)
        spread = 100 * (max(times) / minimum - 1)
        ax.text(x, 3.57, f"{spread:,.0f}%", ha="center", va="center", fontsize=29 if j == focus else 25,
                weight="bold", color=accent if j == focus else INK)
        ax.text(x, 3.03, name, ha="center", va="center", fontsize=11, weight="bold")
        for y, t in zip(rows, times):
            highlighted = t >= highlight_min_ratio * minimum
            if highlighted:
                half = (col - 0.19) / 2
                box(ax, x - half, y - 0.126, 2 * half, 0.252, "#d5e5f7", radius=0.035)
            ax.text(x, y, f"{t:.2f}", ha="center", va="center", fontsize=11.2,
                    weight="bold" if highlighted else "normal", color=INK if highlighted else TEXT2)

    runs = ("Each time is the mean of three runs, each in a fresh process after 60 s idle, with no warm-up\n"
            "except the reference's own: 25 s discarded, then 5 s measured." if source == "naive" else
            "Each time is the mean of three runs, each in a fresh process.")
    footer(fig, "Spread = (maximum − minimum) ÷ minimum. Bold blue cells: at least 20% above the minimum.\n"
                + runs + (note if model else ""))
    return fig


def methods():
    full = load("tools")["full"]
    fig = plate("Seven timing methods: within 6% on one kernel,\n6.6 times apart on another",
                "Time per kernel that seven methods report for the same four kernels on MI355X, in µs.\n"
                "Spread: how far the longest reported time is above the shortest.", 4.38)
    left, pw, gap, top, ph = 2.5, 1.44, 0.15, 0.8, 3.5
    for j, (kernel, name) in enumerate(METHOD_KERNELS):
        ax = axes(fig, left + j * (pw + gap), top, pw, ph, ylim=(8.05, -0.6))
        us = [full[kernel][m]["us"] for m, *_ in METHODS]
        hi = max(us)
        ax.set_xlim(0, hi * 1.52)
        for (m, label, mono, y), v in zip(METHODS, us):
            pair = m in ("dobench", "cudagraph")        # the two functions of the opening
            ax.barh(y, v, height=0.64, color=BLUE if pair else BLUE_M, zorder=2,
                    edgecolor=INK if m == "graph" else "none", linewidth=1.3 if m == "graph" else 0)
            ax.text(v + hi * 0.045, y, f"{v:.1f}" if v >= 100 else f"{v:.2f}", va="center", fontsize=T_SMALL + 0.3,
                    weight="bold" if pair else "normal", color=INK if pair or m == "graph" else TEXT2)
        ax.set(xticks=[], yticks=[])
        clean(ax, keep=("left",))
        ax.spines["left"].set_color(INK)
        ax.text(0, 1.142, name, transform=ax.transAxes, fontsize=11.2, weight="bold", va="bottom")
        ax.text(0, 1.04, "Spread", transform=ax.transAxes, fontsize=T_SMALL + 0.4, color=TEXT2, va="bottom")
        ax.text(0.37, 1.04, f"{full[kernel]['_spread_pct']:.0f}%", transform=ax.transAxes, fontsize=11.4,
                weight="bold", color=INK, va="bottom")
        if j == 0:
            for m, label, mono, y in METHODS:
                ax.text(-0.09, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=9.4 if mono else T_BODY, family=MONO if mono else SANS, linespacing=1.25)
    footer(fig, "Each value is the mean of three fresh processes, one method per process. Bars start at zero; each panel "
                "has its own scale.\nDark bars: Triton's two timing functions, the pair of the opening. Outlined: our "
                "reference.")
    return fig


# --- Figure: a plain loop against graph replay ----------------------------------------------
def timeline():
    d = cached("timeline")
    fig = plate("In a plain loop the GPU waits for the host. In a graph it doesn't.",
                "System-trace excerpts of a 1 MiB read on MI355X. Both panels show the same 180 µs.", 4.05, foot=3)
    host_c, lane_h = "#aab4c2", 0.36
    arrow = dict(arrowstyle="-|>", color=SLATE, lw=0.8, mutation_scale=7, shrinkA=0, shrinkB=0)
    specs = ((0.34, 1.12, (-0.62, 1.62), f"A  Plain loop: one host call per kernel ({len(d['loop'])} kernels shown)"),
             (2.0, 1.41, (-1.2, 1.62),
              f"B  Graph replay: one host call per 16 kernels ({sum(len(g[2]) for g in d['graphs'])} kernels shown)"))
    for i, (top, height, ylim, title) in enumerate(specs):
        ax = axes(fig, 1.22, top, W - 1.22 - ML, height, xlim=(0, 180), ylim=ylim)
        ax.set_title(title, loc="left", fontsize=11.8, weight="bold", pad=8)
        ax.set(yticks=[1, 0], yticklabels=["Host calls", "GPU kernels"], xticks=np.arange(0, 181, 30))
        clean(ax, grid="x")
        ax.tick_params(axis="y", pad=8)
        ax.axhspan(-lane_h / 2, lane_h / 2, color=FILL, zorder=0.5)
        if i == 0:
            ax.set_xticklabels([])
            kernels = [(ks, ke) for _, _, ks, ke in d["loop"]]
            for s, e, ks, ke in d["loop"]:
                ax.broken_barh([(s, e - s)], (1 - lane_h / 2, lane_h), color=host_c, zorder=2)
                ax.broken_barh([(ks, ke - ks)], (-lane_h / 2, lane_h), color=BLUE, zorder=2)
                ax.annotate("", (ks, lane_h / 2 + 0.05), (e, 1 - lane_h / 2 - 0.05), arrowprops=arrow)
            for (_, e0), (s1, _) in zip(kernels[:-1], kernels[1:]):
                ax.text((e0 + s1) / 2, 0, "idle", ha="center", va="center", fontsize=7.8, color=TEXT2, style="italic")
        else:
            for n, (s, e, kernels) in enumerate(d["graphs"]):
                ax.broken_barh([(s, e - s)], (1 - lane_h / 2, lane_h), color=host_c, zorder=2)
                for ks, ke in kernels:
                    ax.broken_barh([(ks, ke - ks)], (-lane_h / 2, lane_h), color=BLUE, edgecolor=BG, linewidth=0.5,
                                   zorder=2)
                ax.annotate("", (kernels[0][0], lane_h / 2 + 0.05), (e, 1 - lane_h / 2 - 0.05), arrowprops=arrow)
                x0, x1 = kernels[0][0], kernels[-1][1]
                ax.plot([x0, x0, x1, x1], [-0.32, -0.44, -0.44, -0.32], color=TEXT2, lw=0.9)
                ax.text((x0 + x1) / 2, -0.56, "16 kernels, back to back", ha="center", va="top", fontsize=T_SMALL,
                        color=TEXT2)
                if n == 1:
                    ax.text(e + 2.5, 1, "queued behind the first graph", va="center", fontsize=T_SMALL - 0.4,
                            color=TEXT2)
            ax.set_xlabel("Time since the first host call shown (µs)", labelpad=6, fontsize=T_SMALL + 0.4)
    footer(fig, "Arrows link each host call to the first kernel it launches; grey space in the GPU lane is idle time.\n"
                "Tracing lengthens the host calls, the back-to-back kernels and the gap between the two graphs, so "
                "read the pattern\nhere and take times from untraced runs.")
    return fig


def timeline_review():
    """Compare equal GPU dispatch counts, not the enclosing event pairs."""
    with (HERE / "timeline_bf16.csv").open() as f:
        rows = list(csv.DictReader(f))
    width = 750
    left = 1.24
    span = W - ML - left
    reads = sum(1 for r in rows if r["loop"] == "read" and r["lane"] == "gpu" and r["loop_elapsed_ns"])
    fig = plate("Kernel launch overhead can leave the GPU idle", None, 6.03, foot=2)
    panels = [
        ("read", "A   Eager  ·  1 MiB read", "Hatched gaps account for {wait:.0f} µs."),
        ("graph", "B   Graph  ·  1 MiB read", "No gaps within the first replay."),
        ("gemm", "C   Eager  ·  Power-bound BF16 GEMM", "The host keeps up without a graph."),
    ]
    for i, (name, title, message) in enumerate(panels):
        trace = [r for r in rows if r["loop"] == name]
        zero = min(int(r["start_ns"]) for r in trace if r["lane"] == "host")
        group = [(r["lane"], int(r["call"]), (int(r["start_ns"]) - zero) / 1000,
                  (int(r["end_ns"]) - zero) / 1000, bool(r["loop_elapsed_ns"])) for r in trace]

        def lane(which):
            return [(n, s, e) for kind, n, s, e, timed in group if kind == which and timed]

        host, gpu = lane("host"), lane("gpu")
        batch = len(gpu) // len(host)
        if name == "graph" and batch != reads:
            raise ValueError("One replay must contain the same number of reads as the eager group")
        focus = gpu[:reads] if name == "graph" else gpu
        gaps = [s - e for (_, _, e), (_, s, _) in zip(focus, focus[1:])]
        if name != "read" and any(gaps):
            raise ValueError(f"Unexpected gaps in {name}; revisit Figure 2 annotations")
        ax = axes(fig, left, 0.35 + i * 1.86, span, 1.38, xlim=(0, width), ylim=(-1.54, 1.95))
        ax.set(yticks=[1.5, 0], yticklabels=["Host calls", "GPU"], xticks=np.arange(0, width + 1, 150))
        clean(ax, grid="x", keep=("bottom",) if i == 2 else ())
        ax.tick_params(axis="y", pad=9)
        ax.tick_params(labelbottom=i == 2)
        panel_title(ax, title)
        ax.annotate(message.format(wait=sum(gaps)), (1, 1), xycoords="axes fraction",
                    xytext=(0, 9), textcoords="offset points",
                    ha="right", fontsize=T_SMALL, color=TEXT2)
        for kind, n, s, e, timed in group:
            if s >= width:
                continue
            y = 1.5 if kind == "host" else 0
            color = (SLATE if y else BLUE) if timed else RULE
            if name == "graph" and kind == "gpu" and timed and n > 1:
                color = BLUE_M
            ax.add_patch(Rectangle((s, y - 0.32), e - s, 0.64, color=color, lw=0, zorder=2))
        for (_, _, end), gap in zip(focus, gaps):
            if gap > 0:
                ax.add_patch(Rectangle((end, -0.32), gap, 0.64, facecolor=ROSE_L,
                                       edgecolor=ROSE, lw=0, hatch="///", zorder=2))
        for n, s, e in host:
            first, last = gpu[(n - 1) * batch][1], gpu[n * batch - 1][2]
            if name == "read":
                ax.annotate("", (first, 0.33), (e, 1.17), arrowprops=dict(
                    arrowstyle="-|>", color=SLATE, lw=0.7, mutation_scale=6, shrinkA=0, shrinkB=0))
                continue
            # Stagger the elbows so later submissions travel above earlier ones.
            x = (s + e) / 2
            y = 0.51 + 0.16 * (n - 1)
            ax.plot([x, x, first], [1.18, y, y], color=SLATE, lw=1, solid_capstyle="butt")
            ax.annotate("", (first, 0.32), (first, y + 0.01), arrowprops=dict(
                arrowstyle="-|>", color=SLATE, lw=1, mutation_scale=7, shrinkA=0, shrinkB=0))
            if name == "graph":
                ax.text(x, 1.5, str(n), color=BG, ha="center", va="center", fontsize=T_SMALL)
            else:
                ax.vlines(first, -0.32, 0.32, color=BLUE_M, lw=1, zorder=3)
            label = "Replay" if name == "graph" else "GEMM"
            ax.text((first + last) / 2, 0, f"{label} {n}", ha="center", va="center",
                    color=INK if name == "graph" and n > 1 else BG, weight="bold", fontsize=T_SMALL)
        if name == "gemm":
            for _, boundary, _ in gpu[1:]:
                ax.annotate("No gap", (boundary, -0.32), (boundary, -0.95), ha="center", va="top",
                            color=TEAL, weight="bold", fontsize=T_SMALL,
                            arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.2, shrinkB=0))
            continue
        start, stop = focus[0][1], focus[-1][2]
        ax.add_patch(Rectangle((start, -1.17), stop - start, 0.85, color=BLUE_L, lw=0, zorder=0.5))
        ax.plot([start, start, stop, stop], [-0.32, -1.17, -1.17, -0.32], color=ACCENT, lw=1.2)
        ax.text((start + stop) / 2, -0.76, f"{reads} reads: {stop - start:.0f} µs",
                ha="center", va="center", color=ACCENT, weight="bold", fontsize=10)
        if name == "graph":
            ax.text(stop + 10, -0.76, "The host queues replays 2–4 before replay 1 ends.",
                    va="center", color=TEXT2, fontsize=T_SMALL)
    ax.set_xlabel("Time since the first host launch began (µs)", labelpad=6)
    footer(fig, "MI355X  •  Arrows link host calls to GPU work. Hatching shows waits. Light gray shows later work.\n"
                "Brackets use kernel timestamps, not event pairs. Tracing changes the timings.")
    return fig


# --- Figure: cache state pushes the time either way -------------------------------------------
def cache_state():
    warm, bench, flip = load("warm"), load("dobench")["skinny64"]["full"], load("cgflip")["m512"]["full"]
    reuse = [warm[k][k]["one_set"]["us_vs_base_pct"] for k in ("read64", "gemm_lp", "gemm_pb")]
    flush = [bench[k]["diff_pct"] for k in ("dobench", "dobench_readflush", "dobench_noflush")]
    cg_rot = flip["recipe_cg"]["diff_pct"]
    cg_bench = 100 * (flip["dobench_cg"]["us"] / flip["dobench_def"]["us"] - 1)
    fig = plate("The cache can push the reported time either way",
                "Change in reported time on MI355X. Reused buffers report less time; a writing flush reports more.", 5.32)
    lim, lw_ = (-14.5, 27), 3.05
    pw = W - lw_ - 2 * ML

    def bars(ax, ys, vals):
        for y, v in zip(ys, vals):
            color = TEAL if v < 0 else ROSE
            ax.barh(y, v, height=0.62, color=color, zorder=2)
            ax.text(v + (0.5 if v > 0 else -0.5), y, pct(v), ha="left" if v > 0 else "right", va="center",
                    fontsize=T_BODY, weight="bold", color=color)
        ax.axvline(0, color=INK, lw=1.1, zorder=3)
        ax.set_xlim(*lim)
        clean(ax, grid="x", keep=())
        ax.tick_params(axis="y", pad=lw_ * 72 - 14)
        for t in ax.get_yticklabels():
            t.set_ha("left")

    a = axes(fig, lw_ + ML, 0.3, pw, 2.72, ylim=(7.0, -1.25))
    ys = [0, 1, 2, 4.3, 5.3, 6.3]
    a.set(yticks=ys, xticks=[-10, 0, 10, 20], xticklabels=[])
    a.set_yticklabels(["64 MiB read", "GEMM below the power limit", "Power-bound GEMM",
                       "A 256 MiB write, as shipped", "Replaced by a 512 MiB read", "Removed"])
    bars(a, ys, reuse + flush)
    for y, text in ((-0.82, "One set of buffers instead of rotating copies"),
                    (3.48, "do_bench's flush before every call, skinny GEMM")):
        a.text(-lw_ / pw, y, text, transform=a.get_yaxis_transform(), fontsize=T_BODY, weight="bold", va="center")
    a.text(0, -1.4, "Baseline: graph replay over rotating copies", ha="center", va="bottom", fontsize=T_SMALL,
           color=TEXT2)

    b = axes(fig, lw_ + ML, 3.62, pw, 1.0, ylim=(1.75, -1.25))
    b.set(yticks=[0, 1], xticks=[-10, 0, 10, 20])
    b.set_yticklabels(["Timed with rotating copies", "Timed with do_bench"])
    bars(b, [0, 1], [cg_rot, cg_bench])
    b.xaxis.set_major_formatter(FuncFormatter(pct_tick))
    b.text(-lw_ / pw, -0.82, "Loads with the .cg cache modifier, 512×32768×8192 GEMM",
           transform=b.get_yaxis_transform(), fontsize=T_BODY, weight="bold", va="center")
    b.text(0, -1.4, "Baseline: default loads, same timing method", ha="center", va="bottom", fontsize=T_SMALL,
           color=TEXT2)
    handles = [Rectangle((0, 0), 1, 1, color=TEAL, label="Reports less time than the baseline"),
               Rectangle((0, 0), 1, 1, color=ROSE, label="Reports more time")]
    h = fig.get_figheight()
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=((ML - 0.04) / W, 0.86 / h), ncols=2, frameon=False,
               fontsize=T_SMALL, handlelength=1.0, handleheight=0.9, columnspacing=2.0, borderaxespad=0)
    footer(fig, "Flush rows time each call separately, as do_bench does. Every condition was measured in three fresh "
                "processes, except\nthe one-set rows, which alternate both conditions in one process.")
    return fig


def hbm_per_launch(condition):
    """Estimate GPU-wide bytes per launch from decimal GB/s and microseconds."""
    mib = condition["dram_gbps"] * condition["us"] * 1000 / 2**20
    if mib < 0.1:
        return f"{mib * 1024:.0f} KiB"
    value = f"{mib:.2f}" if mib < 1 else f"{mib:.1f}"
    return f"{value.rstrip('0').rstrip('.')} MiB"


def cache_buffer_reuse(model=False):
    run = load("figure3_repeat_dec15/gpu5" if model else "warm")
    gemm = (MODEL_KERNEL, MODEL_LABEL, "64 × 4096 × 2048 · BF16") if model else (
        "gemm_lp", "2048 × 2048 × 8192 GEMM", "256 × 256 tile · below-limit example")
    power = ("Power-bound GEMM", "4096 × 4096 × 8192 · BF16") if model else (
        "4096 × 4096 × 8192 GEMM", "256 × 256 tile · power-bound")
    tracks = [(1.59, "read64", "64 MiB read", ""), (1.04, *gemm), (0.49, "gemm_pb", *power)]
    if model:
        tracks.insert(0, (2.14, "read1m", "1 MiB read", ""))
    warm = {key: run[key][key] for _, key, _, _ in tracks if key in run}
    if model:
        # The same GPU, harness and protocol as the other rows, with BF16 tensors.
        warm["gemm_pb"] = load("figure3_bf16_dec15/gpu5")["gemm_pb_bf16"]["gemm_pb_bf16"]
    changes = {key: warm[key]["one_set"]["us_vs_base_pct"] for _, key, _, _ in tracks}
    height, width = tracks[0][0] + 0.64, W - 2 * ML
    fig = plate("Reusing buffers can hide almost all HBM traffic" if model else
                "Reusing buffers shortens these kernel timings",
                "MI355X · Rotating copies → one reused buffer set. Both runs use graph replay." if model else
                "MI355X · same graph-replay timing, with reused buffers or rotating copies.",
                height, foot=2 if model else 1)
    ax = blank(fig, ML, 0, width, height)
    left, span = (3.81, 2.10) if model else (2.87, 2.57)
    largest = max(11.0, max(abs(value) for value in changes.values()))

    def label(x, y, text, fontsize=11, weight="normal", color=INK, ha="left"):
        ax.text(x, y, text, fontsize=fontsize, weight=weight, color=color, ha=ha, va="center")

    top = height - 0.15
    label(0, top, "Kernel", fontsize=T_SMALL, color=MUTED)
    if model:
        label(3.56, top, "Time (µs)", fontsize=T_SMALL, color=MUTED, ha="right")
        label(left, top, "Time saved", fontsize=T_SMALL, color=MUTED)
        label(width, top, "Est. HBM traffic per launch", fontsize=T_SMALL, color=MUTED, ha="right")
    else:
        label(left, top, "Change with reused buffers", fontsize=T_SMALL, color=MUTED)
        label(6.92, top, "Rotating (µs)", fontsize=T_SMALL, color=MUTED, ha="right")
        label(width, top, "Reused (µs)", fontsize=T_SMALL, color=MUTED, ha="right")
    ax.hlines(top - 0.15, 0, width, color=RULE, linewidth=0.8)
    ax.vlines(left, 0.21, top - 0.29, color=RULE, linewidth=0.8)

    for y, key, name, detail in tracks:
        change = changes[key]
        length = abs(change) / largest * span
        label(0, y + 0.08 if detail else y, name, weight="semibold")
        if detail:
            label(0, y - 0.14, detail, fontsize=9.5, color=MUTED)
        ax.add_patch(Rectangle((left, y - 0.125), length, 0.25,
                               facecolor=ACCENT if change <= 0 else ROSE, edgecolor="none"))
        inside = length >= 0.67
        label(left + length + (-0.10 if inside else 0.10), y, pct(-change, plus=False) if model else pct(change),
              weight="bold", color=BG if inside else INK, ha="right" if inside else "left")
        rotating, reused = (warm[key][cond] for cond in ("rotating", "one_set"))
        if model:
            places = 3 if rotating["us"] < 10 else 2
            times = f"{rotating['us']:.{places}f} → {reused['us']:.{places}f}"
            label(3.56, y, times, color=TEXT2, ha="right")
            traffic = f"{hbm_per_launch(rotating)} → {hbm_per_launch(reused)}"
            label(width, y, traffic, fontsize=T_BODY, color=TEXT2, ha="right")
        else:
            places = 2 if key == "read64" else 1
            label(6.92, y, f"{rotating['us']:.{places}f}", color=TEXT2, ha="right")
            label(width, y, f"{reused['us']:.{places}f}", color=TEXT2, ha="right")

    footer(fig, "HBM traffic estimated from GPU-wide firmware metrics sampled at 1 ms intervals. Includes reads and writes.\n"
                "For both GEMMs, the traffic left with reused buffers is the output being written back; the inputs come from cache."
           if model else "Bars show the size of the change: − means less time, + means more. No per-call flush in either run.")
    return fig


# --- Figure: time against clock -----------------------------------------------------------------
def _curve_axes(fig):
    ax = axes(fig, 1.02, 0.12, W - 1.02 - ML - 0.1, 3.3, xlim=(1000, 2300), ylim=(100, 310))
    ax.set(xticks=[1000, 1200, 1400, 1600, 1800, 2000, 2200], yticks=[100, 150, 200, 250, 300])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_xlabel("Clock the kernel reached (MHz, slowest compute die)", labelpad=7, fontsize=T_SMALL + 0.4)
    ax.set_ylabel("Time per kernel (µs)", labelpad=8, fontsize=T_SMALL + 0.4)
    clean(ax, grid="y")
    ax.tick_params(axis="y", labelsize=T_SMALL)
    return ax


def _hyperbola(ax, cycles):
    clk = np.linspace(1040, 2270, 200)
    ax.plot(clk, cycles / clk, color=RULE, lw=5.5, solid_capstyle="round", zorder=1)
    ax.text(1110, cycles / 1110 + 12, f"Equal work: {round(cycles, -2):,.0f} cycles ÷ clock", fontsize=T_SMALL,
            color=TEXT2, va="bottom")


LABEL = dict(fontsize=T_BODY, weight="bold")
NOTE = dict(fontsize=T_SMALL, color=TEXT2, linespacing=1.32, va="top")


def clock_inputs():
    """The same GEMM on three inputs, at the default clock and under two caps (strip run, newer firmware)."""
    runs = load("strip")["runs"]
    names = (("gemm_pb", "o", SLATE), ("gemm_pb_relu", "s", TEAL), ("gemm_pb_binary", "^", TEAL))
    free, capped = runs["strip_free"]["res"], runs["strip_sclk1680"]["res"]
    cycles = free["gemm_pb"]["cycles_slowest"]
    fig = plate("Same instructions, one curve: the input picks the clock,\nand the clock sets the time",
                "One power-bound GEMM on MI355X with three kinds of input data, at the default clock and under a "
                "clock cap.", 3.95)
    ax = _curve_axes(fig)
    _hyperbola(ax, cycles)
    for key, marker, color in names:
        for run in ("strip_sclk1500", "strip_sclk1680"):
            d = runs[run]["res"][key]
            ax.scatter(d["clk_slowest_mhz"], d["us"], marker=marker, s=46, facecolors=BG, edgecolors=color,
                       linewidths=1.5, zorder=3)
        d = free[key]
        ax.scatter(d["clk_slowest_mhz"], d["us"], marker=marker, s=66, color=color, edgecolors=BG, linewidths=0.8,
                   zorder=4)
    rn, relu, binary, held = free["gemm_pb"], free["gemm_pb_relu"], free["gemm_pb_binary"], capped["gemm_pb_relu"]
    ax.text(1440, 272, "Random normal", **LABEL)
    ax.text(1440, 265, f"{rn['us']:.1f} µs at {rn['clk_slowest_mhz']:,.0f} MHz", **NOTE)
    leader(ax, (rn["clk_slowest_mhz"], rn["us"]), (1432, 274))
    ax.text(1775, 226, "After a ReLU", color=TEAL, **LABEL)
    ax.text(1775, 219, f"{relu['us']:.1f} µs at {relu['clk_slowest_mhz']:,.0f} MHz\n"
            f"{100 * (1 - relu['us'] / rn['us']):.0f}% less time for the same work", **NOTE)
    leader(ax, (relu["clk_slowest_mhz"], relu["us"]), (1768, 228))
    over = 100 * (binary["cycles_slowest"] / cycles - 1)
    ax.text(1835, 137, "0 or 1 at random", color=TEAL, **LABEL)
    ax.text(1835, 130, f"{binary['us']:.1f} µs at {binary['clk_slowest_mhz']:,.0f} MHz\n"
            f"{over:.1f}% more cycles than the curve", **NOTE)
    leader(ax, (binary["clk_slowest_mhz"], binary["us"]), (1960, 146))
    ax.text(1060, 168, "After a ReLU, under a clock cap", color=TEAL, **LABEL)
    ax.text(1060, 161, f"{held['us']:.1f} µs at {held['clk_slowest_mhz']:,.0f} MHz: the same time as\nrandom normal "
            "at the same clock", **NOTE)
    leader(ax, (held["clk_slowest_mhz"], held["us"]), (1300, 177))
    footer(fig, "Circles: random normal. Squares: the same data after a ReLU. Triangles: 0 or 1 at random. Hollow: "
                "under clock caps of 1,500 and\n1,680 MHz. Cycles are time × clock. These runs used newer firmware "
                "than the other figures, so this kernel's times are longer here.")
    return fig


def aiter_clock_comparison(variant, title, subtitle, row_heading, variant_name, baseline_heading,
                           throughput_heading, highlight, caveat, throughput_note):
    """Compare a variant with the full, uncapped random-normal AITER GEMM."""
    runs = load("strip_bf16_dec15")["runs"]
    free, capped = runs["strip_free"]["res"], runs["strip_sclk2080"]["res"]
    baseline = free["gemm_pb"]
    measured = capped[variant]
    clock = baseline["clk_slowest_mhz"]
    scaled = dict(measured, us=measured["us"] * measured["clk_slowest_mhz"] / clock, clk_slowest_mhz=clock)
    cap = runs["strip_sclk2080"]["clock_state"]["od_sclk_max_mhz"]
    notes = (
        f"{cap:,} MHz cap: {measured['us']:.1f} µs × "
        f"({measured['clk_slowest_mhz']:,.1f} MHz ÷ {clock:,.1f} MHz) ≈ {scaled['us']:.1f} µs.",
        "Scaling uses unrounded values and assumes unchanged elapsed cycles over the small clock adjustment.",
        throughput_note,
    )
    height, width = 2.26, W - 2 * ML
    fig = plate(title, subtitle, height, foot=len(notes))
    ax = blank(fig, ML, 0, width, height)
    accent = ACCENT
    bar_start, bar_width, scale_us = 2.08, 1.95, 220
    delta_col, clock_col, cycle_col = 5.02, 5.94, 7.00
    flops = 2 * 4096 * 4096 * 8192

    def bar_end(us):
        return bar_start + bar_width * us / scale_us

    def label(x, y, text, size=11, color=INK, weight="normal", ha="left"):
        ax.text(x, y, text, fontsize=size, color=color, weight=weight, ha=ha, va="center")

    for x, text, alignment in (
        (0, row_heading, "left"),
        (bar_start, "Time per kernel", "left"),
        (delta_col, f"vs. {baseline_heading.lower()}", "right"),
        (clock_col, "Clock used", "right"),
        (cycle_col, "Elapsed cycles", "right"),
        (width, throughput_heading, "right"),
    ):
        label(x, 2.10, text, size=9.6, color=MUTED, ha=alignment)

    ax.hlines(1.95, 0, width, color=RULE, linewidth=0.8)
    ax.vlines(bar_start, 0.24, 1.86, color=RULE, linewidth=0.8, zorder=0)
    ax.vlines(bar_end(baseline["us"]), 0.24, 1.64, color="#79879a", linewidth=1.0,
              linestyle=(0, (2, 2)), zorder=0)

    rows = (
        (baseline_heading, "No added cap", baseline),
        (variant_name, "No added cap", free[variant]),
        (variant_name, "Scaled to baseline clock", scaled),
    )
    for i, (y, (name, setting, data)) in enumerate(zip((1.65, 1.07, 0.49), rows)):
        delta = 100 * (data["us"] / baseline["us"] - 1)
        relative = "Baseline" if i == 0 else f"{abs(delta):.1f}% {'less' if delta < 0 else 'more'} time"
        focal = i == highlight
        fill = "#8291a3" if i == 0 else accent if focal else "#8fb4e6"
        end = bar_end(data["us"])
        label(0, y + 0.08, name, weight="semibold")
        label(0, y - 0.14, setting, size=9.5, color=MUTED)
        ax.add_patch(Rectangle((bar_start, y - 0.125), end - bar_start, 0.25, facecolor=fill, edgecolor="none"))
        label(end - 0.09, y, f"{data['us']:.1f} µs", color=BG if focal else INK, weight="bold", ha="right")
        label(delta_col, y, relative, size=11.2 if focal else 10.2,
              color=accent if focal else TEXT2, weight="bold" if focal else "normal", ha="right")
        if i == caveat[0]:
            label(delta_col, y - 0.21, caveat[1], size=9, color=MUTED, ha="right")
        label(clock_col, y, f"{data['clk_slowest_mhz']:,.0f} MHz",
              color=accent if focal and i == 1 else TEXT2,
              weight="semibold" if focal and i == 1 else "normal", ha="right")
        label(cycle_col, y, f"{data['cycles_slowest'] / 1000:.1f}k", color=TEXT2, ha="right")
        label(width, y, f"{flops / (data['us'] * 1e6):,.0f}", color=accent if focal else TEXT2,
              weight="bold" if focal else "normal", ha="right")

    footer(fig, "\n".join(notes))
    return fig


def clock_cap_comparison():
    return aiter_clock_comparison(
        "gemm_pb_relu", "A clock cap can hide a real timing difference",
        "One BF16 power-bound GEMM on MI355X. All three runs execute the same instructions.",
        "Input / setting", "Post-ReLU", "Random normal", "TFLOPS", 1, (2, "Hides the timing gap"),
        "TFLOPS uses 2MNK ÷ time; the last row uses scaled time.",
    )


def tile_padding_clock():
    """M=384: show the tuning decision, then the sweep and the uncapped fill comparison."""
    runs = load("pad_tiles_dec16/m384")["m384"]
    exact, copied, zeros = "128x256_mask", "256x256_clamp", "256x256_mask"
    # Both 128-row variants fit M. Use the same series throughout, not the faster of two runs.
    rows = [(exact, "128×256", "None"), (copied, "256×256", "Copy last row"), (zeros, "256×256", "Fill with zeros")]
    caps = (1500, 1650, 1700, 1750, 1800, 2080, None)

    def point(key, cap=None):
        row = runs["m384" if cap is None else f"m384_sclk{cap}"][key]
        return row["clk_slowest_mhz"], row["us"]

    def marker(ax, key, x, y, size):
        color = SLATE if key == exact else ACCENT
        ax.scatter(x, y, s=size, marker="o" if key == exact else "s", facecolor=BG if key == zeros else color,
                   edgecolor=color, lw=1.5 if key == zeros else .5, zorder=5)

    def label(ax, x, y, text, color=INK, weight="normal", size=T_BODY, ha="left"):
        ax.text(x, y, text, color=color, weight=weight, fontsize=size, ha=ha, va="center")

    fig = plate("A clock cap can reverse a tuning decision",
                "Gluon BF16 GEMM on MI355X · DeepSeek-V4-Flash LM head (TP = 2) · 384 × 64,640 × 4,096",
                6.13, foot=2)
    width = W - 2 * ML
    top = blank(fig, ML, 0, width, 2.01)
    for x, title in [(.22, "Tile"), (1.18, "Rows along M"), (3.82, "Row padding"),
                     (5.9, "1,750 MHz cap"), (7.5, "No added cap")]:
        label(top, x, 1.84, title, TEXT2, "semibold", 9.8, "center" if x > 5 else "left")
    top.hlines(1.65, 0, width, color=RULE, lw=.8)
    for (key, tile, fill), y in zip(rows, (1.39, .96, .53)):
        marker(top, key, .056, y, 36)
        label(top, .22, y, tile, weight="semibold")
        label(top, 3.82, y, fill)
        # One unit spans 128 rows. Keep the outer tile boundary intact across the padding.
        step, unit = (1 if key == exact else 2), .6
        for start in range(0, 3, step):
            x = 1.18 + start * unit
            real = min(step, 3 - start)
            top.add_patch(Rectangle((x, y - .12), real * unit, .24, color=BLUE_L))
            if real < step:
                top.add_patch(Rectangle((x + unit, y - .12), unit, .24, facecolor=BLUE_L if key == copied else BG,
                                        hatch="////" if key == copied else None, edgecolor=BLUE_M, lw=.5))
                top.vlines(x + unit, y - .12, y + .12, color=ACCENT, lw=.75, linestyle=(0, (2, 1)))
                label(top, x + 1.5 * unit, y, "Copy" if key == copied else "0",
                      ACCENT, "bold", 9.4 if key == copied else 10.5, "center")
            top.add_patch(Rectangle((x, y - .12), step * unit, .24, fill=False, edgecolor=ACCENT, lw=1))
            label(top, x + real * unit / 2, y, str(real * 128), ACCENT, "semibold", T_SMALL, "center")
        for cap, x in [(1750, 5.9), (None, 7.5)]:
            mhz, us = point(key, cap)
            fastest = us == min(point(k, cap)[1] for k, _, _ in rows)
            if fastest:
                box(top, x - .65, y - .19, 1.30, .38, ACCENT, .04)
            label(top, x, y + .065, f"{us:.1f} µs", BG if fastest else TEXT2, "bold" if fastest else "normal", 11.3,
                  "center")
            label(top, x, y - .105, f"at {mhz:,.0f} MHz", BG if fastest else MUTED, size=8.6, ha="center")
    label(top, 0, .10, "Both 256×256 configurations compute 512 rows. The last 128 rows hold copies or zeros.",
          TEXT2, size=10.2)

    heads = blank(fig, ML, 2.22, width, .54)
    label(heads, 0, .36, "A.  The larger tile gains more as clocks rise", weight="bold", size=11.4)
    label(heads, 4.65, .36, "B.  Zero padding puts it ahead", weight="bold", size=11.6)
    label(heads, 0, .09, "Time per kernel (µs) · Lower is better", TEXT2, size=9.8)
    label(heads, 4.65, .09, "Time per kernel (µs) · No added cap, enlarged", TEXT2, size=9.8)
    a = axes(fig, .91, 2.96, 3.73, 2.50, xlim=(1170, 1820), ylim=(180, 260))
    b = axes(fig, 5.48, 2.96, 3.05, 2.50, xlim=(1540, 1820), ylim=(186, 202))
    clocks = [point(k)[0] for k in (copied, zeros, exact)]
    for ax, xt, yt in [(a, [1200, 1400, 1600, 1800], [180, 200, 220, 240, 260]), (b, clocks, [188, 192, 196, 200])]:
        clean(ax, grid="y", keep=("left", "bottom"))
        ax.set_xticks(xt, [f"{v:,.0f}" for v in xt])
        ax.set_yticks(yt)
        ax.set_xlabel("Achieved clock (MHz)", labelpad=8)
    a.add_patch(Rectangle((1540, 186), 280, 16, facecolor=FILL, edgecolor=RULE, lw=1, zorder=0))
    for key, color in [(exact, SLATE), (zeros, ACCENT)]:
        # The two highest caps did not bind. Sort each cluster by achieved clock, not cap.
        low = sorted(point(key, cap) for cap in caps[:4])
        high = sorted(point(key, cap) for cap in caps[4:])
        for cluster in (low, high):
            a.plot(*zip(*cluster), lw=1.9, color=color)
        a.plot(*zip(low[-1], high[0]), lw=1.5, ls=(0, (3, 3)), color=color)
        for x, y in low + high:
            marker(a, key, x, y, 23)
    px, py = point(exact, 1750)
    qx, qy = point(zeros, 1750)
    a.plot([px, qx], [py, qy], lw=1.1, color=SLATE, ls=(0, (2, 2)), zorder=1)
    a.plot([qx + 7, 1475, 1490], [(py + qy) / 2, 229, 229], lw=.85, color=SLATE)
    label(a, 1500, 233, "1,750 MHz cap", INK, "semibold", T_SMALL)
    label(a, 1500, 226.5, "Both near 1,400 MHz", TEXT2, size=9.4)
    label(a, 1430, 246, "256×256 · Zeros", ACCENT, "semibold", 10.2)
    leader(a, point(zeros, 1650), (1440, 243), ACCENT)
    label(a, 1200, 194, "128×256\nFits M exactly", SLATE, "semibold", 10.1)
    leader(a, point(exact, 1650), (1270, 201), SLATE)
    label(a, 1676, 216, "Detail in B", TEXT2, "normal", T_SMALL, "center")
    leader(a, (1676, 201), (1676, 209))

    for key, name, tx, ty, align in [(copied, "Copy last row", 1597, 199.2, "left"),
                                     (exact, "128×256", 1803, 194.8, "right"), (zeros, "Zeros", 1663, 190.1, "right")]:
        x, y = point(key)
        b.vlines(x, 186, y, color=RULE, lw=1, linestyle=(0, (2, 2)))
        marker(b, key, x, y, 55)
        label(b, tx, ty, name, SLATE if key == exact else ACCENT, "semibold", 10.1, align)
        label(b, tx, ty - 1.15, f"{y:.1f} µs", TEXT2, size=9.8, ha=align)
    b.annotate("", point(zeros), point(copied),
               arrowprops=dict(arrowstyle="-|>", lw=1.7, shrinkA=6, shrinkB=6, color=ACCENT))
    label(b, 1684, 197.8, f"{point(zeros)[0] - point(copied)[0]:+.0f} MHz", ACCENT, "bold")
    label(b, 1684, 196.65, f"{100 * (1 - point(zeros)[1] / point(copied)[1]):.1f}% less time", ACCENT, "bold")
    footer(fig, "Table: time per kernel and the slowest die's achieved clock. A cap is a ceiling: under 1,750 MHz both tiles "
                "ran near 1,400 MHz.\nA: Dashed lines bridge unmeasured clocks. B: The arrow compares two padding methods "
                "on the 256×256 tile.")
    return fig


def lds_clock_comparison():
    """Pair each stripped loop with its own full kernel under the same clock policy."""
    data = json.loads((HERE / "revised-a-figure-1/timing_lds_bf16.json").read_text())
    width, height = W - 2 * ML, 5.94
    fig = plate("When a clock cap makes a comparison fairer",
                "Gluon BF16 GEMM on MI355X · 4,096 × 4,096 × 8,192 · 64 LDS reads removed from the hot loop",
                height, foot=2)
    ax = blank(fig, ML, 0, width, height)

    def label(x, y, text, color=INK, size=T_BODY, weight="normal", ha="left"):
        ax.text(x, y, text, color=color, fontsize=size, weight=weight, va="center", ha=ha)

    def arrow(start, end, y):
        ax.annotate("", (end, y), (start, y), arrowprops=dict(arrowstyle="-|>", color=ACCENT,
                                                             lw=1.45, shrinkA=0, shrinkB=0))

    # Only the hot loop's LDS-to-register transfers are removed.
    for stripped_loop, y in [(False, 5.55), (True, 5.06)]:
        label(0, y, "Stripped loop" if stripped_loop else "Full loop", weight="semibold")
        for x, w, title in [(1.34, 1.39, "Global memory"), (3.36, .73, "LDS"),
                            (5.48, 1.08, "Registers"), (7.16, 1, "MFMAs")]:
            box(ax, x, y - .155, w, .31, BLUE_L, .04)
            label(x + w / 2, y, title, ACCENT, 9.8, "semibold", "center")
        arrow(2.80, 3.29, y)
        arrow(6.62, 7.10, y)
        if stripped_loop:
            ax.hlines(y, 4.16, 5.41, color=RULE, lw=1.35, linestyle=(0, (2, 2)))
            for sign in (-1, 1):
                ax.plot([4.708, 4.862], [y + sign * .077, y - sign * .077], color=ROSE, lw=1.85)
        else:
            arrow(4.16, 5.41, y)
    label(4.785, 5.80, "LDS reads", TEXT2, 9.5, "semibold", "center")
    label(0, 4.65, "Without LDS reads, the matrix instructions reuse the same register values throughout the hot loop.",
          TEXT2, 10.3)
    label(0, 4.39, "We either leave those values uncontrolled or initialize the registers from the first tile (repeated BF16).",
          TEXT2, 10.3)

    clock, watts, elapsed, origin = 2.18, 3.55, 4.87, 6.65
    label(0, 3.98, "Register initialization", TEXT2, T_SMALL, "semibold")
    for x, name, sub in [(clock, "Clock (MHz)", "Full → stripped"), (watts, "Socket power (W)", "Full → stripped"),
                         (elapsed, "Time", "Change vs. full"), (origin, "Estimated cycles", "Change vs. full")]:
        label(x, 3.98, name, TEXT2, T_SMALL, "semibold", "center")
        label(x, 3.75, sub, MUTED, T_FOOT, "normal", "center")
    ax.hlines(3.56, 0, width, color=RULE, lw=.9)
    pairs = [("Uncontrolled", "full", "loop_no_lds"), ("Repeated BF16", "seed_full", "seed_repeat")]
    for tag, y, heading, note in [
        ("free", 3.30, "A.  No added cap", "Less time can mean more cycles"),
        ("sclk1800", 1.87, "B.  1,800 MHz cap", "Both versions take about 1.3% fewer cycles"),
    ]:
        label(0, y, heading, size=11.8, weight="bold")
        label(width, y, note, ACCENT if tag == "sclk1800" else TEXT2, 10.5, "semibold", "right")
        ax.vlines(origin, y - 1.115, y - .19, color=RULE, lw=1.1)
        for j, (name, ref, variant) in enumerate(pairs):
            base, test = data[tag][ref], data[tag][variant]
            yy = y - .41 - j * .47
            label(0, yy, name, size=10.1, weight="semibold" if not j else "normal")
            for x, key in [(clock, "clk_slowest_mhz"), (watts, "socket_w")]:
                label(x, yy, f"{base[key]:,.0f} → {test[key]:,.0f}", TEXT2, 9.9, "normal", "center")
            label(elapsed, yy, pct(test["us_vs_base_pct"], 2), TEAL, 10.2, "semibold", "center")
            v, ci = test["cycles_slowest_vs_base_pct"], test["cycles_slowest_vs_base_ci"]
            color = TEAL if v < 0 else ROSE
            scale = .24  # Inches per percentage point, shared by both panels.
            end = origin + v * scale
            ax.barh(yy, v * scale, left=origin, height=.195, color=color, linewidth=0)
            ax.errorbar(end, yy, xerr=ci * scale, fmt="none", ecolor=INK, elinewidth=1, capsize=2.6,
                        capthick=1, zorder=5)
            side = -1 if v < 0 else 1
            label(end + side * (ci * scale + .07), yy, pct(v, 2), color, 10.5, "bold", "right" if v < 0 else "left")
    ax.hlines(2.115, 0, width, color=GRID, lw=.95)
    box(ax, 0, .035, width, .49, BLUE_L, .04)
    label(width / 2, .28, "At a higher compute clock, a memory wait of the same duration costs more cycles.",
          ACCENT, 10.8, "bold", "center")
    footer(fig, "Estimated cycles = time × slowest die’s clock. Whiskers show paired 95% confidence intervals over four rounds.\n"
           "Each row uses a full kernel with the same register setup. Neither stripped loop computes a correct GEMM.")
    return fig


def clock_match_comparison():
    return aiter_clock_comparison(
        "gemm_pb_loop_no_global", "Match the clock to see what removing loads buys",
        "One BF16 power-bound GEMM on MI355X. The prologue and output stores stay intact.",
        "Kernel / setting", "Hot-loop loads removed", "Full kernel", "Nominal TFLOPS", 2,
        (1, "Clock gain included"),
        "Nominal TFLOPS uses 2MNK ÷ time; the stripped kernel does not produce a correct GEMM.",
    )


def clock_zeros():
    """Zeros against random normal, uncapped and under caps (fills and lock runs, the firmware of most figures)."""
    fills = load("fills")["gemm_pb"]["gemm_pb"]
    runs = load("lock")["runs"]
    cycles = fills["randn"]["cycles_slowest"]
    fig = plate("Zero-filled inputs don't remove any work. They raise the clock.",
                "One power-bound GEMM on MI355X with random normal and all-zero inputs, at the default clock\n"
                "and under clock caps.", 3.95)
    ax = _curve_axes(fig)
    _hyperbola(ax, cycles)
    for name in ("lock_sclk1400", "lock_sclk1670", "lock_sclk1700", "lock_sclk2000"):   # one run per cap
        for key, marker, color in (("gemm_pb", "o", SLATE), ("gemm_pb_zeros", "s", TEAL)):
            d = runs[name]["res"][key]
            ax.scatter(d["clk_slowest_mhz"], d["us"], marker=marker, s=44, facecolors=BG, edgecolors=color,
                       linewidths=1.4, zorder=3)
    rn, zeros = fills["randn"], fills["zeros"]
    ax.scatter(rn["clk_slowest_mhz"], rn["us"], marker="o", s=66, color=SLATE, edgecolors=BG, linewidths=0.8, zorder=4)
    ax.scatter(zeros["clk_slowest_mhz"], zeros["us"], marker="s", s=62, color=TEAL, edgecolors=BG, linewidths=0.8,
               zorder=4)
    ax.text(1660, 252, "Random normal", **LABEL)
    ax.text(1660, 245, f"{rn['us']:.1f} µs at {rn['clk_slowest_mhz']:,.0f} MHz", **NOTE)
    leader(ax, (rn["clk_slowest_mhz"], rn["us"]), (1652, 254))
    over = 100 * (zeros["cycles_slowest"] / cycles - 1)
    ax.text(1930, 199, "Zeros", color=TEAL, **LABEL)
    ax.text(1930, 192, f"{zeros['us']:.1f} µs at {zeros['clk_slowest_mhz']:,.0f} MHz\n"
            f"{100 * (1 - zeros['us'] / rn['us']):.0f}% less time, with {over:.1f}% more cycles", **NOTE)
    leader(ax, (zeros["clk_slowest_mhz"], zeros["us"]), (2140, 170))
    cap = runs["lock_sclk1400"]["res"]["gemm_pb_zeros"]
    ax.text(1060, 168, "Under clock caps (hollow markers)", **LABEL)
    ax.text(1060, 161, "both inputs stay on the curve: where they reach\nthe same clock, they report the same time",
            **NOTE)
    leader(ax, (cap["clk_slowest_mhz"], cap["us"]), (1268, 177))
    footer(fig, "Circles: random normal. Squares: zeros. Hollow: one run under each cap of 1,400, 1,670, 1,700 and "
                "2,000 MHz.\nCycles are time × clock.")
    return fig


# --- Figure: a stripped kernel at its own clock and at the real kernel's ---------------------------
def stripped():
    res = load("strip")
    free = res["runs"]["strip_free"]["res"]
    matched = {(m["cond"], m["label"]): m for m in res["matched"]}
    fill, full = free["v9_full_fill"], free["v9_full"]
    rand, rand_m = free["v9_no_global_rand"], matched[("v9_no_global_rand", "sclk1680")]
    stale_m = matched[("v9_no_global", "sclk1680")]
    # With stale operands the default-clock time depends on what ran before. Per-block means of the four measured
    # rounds in strip/strip_free_replays.npz (raw data, not tracked): 155.3 µs after the post-ReLU GEMM, 181.0 after
    # the random-operand kernel, 190.5 after the random-normal GEMM (twice). A warm-up block after the 0-or-1 GEMM
    # gave 139.3 µs; the experiment's protocol discards warm-up blocks, so the figure leaves it out.
    stale_lo, stale_hi = 155.3, 190.5
    fig = plate("Deleting the loads seems to save 19%.\nAt the real kernel's clock it saves about 3%.",
                "A power-bound GEMM on MI355X with every load from memory deleted, against the real kernel.", 4.1)
    lw_ = 3.2
    pw = W - lw_ - 2 * ML
    ax = axes(fig, lw_ + ML, 0.1, pw, 3.5, xlim=(0, 300), ylim=(7.0, -1.15))
    own = dict(facecolor=TEAL_L, edgecolor=TEAL_M, hatch="////", linewidth=0)      # at the stripped kernel's own clock
    rows = (
        (0.0, "Real kernel, with the same fill", f"{fill['clk_slowest_mhz']:,.0f} MHz", fill["us"], None, None),
        (1.0, "Loads deleted, default clock", f"{rand['clk_slowest_mhz']:,.0f} MHz", rand["us"], own, fill["us"]),
        (2.0, "Loads deleted, real kernel's clock", f"{fill['clk_slowest_mhz']:,.0f} MHz",
         rand_m["at_ref_clock_us"], dict(color=TEAL), fill["us"]),
        (4.2, "Real kernel", f"{full['clk_slowest_mhz']:,.0f} MHz", full["us"], None, None),
        (6.2, "Loads deleted, real kernel's clock", f"{full['clk_slowest_mhz']:,.0f} MHz",
         stale_m["at_ref_clock_us"], dict(color=TEAL), full["us"]),
    )
    col = 296
    for y, name, clock, us, style, ref in rows:
        ax.barh(y, us, height=0.62, zorder=2, **(style or dict(color=SLATE)))
        ax.text(us - 5, y, f"{us:.1f} µs", va="center", ha="right", fontsize=T_BODY, weight="bold",
                color=INK if style is own else BG, zorder=4)
        if ref:
            ax.text(col, y, minus(f"{100 * (us / ref - 1):.1f}%"), va="center", ha="right", fontsize=T_BODY,
                    weight="bold", color=TEAL)
    y = 5.2     # the stale kernel at its own clock is a range
    ax.barh(y, stale_lo, height=0.62, zorder=2, **own)
    ax.barh(y, stale_hi - stale_lo, left=stale_lo, height=0.62, facecolor=BG, edgecolor=TEAL_M, linewidth=1.0,
            linestyle=(0, (3, 2)), zorder=2)
    ax.text(stale_lo - 5, y, f"{stale_lo:.1f} to {stale_hi:.1f} µs", va="center", ha="right", fontsize=T_BODY,
            weight="bold", zorder=4)
    ax.text(col, y, minus(f"-{100 * (1 - stale_lo / full['us']):.0f} to -{100 * (1 - stale_hi / full['us']):.0f}%"),
            va="center", ha="right", fontsize=T_BODY, weight="bold", color=TEAL)
    for x0, y0, y1 in ((fill["us"], -0.45, 2.45), (full["us"], 3.75, 6.65)):
        ax.plot([x0, x0], [y0, y1], color=INK, lw=0.9, ls=(0, (3, 2.5)), zorder=3)
    labels = [(r[0], r[1], r[2]) for r in rows] + [(5.2, "Loads deleted, default clock", "clock varies with the "
                                                      "kernel before")]
    for y, name, clock in labels:
        ax.text(-lw_ / pw, y - 0.14, name, transform=ax.get_yaxis_transform(), va="center", fontsize=T_BODY)
        ax.text(-lw_ / pw, y + 0.24, clock, transform=ax.get_yaxis_transform(), va="center",
                fontsize=T_SMALL - 0.4, color=TEXT2)
    for y, text in ((-0.8, "Stripped kernel fed random values"),
                    (3.4, "Stripped kernel fed whatever the last kernel left behind")):
        ax.text(-lw_ / pw, y, text, transform=ax.get_yaxis_transform(), va="center", fontsize=T_BODY, weight="bold")
    ax.text(col, -0.8, "Against the real kernel", ha="right", va="center", fontsize=T_SMALL, color=TEXT2)
    ax.set(yticks=[], xticks=[0, 50, 100, 150, 200])
    ax.set_xlabel("Time per kernel (µs)", labelpad=7, fontsize=T_SMALL + 0.4, loc="left")
    clean(ax, grid="x")
    footer(fig, "Hatched: at the stripped kernel's own clock. Solid teal: scaled to the real kernel's clock, from a run "
                "under a 1,680 MHz cap.\nDashed lines mark the real kernel's time. The dashed range depends on which "
                "kernel ran before.")
    return fig


# --- Figure: warm-up from cold -------------------------------------------------------------------
def warmup():
    d = cached("warmup")
    mid, lo, hi, mean = (np.array(d[k], dtype=float) for k in ("mid", "lo", "hi", "mean"))
    ok = ~np.isnan(mean)        # bins without a replay are skipped, not left as gaps in the line
    mid, lo, hi, mean = mid[ok], lo[ok], hi[ok], mean[ok]
    m = mi450("warmup")
    t450 = np.sqrt(np.array(m["t_lo_s"], dtype=float).clip(1e-4) * np.array(m["t_hi_s"], dtype=float))
    p450 = series(m["pct"])
    keep = ~np.isnan(p450)
    t450, p450 = t450[keep], p450[keep]
    fig = plate("Warming up has two time scales: milliseconds, then tens of seconds",
                "Power-bound GEMM started on a cold GPU. Time per kernel against the level each run settles at,\n"
                "the mean of its last minute.", 3.55, foot=3)
    left, wa, gap = 1.0, 2.25, 0.62
    wb = W - left - wa - gap - ML
    a = axes(fig, left, 0.34, wa, 2.6)
    b = axes(fig, left + wa + gap, 0.34, wb, 2.6)
    for ax, xlim, ylim, ticks, yticks in ((a, (0.0015, 0.1), (-27, 49), [0.01, 0.1], [-20, 0, 20, 40]),
                                          (b, (0.1, 900), (-5.6, 1.9), [0.1, 1, 10, 100], [-4, -2, 0])):
        mine, theirs = (mid >= xlim[0]) & (mid <= xlim[1] * 1.05), (t450 >= xlim[0]) & (t450 <= xlim[1] * 1.05)
        ax.fill_between(mid[mine], lo[mine], hi[mine], color=BLUE_L, linewidth=0, zorder=1.5)
        ax.plot(mid[mine], mean[mine], color=BLUE, lw=2.0, zorder=3)
        ax.plot(t450[theirs], p450[theirs], color=ORANGE, lw=2.0, zorder=3)
        ax.axhline(0, color=INK, lw=0.9, zorder=2)
        ax.set(xscale="log", xlim=xlim, ylim=ylim, yticks=yticks)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g} s"))
        ax.yaxis.set_major_formatter(FuncFormatter(pct_tick))
        ax.tick_params(axis="y", labelsize=T_SMALL)
        clean(ax, grid="y")
    a.set_ylabel("Time per kernel, against settled", labelpad=6, fontsize=T_SMALL + 0.4)
    panel_title(a, "A  The first 0.1 s")
    panel_title(b, "B  After 0.1 s, on a scale ten times finer")
    a.text(0.0105, 41, "MI355X", color=BLUE, weight="bold", fontsize=T_BODY, va="center")
    a.text(0.0105, 36.5, "up to 40% above,\nmean and range\nof three runs", color=BLUE, fontsize=T_SMALL, va="top",
           linespacing=1.3)
    a.text(0.0019, -5.5, "MI450", color=ORANGE, weight="bold", fontsize=T_BODY, va="center")
    a.text(0.0019, -8.6, "about 21% below\nfor 40 ms, one run", color=ORANGE, fontsize=T_SMALL, va="top",
           linespacing=1.3)
    b.axhspan(-0.25, 0.25, color="#d9dee6", zorder=1)
    b.text(820, -0.5, "within ±0.25% of the settled level", ha="right", va="top", fontsize=T_SMALL, color=TEXT2)
    for x0, x1, text, ha, x in ((0.5, 2.5, "0.5 s warm-up,\n2 s measured", "center", np.sqrt(0.5 * 2.5)),
                                (20, 25, "20 s warm-up,\n5 s measured", "left", 20)):
        b.axvspan(x0, x1, color=FILL, zorder=0.5)
        b.text(x, 1.78, text, ha=ha, va="top", fontsize=T_SMALL - 0.6, color=TEXT2, linespacing=1.25)
    b.text(5.2, -2.6, "MI355X", color=BLUE, weight="bold", fontsize=T_BODY, va="center")
    leader(b, (4.6, -0.82), (6.4, -2.25), color=BLUE)
    b.text(0.5, -4.6, "MI450", color=ORANGE, weight="bold", fontsize=T_BODY, va="center")
    b.set_xlabel("Time since the first kernel (log scale)", labelpad=6, fontsize=T_SMALL + 0.4, loc="left")
    footer(fig, "Above zero: the kernel runs for longer than it will once settled. Shaded in B: two measurement windows "
                "discussed in the text.\nMI355X: three cold runs. MI450: one 900 s run, the slowest to settle of four "
                "cold starts, on pre-release hardware\nand software.")
    return fig


def timing_panel(ax, title, x_label, xlim, xticks, ylim, yticks, *, log=False):
    panel_title(ax, title)
    ax.set(xscale="log" if log else "linear", xlim=xlim, ylim=ylim, yticks=yticks)
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(pct_tick))
    ax.tick_params(axis="y", labelsize=T_SMALL)
    ax.set_xlabel(x_label, labelpad=5, fontsize=T_SMALL + 0.4)
    ax.axhline(0, color=SLATE, lw=0.9, zorder=2)
    clean(ax, grid="y")


SKINNY = "#153660"
SKINNY_455 = "#9e4512"


def gemm_line(skinny, solid_width=1.9):
    """Use the same dash length and weight for skinny series and their legends."""
    return dict(ls="--", lw=1.15) if skinny else dict(ls="-", lw=solid_width)


def timing_legend(fig, curves):
    items = [Line2D([], [], color=c, **gemm_line(skinny, 2),
                    label=gpu + (" skinny" if skinny else " power-bound"))
             for gpu, _, c, _, skinny in curves]
    fig.legend(handles=items, loc="upper left", bbox_to_anchor=(ML/W, 1-(fig.head-.05)/fig.get_figheight()),
               ncol=4, borderaxespad=0, frameon=False, fontsize=T_BODY, columnspacing=1.6)


def timing_data():
    """Only plot measured traces. Each uses its own matched reference."""
    other = json.loads((HERE / "revised-a-figure-1/timing_mi455x_bf16.json").read_text())
    local = load("bf16_timing")
    np.testing.assert_allclose(other["edges_s"], local["edges_s"])
    return np.array(local["edges_s"]), (
        ("MI355X", local["gemm_pb"], ACCENT, ACCENT, False),
        ("MI455X", other["gemm_pb_bf16"], ORANGE, "#b65309", False),
        ("MI355X", local["glm5_m64"], SKINNY, SKINNY, True),
        ("MI455X", other["glm5_m64_bf16"], SKINNY_455, SKINNY_455, True),
    )


def timing_band(ax, x, runs, color, skinny=False):
    y = np.asanyarray(runs)
    ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=.12 if skinny else .19, lw=0, zorder=1.5)
    ax.plot(x, y.mean(0), color=color, **gemm_line(skinny), zorder=3)
    return y.mean(0)


def timing_label(ax, point, pos, text, color, **kw):
    ax.annotate(text, point, pos, color=color, weight="bold", fontsize=T_SMALL, va="center",
                arrowprops=dict(arrowstyle="-", color=color, lw=.85, shrinkA=4, shrinkB=4), **kw)


def cold_start_points(data, skinny):
    """Keep the sparse early replays distinct; group dense points only for display."""
    t = np.asarray(data["first_ms"])
    runs = np.asarray(data["first_pct"])
    if skinny:
        # The compact export aligns replay indices across starts. Bin by
        # their mean midpoint, averaging within each start before plotting.
        edges = np.geomspace(2, 10, 17)
        cut = np.searchsorted(t, edges)
        assert (np.diff(cut) > 0).all()
        groups = [slice(i, j) for i, j in zip(cut[:-1], cut[1:])]
        t = np.r_[t[:cut[0]], [t[g].mean() for g in groups]]
        runs = np.column_stack([runs[:, :cut[0]], *(runs[:, g].mean(1) for g in groups)])
    bins = np.geomspace(10, 100, len(data["tail_pct"][0]) + 1)
    return np.r_[t, np.sqrt(bins[1:] * bins[:-1])], np.column_stack((runs, data["tail_pct"]))


def warmup_review():
    edges, curves = timing_data()
    fig = plate("The skinny GEMMs start slower but settle sooner",
                "BF16 time per GEMM vs. settled time  ·  Power-bound GEMM  ·  GLM-5 skinny GEMM: below the limit",
                6.76, foot=3)
    timing_legend(fig, curves)
    width = W - 1 - ML
    a, b = axes(fig, 1, .79, width, 2.5), axes(fig, 1, 4.19, width, 2.03)
    timing_panel(a, "A  First 100 ms", "Time since start (ms, log scale)",
                 (.03, 100), [.05, .1, .2, .5, 1, 2, 5, 10, 20, 50, 100],
                 (-60, 202), [-20, 0, 40, 80, 120, 160, 200], log=True)
    timing_panel(b, "B  After 100 ms", "Time since start (s, log scale)",
                 (.1, 305), [.1, 1, 10, 100, 300], (-6.25, 1.9), [-6, -4, -2, 0], log=True)
    for gpu, d, color, label, skinny in curves:
        t, runs = cold_start_points(d, skinny)
        y = timing_band(a, t, runs, color, skinny)
        marker = "s" if skinny else "o"
        a.plot(t[0], y[0], marker, color=color, ms=5.5, zorder=4)
        a.plot(t[1:4], y[1:4], marker, color=color, ms=3.8, markerfacecolor=BG, zorder=4)
        late = np.ma.array(d["late_pct"], copy=True)
        if gpu == "MI355X" and not skinny:
            # The original r2 long-graph phase has no valid steady baseline.
            # Keep all three original short-graph starts in A (see claims.md).
            retry, = d["cold_retry"]
            idx = [r["tag"] for r in d["cold"]].index(retry["tag"])
            late[idx] = retry["late_pct"]
        elif gpu == "MI455X" and not skinny:
            # Pending a clean rerun, omit only the bin containing the
            # recorded 1.013 s stall. No interpolation or edit to the export.
            for i, run in enumerate(d["cold"]):
                for start_ms in run["fine_start_stalls_ms"]:
                    if run["tag"] == "cold_r0" and start_ms == 1013.37:
                        late[i, np.searchsorted(edges, start_ms / 1000, side="right") - 1] = np.ma.masked
        seconds = np.sqrt(edges[1:] * edges[:-1])
        settled = timing_band(b, seconds, late, color, skinny)
        if skinny:
            pos = (.11, 143 if gpu == "MI355X" else 181)
            timing_label(a, (t[0], y[0]), pos, f"{gpu} skinny   {pct(y[0], 0)} for the first four launches", label)
        elif gpu == "MI355X":
            timing_label(a, (t[0], y[0]), (.62, 96), f"{gpu} power-bound   {pct(y[0], 0)} for the first four launches", label)
            peak = 1 + y[1:].argmax()
            timing_label(a, (t[peak], y[peak]), (8, 60), "Second slowdown", label)
            idx = np.argmin(abs(seconds - 11.5))
            timing_label(b, (seconds[idx], settled[idx]), (5.4, -2.8), gpu+" power-bound", label)
        else:
            timing_label(a, (t[0], y[0]), (.034, -38), f"{gpu} power-bound   {pct(y[0])}\nFirst four launches", label)
            early = np.mean([r["pct"] for r in d["cold"]])
            a.text(96, -44, f"{gpu} power-bound   {-early:.1f}% less time over the first 40 ms", ha="right",
                   color=label, weight="bold", fontsize=T_SMALL)
            b.text(.85, -4.55, gpu+" power-bound", color=label, weight="bold")
    b.axvspan(25, 30, color=BLUE_L, zorder=0.65)
    b.axhspan(-.25, .25, color="#e5e9ef", zorder=1)
    timing_label(b, (np.sqrt(25*30), .95), (18, 1.12), "Example: warm up 25 s, measure 5 s", ACCENT, ha="right")
    b.text(275, -.62, "±0.25% of settled", ha="right", va="top", color=TEXT2, fontsize=T_SMALL)
    footer(fig, "Each marker is a four-launch replay, plotted at its midpoint. We mark the first four replays of each curve.\n"
                "We group skinny replays from 2 ms and power-bound replays from 10 ms. Lines show means and bands show ranges.\n"
                "Three starts per curve. In B, one MI455X interval uses two starts and one MI355X power-bound start is a repeat.")
    return fig


# --- Figure: the boost after a pause ----------------------------------------------------------------
def rate_change_as_time(rate_pct):
    """Convert a change in kernels per second to a change in time per kernel."""
    return 100 * (1 / (1 + np.asarray(rate_pct, dtype=float) / 100) - 1)


def pause_curves():
    d = cached("boost")
    # MI450 gain in dispatch rate over the first 20 ms: lowest and highest of the four pause conditions (host or
    # GPU pause, after 1 s or 30 s) in gfx12-gluon-tutorials mres/results/long/boost_short/summary.md.
    g = np.array([.2, .5, 1, 2, 3, 5, 7.5, 10, 15, 20])
    rate_lo = np.array([-.2, -.4, .5, 1.6, 3.4, 6.1, 9.0, 12.7, 17.5, 18.1])
    rate_hi = np.array([.4, .7, 2.7, 2.2, 3.7, 6.6, 9.9, 14.3, 18.4, 19.2])

    lo, hi = rate_change_as_time(rate_hi), rate_change_as_time(rate_lo)
    pause = mi450("pause")
    after5 = series(pause["by_pause_s"]["0.005"]["post"])
    t5 = (np.array(pause["post_t_lo_s"]) + pause["bin_s"] / 2) * 1e3
    # MI355X: the three runs in the same 1 ms bins as MI450
    t = np.concatenate([r["t"] for r in d["runs"]])
    v = np.concatenate([r["pct"] for r in d["runs"]])
    bins = [(i + 0.5, v[(t >= i) & (t < i + 1)]) for i in range(50)]
    bt = np.array([x for x, vals in bins if len(vals)])
    bmean, bmin, bmax = (np.array([f(vals) for _, vals in bins if len(vals)]) for f in (np.mean, np.min, np.max))
    return ((bt, bmean, bmin, bmax), (t5, after5),
            (np.array(d["gaps_ms"]), rate_change_as_time(d["first20"])), (g, lo, hi))


def boost():
    (bt, bmean, bmin, bmax), (t5, after5), (gaps, first20), (g, lo, hi) = pause_curves()
    fig = plate("After a 5 ms pause, MI450's kernels run for less time for 20 ms.\nMI355X's run for more.",
                "Power-bound GEMM. Time per kernel against the steady level just before the pause.", 5.6, foot=3)
    a = axes(fig, 1.0, 0.34, W - 1.0 - ML, 1.95, xlim=(0, 50), ylim=(-14, 34))
    a.axvspan(0, 20, color=FILL, zorder=0.5)
    a.fill_between(bt, bmin, bmax, color=BLUE_L, linewidth=0, zorder=1.5)
    a.plot(bt, bmean, color=BLUE, lw=2.0, zorder=3)
    a.plot(t5, after5, color=ORANGE, lw=2.0, zorder=4)
    a.axhline(0, color=INK, lw=0.9, zorder=2)
    a.set(yticks=[-10, 0, 10, 20, 30], xticks=[0, 10, 20, 30, 40, 50])
    panel_title(a, "A  The 50 ms after a 5 ms pause")
    a.text(19.6, 30.2, "First 20 ms, averaged in panel B", ha="right", va="center", fontsize=T_SMALL, color=TEXT2)
    a.text(22, 24.5, "MI355X", color=BLUE, weight="bold", fontsize=T_BODY, va="center")
    a.text(22, 20.6, "a few shorter launches, then longer kernels for about 20 ms\n(mean and range of three runs)",
           color=BLUE, fontsize=T_SMALL, va="top", linespacing=1.3)
    a.annotate("the boost", (bt[0], bmean[0]), (4.2, -11.2), fontsize=T_SMALL, color=BLUE, va="center",
               arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8, shrinkA=2, shrinkB=4))
    a.text(22, -9.8, "MI450", color=ORANGE, weight="bold", fontsize=T_BODY, va="center")
    a.text(26.2, -9.8, "about 6% less time for 20 ms (mean of four runs)", color=ORANGE, fontsize=T_SMALL,
           va="center")
    a.set_xlabel("Time since the end of the pause (ms)", labelpad=5, fontsize=T_SMALL + 0.4)

    b = axes(fig, 1.0, 3.2, W - 1.0 - ML, 1.9, xlim=(0.15, 135), ylim=(-19, 19))
    b.axvline(5, color=RULE, lw=1.0, ls=(0, (3, 2.5)), zorder=1)
    b.text(5.4, 16.2, "5 ms pause: panel A", fontsize=T_SMALL, color=TEXT2, va="center")
    b.plot(gaps[gaps <= 100], first20[gaps <= 100], "o-", color=BLUE, ms=4.8, lw=1.9, zorder=3)
    b.plot(g, (lo + hi) / 2, "-", color=ORANGE, lw=1.9, zorder=3)
    b.errorbar(g, (lo + hi) / 2, yerr=(hi - lo) / 2, fmt="none", ecolor=ORANGE, elinewidth=1.6, capsize=3.5,
               capthick=1.6, zorder=4)
    at5 = float(first20[list(gaps).index(5.0)])
    b.text(4.55, at5 + 1.2, pct(at5), ha="right", va="bottom", fontsize=T_SMALL + 0.3, weight="bold", color=BLUE)
    b.text(4.55, (lo[5] + hi[5]) / 2 - 1.4, minus("about -6%"), ha="right", va="top", fontsize=T_SMALL + 0.3,
           weight="bold", color=ORANGE)
    b.axhline(0, color=INK, lw=0.9, zorder=2)
    b.set(xscale="log", yticks=[-10, 0, 10])
    b.xaxis.set_major_locator(FixedLocator([.2, .5, 1, 2, 5, 10, 20, 50, 100]))
    b.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    b.xaxis.set_minor_locator(NullLocator())
    panel_title(b, "B  Average over the first 20 ms, by length of pause")
    b.text(40, 9.6, "MI355X", color=BLUE, weight="bold", fontsize=T_BODY, va="center")
    b.text(27, -12.2, "MI450", color=ORANGE, weight="bold", fontsize=T_BODY, va="center")
    b.text(27, -16.0, "range over four kinds of pause", color=ORANGE, fontsize=T_SMALL, va="center")
    b.set_xlabel("Length of the pause (ms, log scale)", labelpad=5, fontsize=T_SMALL + 0.4)
    for ax in (a, b):
        ax.yaxis.set_major_formatter(FuncFormatter(pct_tick))
        ax.tick_params(axis="y", labelsize=T_SMALL)
        ax.set_ylabel("Time per kernel, against before", labelpad=6, fontsize=T_SMALL + 0.4)
        clean(ax, grid="y")
    footer(fig, "Above zero: kernels run for longer than before the pause. Below zero: for less time. Panel B uses a "
                "different estimate for each\nGPU, so compare the shapes, not the decimals. MI450 bars: the range over "
                "four kinds of pause (made by the host or on the\nGPU, after 1 s or 30 s of running). MI450 is "
                "pre-release hardware and software.")
    return fig


def boost_review():
    _, curves = timing_data()
    gaps = sorted({r["gap_ms"] for _, d, *_ in curves for r in d["gap"]})
    clock_color = "#78389d"
    fig = plate("After a pause, the timing window can flip the result",
                "BF16 time per GEMM vs. before the pause  ·  Power-bound GEMM  ·  GLM-5 skinny GEMM: below the limit",
                7.26, foot=3)
    timing_legend(fig, curves)
    a = axes(fig, .94, .78, 7.13, 2.95)
    b = axes(fig, .94, 4.65, 7.13, 2.08)
    timing_panel(a, "A  After a 5 ms pause", "Time since restart (ms)",
                 (0, 50), [0, 10, 20, 30, 40, 50], (-17, 48), [-10, 0, 10, 20, 30, 40])
    timing_panel(b, "B  First 20 ms, by pause length", "Requested pause (ms)",
                 (-.55, 20.48), gaps, (-20, 20), [-20, -10, 0, 10, 20])
    clock = a.twinx()
    clock.set_ylim(1000, 2600)
    clock.set_yticks(np.arange(1000, 2601, 400))
    clock.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    clock.spines[:].set_visible(False)
    clock.tick_params(axis="y", labelcolor=clock_color, labelsize=T_SMALL, length=0, pad=6)
    a.text(1.079, 1.055, "MI355X clocks (MHz)", color=clock_color, weight="bold", ha="right", transform=a.transAxes,
           fontsize=T_SMALL)
    a.axvspan(0, 20, color=FILL, zorder=0.5)
    a.text(19.45, 43, "First 20 ms shown in B", ha="right", color=TEXT2, fontsize=9.1)
    b.axvspan(4.65, 5.35, color="#e5e9ef", zorder=.5)
    b.axvline(5, color=RULE, lw=1, ls=(0, (3, 2.5)), zorder=1)
    for gpu, d, color, label, skinny in curves:
        blue = gpu == "MI355X"
        marker = "s" if skinny else ("o" if blue else "D")
        ms = np.arange(50) + .5
        trace = timing_band(a, ms, d["probe_pct"], color, skinny)
        if gpu == "MI355X":
            runs = [r for r in d["gap"] if r["gap_ms"] == 5]
            (width,) = {r.get("clock_bin_ms", 1) for r in runs}
            clock_ms = np.arange(0, 50, width) + width / 2
            mhz = np.mean([r["probe_clock_mhz"] for r in runs], axis=0)
            clock.plot(clock_ms, mhz, color=clock_color, **gemm_line(skinny, 1.6))
            clock.text(33, 2450 if skinny else 1810, "Skinny clock" if skinny else "Power-bound clock",
                       color=clock_color, weight="bold", fontsize=T_SMALL)
        if blue and not skinny:
            a.plot(.5, trace[0], marker, color=color, ms=4.5, zorder=4)
            timing_label(a, (.5, trace[0]), (3, -13.2), f"MI355X power-bound: {pct(trace[0])} in the first ms", label)
            timing_label(a, (3.5, trace[3]), (7.2, 25), f"{pct(trace[3])} at 3–4 ms", label)
        elif not blue and not skinny:
            a.text(25, -11.5, "MI455X power-bound: faster in every 1 ms mean", color=label, weight="bold", fontsize=9.3)
        x, low, y, high = pause_stats(d["gap"])
        errors = np.array([y - low, high - y])
        b.errorbar(x[1:], y[1:], yerr=errors[:, 1:], fmt=marker, color=color, ms=4, **gemm_line(skinny),
                   elinewidth=1.2, capsize=3, zorder=3)
        b.errorbar(0, y[0], yerr=errors[:, :1], fmt=marker, ms=3.6 if blue else 7, color=color,
                   markerfacecolor=color if blue else BG, elinewidth=1.2, capsize=3, zorder=5 if blue else 4)
        at5 = y[x == 5].item()
        b.plot(5, at5, marker, color=color, ms=6, zorder=4)
        if skinny:
            timing_label(b, (5, at5), (7, -3.8 if blue else 3.6), f"{gpu} skinny at 5 ms: {pct(at5)}", label)
            continue
        timing_label(b, (5, at5), (5.8, 16 if blue else -15), f"5 ms pause in A: {pct(at5)}", label)
        b.text(15, 7 if blue else -10.4, gpu+" power-bound", weight="bold", color=label)
    timing_label(b, (0, 0), (.25, 14), "No pause\n(baseline check)", TEXT2)
    footer(fig, "A shows time in 1 ms intervals. Purple lines show the mean clock across eight MI355X dies in 2 ms intervals.\n"
                "B averages time per GEMM over the first 20 ms after restart, excluding the pause. Bands and bars show the\n"
                "timing range across six runs at 2–5 ms and three elsewhere. Each GEMM uses its own pre-pause baseline.")
    return fig


def pause_stats(runs):
    gaps = np.unique([r["gap_ms"] for r in runs])
    groups = [[r["pct"] for r in runs if r["gap_ms"] == gap] for gap in gaps]
    return gaps, *(np.array([stat(group) for group in groups]) for stat in (min, np.mean, max))


def bf16_recovery():
    """Time, firmware clock and socket power on a common 2 ms grid."""
    _, curves = timing_data()
    fig = plate("After a pause, the power-bound GEMMs run at different clocks",
                "BF16  ·  Time and clock changes relative to each kernel’s own baseline  ·  Socket power in watts",
                6.86, foot=3)
    timing_legend(fig, curves)
    rows = (("time_pct", "Time per GEMM", .89, 1.68, (-10, 39), [0, 10, 20, 30]),
            ("clock_pct", "Mean compute clock", 3.03, 1.44, (-40, 41), [-30, 0, 30]),
            ("watts", "Socket power (W)", 4.96, 1.4, (0, 1700), [0, 700, 1400]))
    for col, (gpu, kind) in enumerate((("MI355X", "cold"), ("MI355X", "gap"), ("MI455X", "gap"))):
        limit = 2500 if gpu == "MI455X" else 1400
        title = gpu + (" · Cold start" if kind == "cold" else " · 5 ms pause")
        for metric, name, top, ht, ylim, ticks in rows:
            ax = axes(fig, .94 + col*2.79, top, 2.2, ht)
            if metric == "watts":
                ylim, ticks = (0, limit * 1.24), [0, limit / 2, limit]
            timing_panel(ax, "", "", (0, 40), [0, 10, 20, 30, 40], ylim, ticks)
            ax.set_title(name, loc="left", weight="bold", fontsize=T_SMALL, pad=6)
            ax.axvspan(4, 6, color="#e5e9ef", zorder=.5)
            if metric == "time_pct":
                ax.text(0, 1.255, title, transform=ax.transAxes, fontsize=T_BODY, weight="bold")
            if metric == "watts":
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
                ax.set_xlabel("Time since restart (ms)" if col else "Time since start (ms)", fontsize=T_SMALL)
                ax.axhline(limit, color=SLATE, ls=(0, (3, 2)), lw=1.2)
                ax.text(38, limit*1.13, f"{limit:,} W limit", ha="right", color=TEXT2, fontsize=9)
            else:
                ax.tick_params(axis="x", labelbottom=False)
            for device, data, color, label, skinny in curves:
                if gpu != device:
                    continue
                runs = [r["recovery"] for r in data[kind] if kind == "cold" or r["gap_ms"] == 5]
                edges = np.array(runs[0]["edges_ms"])
                t = (edges[:-1] + edges[1:]) / 2
                y = timing_band(ax, t, [r[metric] for r in runs], color, skinny)
                if not skinny and metric != "watts":
                    at5 = y[t == 5].item()
                    ax.plot(5, at5, "o", color=color, ms=4.5)
                    pos = (14, 25 if gpu == "MI455X" else (-26 if metric == "clock_pct" else 29))
                    timing_label(ax, (5, at5), pos, f"Power-bound  {pct(at5)}", label)
    footer(fig, "Gray marks 4–6 ms. Each point covers 2 ms. Lines show means and bands show ranges across three cold\n"
                "starts or six restarts. Compare with settled work for cold starts and with pre-pause work for restarts.\n"
                "Clocks average eight compute dies. Power scales differ by GPU. Samples cannot resolve individual launches.")
    return fig


def bf16_pauses():
    """Detail of the MI355X BF16 pause sweep."""
    data = load("bf16_timing")
    fig = plate("On MI355X, pauses barely change the skinny GEMM’s time",
                "BF16 · average time per GEMM in the first 20 ms relative to the pre-pause average", 3.42, foot=2)
    ax = axes(fig, 1, .12, W - 1 - ML, 2.70)
    timing_panel(ax, "", "Requested pause (ms)", (-.5, 20.5), [0, 1, 2, 3, 4, 5, 10, 20],
                 (-3, 16), [0, 5, 10, 15])
    ax.axvspan(4.65, 5.35, color=FILL, zorder=.5)
    for key, name, color, marker in (("gemm_pb", "Power-bound GEMM", ACCENT, "o"),
                                     ("glm5_m64", "GLM-5 skinny GEMM", SKINNY, "s")):
        gaps, low, mean, high = pause_stats(data[key]["gap"])
        ax.errorbar(gaps, mean, yerr=[mean-low, high-mean], color=color, fmt=marker, **gemm_line(key == "glm5_m64", 2),
                    ms=4, elinewidth=1.2, capsize=3, zorder=3)
        upper = key == "gemm_pb"
        at5 = mean[gaps == 5].item()
        timing_label(ax, (5, at5), (1, 12.5 if upper else -1.95),
                     f"5 ms pause: {pct(at5)}", color)
        ax.text(12, 13.25 if upper else 1.6, name, color=color, weight="bold")
    footer(fig, "Points show the mean and bars the range of six runs at 2, 3, 4 and 5 ms and three runs elsewhere.\n"
                "The 0 ms point is uninterrupted work. Each kernel is compared with its own time before the pause.")
    return fig


# --- Figure: repeatable is not representative ----------------------------------------------------------
def context():
    parts = load("parts")
    nb = load("neighbours")["gemm_pb"]
    within = parts["gemm_pb"]["within_pct"]
    between = parts["gemm_pb (recipe, one process)"]["between_pct"]
    bench = parts["gemm_pb (dobench, one process)"]["between_pct"]
    def neighbor_row(y, label, key):
        delta = nb[key]["us_vs_base_pct"]
        ci = nb[key]["us_vs_base_ci"]
        sign = "less time" if delta < 0 else "more time"
        color = TEAL if delta < 0 else ROSE
        return (y, label, abs(delta), color, f"{abs(delta):.1f}%", sign, ci)

    neighbors = (
        neighbor_row(4.3, "Next to another power-bound GEMM", "v9_50"),
        neighbor_row(5.3, "Next to a 64 MiB read", "read50"),
        neighbor_row(6.3, "Next to a light kernel", "spin50"),
    )
    rows = (
        (0.0, "Same GPU, a new process", within, SLATE, f"{within:.2f}%", "range of two processes", None),
        (1.0, "Another GPU in the same node", between, SLATE, f"{between:.1f}%", "range over eight GPUs", None),
        (2.0, "Another GPU, timed with do_bench", bench, SLATE, f"{bench:.1f}%", "range over eight GPUs", None),
        *neighbors,
    )
    max_change = max(row[2] for row in neighbors)
    fig = plate("Repeating the benchmark changes the result by 0.2%.\n"
                f"Changing what runs next to the kernel changes it by up to {max_change:.1f}%.",
                "One power-bound GEMM on MI355X. Top: the range between repeated results.\n"
                "Bottom: the change against running alone.", 3.2, foot=3)
    lw_ = 3.15
    pw = W - lw_ - 2 * ML - 0.05
    right = max(12.4, max(v + (ci or 0) for _, _, v, _, _, _, ci in rows) + 3.5)
    ax = axes(fig, lw_ + ML, 0.08, pw, 2.75, xlim=(0, right), ylim=(7.0, -1.2))
    fig.canvas.draw()
    for y, name, v, color, text, unit, ci in rows:
        ax.barh(y, v, height=0.62, color=color, zorder=2)
        if ci:      # the 95% interval of the change
            ax.errorbar(v, y, xerr=[[min(ci, v)], [ci]], fmt="none", ecolor=INK, elinewidth=1.0, capsize=3,
                        capthick=1.0, zorder=3)
        value = ax.text(v + (ci or 0) + 0.18, y, text, va="center", fontsize=T_BODY, weight="bold", color=INK)
        ax.text(right_of(value, 0.12), y, unit, va="center", fontsize=T_SMALL, color=TEXT2)
    ax.set(yticks=[r[0] for r in rows], yticklabels=[r[1] for r in rows], xticks=[0, 2, 4, 6, 8, 10])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    clean(ax, grid="x", keep=())
    ax.axvline(0, color=INK, lw=1.1, zorder=3)
    ax.tick_params(axis="y", pad=lw_ * 72 - 14)
    for t in ax.get_yticklabels():
        t.set_ha("left")
    for y, text in ((-0.82, "Repeat the same measurement"), (3.48, "Run it alongside other work")):
        ax.text(-lw_ / pw, y, text, transform=ax.get_yaxis_transform(), fontsize=T_BODY, weight="bold", va="center")
    footer(fig, "Repeat rows: the spread between results. The first is the mean over eight GPUs, each timed in two "
                "processes.\nNeighbor rows: each workload runs for about half of the time on one GPU. Whiskers show the "
                "95% interval of the change,\ndrawn on its size.")
    return fig


def context_model():
    data = load("interleave_bf16_dec15")
    conds = data["conditions"]
    width, height = W - 2 * ML, 4.25
    fig = plate("The power-bound GEMM takes less time. Its partner takes more.",
                "MI355X · One BF16 power-bound GEMM launch per sequence. Bars show time per launch relative to solo.",
                height, foot=2)
    ax = blank(fig, ML, 0, width, height)
    zero, scale, watts, clock = 3.13, 0.095, 6.80, width
    for x, label, align, color in ((0, "Partner launches", "left", TEXT2),
                                   (zero - 0.25, "Power-bound GEMM", "right", SLATE),
                                   (zero, "0%", "center", MUTED),
                                   (zero + 0.25, "Partner", "left", ACCENT),
                                   (watts, "Socket power", "right", TEXT2),
                                   (clock, "Mean clock", "right", TEXT2)):
        ax.text(x, 4.08, label, ha=align, va="center", color=color, fontsize=T_SMALL,
                weight="normal" if label == "0%" else "semibold")
    ax.hlines(3.90, 0, width, color=RULE, lw=0.8)

    def telemetry(t, y, color=TEXT2):
        ax.text(watts, y, f"{t['socket_w']:,.0f} W", color=color, ha="right", va="center")
        ax.text(clock, y, f"{t['mean_clk_mhz']:,.0f} MHz", color=color, ha="right", va="center")

    for key, title, n, y in (("glm", MODEL_LABEL, 26, 3.68), ("read", "64 MiB read", 16, 2.14)):
        ax.text(0, y, title, weight="bold", va="center")
        ax.text(watts - 0.78, y, "Alone", ha="right", va="center", fontsize=T_SMALL, color=MUTED)
        telemetry(conds[key]["telemetry"], y, MUTED)
        ax.vlines(zero, y - 1.24, y - 0.22, color=RULE, lw=1.1, zorder=3)
        for i, count in enumerate((1, n)):
            c = conds[f"{key}_1_{count}"]
            cy = y - 0.48 - 0.53 * i
            ax.text(0.12, cy + 0.08, f"{count} {'launch' if count == 1 else 'launches'}", va="center")
            share = c["kernels"][key]["duty_pct"]
            ax.text(0.12, cy - 0.12, f"{share:.0f}% of traced time", va="center", fontsize=T_SMALL, color=MUTED)
            for k, color in (("power", SLATE), (key, ACCENT)):
                v = c["kernels"][k]["change_pct"]
                dx = v * scale  # One linear scale, both sides of zero, for all four schedules.
                ax.barh(cy, dx, left=zero, height=0.17, color=color, linewidth=0)
                ax.text(zero + dx + (0.07 if v >= 0 else -0.07), cy, pct(v), color=color,
                        weight="bold", ha="left" if v >= 0 else "right", va="center")
            telemetry(c["telemetry"], cy)
    ax.hlines(2.40, 0, width, color=GRID, lw=0.8)
    control = conds["power_repeat"]["kernels"]["power"]
    lo, hi = control["paired_range_pct"]
    box(ax, 0, 0.04, width, 0.64, FILL)
    ax.text(0.13, 0.49, "Control: power-bound GEMM alone, same graph and buffers", weight="semibold", va="center")
    ax.text(0.13, 0.23, f"Mean change {pct(control['change_pct'], 2)}; range {pct(lo, 2)} to {pct(hi, 2)} "
            f"over {data['rounds']} paired rounds.", va="center", fontsize=T_SMALL, color=TEXT2)
    telemetry(conds["power"]["telemetry"], 0.37)
    footer(fig, "Repeating the partner fills time with lower-power work; the counts are not from a model trace.\n"
                "Power and clock describe the whole schedule. The clock is averaged across the eight compute dies.")
    return fig


def interleave_counts():
    sweeps = [load("interleave_bf16_dec15"), load("interleave_groups_bf16_dec15")]
    fig = plate("A shorter power-bound GEMM can mean a longer neighbor",
                "MI355X · BF16 GEMMs · Each kernel is compared with its own solo time. Negative means less time per launch.",
                5.57, foot=2)
    series_keys = (("glm", "GLM-5 skinny GEMM", ACCENT, "o"), ("read", "64 MiB read", INK, "s"))
    fig.legend(handles=[Line2D([], [], color=col, marker=marker, **gemm_line(k == "glm", 1.4), ms=5, label=label,
                               markerfacecolor=col if k == "glm" else BG)
                        for k, label, col, marker in series_keys],
               title="Kernel paired with the power-bound GEMM", loc="upper left",
               bbox_to_anchor=(ML / W, 1 - fig.head / fig.get_figheight()), frameon=False,
               ncols=2, borderaxespad=0, fontsize=T_SMALL, title_fontsize=T_SMALL)

    for row, (top, ylabel) in enumerate(((1.04, "Power-bound GEMM vs. solo"), (3.41, "Partner time vs. solo"))):
        axes_row = []
        for col, (data, left, width, heading) in enumerate(zip(
                sweeps, (0.95, 6.21), (4.65, 2.34), ("Vary the launch ratio", "Keep counts equal"))):
            ax = axes(fig, left, top, width, 1.53)
            mixed = [c for c in data["conditions"].values()
                     if len(c["counts"]) == 2 and any(k in c["counts"] for k, *_ in series_keys)]
            ratios = sorted({tuple(c["counts"].values()) for c in mixed},
                            key=(lambda r: r[1] / r[0]) if col == 0 else (lambda r: r[0]))
            for idx, (k, _, color, marker) in enumerate(series_keys):
                points = [(ratios.index(tuple(c["counts"].values())), c["kernels"][k if row else "power"])
                          for c in mixed if k in c["counts"]]
                x, values = zip(*sorted(points))
                ax.errorbar(np.array(x) + (idx - 0.5) * 0.065, [v["change_pct"] for v in values],
                            yerr=[v["ci95_pp"] for v in values], color=color, fmt=marker,
                            **gemm_line(k == "glm", 1.25), ms=4, elinewidth=1.0, capsize=2,
                            markerfacecolor=color if idx == 0 else BG)
            ax.set(xticks=range(len(ratios)), xticklabels=[f"{a}:{b}" for a, b in ratios],
                   xlim=(-0.42, len(ratios) - 0.58))
            ax.yaxis.set_major_formatter(FuncFormatter(pct_tick))
            ax.axhline(0, color=INK, lw=0.9, zorder=1)
            clean(ax, grid="y")
            ax.tick_params(labelsize=T_SMALL - 0.4)
            if not col:
                ax.set_ylabel(ylabel, fontsize=T_SMALL)
            if row:
                ax.set_xlabel("Power-bound GEMM : partner launches", fontsize=T_SMALL, labelpad=5)
            else:
                panel_title(ax, heading)
            axes_row.append(ax)
        lo = min(ax.get_ylim()[0] for ax in axes_row)
        hi = max(ax.get_ylim()[1] for ax in axes_row)
        for ax in axes_row:
            ax.set_ylim(lo, hi)
    footer(fig, "Each schedule repeats on one stream: 1:3 means one power-bound GEMM, then three partner launches.\n"
                "Whiskers: pointwise 95% confidence intervals over five paired rounds per sweep.")
    return fig


# --- Figure: the ladder (B) ----------------------------------------------------------------------------
def ladder():
    data = load("ladder")
    steps = (("naive", "Naive loop", "a timer around every call"),
             ("graph", "Graph replay", "no host between kernels"),
             ("cold", "Rotating copies", "data comes from memory"),
             ("data", "Random inputs", "realistic power draw"),
             ("settled", "Warm up, then measure", "the reference"))
    tracks = (("gemm_pb", "Power-bound GEMM"), ("read64", "64 MiB read"), ("read1m", "1 MiB read"))
    fig = plate("One harness, three kernels: each fix changes a different one",
                "Reported time against the finished harness (step 4) as the fixes accumulate, on MI355X.", 4.0)
    lw_, pw, vw, gap, top, ph = 2.42, 1.2, 0.68, 0.05, 0.36, 2.95
    lim, clip = (-42, 84), 78
    for j, (kernel, name) in enumerate(tracks):
        ax = axes(fig, ML + lw_ + j * (pw + vw + gap), top, pw, ph, xlim=lim, ylim=(4.55, -0.55))
        ax.axvline(0, color=INK, lw=1.1, zorder=3)
        col = 1 + (vw - 0.06) / pw
        for i, (step, *_) in enumerate(steps):
            v = data[kernel][step]["vs_settled_pct"]
            color = TEAL if v < 0 else ROSE
            if i == 4:
                ax.scatter(0, i, marker="D", s=34, color=INK, zorder=4)
                ax.text(col, i, f"{data[kernel][step]['us']:.2f} µs", transform=ax.get_yaxis_transform(), ha="right",
                        va="center", fontsize=T_SMALL + 0.3, weight="bold")
                continue
            ax.barh(i, min(v, clip), height=0.6, color=color, zorder=2)
            if v > clip:   # an honest break: this bar runs off the common scale
                for x in (clip - 15, clip - 10.5):
                    ax.add_patch(Polygon([(x, i - 0.36), (x + 2.8, i - 0.36), (x + 6.0, i + 0.36), (x + 3.2, i + 0.36)],
                                         closed=True, facecolor=BG, edgecolor="none", zorder=3))
            ax.text(col, i, pct(v, 0 if abs(v) >= 100 else 1), transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=T_SMALL + 0.3, weight="bold", color=color)
        ax.set(yticks=[], xticks=[-25, 0, 25, 50, 75])
        ax.set_xticklabels([minus("-25%"), "", "", "+50%", ""])
        ax.tick_params(axis="x", labelsize=T_SMALL - 0.6)
        clean(ax, grid="x", keep=())
        ax.text(0, 1.045, name, transform=ax.transAxes, fontsize=11.2, weight="bold", va="bottom")
        if j == 0:
            for i, (_, title, sub) in enumerate(steps):
                x = -lw_ / pw
                ax.text(x, i - 0.02, str(i), transform=ax.get_yaxis_transform(), fontsize=13, weight="bold",
                        color=SLATE, va="center")
                ax.text(x + 0.27 / pw, i - 0.16, title, transform=ax.get_yaxis_transform(), fontsize=T_BODY,
                        weight="bold", va="center")
                ax.text(x + 0.27 / pw, i + 0.2, sub, transform=ax.get_yaxis_transform(), fontsize=T_SMALL - 0.3,
                        color=TEXT2, va="center")
    handles = [Rectangle((0, 0), 1, 1, color=TEAL, label="Reports less time than step 4"),
               Rectangle((0, 0), 1, 1, color=ROSE, label="Reports more time"),
               Line2D([], [], marker="D", ls="none", color=INK, markersize=5.5, label="Step 4, with its time per kernel")]
    h = fig.get_figheight()
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=((ML - 0.04) / W, 0.86 / h), ncols=3, frameon=False,
               fontsize=T_SMALL, handlelength=1.0, handleheight=0.9, columnspacing=2.0, borderaxespad=0)
    footer(fig, "Each bar is the mean of three fresh processes, each started on a cooled GPU. All three panels share one "
                "scale;\nthe 1 MiB read's step 0 bar runs off it.")
    return fig


# --- Figure: the effect of each mistake, by kind of kernel (C) --------------------------------------------
MATRIX = (
    # label, against, then one cell per kind: (text, note, signed size for the colour, kind of cell) or None
    ("One timer around a plain loop", "pitfall 1 · against our reference",
     (("+300%", "1 MiB read", 300, "s"), None, None, None)),
    ("do_bench, as shipped", "pitfalls 1 and 3 · against our reference",
     (("+196%", "1 MiB read", 196, "s"), ("+21 to +23%", "skinny GEMM, read", 23, "s"), None,
      ("−1.3 to −1.6%", "", -1.6, "s"))),
    ("One set of buffers", "pitfall 2 · against rotating copies",
     (None, ("−9.9%", "64 MiB read", -9.9, "s"), ("−9.4%", "", -9.4, "s"), ("−5.3%", "", -5.3, "s"))),
    ("Zero-filled inputs", "pitfall 4 · against random normal",
     (None, ("within 0.41%", "skinny GEMM, any fill", 0, "n"), ("−3.1%", "", -3.1, "s"), ("−20%", "", -20, "s"))),
    ("A short run from a cold GPU", "pitfall 5 · 0.5 s + 2 s, largest difference",
     (None, ("1.15%", "64 MiB read", 1.15, "u"), ("0.23%", "", 0.23, "u"), ("1.4%", "", 1.4, "u"))),
    ("Counter collection", "pitfall 6 · the tool's time, against no tool",
     (None, ("+3.7 to +4.0%", "64 MiB read", 4.0, "s"), ("within 0.4%", "", 0, "n"),
      ("−8.6 to −10.3%", "", -10.3, "s"))),
    ("A 1,670 MHz clock cap", "pitfall 8 · against no cap",
     (None, ("+6%", "64 MiB read", 6, "s"), ("+33 to +35%", "", 35, "s"), ("+18.7%", "", 18.7, "s"))),
    ("Deleting the main loop's loads", "pitfall 10 · against the full kernel",
     (None, None, ("−8.3%", "", -8.3, "s"), ("−12.8%", "", -12.8, "s"))),
    ("Other kernels running alongside", "last section · against running alone",
     (None, ("within 0.84%", "64 MiB read", 0, "n"), ("within 0.6%", "", 0, "n"), ("up to −9%", "", -9.0, "s"))),
)


def effects():
    cols = ("Launch-bound", "Memory-bound", "Below the\npower limit", "Power-bound")
    lw_, ch, gx, gy = 3.0, 0.5, 0.08, 0.075
    width = W - 2 * ML
    cw = (width - lw_ - 3 * gx) / 4
    n = len(MATRIX)
    grid = n * (ch + gy)
    fig = plate("The same change to a benchmark has a different effect\non each kind of kernel",
                "Change in measured time on MI355X when one condition changes, each against its own baseline.",
                0.52 + grid + 0.5, foot=3)
    ax = blank(fig, ML, 0, width, 0.52 + grid)

    def shade(v, kind):
        if kind == "n":
            return FILL, TEXT2
        if kind == "u":
            return FILL, INK
        pale, mid, full = (TEAL_L, TEAL_M, TEAL) if v < 0 else (ROSE_L, ROSE_M, ROSE)
        return (full, BG) if abs(v) >= 15 else (mid, INK) if abs(v) >= 5 else (pale, INK)

    for j, name in enumerate(cols):
        ax.text(lw_ + j * (cw + gx) + cw / 2, grid + 0.08, name, ha="center", va="bottom", fontsize=T_BODY,
                weight="bold", linespacing=1.2)
    for i, (label, against, cells) in enumerate(MATRIX):
        y = grid - (i + 1) * (ch + gy) + gy
        ax.text(0, y + ch * 0.66, label, fontsize=T_BODY, weight="bold", va="center")
        ax.text(0, y + ch * 0.27, against, fontsize=T_SMALL - 0.5, color=TEXT2, va="center")
        for j, cell in enumerate(cells):
            x = lw_ + j * (cw + gx)
            if cell is None:
                ax.plot([x + cw / 2 - 0.07, x + cw / 2 + 0.07], [y + ch / 2] * 2, color=RULE, lw=1.2)
                continue
            text, note, v, kind = cell
            bg, fg = shade(v, kind)
            box(ax, x, y, cw, ch, bg, radius=0.05)
            ax.text(x + cw / 2, y + ch * (0.63 if note else 0.5), text, ha="center", va="center",
                    fontsize=T_SMALL + 0.4,
                    weight="bold" if kind != "n" else "normal", color=fg)
            if note:
                ax.text(x + cw / 2, y + ch * 0.24, note, ha="center", va="center", fontsize=8.2,
                        color=fg if bg in (TEAL, ROSE) else TEXT2)
    key = blank(fig, ML, 0.52 + grid + 0.16, width, 0.3)
    fig.canvas.draw()
    x = 0.0
    for lead, shades in (("Less time", (TEAL_L, TEAL_M, TEAL)), ("More time", (ROSE_L, ROSE_M, ROSE))):
        word = key.text(x, 0.15, lead, fontsize=T_SMALL, weight="bold", va="center")
        x = right_of(word, 0.12)
        for color, text in zip(shades, ("under 5%", "5 to 15%", "15% or more")):
            box(key, x, 0.06, 0.2, 0.18, color, radius=0.03)
            word = key.text(x + 0.25, 0.15, text, fontsize=T_SMALL - 0.3, color=TEXT2, va="center")
            x = right_of(word, 0.14)
        x += 0.3
    footer(fig, "Grey: no change beyond the stated bound, or a difference given without a sign. A dash: does not "
                "apply, or not measured on\nits own (the plain loop also reused one set of buffers, which is the "
                "third row). Each row is one experiment with one\ncondition changed; the effects do not add up.")
    return fig


# --- thumbnails ---------------------------------------------------------------------------------------------
COVERS = {
    "a": ("THREE QUESTIONS", "What your kernel\ntime depends on", "The timer, the cache, and the clock", "#9cc3f5"),
    "b": ("A BENCHMARKING LADDER", "From a naive loop\nto a repeatable time", "Four fixes, measured one at a time",
          "#8ed9cf"),
    "c": ("A FIELD GUIDE", "Ten kernel\nbenchmarking pitfalls", "What to change, and how to check it", "#f3b08c"),
}


def cover(letter):
    kicker, title, sub, accent = COVERS[letter]
    navy, soft = "#0f1b2d", "#25364f"
    fig = plt.figure(figsize=(8, 4.5), facecolor=navy)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 8), ylim=(0, 4.5))
    ax.set_axis_off()
    ax.text(0.55, 3.72, kicker, fontsize=11.5, weight="bold", color=accent, va="center")
    ax.text(0.53, 3.3, title, fontsize=30, weight="bold", color="#ffffff", va="top", linespacing=1.08)
    ax.text(0.55, 1.18, sub, fontsize=12.5, color="#cfd9e6", va="center")
    ax.plot([0.55, 7.45], [0.72, 0.72], color=soft, lw=1)
    ax.text(0.55, 0.42, "GPU KERNEL BENCHMARKING  ·  AMD INSTINCT", fontsize=8.6, weight="bold", color="#8fa0b6",
            va="center")
    if letter == "a":       # the opening: how much more time do_bench reports than do_bench_cudagraph
        for i, (extra, text) in enumerate(((4, "+4%"), (29, "+29%"), (37, "+37%"), (244, "+244%"))):
            y = 3.02 - 0.5 * i
            box(ax, 5.3, y, 0.45, 0.28, soft, radius=0.05)
            box(ax, 5.75, y, max(0.05, 0.45 * extra / 100), 0.28, accent, radius=0.04)
            ax.text(5.82 + 0.45 * extra / 100, y + 0.14, text, fontsize=10.5, weight="bold", color="#ffffff",
                    va="center")
    elif letter == "b":     # five rungs between two rails; the top one is the reference
        for x in (5.75, 7.25):
            box(ax, x, 1.3, 0.1, 2.2, soft, radius=0.04)
        for i in range(5):
            box(ax, 5.85, 1.48 + 0.43 * i, 1.4, 0.12, accent if i == 4 else soft, radius=0.04)
    else:                   # the grid of effects
        on = {(0, 0), (1, 1), (1, 3), (2, 3), (3, 2), (0, 3)}
        for r in range(4):
            for c in range(4):
                box(ax, 5.62 + 0.47 * c, 1.42 + 0.47 * r, 0.4, 0.4, accent if (r, c) in on else soft, radius=0.06)
    return fig


FIGURES = {
    "methods": methods,
    "methods-hero": methods_hero,
    "methods-hero-grouped": methods_hero_grouped,
    "methods-repeatability": lambda: methods_repeatability(repeatability_data(), recommendation_first=True),
    "known-change": known_change,
    "methods-model": lambda: methods_hero_grouped(model="wrapper", source="tools"),
    "loop-vs-graph": timeline,
    "loop-vs-graph-review": timeline_review,
    "cache-state": cache_state,
    "cache-buffer-reuse": cache_buffer_reuse,
    "cache-model": lambda: cache_buffer_reuse(model=True),
    "clock-and-inputs": clock_inputs,
    "clock-cap-comparison": clock_cap_comparison,
    "tile-padding-clock": tile_padding_clock,
    "lds-clock-comparison": lds_clock_comparison,
    "clock-match-comparison": clock_match_comparison,
    "clock-and-zeros": clock_zeros,
    "stripped-kernel": stripped,
    "warmup-from-cold": warmup,
    "warmup-review": warmup_review,
    "boost-after-pause": boost,
    "boost-review": boost_review,
    "bf16-pauses": bf16_pauses,
    "bf16-recovery": bf16_recovery,
    "repeatable-vs-realistic": context,
    "repeatable-model": context_model,
    "interleave-counts": interleave_counts,
    "ladder": ladder,
    "effects-by-kernel": effects,
}

DRAFT_COVERS = {**{name: name for name in COVERS}, "a-figure-1": "a"}
FIGURE_VARIANTS = {
    ("a", "methods"): "methods-hero",
    ("a-figure-1", "methods"): "methods-repeatability",
    ("a-figure-1", "loop-vs-graph"): "loop-vs-graph-review",
    ("a-figure-1", "cache-state"): "cache-model",
    ("a-figure-1", "repeatable-vs-realistic"): "repeatable-model",
    ("a-figure-1", "clock-and-inputs"): "tile-padding-clock",
    ("a-figure-1", "stripped-kernel"): "lds-clock-comparison",
    ("a-figure-1", "warmup-from-cold"): "warmup-review",
    ("a-figure-1", "boost-after-pause"): "boost-review",
}


def save(fig, path):
    metadata = {"Date": None} if path.suffix == ".svg" else None
    fig.savefig(path, dpi=160, metadata=metadata, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_all(out):
    import cairosvg
    out.mkdir(parents=True, exist_ok=True)
    for key, draw in FIGURES.items():
        save(draw(), out / f"{key}.svg")
        cairosvg.svg2png(url=str(out / f"{key}.svg"), write_to=str(out / f"{key}.png"), output_width=1350)
    for letter in COVERS:
        save(cover(letter), out / f"cover-{letter}.png")
    print("wrote", len(FIGURES), "figures and", len(COVERS), "covers to", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--all", metavar="DIR", help="render every figure to DIR as SVG and PNG, for review")
    group.add_argument("--draft", choices=tuple(DRAFT_COVERS), help="rebuild only the specified revised draft")
    group.add_argument("--glm5-direct-preview", action="store_true", help="render the direct-launch Figure 1 alternative")
    group.add_argument("--known-change-preview", action="store_true", help="render the Figure 1 companion")
    ap.add_argument("--figures", metavar="N[,N...]", help="rebuild only these figure numbers and the preview")
    args = ap.parse_args()
    if args.figures and not args.draft:
        ap.error("--figures requires --draft")
    requested = set(args.figures.split(",")) if args.figures else None
    if args.glm5_direct_preview or args.known_change_preview:
        out = HERE / "revised-a-figure-1" / "alternatives"
        out.mkdir(exist_ok=True)
        for ext in ("svg", "png"):
            if args.known_change_preview:
                save(known_change(), out / f"figure-1-known-change.{ext}")
            else:
                save(methods_hero_grouped(model="direct", source="tools"), out / f"figure-1-glm5-direct.{ext}")
        return
    if args.all:
        render_all(Path(args.all))
        return
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        for name in (args.draft,) if args.draft else DRAFT_COVERS:
            draft = HERE / f"revised-{name}" / "README.md"
            if not draft.exists():
                continue
            images = draft.parent / "images"
            images.mkdir(parents=True, exist_ok=True)
            names = {
                filename: FIGURE_VARIANTS.get((name, key), key)
                for filename, key in re.findall(
                    r"(?:^```\{figure\} |\]\()\./images/(figure-\d+-([\w-]+)\.svg)(?=$|\))", draft.read_text(), re.M
                )
            }
            if not names:
                raise ValueError(f"No figures referenced by {draft}")
            if requested is not None:
                available = {filename.split("-")[1] for filename in names}
                if requested - available:
                    ap.error(f"unknown figure numbers: {', '.join(sorted(requested - available))}")
                names = {filename: key for filename, key in names.items()
                         if filename.split("-")[1] in requested}
            for key in names.values():
                source = cache / f"{key}.svg"
                if not source.exists():
                    save(FIGURES[key](), source)
            if requested is None:
                for old in images.glob("figure-*.svg"):
                    if old.name not in names:
                        old.unlink()
            for filename, key in names.items():
                copyfile(cache / f"{key}.svg", images / filename)
            if "boost-review" in names.values():
                save(bf16_pauses(), images / "bf16-pauses.svg")
                save(bf16_recovery(), images / "bf16-recovery.svg")
            if requested is None:
                save(cover(DRAFT_COVERS[name]), images / "kernel-timing-thumbnail.png")
            preview(str(draft))


if __name__ == "__main__":
    main()
