"""Figure of mre_rotation_rule.py --sweep: the share of each kernel's data served from cache.

  left   kernels with data that installs in the cache: against the shortest gap of installing data
         between two uses of a copy (per-tensor rotation; the same axis as the gap experiment)
  right  the read with .cg loads, where nothing installs: against the gap of all data, rotating the
         non-temporal tensor itself
Markers: where each rule lands (triangle footprint512, square lru256, star ours). Every point is the
lowest of its repeats, against the lowest repeat of the cold reference.

    python mre_rotation_rule_plot.py          # results/mi355x/rotation_rule/fig1_rotation_rule.png
"""

import argparse
import collections
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mre_rotation_rule import OUT

MARK = {"footprint512": ("^", "hipBLASLt: 512 MiB footprint"), "lru256": ("s", "LRU any-order: 256 MiB"),
        "approach 1": ("*", "approach 1: hints known"),
        "approach 2": ("D", "approach 2: hints not known")}
COLOR = {("gemm_pb", ".cg"): "C0", ("gemm_pb", ""): "C0", ("skinny64_nt", ".cg"): "C3", ("skinny64_nt", ""): "C3",
         ("read64", ""): "C2", ("read64", ".cg"): "C4"}


def load(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "rows_*.jsonl"))):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    best = collections.defaultdict(dict)  # (tag, kernel) -> rule -> lowest row
    for r in rows:
        b = best[(r["tag"], r["kernel"])]
        if r["rule"] not in b or r["hbm_per_dispatch"] < b[r["rule"]]["hbm_per_dispatch"]:
            b[r["rule"]] = r
    return {key: rules for key, rules in best.items() if any(k.startswith(("sweep", "ntsweep")) for k in rules)}


def label(kernel, r):
    if kernel == "read64":
        return f"read64, {'.cg' if r['read_cache'] else 'default'} loads"
    return {"gemm_pb": "gemm_pb (A, B, C installing)", "skinny64_nt": "skinny64_nt (A, C installing; B .cg)"}[kernel]


BAR_RULES = [("hot", "no rotation"), ("footprint512", "hipBLASLt (512 MiB footprint)"),
             ("lru256", "LRU any-order (256 MiB)"), ("approach 1", "approach 1: hints known"),
             ("approach 2", "approach 2: hints not known")]
BAR_KERNELS = [("gemm_pb", "gemm_pb\n4096 x 4096 x 8192, default"), ("skinny64_nt", "skinny64_nt\nM 64, B .cg"),
               ("read64", "read64\n64 MiB, .cg loads")]


def by_rule(d, tags):
    """{(kernel, rule): rows} from the runs `tags` (comma list); each kernel from the first run that has it."""
    by, owner = collections.defaultdict(list), {}
    for tag in tags.split(","):
        for r in (json.loads(l) for l in open(os.path.join(d, f"rows_{tag}.jsonl")) if l.strip()):
            if owner.setdefault(r["kernel"], tag) == tag:
                by[(r["kernel"], r["rule"])].append(r)
    return by


def bars(d, tags):
    """% served from cache per kernel and rule, lowest repeat; hatched where the repeats differ by
    more than 0.02 D."""
    by = by_rule(d, tags)
    fig, ax = plt.subplots(figsize=(13, 6))
    w = 0.16
    for j, (rule, rlabel) in enumerate(BAR_RULES):
        for i, (kernel, _) in enumerate(BAR_KERNELS):
            rs = by.get((kernel, rule))
            if not rs:
                continue
            cold = min(r["hbm_per_dispatch"] for r in by[(kernel, "cold")])
            lo = min(r["hbm_per_dispatch"] for r in rs)
            spread = (max(r["hbm_per_dispatch"] for r in rs) - lo) / rs[0]["d_all"]
            served = max(0.0, 100 * (1 - lo / cold))
            x = i + (j - 2) * w
            ax.bar(x, served, w * 0.92, color=f"C{j}", hatch="//" if spread > 0.02 else None, edgecolor="k", lw=0.5)
            n = rs[0]["copies"]
            mem = rs[0]["memory"] / 2**30
            label = f"{served:.1f}%   {'/'.join(str(v) for v in n.values())} copies, {mem:.1f} GiB"
            ax.text(x, served * 1.2 + 0.015, label, ha="center", va="bottom", fontsize=7, rotation=90)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=f"C{j}", edgecolor="k", lw=0.5, label=lab) for j, (_, lab) in enumerate(BAR_RULES)]
    handles.append(Patch(facecolor="white", edgecolor="k", lw=0.5, hatch="//", label="repeats differ by > 0.02 D"))
    ax.legend(handles=handles, fontsize=8, loc="upper right")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylim(0, 3000)
    ax.set_yticks([0, 0.1, 0.3, 1, 3, 10, 30, 100])
    ax.set_yticklabels(["0", "0.1", "0.3", "1", "3", "10", "30", "100"])
    ax.set_xticks(range(len(BAR_KERNELS)))
    ax.set_xticklabels([k[1] for k in BAR_KERNELS])
    ax.set_ylabel("% of the cold HBM traffic served from cache (0 = cold)")
    ax.set_title("Rotation rules on the test kernels: what each leaves cached "
                 "(labels: served from cache, copies of each tensor, memory)", fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    path = os.path.join(d, "fig2_rotation_rules.png")
    fig.savefig(path, dpi=130)
    print(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=OUT)
    ap.add_argument("--bars", default=None,
                    help="comma list of run tags: grouped bars of every rule (fig2_rotation_rules.png)")
    ap.add_argument("--markers", default=None, help="comma list of run tags to take the rule markers from")
    a = ap.parse_args()
    if a.bars:
        return bars(a.dir, a.bars)
    best = load(a.dir)
    if a.markers:  # rule markers from these runs, against their own cold reference
        mk = by_rule(a.dir, a.markers)
        for (tag, kernel), rules in best.items():
            if rules["cold"]["read_cache"] != ".cg" and kernel == "read64":
                continue  # the marker runs have the .cg read only
            for rule in MARK:
                rules.pop(rule, None)
                if (kernel, rule) in mk:
                    cold = min(r["hbm_per_dispatch"] for r in mk[(kernel, "cold")])
                    low = min(mk[(kernel, rule)], key=lambda r: r["hbm_per_dispatch"])
                    rules[rule] = dict(low, hbm_per_dispatch=low["hbm_per_dispatch"] / cold
                                       * rules["cold"]["hbm_per_dispatch"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw=dict(width_ratios=[3, 2]))
    for (tag, kernel), rules in sorted(best.items()):
        cold = rules["cold"]["hbm_per_dispatch"]
        served = lambda r: 100 * (1 - r["hbm_per_dispatch"] / cold)
        nt_only = rules["cold"]["d_inst"] == 0
        ax, xkey, prefix = (axes[1], "gap_all_mib", "ntsweep") if nt_only else (axes[0], "gap_mib", "sweep")
        color = COLOR[(kernel, rules["cold"]["read_cache"])]
        pts = sorted((r[xkey], served(r)) for k, r in rules.items() if k.startswith(prefix) or k == "hot")
        ax.plot([g for g, _ in pts], [s for _, s in pts], color=color, marker="o", ms=3, lw=1.3,
                label=label(kernel, rules["cold"]))
        for rule, (m, _) in MARK.items():
            if rule not in rules:
                continue
            r = rules[rule]
            ax.plot(r[xkey], served(r), marker=m, ms=14 if m == "*" else 9, color=color, mec="k", ls="none")
    for ax, xlabel, title in (
            (axes[0], "shortest gap of installing data between two uses of a copy (MiB)",
             "Data that installs in the cache"),
            (axes[1], "shortest gap of all data between two uses of a copy (MiB)",
             "Read with .cg loads: nothing installs; reuse is in L2")):
        for rule, (m, text) in MARK.items():
            ax.plot([], [], marker=m, color="0.6", mec="k", ls="none", ms=9, label=text)
        ax.axvline(512, color="0.6", lw=0.8)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_yscale("symlog", linthresh=0.1)  # linear below 0.1%, so 0 stays on the axis
        ax.set_ylim(-0.02, 150)
        ax.set_yticks([0, 0.1, 0.3, 1, 3, 10, 30, 100])
        ax.set_yticklabels(["0", "0.1", "0.3", "1", "3", "10", "30", "100"])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("% of the cold HBM traffic served from cache")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("How much each rotation leaves cached (0% = cold); markers: where each rule lands", fontsize=11)
    fig.tight_layout()
    path = os.path.join(a.dir, "fig1_rotation_rule.png")
    fig.savefig(path, dpi=130)
    print(path)


if __name__ == "__main__":
    main()
