"""Blog sweep, mistake 10: the same kernel on the eight GPUs of one node.

On every GPU at once (one instance each, --gpus), PROCS processes per kernel in a shuffled order, each with a
fresh rotating ring, warmed up from whatever state it finds to the stopping test, then ROUNDS blocks of 5 s
(blog_common, one condition). One more process per GPU times gemm_pb with do_bench as shipped next to the
recipe (blog_dobench's conditions, paired blocks). The run JSONs record each GPU's identity (serial, VBIOS,
power cap).

    python3 blog_parts.py --gpus 0,1,2,3,4,5,6,7      # ~20 min, needs the whole node -> results/blog/parts/
    python3 blog_parts.py --summary
"""

import json
import os
import random
import subprocess
import sys
import zlib

import numpy as np

import blog_common as bc
import stop_common as sc

KERNELS = ["gemm_pb", "gemm_lp", "read64", "skinny64_nt"]
PROCS = 2


def build(spec):
    if spec["kernel"] == "dobench":
        import blog_dobench as bd
        return bd.build(dict(spec, group=spec.get("dobench_kernel", "gemm_pb"), conds=["recipe", "dobench"]))
    c, info = bc.kernel_cond(spec["kernel"], spec["kernel"], seed=spec["seed"])
    return [c], dict(kernel=spec["kernel"])


def specs(a, bdf):
    bus = bdf.split(":")[1]
    out = []
    for p in range(a.procs):
        block = [dict(exp="parts", group=k, kernel=k, tag=f"{k}_b{bus}_p{p}{a.suffix}", conds=[k], mode="quick",
                      rounds=a.rounds, block_s=a.block_s, scale=a.scale, seed=1000 * p + zlib.crc32(bus.encode()) % 997)
                 for k in a.kernels.split(",")]
        if p == 0:
            block.append(dict(exp="parts", group="dobench", kernel="dobench", tag=f"dobench_b{bus}{a.suffix}",
                              conds=["recipe", "dobench"], mode="quick", rounds=a.rounds, block_s=a.block_s,
                              scale=a.scale, seed=7, dobench_kernel=a.dobench_kernel))
        random.Random(zlib.crc32(f"{bus}-{p}".encode())).shuffle(block)
        out += block
    return out


def summary(out):
    ms = bc.runs(out)
    by = {}
    for m in ms:
        if m["group"] == "dobench":
            for c, u in m["quick"].items():
                by.setdefault(f"{m.get('dobench_kernel', 'gemm_pb')} ({c}, one process)", {}).setdefault(
                    m["gpu"]["bdf"], []).append((u, m))
            continue
        by.setdefault(m["group"], {}).setdefault(m["gpu"]["bdf"], []).append((m["quick"][m["group"]], m))
    gpus = sorted({m["gpu"]["bdf"] for m in ms})
    L = ["# The same kernels on every GPU of the node (MI355X)", "",
         "Every GPU at the same time; per kernel and GPU, separate processes with fresh rotating rings, each warmed up "
         "to the stopping test from the state it found. 'between GPUs': (max - min) / mean of the per-GPU means; "
         "'within': the mean over GPUs of (max - min) / mean of their processes.", "", "## GPUs", ""]
    ident = {m["gpu"]["bdf"]: m["gpu"] for m in ms}
    L += sc.md_table(["BDF", "amd-smi", "HIP", "serial", "VBIOS", "power cap W"],
                     [[b, ident[b]["amd_smi_index"], ident[b]["hip_visible_devices"], ident[b]["serial"], ident[b]["vbios"],
                       sc.fmt(ident[b]["power_cap_w"], ".0f")] for b in gpus])
    res = {}
    for k, per in by.items():
        means = {b: float(np.mean([u for u, _ in v])) for b, v in per.items()}
        within = [100 * np.ptp([u for u, _ in v]) / np.mean([u for u, _ in v]) for v in per.values() if len(v) > 1]
        allm = np.array(list(means.values()))
        res[k] = dict(per_gpu=means, between_pct=float(100 * np.ptp(allm) / allm.mean()) if len(allm) > 1 else None,
                      within_pct=float(np.mean(within)) if within else None)
        rows = []
        for b in gpus:
            v = per.get(b, [])
            if not v:
                continue
            pmv = []
            for _, m in v:
                rws = [r for r in bc.block_rows(*bc.load(out, m["tag"])) if r["round"] >= 0]
                pmv.append({f: np.mean([r.get(f, np.nan) for r in rws]) for f in ("clk_mhz", "clk_slowest_mhz", "socket_w", "ppt", "socket_c")})
            rows.append([b, len(v), f"{means[b]:.3f}", f"{100 * (means[b] / allm.mean() - 1):+.2f}",
                         ", ".join(f"{u:.3f}" for u, _ in v)] + [f"{np.mean([p[f] for p in pmv]):{s}}" for f, s in
                                                                   (("clk_mhz", ".0f"), ("clk_slowest_mhz", ".0f"), ("socket_w", ".0f"),
                                                                    ("ppt", ".2f"), ("socket_c", ".1f"))])
        L += ["", f"## {k}: between GPUs {sc.fmt(res[k]['between_pct'], '.2f')}%, within {sc.fmt(res[k]['within_pct'], '.2f')}%", ""]
        L += sc.md_table(["GPU", "processes", "us", "vs node mean %", "per process", "clock MHz", "slowest XCD MHz",
                          "socket W", "PPT", "socket C"], rows)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(L))


def _per_gpu(out):
    """{kernel: {bdf: dict(us, clk, slowest, w, ppt)}}: the mean over a GPU's processes (the recipe's
    one-process gemm_pb from the dobench group as 'gemm_pb (one process)')."""
    acc = {}
    for m in bc.runs(out):
        rws = [r for r in bc.block_rows(*bc.load(out, m["tag"])) if r["round"] >= 0]
        for c, u in m["quick"].items():
            k = f"{m.get('dobench_kernel', 'gemm_pb')} (one process)" if m["group"] == "dobench" else m["group"]
            if m["group"] == "dobench" and c != "recipe":
                continue
            rc = [r for r in rws if r["cond"] == c] or rws
            acc.setdefault(k, {}).setdefault(m["gpu"]["bdf"], []).append(
                dict(us=u, **{f: np.mean([r[f] for r in rc]) for f in ("clk_mhz", "clk_slowest_mhz", "socket_w", "ppt")}))
    return {k: {b: {f: float(np.mean([x[f] for x in v])) for f in v[0]} for b, v in per.items()} for k, per in acc.items()}


def compare(old, new, path, labels=("8 Dec, PMFW 04.86.11.02", "11 Dec, PMFW 04.86.18.00, changed settings")):
    """Per kernel and GPU, the time per dispatch of two runs of this script side by side (figure) and a
    table (path with .md)."""
    import matplotlib.pyplot as plt
    a, b = _per_gpu(old), _per_gpu(new)
    ks = [k for k in a if k in b]
    fig, axs = plt.subplots(1, len(ks), figsize=(4.2 * len(ks), 4.6), squeeze=False)
    L = [f"# Per-GPU kernel times: {labels[0]} against {labels[1]}", "",
         f"`{old}` against `{new}`. Mean over each GPU's processes; change: + is slower.", ""]
    for ax, k in zip(axs[0], ks):
        gpus = sorted(set(a[k]) & set(b[k]))
        x = np.arange(len(gpus))
        ua, ub = np.array([a[k][g]["us"] for g in gpus]), np.array([b[k][g]["us"] for g in gpus])
        ax.bar(x - 0.2, ua, 0.4, color="tab:blue", label=labels[0])
        ax.bar(x + 0.2, ub, 0.4, color="tab:green", label=labels[1])
        d = 100 * (ub / ua - 1)
        for xi, u, di in zip(x, np.maximum(ua, ub), d):
            ax.text(xi, u, f"{di:+.1f}", ha="center", va="bottom", fontsize=7)
        lo, hi = min(ua.min(), ub.min()), max(ua.max(), ub.max())
        ax.set(ylim=(lo - 0.06 * hi, hi * 1.04), xticks=x, ylabel="time per dispatch (us)",
               title=f"{k}\nmean change {d.mean():+.2f}% (labels: % per GPU)")
        ax.set_xticklabels([g.split(":")[1] for g in gpus])
        ax.set_xlabel("GPU (PCI bus)")
        ax.grid(axis="y", alpha=0.3)
        L += [f"## {k}: mean change {d.mean():+.2f}%", ""]
        L += sc.md_table(["GPU", "us before", "us now", "change %", "clock MHz before / now",
                          "slowest XCD MHz before / now", "socket W before / now", "PPT before / now"],
                         [[g, f"{a[k][g]['us']:.3f}", f"{b[k][g]['us']:.3f}", f"{di:+.2f}",
                           f"{a[k][g]['clk_mhz']:.0f} / {b[k][g]['clk_mhz']:.0f}",
                           f"{a[k][g]['clk_slowest_mhz']:.0f} / {b[k][g]['clk_slowest_mhz']:.0f}",
                           f"{a[k][g]['socket_w']:.0f} / {b[k][g]['socket_w']:.0f}",
                           f"{a[k][g]['ppt']:.2f} / {b[k][g]['ppt']:.2f}"] for g, di in zip(gpus, d)]) + [""]
    axs[0, 0].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    open(os.path.splitext(path)[0] + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    spec = sc.worker_spec()
    if spec is not None:
        conds, meta = build(spec)
        bc.measure(spec, conds, extra=meta)
        return
    ap = bc.arg_parser("parts")
    ap.add_argument("--gpus", help="HIP indices: one instance per GPU, all at once")
    ap.add_argument("--procs", type=int, default=PROCS)
    ap.add_argument("--kernels", default=",".join(KERNELS), help="comma separated stop_common kernels")
    ap.add_argument("--dobench-kernel", default="gemm_pb", help="the kernel of the extra do_bench process per GPU")
    ap.add_argument("--one", action="store_true", help="(internal) run this GPU's specs")
    ap.add_argument("--compare", metavar="OLD", help="plot OLD's per-GPU times against --out's (compare_<OLD>.png)")
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare, a.out, os.path.join(a.out, f"compare_{os.path.basename(a.compare.rstrip('/'))}.png"))
    if a.gpus:
        args = [x for x in sys.argv[1:] if not x.startswith("--gpus") and x != a.gpus]
        ps = []
        os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
        for g in a.gpus.split(","):
            env = dict(os.environ, HIP_VISIBLE_DEVICES=g)
            log = open(os.path.join(a.out, "logs", f"instance_hip{g}.log"), "w")
            ps.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "--one", *args], env=env,
                                       stdout=log, stderr=subprocess.STDOUT, cwd=sc.HERE))
        rc = [p.wait() for p in ps]
        print("instances finished:", rc, flush=True)
        summary(a.out)
        return
    if a.one:
        bc.run_specs(__file__, specs(a, sc.visible_bdf()), a.out)
        return
    summary(a.out)


if __name__ == "__main__":
    main()
