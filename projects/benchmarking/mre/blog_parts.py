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
        return bd.build(dict(spec, group="gemm_pb", conds=["recipe", "dobench"]))
    c, info = bc.kernel_cond(spec["kernel"], spec["kernel"], seed=spec["seed"])
    return [c], dict(kernel=spec["kernel"])


def specs(a, bdf):
    bus = bdf.split(":")[1]
    out = []
    for p in range(a.procs):
        block = [dict(exp="parts", group=k, kernel=k, tag=f"{k}_b{bus}_p{p}{a.suffix}", conds=[k], mode="quick",
                      rounds=a.rounds, block_s=a.block_s, scale=a.scale, seed=1000 * p + zlib.crc32(bus.encode()) % 997)
                 for k in KERNELS]
        if p == 0:
            block.append(dict(exp="parts", group="dobench", kernel="dobench", tag=f"dobench_b{bus}{a.suffix}",
                              conds=["recipe", "dobench"], mode="quick", rounds=a.rounds, block_s=a.block_s,
                              scale=a.scale, seed=7))
        random.Random(zlib.crc32(f"{bus}-{p}".encode())).shuffle(block)
        out += block
    return out


def summary(out):
    ms = bc.runs(out)
    by = {}
    for m in ms:
        if m["group"] == "dobench":
            for c, u in m["quick"].items():
                by.setdefault(f"gemm_pb ({c}, one process)", {}).setdefault(m["gpu"]["bdf"], []).append((u, m))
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


def main():
    spec = sc.worker_spec()
    if spec is not None:
        conds, meta = build(spec)
        bc.measure(spec, conds, extra=meta)
        return
    ap = bc.arg_parser("parts")
    ap.add_argument("--gpus", help="HIP indices: one instance per GPU, all at once")
    ap.add_argument("--procs", type=int, default=PROCS)
    ap.add_argument("--one", action="store_true", help="(internal) run this GPU's specs")
    a = ap.parse_args()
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
