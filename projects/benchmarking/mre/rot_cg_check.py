"""Is the HBM/D shortfall of non-temporal (.cg) reads a cache effect or the firmware counter?

Cold reads with the default hint read HBM/D = 1.001, but .cg reads plateau at 0.97 to 0.99 even at
r = 8, and the 1 GiB .cg read gives 0.98 with nothing left to reuse. The .cg kernel is also the
fastest (about 7.1 TB/s). Two checks:

  bandwidth   the ring read at D = 100 MiB, r = 1, 3, 8, default and .cg, with 1, 2, 4 and 8
              programs per CU (ROT_SHAPE), so the same traffic runs at about 2 to 7 TB/s. If .cg
              reaches 1.00 at low bandwidth, the counter under-counts near peak.
  energy      HBM energy per byte (HbmEnergyAcc / DRAM bytes, and per kernel byte): the same
              energy per byte for both hints means the same traffic per byte.
The L2 latency check under rocprofv3 --pmc is rot_pmc.py --only (see main).

    HIP_VISIBLE_DEVICES=4 python rot_cg_check.py --out results/rotating/cg_check
    python rot_cg_check.py --out results/rotating/cg_check --plot
"""

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PPCS = [1, 2, 4, 8]


def run(out, repeats):
    for ppc in PPCS:
        env = dict(os.environ, ROT_SHAPE=f"1024,4,{ppc},4")
        cmd = [sys.executable, os.path.join(HERE, "rot_read.py"), "--kind", "read", "--d-mib", "100",
               "--r", "1,3,8", "--lhints", "none,.cg", "--orders", "fwd", "--repeats", str(repeats),
               "--out", out, "--tag", f"_ppc{ppc}"]
        subprocess.run(cmd, check=True, env=env, cwd=HERE)
        print(f"ppc {ppc} done", flush=True)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for p in glob.glob(os.path.join(out, "rows_read_*_ppc*.jsonl")):
        rows += [json.loads(l) for l in open(p) if l.strip()]
    g = {}
    for r in rows:
        g.setdefault((r["ppc"], r["lhint"], r["r"]), []).append(r)
    table = []
    for (ppc, hint, rr), rs in sorted(g.items()):
        med = lambda f: float(np.median([x[f] for x in rs if f in x]))
        hbm_bytes = med("hbm_bytes_per_dispatch")
        dram_gbps = med("dram_gbps")
        table.append(dict(ppc=ppc, hint=hint, r=rr, kernel_gbps=med("kernel_gbps"), hbm_over_d=med("hbm_over_d"),
                          hbm_w=med("hbm_w"), dram_gbps=dram_gbps,
                          hbm_pj_per_dram_byte=med("hbm_w") / (dram_gbps * 1e9) * 1e12,
                          hbm_pj_per_kernel_byte=med("hbm_w") / (med("kernel_gbps") * 1e9) * 1e12,
                          socket_w=med("socket_w"), us=med("us"), n=len(rs)))
    json.dump(table, open(os.path.join(out, "summary.json"), "w"), indent=1)
    L = ["| programs per CU | hint | r | kernel GB/s | HBM/D | HBM power (W) | HBM pJ per DRAM byte | "
         "HBM pJ per kernel byte |", "|---|---|---|---|---|---|---|---|"]
    for t in table:
        L.append(f"| {t['ppc']} | {t['hint']} | {t['r']:g} | {t['kernel_gbps']:.0f} | {t['hbm_over_d']:.3f} | "
                 f"{t['hbm_w']:.1f} | {t['hbm_pj_per_dram_byte']:.2f} | {t['hbm_pj_per_kernel_byte']:.2f} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for hint, c in (("default", "tab:blue"), (".cg", "tab:red")):
        for rr, mk in ((1, "s"), (3, "^"), (8, "o")):
            ts = sorted([t for t in table if t["hint"] == hint and t["r"] == rr], key=lambda t: t["kernel_gbps"])
            if not ts:
                continue
            x = [t["kernel_gbps"] / 1e3 for t in ts]
            axs[0].plot(x, [t["hbm_over_d"] for t in ts], mk + "-", color=c, ms=5, lw=1, label=f"{hint}, r = {rr}")
            axs[1].plot(x, [t["hbm_pj_per_kernel_byte"] for t in ts], mk + "-", color=c, ms=5, lw=1,
                        label=f"{hint}, r = {rr}")
    axs[0].set(xlabel="kernel bandwidth (TB/s), from 1 to 8 programs per CU", ylabel="HBM bytes per dispatch / D",
               title="firmware HBM traffic against bandwidth (D = 100 MiB read)")
    axs[1].set(xlabel="kernel bandwidth (TB/s)", ylabel="HBM energy per kernel byte (pJ)",
               title="HBM energy per byte the kernel reads")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cg_check.png"), dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/rotating/cg_check")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if not a.plot:
        run(out, a.repeats)
        # L2 latency in the same session: read D = 100 MiB, fwd, default r = 1, 3, 8 and .cg r = 1, 3, 8
        subprocess.run([sys.executable, os.path.join(HERE, "rot_pmc.py"), "--out", os.path.join(out, "pmc"),
                        "--only", "0,3,7,16,17,18"], check=True, cwd=HERE)
    plot(out)


if __name__ == "__main__":
    main()
