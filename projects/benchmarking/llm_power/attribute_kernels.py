"""Kernel attribution per phase from a rocprofv3 --kernel-trace run of phases.py or
train_proxy.py (same phases.json format, sampler running alongside).

    VLLM_ENABLE_V1_MULTIPROCESSING=0 rocprofv3 --kernel-trace --output-format csv \
        -d results/X_trace/rocprof -o trace -- python phases.py --out results/X_trace --min-s 4
    python attribute_kernels.py results/X_trace

The in-process engine (VLLM_ENABLE_V1_MULTIPROCESSING=0) is needed: with the default engine
subprocess, rocprofv3 loses most records when vLLM terminates the engine at shutdown.

Per phase: kernel time / wall time, the share of kernel time per class, and the top kernels.
Per 1 ms pm_metrics window: kernel time per class inside the window, giving each window a
dominant class; power and clock are then averaged by (phase, dominant class).
Writes <dir>/attribution.md and <dir>/attribution.json.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "mre"))
from timing_common import pm_sampler as pm  # noqa: E402

# first match wins: MoE and attention names often contain "gemm"/"mm", and torch.compile's
# fused norm/rope kernels contain "index_select"
CLASSES = [
    ("comm", r"nccl|rccl|all_?reduce|cross_device|custom_ar|allgather|reduce_scatter"),
    ("norm_elementwise", r"^triton_(poi|per|red)_"),
    ("moe", r"moe|fmoe|topkGating|expert|MoeSorting|grouped_mm|grouped_gemm|GroupedGemm|"
            r"indexFuncLargeIndex|indexing_backward|scatter_add|radixSort|DeviceRadixSort|"
            r"bincount|merge_sort|onesweep"),
    ("attention", r"attention|attn|paged_|flash|fmha|_fwd_kernel|_bwd_kernel|reshape_and_cache|"
                  r"mha_|aotriton|bwd_kernel_d|flyc_bwd|flyc_fwd"),
    ("gemm", r"Cijk_|gemm|Gemm|wvSplitK|wv_splitk|hgemm|matmul|_mm_|gemv|ck_tile.*Gemm|bf16gemm"),
    ("norm_elementwise", r"rms|norm|triton_|elementwise|act_and_mul|silu|rotary|rope|copy|fill|"
                         r"reduce|softmax|cat|vectorized|unrolled|adam|Adam|foreach|multi_tensor|"
                         r"cross_entropy|log_softmax|embedding|random|distribution"),
]
CLASS_NAMES = list(dict.fromkeys(c for c, _ in CLASSES)) + ["other"]
_RX = [(c, re.compile(p)) for c, p in CLASSES]


def classify(name):
    for c, rx in _RX:
        if rx.search(name):
            return c
    return "other"


def load_trace(d):
    files = glob.glob(os.path.join(d, "rocprof", "**", "*kernel_trace.csv"), recursive=True)
    if not files:
        sys.exit(f"no kernel_trace.csv under {d}/rocprof")
    parts = [pd.read_csv(f, usecols=["Kernel_Name", "Start_Timestamp", "End_Timestamp"],
                         dtype={"Kernel_Name": "category"}) for f in files]
    df = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    df = df.sort_values("Start_Timestamp", kind="stable", ignore_index=True)
    names = df["Kernel_Name"].astype("category")
    cats = names.cat.categories
    cls_of_cat = np.array([CLASS_NAMES.index(classify(n)) for n in cats])
    code = names.cat.codes.to_numpy()
    cls = cls_of_cat[code]
    cls = expert_gemm_runs(cls)
    return dict(start=df["Start_Timestamp"].to_numpy(np.int64), end=df["End_Timestamp"].to_numpy(np.int64),
                code=code, names=np.asarray(cats), cls=cls)


def expert_gemm_runs(cls, min_run=32):
    """torch._grouped_mm on ROCm launches one hipBLASLt GEMM per expert, with the same names
    as dense GEMMs. Runs of >= min_run back-to-back GEMM dispatches are reclassified as MoE."""
    g = cls == CLASS_NAMES.index("gemm")
    if not g.any():
        return cls
    edges = np.flatnonzero(np.diff(np.concatenate(([0], g.astype(np.int8), [0]))))
    out = cls.copy()
    for s, e in zip(edges[::2], edges[1::2]):
        if e - s >= min_run:
            out[s:e] = CLASS_NAMES.index("moe")
    return out


def busy_before(start, end, t):
    """Sum over kernels of the part of [start, end] before t, for each t (kernels may overlap)."""
    s, e = np.sort(start), np.sort(end)
    cs, ce = np.concatenate(([0], np.cumsum(s, dtype=np.float64))), np.concatenate(([0], np.cumsum(e, dtype=np.float64)))
    i, j = np.searchsorted(s, t), np.searchsorted(e, t)
    return (i * t.astype(np.float64) - cs[i]) - (j * t.astype(np.float64) - ce[j])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.dir, "phases.json")))
    phases = [p for p in meta["phases"] if p.get("kind") != "idle"]
    tr = load_trace(a.dir)
    dur = tr["end"] - tr["start"]
    print(f"{len(dur)} dispatches, {len(tr['names'])} distinct kernels", flush=True)

    files = meta.get("pm_files") or {meta["bdfs"][0]: "pm.npz"}
    w = pm.windows(pm.load(os.path.join(a.dir, next(iter(files.values())))))
    edges = np.concatenate(([w["host_ns"][0] - 1_000_000], w["host_ns"])).astype(np.int64)
    per_cls_win = np.stack([np.diff(busy_before(tr["start"][tr["cls"] == k], tr["end"][tr["cls"] == k], edges))
                            for k in range(len(CLASS_NAMES))], axis=1)  # [windows, classes] ns
    win_ns = np.diff(edges).astype(np.float64)

    out, md = {}, []
    md.append("| phase | kernel/wall | " + " | ".join(CLASS_NAMES) + " |")
    md.append("|---|---:|" + "---:|" * len(CLASS_NAMES))
    tops, dom_rows = [], []
    for p in phases:
        t0, t1 = p["t_start_ns"], p["t_end_ns"]
        m = (tr["start"] >= t0) & (tr["start"] < t1)
        tot = dur[m].sum()
        share = {c: float(dur[m & (tr["cls"] == k)].sum() / tot) if tot else 0.0
                 for k, c in enumerate(CLASS_NAMES)}
        codes, inv = np.unique(tr["code"][m], return_inverse=True)
        ksum = np.bincount(inv, weights=dur[m])
        kcnt = np.bincount(inv)
        order = np.argsort(-ksum)[: a.top]
        pc, pcls = tr["code"][m], tr["cls"][m]
        top = [dict(name=str(tr["names"][codes[i]]),
                    cls=CLASS_NAMES[np.bincount(pcls[pc == codes[i]], minlength=len(CLASS_NAMES)).argmax()],
                    share=float(ksum[i] / tot), count=int(kcnt[i]), mean_us=float(ksum[i] / kcnt[i] / 1e3))
               for i in order]
        rec = dict(dispatches=int(m.sum()), kernel_over_wall=float(tot / (t1 - t0)), class_share=share, top=top)

        wm = (w["host_ns"] >= t0 + 500_000_000) & (w["host_ns"] <= t1)
        dom = per_cls_win[wm].argmax(axis=1)
        idle = per_cls_win[wm].sum(axis=1) < 0.05 * win_ns[wm]
        rec["by_dominant_class"] = {}
        for k, c in enumerate(CLASS_NAMES):
            sel = (dom == k) & ~idle
            if sel.sum() < 20:
                continue
            idx = np.flatnonzero(wm)[sel]
            rec["by_dominant_class"][c] = dict(
                windows=int(sel.sum()), socket_w=float(w["socket_w"][idx].mean()),
                xcd_w=float(w["xcd_w"][idx].mean()), clk_mhz=float(w["clk_mhz"][idx].mean()),
                ppt_pct=float(100 * w["ppt_frac"][idx].mean()),
                class_fill=float(per_cls_win[idx, k].sum() / win_ns[idx].sum()))
            dom_rows.append((p["name"], c, rec["by_dominant_class"][c]))
        out[p["name"]] = rec
        md.append(f"| {p['name']} | {rec['kernel_over_wall']:.2f} | "
                  + " | ".join(f"{100 * share[c]:.1f}" for c in CLASS_NAMES) + " |")
        tops.append(f"\n**{p['name']}** ({rec['dispatches']} dispatches)\n")
        tops += [f"- {t['share'] * 100:5.1f}% {t['cls']:16s} n={t['count']:6d} {t['mean_us']:8.1f} us  "
                 f"`{t['name'][:90]}`" for t in top]

    md.append("\nPower and clock by dominant kernel class (1 ms windows, class with most kernel time; "
              "fill = that class's summed kernel time / window time, above 100 % where kernels "
              "overlap):\n")
    md.append("| phase | dominant class | windows | fill % | socket W | XCD W | clk MHz | PPT % |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for name, c, r in dom_rows:
        md.append(f"| {name} | {c} | {r['windows']} | {100 * r['class_fill']:.0f} | {r['socket_w']:.0f} | "
                  f"{r['xcd_w']:.0f} | {r['clk_mhz']:.0f} | {r['ppt_pct']:.1f} |")
    md.append("\nTop kernels per phase (share of kernel time):")
    md += tops
    text = "\n".join(md)
    open(os.path.join(a.dir, "attribution.md"), "w").write(text + "\n")
    json.dump(out, open(os.path.join(a.dir, "attribution.json"), "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()
