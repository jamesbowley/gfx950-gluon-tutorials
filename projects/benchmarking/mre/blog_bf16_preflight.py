"""Preflight of the BF16 reruns (docs/blog/drafts/kernel-timing/revised-a-v2/BF16_RUN_PLAN.md, step 1).

Per kernel (stop_common's gemm_pb_bf16, gemm_lp_bf16, skinny64_bf16), one process:
  dtypes       the A, B and C tensors the kernel runs on, and the MFMA instructions of its compiled code
               (BF16: v_mfma_f32_*_bf16)
  correctness  the first launch against an FP32 matmul of the same inputs
  power limit  its per-tensor rotating ring as a graph of at least 4 ms, replayed back to back for SOLO_S
               after the GPU idled until its socket temperature stopped falling (up to COOL_MAX_S); the
               fraction of firmware ticks at the power limit (PPT) from SKIP_S on

    HIP_VISIBLE_DEVICES=7 python3 blog_bf16_preflight.py --out results/blog/preflight_bf16_dec17   # ~12 min
    python3 blog_bf16_preflight.py --summary --out results/blog/preflight_bf16_dec17
"""

import argparse
import glob
import json
import os
import re
import time

import numpy as np

import blog_common as bc
import stop_common as sc

KERNELS = ["gemm_pb_bf16", "gemm_lp_bf16", "skinny64_bf16"]
SOLO_S = 120.0
SKIP_S = 2.0
COOL_MAX_S = 120.0
PB_MIN_PPT = 0.95
LP_MAX_PPT = 0.10


def checks(name):
    """dtypes, MFMA instructions and the error of one launch on one set of inputs."""
    import torch
    from timing_common import rotation
    spec = sc.KERNELS[name]
    t = {}
    for i, (k, (shape, dtype, filled)) in enumerate(rotation.tensors_of(spec).items()):
        torch.manual_seed(1009 * i)
        t[k] = rotation.fill(k, shape, dtype, "randn") if filled else torch.empty(shape, device="cuda", dtype=dtype)
    launch, _, info = rotation.launch_of(spec, t)
    t["C"].fill_(float("nan"))
    compiled = launch()
    torch.cuda.synchronize()
    ref = t["A"].float() @ t["B"].float().T
    y = t["C"].float()
    asm = compiled.asm.get("amdgcn", "") if hasattr(compiled, "asm") else ""
    mfma = sorted(set(re.findall(r"v_mfma_\w+", asm)))
    return dict(dtypes={k: str(v.dtype) for k, v in t.items()}, mfma=mfma,
                bf16_mfma=bool(mfma) and all(m.endswith("bf16") for m in mfma),
                rel_l2=float((y - ref).norm() / ref.norm()), max_abs_err=float((y - ref).abs().max()),
                ref_max_abs=float(ref.abs().max()), nan=bool(torch.isnan(y).any()), kernel_name=info["name"])


def worker(spec):
    import torch
    from timing_common import boundary
    out, tag, name = spec["out"], spec["tag"], spec["kernel"]
    meta = dict(spec, checks=checks(name))
    torch.cuda.empty_cache()
    launchers, info = sc.build(name)
    g, n, t = sc.graph(launchers)
    meta.update(info=info, n=n, us_estimate=t, gpu=bc.gpu_identity(spec["bdf"]), git=bc.git_state())
    torch.cuda.synchronize()
    seconds = SOLO_S * spec["scale"]
    with sc.Recording(out, tag, spec["bdf"]) as rec:
        time.sleep(bc.IDLE_S)
        r = boundary.run(g, seconds)
        time.sleep(bc.IDLE_S)
    sc.save_replays(out, tag, r, rec.t_ref_ns)
    meta.update(replays=int(len(r["us"])), us=float(r["us"].mean() / n), env=sc.environment())
    sc.save_json(os.path.join(out, tag + ".json"), meta)


def row(out, tag):
    m, r = sc.load_replays(out, tag)
    p = sc.load_pm(os.path.join(out, tag + "_pm.npz"))
    t0, t1 = r["start_s"][0], r["end_s"][-1]
    w = bc.pm_window(p, t0 + SKIP_S * m["scale"], t1)
    us = sc.mean_between(r, SKIP_S * m["scale"], sc.duration(r))
    flops = m["info"].get("flops", 0)
    return dict(tag=tag, kernel=m["kernel"], bdf=m["bdf"], pmfw=hex(int(p["pmfw_version"])), checks=m["checks"],
                us=us, tflops=flops / us / 1e6 if flops else None, ppt=w.get("ppt"), clk_mhz=w.get("clk_mhz"),
                socket_w=w.get("socket_w"), socket_c=w.get("socket_c"), limit_w=w.get("limit_w"),
                cooling=m.get("cooling"), seconds=sc.duration(r))


def summary(out):
    tags = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(out, "*.json")) if "summary" not in f)
    rows = [row(out, t) for t in tags]
    L = ["# BF16 preflight (MI355X)", "",
         f"Per kernel: one set of inputs checked against an FP32 matmul; then its rotating ring as a 4 ms graph, back to "
         f"back for {SOLO_S:g} s after the GPU cooled (up to {COOL_MAX_S:g} s). PPT: fraction of firmware ticks at the "
         f"power limit from {SKIP_S:g} s on.", ""]
    L += sc.md_table(["kernel", "BDF", "PMFW", "A / B / C", "MFMA", "rel L2 vs FP32", "us", "TFLOPS", "PPT",
                      "clock MHz", "socket W", "socket C", "limit W", "s"],
                     [[x["kernel"], x["bdf"], x["pmfw"], " / ".join(x["checks"]["dtypes"].values()),
                       ", ".join(x["checks"]["mfma"]), f"{x['checks']['rel_l2']:.2e}", f"{x['us']:.3f}",
                       sc.fmt(x["tflops"], ".0f"), sc.fmt(x["ppt"], ".3f"), sc.fmt(x["clk_mhz"], ".0f"),
                       sc.fmt(x["socket_w"], ".0f"), sc.fmt(x["socket_c"], ".1f"), sc.fmt(x["limit_w"], ".0f"),
                       f"{x['seconds']:.0f}"] for x in rows])
    stops = []
    for x in rows:
        c = x["checks"]
        if not c["bf16_mfma"] or set(c["dtypes"].values()) != {"torch.bfloat16"} or c["nan"] or c["rel_l2"] > 0.01:
            stops.append(f"{x['kernel']}: dtype, MFMA or correctness check failed ({c})")
        if x["kernel"] == "gemm_pb_bf16" and (x["ppt"] or 0) < PB_MIN_PPT:
            stops.append(f"gemm_pb_bf16 at the power limit {100 * (x['ppt'] or 0):.1f}% of the time, below "
                         f"{100 * PB_MIN_PPT:.0f}%")
        if x["kernel"] == "gemm_lp_bf16" and (x["ppt"] or 0) > LP_MAX_PPT:
            stops.append(f"gemm_lp_bf16 at the power limit {100 * x['ppt']:.1f}% of the time, above "
                         f"{100 * LP_MAX_PPT:.0f}%")
    L += ["", "**Stop conditions:** " + ("; ".join(stops) if stops else "none met, go ahead."), ""]
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(dict(rows=rows, stops=stops), open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(txt)
    return stops


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default=",".join(KERNELS))
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the solo run and the cooling limit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if not a.summary:
        specs = [dict(tag=k, kernel=k, scale=a.scale, cool=True) for k in a.kernels.split(",")]
        sc.run_specs(__file__, specs, a.out, cool_max_s=COOL_MAX_S * a.scale,
                     describe=lambda m: f"{m['us']:.3f} us, {m['checks']['mfma']}, rel L2 {m['checks']['rel_l2']:.1e}")
    stops = summary(a.out)
    raise SystemExit(1 if stops else 0)


if __name__ == "__main__":
    main()
