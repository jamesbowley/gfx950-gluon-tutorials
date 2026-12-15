"""Paired MI355X BF16 cold starts and pauses for the kernel-timing post.

From mre/, on an idle GPU with default clocks and the AITER checkout on PYTHONPATH:
    ROCR_VISIBLE_DEVICES=5 python blog_bf16_timing.py cold --out results/blog/bf16_timing/cold
    ROCR_VISIBLE_DEVICES=2 python blog_bf16_timing.py gap --out results/blog/bf16_timing/gap
    ROCR_VISIBLE_DEVICES=2 python blog_bf16_timing.py gap --skinny64 --out results/blog/bf16_timing/gap64

The gap64 rerun uses one complete weight rotation per reference and probe replay.
One GPU per experiment. Rerun the same command to resume.
For a separate sensitivity check, pass --only TAG [TAG ...] --out NEW.
Keep both sets of results.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np

import blog_common as bc
import power_limit as pl
import stop_common as sc


def trials(kind, kernel):
    for rep in range(3 if kind == "cold" else 6):
        gaps = [None] if kind == "cold" else ([0, 1, 2, 3, 4, 5, 10, 20] if rep < 3 else [2, 3, 4, 5])
        random.Random(2718 + rep).shuffle(gaps)
        for gap in gaps:
            label = "cold" if gap is None else f"gap{gap}ms"
            yield f"{kernel}_{label}_r{rep}", rep, gap


def run(out, kind, kernel, device, only, fine_n):
    import torch
    from timing_common import graph_time, rotation

    pending = []
    for tag, rep, gap in trials(kind, kernel):
        if only and tag not in only:
            continue
        path = out / f"{tag}.json"
        if path.exists():
            prior = json.loads(path.read_text())
            if prior["bdf"] != device["bdf"] or prior["dtype"] != "bfloat16" or prior["fine_n"] != fine_n:
                raise ValueError(f"incompatible existing results: {path}")
        else:
            pending.append((tag, rep, gap))
    if not pending:
        return
    spec = dict(bc.kernel_spec(kernel), dtype="bfloat16")
    launchers, info = rotation.build(spec, seed=0)
    sc.flush_read()
    full, n, estimate = sc.graph(launchers)
    assert n % len(launchers) == 0 and len(launchers) % fine_n == 0
    if fine_n == 64:
        assert len(launchers) == info["period"] == 64
    fine = [graph_time._graph(launchers[i:i+fine_n], fine_n) for i in range(0, len(launchers), fine_n)]
    for graph in fine:
        graph.replay()
    torch.cuda.synchronize()

    def phase(name, seconds, short=False):
        return dict(name=name, kind="run", graphs=fine if short else [full], n=fine_n if short else n, seconds=seconds)

    print(kernel, info["name"], f"{n} full / {fine_n} fine launches, estimate {estimate:.3f} us", flush=True)
    pl.chain([phase("warmup", 15)], max_inflight=32)
    for tag, rep, gap in pending:
        meta = dict(tag=tag, kind=kind, kernel=kernel, spec=spec, dtype=spec["dtype"], rep=rep,
                    bdf=device["bdf"], gap=None if gap is None else gap / 1000, seed=0,
                    env=sc.environment(), n_full=n, fine_n=fine_n, info=info, max_inflight=32,
                    utc=datetime.now(timezone.utc).isoformat())
        if kind == "cold":
            ops = [phase("fine_start", 2, True), phase("full", 300), phase("ref", 2, True)]
            meta["cooling"] = sc.cool_down(device["bdf"])
        else:
            ops = [phase("heat", 29), phase("ref", 1, True)]
            if gap:
                ops.append(dict(name="idle", kind="idle", seconds=gap / 1000, n=0))
            ops.append(phase("probe_fine", 1, True))
        meta["ops"] = [{k: v for k, v in op.items() if k != "graphs"} for op in ops]
        with sc.Recording(str(out), tag, device["bdf"]) as rec:
            time.sleep(1)
            if kind == "cold":
                meta["deep_wait"] = pl.wait_deep_idle(device["bdf"])
            r = pl.chain(ops, max_inflight=32, audit_queue=True)
            time.sleep(1)
        offset = (r["t0_ns"] - rec.t_ref_ns) / 1e9
        np.savez_compressed(out / f"{tag}_spans.npz", us=r["us"], seg=r["seg"], busy=r["busy"],
                            start_offset_s=offset, host_s=(r["host_ns"] - rec.t_ref_ns) / 1e9)
        meta.update(idle_host_s=r["idle_host_s"], spans=len(r["us"]), late=int((r["busy"] == 0).sum()))
        sc.save_json(str(out / f"{tag}.json"), meta)
        print(tag, "spans", meta["spans"], "late submissions", meta["late"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["cold", "gap"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skinny64", action="store_true", help="repeat only GLM-5 pauses with 64 launches per graph")
    parser.add_argument("--only", nargs="+", help="repeat selected trial tags in a fresh output directory")
    args = parser.parse_args()
    if args.skinny64 and args.kind != "gap":
        parser.error("--skinny64 is only for the pause sweep")
    kernels = ("glm5_m64",) if args.skinny64 else ("glm5_m64", "gemm_pb")
    tags = {tag for kernel in kernels for tag, _, _ in trials(args.kind, kernel)}
    if args.only and not set(args.only) <= tags:
        parser.error(f"unknown tags: {set(args.only) - tags}")
    bdf = sc.visible_bdf()
    if bc.busy(bdf) or bc.clock_state(bdf)["perf_level"] != "auto":
        raise RuntimeError(f"Select an idle GPU running at default clocks: {bdf}")
    import aiter
    device = bc.gpu_identity(bdf)
    if sc.environment()["bdf"] != bdf:
        raise RuntimeError("Visible GPU changed")
    args.out.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(["git", "-C", str(Path(aiter.__file__).parent),
                                        "rev-parse", "HEAD"], text=True).strip()
    sc.save_json(str(args.out / f"device_{time.time_ns()}.json"),
                 dict(device=device, env=sc.environment(), aiter=revision, source=bc.git_state()))
    print(bdf, revision, flush=True)
    for kernel in kernels:
        run(args.out, args.kind, kernel, device, args.only, 64 if args.skinny64 else 4)


if __name__ == "__main__":
    main()
