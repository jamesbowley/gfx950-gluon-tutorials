"""MRE: one buffer read again and again, with no other traffic. How much of each read comes from cache,
and from which cache, for each load hint?

Every launch reads the whole buffer of S MiB in 16 KiB chunks; workgroup p reads chunks p + start,
p + start + P, ... (P workgroups, 1,024 by default as in the read64 test kernel). Hints, with the bits
Triton sets on gfx950:
  default, .ca   no bits
  .cg            nt sc0: L2 hit-stream and miss-stream; the Infinity Cache doesn't install a miss
  .cv            sc0 sc1
Workgroups go round-robin over the 8 XCDs, and each XCD has its own L2, while the Infinity Cache is
shared. So:
  same XCD   start 0 every launch: a chunk is read on the same XCD every launch
  2 XCDs     start alternates 0, 1: a chunk is read on its XCD every second launch, on the
             neighbouring one in between
  8 XCDs     start cycles 0 to 7: a chunk is read on each XCD in turn, on the same one once in 8
Reuse in the Infinity Cache doesn't depend on the XCD; reuse in L2 can only happen on the XCD that
read the chunk before, so it falls to about 1/2 and 1/8 if it lives in L2.

Each point: a 1 GiB default-load flush, 0.5 s of warm-up, 1 s of the firmware HBM counter
(common/measure.py), --repeats times round-robin; the lowest repeat is kept, because the counter
covers the whole GPU and other processes' traffic can only add to it. Printed: HBM per read over S,
and MiB per read served from cache (S - HBM).

    HIP_VISIBLE_DEVICES=4 python mre_l2_residue.py --tag r0        # ~9 min
    HIP_VISIBLE_DEVICES=4 python mre_l2_residue.py --quick         # ~1.5 min
    python mre_l2_residue.py --plot                                # fig1_l2_residue.png
"""

import argparse
import collections
import glob
import json
import os
import subprocess

import triton
import triton.language as tl

MIB = 2**20
CH = 4096  # fp32 per chunk (16 KiB), one load per workgroup per iteration, as in read64
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "mi355x", "l2_residue")
SIZES = [8, 16, 32, 48, 64, 128, 256, 384, 512, 1024]
HINTS = {"default": "", ".ca": ".ca", ".cg": ".cg", ".cv": ".cv"}
MAPPINGS = {"same XCD": [0], "2 XCDs": [0, 1], "8 XCDs": list(range(8))}  # start offset of launch j: [j % len]
QUICK = dict(sizes=[32, 64, 256, 1024], hints=["default", ".cg", ".cv"])


@triton.jit
def read_kernel(x_ptr, out_ptr, n_c, start, CH: tl.constexpr, NPROG: tl.constexpr, CACHE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, CH)
    acc = tl.zeros([CH], dtype=tl.float32)
    for c in range(pid, n_c, NPROG):
        off = ((c + start) % n_c).to(tl.int64) * CH
        acc += tl.load(x_ptr + off + offs, cache_modifier=CACHE)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def busy_gpus():
    """GPUs with GFX activity of 5% or more in one amd-smi poll (None if amd-smi is not available)."""
    try:
        out = subprocess.run(["amd-smi", "monitor", "-u", "-w", "1", "-i", "1"], capture_output=True, text=True,
                             timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return [l.split()[1] for l in out.splitlines()
            if len(l.split()) > 5 and l.split()[1].isdigit() and float(l.split()[5]) >= 5]


def run(a):
    import torch

    from common import measure
    from common import pm_sampler as pm

    busy = busy_gpus()
    if busy:
        print(f"WARNING: GPUs {', '.join(busy)} are busy; their traffic adds to the HBM counter of a shared GPU")
    sizes = QUICK["sizes"] if a.quick else [int(s) for s in a.sizes.split(",")]
    hints = QUICK["hints"] if a.quick else a.hints.split(",")
    P = a.programs
    bdf = pm.bdf_of_current_device()
    out = torch.empty(P, device="cuda")
    bufs = {s: torch.randn(s * MIB // 4, device="cuda") for s in sizes}
    flush_buf = torch.randn(1024 * MIB // 4, device="cuda")

    def launch(x, start, cache):
        n_c = x.numel() // CH
        return lambda: read_kernel[(P,)](x, out, n_c, start, CH=CH, NPROG=P, CACHE=cache, num_warps=4)

    def flush():
        launch(flush_buf, 0, "")()
        torch.cuda.synchronize()

    for s in sizes:  # the sum checks the kernel reads every chunk once
        for h in hints:
            launch(bufs[s], 1, HINTS[h])()
            torch.cuda.synchronize()
            ref, got = bufs[s].double().sum().item(), out.double().sum().item()
            assert abs(got - ref) <= 1e-3 * max(1.0, abs(ref)) + 1e-2 * bufs[s].numel() ** 0.5, (s, h, got, ref)

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"rows_{a.tag}.jsonl")
    pts = [(s, h, m) for s in sizes for h in hints for m in MAPPINGS]
    hbm = collections.defaultdict(list)
    for rep in range(a.repeats):
        for s, h, m in pts:
            fs = [launch(bufs[s], st, HINTS[h]) for st in MAPPINGS[m]]
            r = measure.measure(fs, bdf, flush=flush, warmup=0.5, seconds=1.0, min_busy=50.0)
            hbm[(s, h, m)].append(r["hbm_per_dispatch"])
            with open(path, "a") as f:
                f.write(json.dumps(dict(tag=a.tag, bdf=bdf, size_mib=s, hint=h, mapping=m, repeat=rep,
                                        programs=P, **r)) + "\n")
    for h in hints:
        print(f"\n{h} loads ({P} workgroups): HBM per read over S, and MiB per read served from cache")
        print(f"{'S (MiB)':>8s}" + "".join(f"  {m + ': HBM/S':>16s} {'from cache':>12s}" for m in MAPPINGS))
        for s in sizes:
            line = f"{s:8d}"
            for m in MAPPINGS:
                v = hbm[(s, h, m)]
                lo = min(v)
                flag = "*" if (max(v) - lo) / (s * MIB) > 0.02 else " "
                line += f"  {lo / (s * MIB):16.3f} {(s * MIB - lo) / MIB:8.1f} MiB{flag}"
            print(line)
    print(f"\nThe lowest of {a.repeats} repeats; * where they differ by more than 0.02 of S. From cache = S - HBM "
          f"(the {P * 4 // 1024} KiB of partial sums written per read are not subtracted).")


def plot(a):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for f in sorted(glob.glob(os.path.join(a.out, "rows_*.jsonl"))):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    best = {}
    for r in rows:
        k = (r["hint"], r["mapping"], r["size_mib"])
        best[k] = min(best.get(k, float("inf")), r["hbm_per_dispatch"])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sizes = sorted({k[2] for k in best})
    ax.plot(sizes, sizes, color="0.5", ls=":", lw=1, label="all of S from cache")
    ax.axhline(32, color="0.5", ls="--", lw=0.8, label="32 MiB: all of L2 (8 XCDs x 4 MiB)")
    ax.axvline(256, color="0.6", lw=0.8)
    ax.text(262, 0.6, "256 MiB\nInfinity Cache", fontsize=8, color="0.35")
    color = {"default": "C0", ".ca": "C9", ".cg": "C3", ".cv": "C2"}
    for h in [h for h in HINTS if any(k[0] == h for k in best)]:
        for m, ls, mk in (("same XCD", "-", "o"), ("2 XCDs", "--", "s"), ("8 XCDs", ":", "^")):
            pts = sorted((s, max(0.0, (s * MIB - v) / MIB)) for (hh, mm, s), v in best.items() if hh == h and mm == m)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color[h], ls=ls, marker=mk, ms=4, lw=1.3,
                        label=f"{h}, {m}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_ylim(-0.1, 2048)
    ax.set_xlabel("buffer size S, read again and again (MiB)")
    ax.set_ylabel("MiB per read served from cache (S - HBM)")
    ax.set_title("One buffer re-read with no other traffic: where the reuse comes from", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    path = os.path.join(a.out, "fig1_l2_residue.png")
    fig.savefig(path, dpi=130)
    print(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default=",".join(str(s) for s in SIZES))
    ap.add_argument("--hints", default=",".join(HINTS))
    ap.add_argument("--programs", type=int, default=1024)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="4 sizes x 3 hints, about 1 min")
    ap.add_argument("--plot", action="store_true", help="only make the figure from the rows in --out")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    plot(a) if a.plot else run(a)


if __name__ == "__main__":
    main()
