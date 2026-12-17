"""Blog sweep, mistake 7, third follow-up: a kernel whose atomics depend on the data.

Two AITER kernels that count the tokens per expert with atomics:
  routing   the Triton MoE routing (aiter.ops.triton.moe.moe_routing.routing): per-CTA sums, then one
            tl.atomic_add per expert on a histogram
  align     aiter.moe_align_block_size (csrc/kernels/moe_align_block_size_kernels.cu): one workgroup, an
            LDS atomicAdd per token, then another per token for its write position
Timed here on router logits whose top-k is spread evenly over the experts (normal logits) or piles onto a
few hot experts (a bias added to them), with several copies rotated so the input is not reused from one
call to the next. One CUDA graph of CALLS calls, timed with events.

    HIP_VISIBLE_DEVICES=5 PYTHONPATH=../../../../aiter python3 blog_hist_atomic.py [--kernels routing,align]
"""

import json
import os

import torch

from aiter.ops.triton.moe.moe_routing.routing import routing

TOKENS, EXPERTS, TOPK = 8192, 256, 8
COPIES, CALLS, REPS = 16, 64, 20
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "blog", "hist_atomic")


def logits(how, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(TOKENS, EXPERTS, device="cuda", generator=g)
    if how.startswith("hot"):   # hotN: every token's top-k falls in the same N experts
        x[:, :int(how[3:])] += 8.0
    elif how == "zipf":         # popularity falling as 1/rank, a skew between the two
        x += torch.log(1.0 / torch.arange(1, EXPERTS + 1, device="cuda")) * 2.0
    return x.to(torch.bfloat16)


def align_call(block_m=64):
    import aiter
    numel = TOKENS * TOPK
    pad = numel + EXPERTS * (block_m - 1)
    sorted_ids = torch.empty(pad, dtype=torch.int32, device="cuda")
    expert_ids = torch.empty(-(-pad // block_m), dtype=torch.int32, device="cuda")
    token_nums = torch.empty(EXPERTS, dtype=torch.int32, device="cuda")
    post_pad = torch.empty(1, dtype=torch.int32, device="cuda")

    def call(x):
        aiter.moe_align_block_size(x, EXPERTS, block_m, sorted_ids, expert_ids, token_nums, post_pad)
    return call


def time_case(how, kernel):
    xs = [logits(how, s) for s in range(COPIES)]
    if kernel == "align":
        xs = [torch.topk(x.float(), TOPK, dim=1).indices.to(torch.int32) for x in xs]
        fn = align_call()
    else:
        fn = lambda x: routing(x, TOPK)
    fn(xs[0])
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g):
        for i in range(CALLS):
            fn(xs[i % COPIES])
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    us = []
    for _ in range(REPS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        us.append(a.elapsed_time(b) * 1e3 / CALLS)
    ids = torch.topk(logits(how, 0).float(), TOPK, dim=1).indices
    hist = torch.bincount(ids.flatten(), minlength=EXPERTS)
    return dict(kernel=kernel, how=how, us_median=sorted(us)[len(us) // 2], us_min=min(us), us_max=max(us),
                max_tokens_per_expert=int(hist.max()), experts_used=int((hist > 0).sum()))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="routing", help="comma separated: routing, align (align JIT-builds "
                    "AITER's module_moe_asm, which needs pybind11)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    res = []
    for kernel in a.kernels.split(","):
        rs = [time_case(h, kernel) for h in ("uniform", "zipf", "hot32", "hot8")]
        for r in rs:
            r["vs_uniform_pct"] = 100 * (r["us_median"] / rs[0]["us_median"] - 1)
            print(f"{kernel:8s} {r['how']:8s} {r['us_median']:8.2f} us ({r['vs_uniform_pct']:+6.1f}%)  "
                  f"busiest expert {r['max_tokens_per_expert']:6d} tokens, {r['experts_used']} experts used")
        res += rs
    json.dump(dict(tokens=TOKENS, experts=EXPERTS, topk=TOPK, copies=COPIES, calls=CALLS, reps=REPS, results=res),
              open(os.path.join(OUT, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
