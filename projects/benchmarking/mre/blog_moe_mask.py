"""Blog sweep, mistake 7, fifth follow-up: MoE padding rows, repeated or masked, in a real prefill kernel.

tokenspeed's gfx950 BF16 MoE prefill route GEMMs (timing_common.tokenspeed_moe) at Kimi K3's routed
expert shape: latent input 3584, expert hidden 3072, 896 experts, top-16, under 8-way expert
parallelism (this GPU holds experts 0 to 111 and computes only the routes to them). Each expert's
routes are packed into 256-row tiles plus at most one 128-row remainder tile. Two correct kernels:
  shipped  the padding rows load token 0 (stage 1) or route 0 (stage 2)
  masked   the same kernels with a row mask on every load of A: the padding rows are zero-filled
both on the same inputs and routing, per round-number prefill batch. The routing is random top-16
over all 896 experts; the padding it leaves is computed afterwards from the route counts. Inputs and
routing rotate over COPIES sets, the expert weights (7.4 GB a set) over WEIGHT_COPIES. One timed
dispatch is one call of the route kernels (zeroing, alignment, stage 1, stage 2). No clock cap.

    HIP_VISIBLE_DEVICES=4 python3 blog_moe_mask.py          # -> results/blog/moe_mask/
    python3 blog_moe_mask.py --summary
"""

import blog_common as bc

HIDDEN, INTER, EXPERTS, TOPK, EP = 3584, 3072, 896, 16, 8
LOCAL = EXPERTS // EP
COPIES, WEIGHT_COPIES = 8, 2
GROUPS = {
    f"k3_t{t}": dict(tokens=t, conds=["shipped", "masked"], baseline="shipped",
                     label=f"Kimi K3 routed experts (latent 3584, hidden 3072, 896 experts, top-16, EP8: "
                           f"{LOCAL} local), {t} tokens, BF16, tokenspeed route GEMMs.")
    for t in (4096, 8192, 16384)
}


def pad_rows(n, big=256):
    r = n % big
    return 0 if r == 0 else (big - r if r > big // 2 else big // 2 - r)


def build(spec):
    import torch

    from timing_common import tokenspeed_moe as tm
    T = GROUPS[spec["group"]]["tokens"]
    g = torch.Generator(device="cuda").manual_seed(spec["seed"])
    ws = [(torch.randn(LOCAL, 2 * INTER, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g) * 0.02,
           torch.randn(LOCAL, HIDDEN, INTER, device="cuda", dtype=torch.bfloat16, generator=g) * 0.02)
          for _ in range(WEIGHT_COPIES)]
    sets, pads = [], []
    for c in range(COPIES):
        x = torch.randn(T, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g)
        ids = torch.rand(T, EXPERTS, device="cuda", generator=g).argsort(dim=1)[:, :TOPK].to(torch.int32).contiguous()
        out = torch.empty(T * TOPK, HIDDEN, device="cuda", dtype=torch.bfloat16)
        counts = torch.bincount(ids.flatten().long(), minlength=EXPERTS)[:LOCAL].tolist()
        p = sum(pad_rows(n) for n in counts)
        pads.append(dict(routes=sum(counts), pad_rows=p, padding=p / (sum(counts) + p),
                         rows_per_expert=sum(counts) / LOCAL))
        sets.append((x, ids, out))
    mods = {c: tm.load(masked=c == "masked") for c in spec["conds"]}

    def launchers(mod):
        fns = []
        for c, (x, ids, out) in enumerate(sets):
            w13, w2 = ws[c % WEIGHT_COPIES]
            fns.append(lambda x=x, ids=ids, out=out, w13=w13, w2=w2:
                       mod.launch_gluon_bf16_moe_routes_prefill_gfx950(x, w13, w2, ids, 0, out))
        return fns

    ref = {}
    for c, mod in mods.items():
        x, ids, out = sets[0]
        mod.launch_gluon_bf16_moe_routes_prefill_gfx950(x, ws[0][0], ws[0][1], ids, 0, out)
        torch.cuda.synchronize()
        ref[c] = out.clone()
    identical = all(torch.equal(ref[spec["conds"][0]], v) for v in ref.values())
    assert identical, "the masked kernel's routes differ from the shipped kernel's"
    conds = [bc.graph_cond(c, launchers(m), meta=dict(kernel="tokenspeed_bf16_moe_routes_prefill", tokens=T))
             for c, m in mods.items()]
    mean = lambda k: sum(p[k] for p in pads) / len(pads)
    return conds, dict(tokens=T, hidden=HIDDEN, inter=INTER, experts=EXPERTS, topk=TOPK, ep=EP, local=LOCAL,
                       copies=COPIES, weight_copies=WEIGHT_COPIES, outputs_identical=identical, pads=pads,
                       padding=mean("padding"), rows_per_expert=mean("rows_per_expert"),
                       flops=2 * mean("routes") * HIDDEN * 3 * INTER)


if __name__ == "__main__":
    bc.main(__file__, "moe_mask", GROUPS, build,
            "MoE padding rows, repeated or masked, in tokenspeed's BF16 prefill route GEMMs (MI355X)",
            intro=["Same inputs, weights and routing for both kernels; the outputs are checked to be identical "
                   "before timing. Padding: the share of the rows the GEMMs compute that are padding, from the "
                   "route counts of the local experts, averaged over the rotated routing sets."],
            label="kernel")
