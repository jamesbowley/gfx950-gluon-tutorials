"""Blog sweep, the boost after idle time: an isolated kernel after a gap, timed without the trace.

blog_neighbours.py timed its host gaps with the kernel trace (an isolated dispatch, which the trace reads high
for large reads, timing_notes.md "Isolated against back-to-back") or with an event pair around every dispatch
(which times the gap and the wake-up, not the kernel). This puts the gap on the GPU instead, the MI450 study's
method (gfx12 update_2215_mi450.md, mistake 2): no host and no trace in the timed region.

Per target kernel, one process, the paired-block protocol of blog_common (baseline none):
  none          the target's own rotating ring as a graph of at least 4 ms, back to back
  gap<t>        one graph: bursts of BURST target dispatches, each burst followed by a spin kernel on one
                workgroup that lasts t on the GPU's constant 100 MHz clock (blog_neighbours.spin_launch; next to
                no power, but the GPU never enters its idle state, so this is a near-idle gap, as on MI450),
                t = 10 us, 100 us, 1 ms, 5 ms, 20 ms; the time per target from the replay's event span
  spin<t>       a graph of the same spin alone: its own time per dispatch, launch transition included
  null<t>       bursts of BURST empty kernels, each burst followed by the same spin (the subtraction's control)
  empty         empty kernels back to back
The targets' own time after a gap of t: gap<t> - spin<t> / BURST, per measured round, against none in the same
round. A burst rather than one dispatch: the subtraction leaves an error of a few us per gap (the transitions
around a spin differ from those around a target), which a burst of BURST spreads over BURST dispatches; and
on MI355X the boost after a pause lasts about one replay of 4 dispatches (power_clock.md). The firmware
clock and power are the block's means (targets and gap together).

    HIP_VISIBLE_DEVICES=5 python3 blog_gapspin.py          # about 25 min -> results/blog/gapspin/
    python3 blog_gapspin.py --summary
"""

import collections
import math

import numpy as np

import blog_common as bc
import stop_common as sc
from blog_neighbours import spin_launch

TARGETS = ["gemm_pb", "gemm_lp", "read64"]
BURST = 4
GAPS_US = dict(gap10us=10.0, gap100us=100.0, gap1ms=1000.0, gap5ms=5000.0, gap20ms=20000.0)
CONDS = ["none", "empty"] + list(GAPS_US) + ["spin" + g[3:] for g in GAPS_US] + ["null" + g[3:] for g in GAPS_US]
GROUPS = {k: dict(kernel=k, conds=CONDS, baseline="none", label=sc.KERNELS[k]["label"] + ".") for k in TARGETS}


def build(spec):
    k = spec["group"]
    tgt, info = bc.kernel_cond("none", k, seed=spec["seed"])
    target = tgt.keep
    from timing_common import kernels
    empty, _, einfo = kernels.make_empty()
    spins = {}
    conds = []

    def bursts(ls, sp):
        seq = []
        for j in range(math.lcm(len(ls), BURST)):
            seq.append(ls[j % len(ls)])
            if (j + 1) % BURST == 0:
                seq.append(sp)
        return seq

    for c in spec["conds"]:
        if c == "none":
            conds.append(tgt)
            continue
        if c == "empty":
            cond = bc.graph_cond(c, [empty], meta=dict(kernel="empty"))
            cond.keep = ([empty], einfo)
            conds.append(cond)
            continue
        key = c[4:] if c.startswith(("spin", "null")) else c[3:]
        us = GAPS_US["gap" + key]
        if key not in spins:
            spins[key] = spin_launch(us)
        sp = spins[key]
        if c.startswith("gap"):
            seq = bursts(target, sp)
            cond = bc.graph_cond(c, seq, n=lambda d: d * BURST / (BURST + 1), meta=dict(kernel=k, gap_us=us, burst=BURST))
            cond.keep = (seq, target, sp)
        elif c.startswith("null"):
            seq = bursts([empty], sp)
            cond = bc.graph_cond(c, seq, n=lambda d: d * BURST / (BURST + 1), meta=dict(kernel="empty", gap_us=us, burst=BURST))
            cond.keep = (seq, einfo, sp)
        else:
            cond = bc.graph_cond(c, [sp], meta=dict(spin_us=us))
            cond.keep = ([sp],)
        conds.append(cond)
    return conds, dict(kernel=k, kernel_name=info["name"])


def extra(g, m, res):
    """The targets' own time after each gap: gap<t> - spin<t> / BURST, per round, against none in the same round."""
    rows = [r for r in bc.block_rows(*bc.load(m["out"], m["tag"])) if r["round"] >= 0]
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["round"]][r["cond"]] = r["us"]
    tab = []
    for gname, us in GAPS_US.items():
        key = gname[3:]
        sname, nname = "spin" + key, "null" + key
        raw, cor, draw, dcor, resid = [], [], [], [], []
        for rd, d in by.items():
            if not all(x in d for x in (gname, sname, "none")):
                continue
            t = d[gname] - d[sname] / BURST
            raw.append(t)
            draw.append(100 * (t / d["none"] - 1))
            if nname in d and "empty" in d:
                tc = d[gname] - d[nname] + d["empty"]
                cor.append(tc)
                dcor.append(100 * (tc / d["none"] - 1))
                resid.append(BURST * (d[nname] - d["empty"]) - d[sname])
        if not raw:
            continue
        m1, c1 = bc._tci(draw)
        m2, c2 = bc._tci(dcor) if dcor else (float("nan"), float("nan"))
        gr = res.get(gname, {})
        tab.append([gname, f"{us:g}", len(raw), f"{np.mean(raw):.3f}", f"{m1:+.2f} ({c1:.2f})",
                    f"{np.mean(resid):+.2f}" if resid else "", f"{np.mean(cor):.3f}" if cor else "",
                    f"{m2:+.2f} ({c2:.2f})" if dcor else "", sc.fmt(gr.get("clk_mhz"), ".0f"),
                    sc.fmt(gr.get("socket_w"), ".0f"), sc.fmt(gr.get("ppt"), ".2f")])
    L = [f"The targets' own time after a gap, bursts of {BURST}, against none in the same round. 'Minus spin': time "
         f"per target minus the spin alone / {BURST}. 'Residual': what bursts of empty kernels with the same spin take "
         f"beyond {BURST} empty kernels and the spin alone (the transitions around a spin, per gap). 'Corrected': time "
         "per target - time per empty kernel in its bursts + an empty kernel back to back, which removes that "
         "residual (assuming the transitions around a target are those around an empty kernel).", ""]
    L += sc.md_table(["gap", "spin us planned", "rounds", "minus spin us", "minus spin vs none % (95%)",
                      "residual us per gap", "corrected us", "corrected vs none % (95%)", "block clock MHz",
                      "block socket W", "block PPT"], tab)
    return L + [""]


if __name__ == "__main__":
    bc.main(__file__, "gapspin", GROUPS, build,
            "An isolated kernel after a gap, the gap on the GPU (MI355X)",
            intro=[f"Each burst of {BURST} target dispatches is followed by a spin kernel on one workgroup; the targets' own "
                   f"time is the time per target minus the spin's own time / {BURST}, measured in the same rounds. No host gap and no trace in the "
                   "timed region. Clock, power and PPT in the main table are the block's means, target and gap together.",
                   "", "**Correction (blog_readgap.py, 9 Dec):** after gaps of 5 and 20 ms the subtraction is biased. A spin "
                   "timed alone costs 5.1 to 6.9 us more per dispatch than the same spin between other kernels (0.4 us "
                   "at 1 ms), so 'minus spin' reads each target 1.3 to 1.7 us fast at those gaps. The 64 MiB read's "
                   "-11% at 5 and 20 ms is entirely that bias: timed by its own stamps it is unchanged. The empty-kernel "
                   "'corrected' column does not remove it. For the power-bound GEMM, removing 1.27 to 1.31 us gives "
                   "-3.8% (5 ms) and -3.5% (20 ms)."],
            extra=extra)
