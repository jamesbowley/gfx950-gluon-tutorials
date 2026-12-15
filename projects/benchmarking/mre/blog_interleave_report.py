"""Verify exact launch sequences in a blog_interleave trace and summarize both kernels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import blog_common as bc
import blog_neighbours as bn


def decode_window(st, prefixes, counts):
    """Only use complete, ordered cycles. The trace regions are enabled at graph submission."""
    pattern = [k for k, n in counts.items() for _ in range(n)]
    if not st or len(st) % len(pattern):
        raise ValueError(f"incomplete traced cycle for {counts}: {len(st)} dispatches")
    durations = {k: [] for k in counts}
    for i, (name, start, end) in enumerate(st):
        k = pattern[i % len(pattern)]
        # ROCprofiler can place an end a fraction of a microsecond past the next
        # start on one stream. Verify the dispatch order, not an artificial gap.
        if not name.startswith(prefixes[k]) or end <= start or (i and start < st[i - 1][1]):
            raise ValueError(f"unexpected dispatch {i} for {counts}: {name} [{start}, {end}]")
        durations[k].append((end - start) / 1000)
    span = (st[-1][2] - st[0][1]) / 1000
    return {k: dict(us=float(np.mean(t)), launches=len(t), duty_pct=100 * sum(t) / span)
            for k, t in durations.items()}, span / len(st)


def analyze(out):
    m, z, p = bc.load(str(out), "ratios")
    conds = {c["name"]: c for c in m["conds"]}
    blocks = [r for r in bc.block_rows(m, z, p) if r["round"] >= 0]
    windows = bn.stretches(bn.trace(str(out), "ratios"))
    rows = []
    for r, st in zip(blocks, windows, strict=True):
        tag = r["cond"]
        counts = conds[tag]["counts"]
        t = (st[0][1] - m["t_ref_ns"]) * 1e-9
        end = (st[-1][2] - m["t_ref_ns"]) * 1e-9
        if t < r["t0_s"] - 0.1 or end > r["t1_s"] or t > r["t0_s"] + 1:
            raise ValueError(f"wrong trace window: {tag}, round {r['round']}, {t} to {end}")
        values, trace_wall = decode_window(st, m["prefixes"], counts)
        for k, v in values.items():
            rows.append(dict(condition=tag, round=r["round"], kernel=k, **v,
                             block_socket_w=r["socket_w"], block_mean_clk_mhz=r["clk_mhz"], block_ppt=r["ppt"],
                             trace_wall_us_per_dispatch=trace_wall, block_wall_us_per_dispatch=r["us"]))
    solo = {(r["kernel"], r["round"]): r["us"] for r in rows if r["condition"] == r["kernel"]}
    one_each = {(r["condition"].split("_")[0], r["kernel"], r["round"]): r["us"]
                for r in rows if r["condition"].endswith("_1_1")}
    for r in rows:
        r["solo_us"] = solo[r["kernel"], r["round"]]
        r["change_pct"] = 100 * (r["us"] / r["solo_us"] - 1)
        if len(conds[r["condition"]]["counts"]) == 2:
            baseline = one_each[r["condition"].split("_")[0], r["kernel"], r["round"]]
            r["vs_one_each_pct"] = 100 * (r["us"] / baseline - 1)
        else:
            r["vs_one_each_pct"] = None

    summary = {}
    for tag, cond in conds.items():
        counts = cond["counts"]
        kernels = {}
        for k in counts:
            rs = sorted((r for r in rows if r["condition"] == tag and r["kernel"] == k), key=lambda r: r["round"])
            if [r["round"] for r in rs] != list(range(m["rounds"])):
                raise ValueError(f"missing or duplicate rounds for {tag}/{k}")
            deltas = [r["change_pct"] for r in rs]
            avg, ci = bc._tci(deltas)
            kernels[k] = dict(us=float(np.mean([r["us"] for r in rs])), change_pct=avg,
                              ci95_pp=ci, paired_range_pct=[min(deltas), max(deltas)],
                              duty_pct=float(np.mean([r["duty_pct"] for r in rs])))
            if len(counts) == 2:
                delta, half = bc._tci([r["vs_one_each_pct"] for r in rs])
                kernels[k].update(vs_one_each_pct=delta, vs_one_each_ci95_pp=half)
        # One telemetry record per block, shared by both kernels in a mixed graph.
        measured = [r for r in blocks if r["cond"] == tag]
        telemetry = {key: float(np.mean([r[src] for r in measured]))
                     for key, src in (("socket_w", "socket_w"), ("mean_clk_mhz", "clk_mhz"), ("ppt", "ppt"))}
        summary[tag] = dict(counts=counts, kernels=kernels, telemetry=telemetry)
    return rows, dict(bdf=m["gpu"]["bdf"], env=m["env"], rounds=m["rounds"], block_s=m["block_s"],
                      warm=m["warm"], conditions=summary)


def write_report(out):
    rows, data = analyze(out)
    with (out / "rounds.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    write_summary(out, data)


def write_summary(out, data):
    conds = data["conditions"]
    lead = "power" if "power" in conds else "glm"
    names = dict(power="power-bound GEMM", glm="GLM-5 skinny GEMM", read="64 MiB read")
    lead_name = names[lead]
    title = ("Exact launch-count interleaving on MI355X" if lead == "power" else
             "GLM-5 skinny GEMM and 64 MiB read on MI355X: no power-bound GEMM")
    lines = [f"# {title}", "",
             f"GPU `{data['bdf']}`. One process; {data['rounds']} shuffled rounds of {data['block_s']:g} s blocks. "
             f"Warm-up: {data['warm']['seconds']:.0f} s (settled: {data['warm']['settled']}).",
             "One stream, rotating buffers. Both members timed in the same trace; each compared with its **own** "
             "solo trace in the same round. Values are mean paired changes in time per dispatch. ± gives a "
             "pointwise 95% Student-t half-width in percentage points, not a simultaneous band or run-to-run spread.",
             f"The ratio A:B repeats A consecutive {lead_name} launches then B consecutive partner launches. "
             "Percent GPU time is different from percent launches. This is not a measurement of model throughput.",
             "", "## Solo times and repeatability", ""]
    for k in (k for k in names if k in conds):
        t = conds[k]["telemetry"]
        lines.append(f"- {names[k]} alone: {conds[k]['kernels'][k]['us']:.3f} µs, {t['socket_w']:,.0f} W, "
                     f"{t['mean_clk_mhz']:,.0f} MHz (mean across the compute dies), "
                     f"{100 * t['ppt']:.2f}% of the time at the power limit.")
        if f"{k}_repeat" in conds:
            noise = conds[f"{k}_repeat"]["kernels"][k]
            lo, hi = noise["paired_range_pct"]
            lines.append(f"- Identical {names[k]} graph and buffers under a second label: {noise['change_pct']:+.2f}% "
                         f"±{noise['ci95_pp']:.2f} pp. Paired differences: {lo:+.2f}% to {hi:+.2f}%.")
    lines += ["", "## Change from each kernel's solo baseline", "",
              "The last three columns describe the whole schedule, not the individual dispatches. "
              "Firmware readings are averaged after the first second of each block, then across rounds.", "",
              f"| Partner | {lead_name}:partner launches | {lead_name} µs | {lead_name} change (%) ± pp | Partner µs | Partner change (%) ± pp | {lead_name} share of traced time | Socket W | Mean clock MHz | Time at power limit |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    mixes = [c for c in conds.values() if len(c["counts"]) == 2 and all(k in names for k in c["counts"])]
    for c in mixes:
        (_, a), (key, b) = c["counts"].items()
        x, y, t = c["kernels"][lead], c["kernels"][key], c["telemetry"]
        lines.append(f"| {names[key]} | {a}:{b} | {x['us']:.3f} | {x['change_pct']:+.2f} ±{x['ci95_pp']:.2f} "
                     f"| {y['us']:.3f} | {y['change_pct']:+.2f} ±{y['ci95_pp']:.2f} | {x['duty_pct']:.1f}% "
                     f"| {t['socket_w']:,.0f} | {t['mean_clk_mhz']:,.0f} | {100 * t['ppt']:.2f}% |")
    if all(len(set(c["counts"].values())) == 1 for c in mixes):
        lines += ["", "## Does grouping itself matter?", "",
                  "Here both kernels have the same number of launches. Direct paired comparisons against 1:1, "
                  "not against solo, isolate what changes when runs of each kernel get longer.", "",
                  f"| Partner | Counts | {lead_name} change vs 1:1 (%) ± pp | Partner change vs 1:1 (%) ± pp |",
                  "|---|---:|---:|---:|"]
        for c in mixes:
            if c["counts"][lead] > 1:
                (_, a), (key, b) = c["counts"].items()
                x, y = c["kernels"][lead], c["kernels"][key]
                lines.append(f"| {names[key]} | {a}:{b} | {x['vs_one_each_pct']:+.2f} ±{x['vs_one_each_ci95_pp']:.2f} "
                             f"| {y['vs_one_each_pct']:+.2f} ±{y['vs_one_each_ci95_pp']:.2f} |")
    lines += ["", "[Per-round trace counts, means, solo baselines, duty shares and telemetry](rounds.csv). "
              "All measured blocks were matched by timestamp and checked dispatch by dispatch for the programmed order."]
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    write_report(ap.parse_args().out)
