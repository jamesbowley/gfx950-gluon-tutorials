"""Which config a sweep picks by time (no cap) and by elapsed cycles (time x clock: a stand-in for a run
at one held clock), and what the cycles pick costs when it runs with no cap.

    python3 blog_triton_sweep_compare.py results/blog/triton_sweep_dec15/<group> [...]
"""

import json
import sys

import blog_common as bc


SUFFIX = ""   # which runs: the tag is the group name plus this (--suffix _sclk2080 for a capped run)


def all_rows(out):
    rows = []
    for m in bc.runs(out):
        if m["tag"] != m["group"] + SUFFIX:
            continue
        r = bc.block_rows(*bc.load(out, m["tag"]))
        res = bc.paired(r, m["conds"][0]["name"], [c["name"] for c in m["conds"]])
        for name, d in res.items():
            data, _, config = name.rpartition(":")
            rows.append(dict(config=config, data=data or "randn", us=d["us"], clk=d["clk_slowest_mhz"],
                             cycles=d["us"] * d["clk_slowest_mhz"], ppt=d["ppt"]))
    return rows


def by_data(out):
    """{data: rows} of a sweep, and per config the change of clock and time from randn to each other data."""
    rows = all_rows(out)
    groups = {}
    for d in rows:
        groups.setdefault(d["data"], []).append(d)
    return groups


def compare(out, rows=None):
    rows = rows if rows is not None else all_rows(out)
    by_time = sorted(rows, key=lambda d: d["us"])
    by_cycles = sorted(rows, key=lambda d: d["cycles"])
    t, c = by_time[0], by_cycles[0]
    return dict(group=out.rstrip("/").split("/")[-1], time_pick=t, cycles_pick=c,
                cycles_pick_penalty_pct=100 * (c["us"] / t["us"] - 1),
                time_pick_cycles_penalty_pct=100 * (t["cycles"] / c["cycles"] - 1),
                top_time=[d["config"] for d in by_time[:5]], top_cycles=[d["config"] for d in by_cycles[:5]])


def data_report(out):
    """Picks by time for each input data, and per config the clock and time change from randn."""
    groups = by_data(out)
    if len(groups) < 2:
        return
    base = {d["config"]: d for d in groups["randn"]}
    for data, rows in groups.items():
        top = sorted(rows, key=lambda d: d["us"])
        print(f"   {data:9s} pick by time: {top[0]['config']:26s} {top[0]['us']:9.2f} us; top 5 {[d['config'] for d in top[:5]]}")
    for data, rows in groups.items():
        if data == "randn":
            continue
        ch = sorted(((100 * (d["clk"] / base[d["config"]]["clk"] - 1), 100 * (d["us"] / base[d["config"]]["us"] - 1),
                      d["config"]) for d in rows if d["config"] in base), key=lambda x: x[1])
        print(f"   {data} against randn, per config (clock change, time change), fastest-gaining first:")
        for item in ch[:6] + [None] + ch[-4:]:
            if item is None:
                print("      ...")
                continue
            clk, us, cfg = item
            print(f"      {cfg:26s} clock {clk:+5.1f}%  time {us:+5.1f}%")
        rank_r = [d["config"] for d in sorted(groups["randn"], key=lambda d: d["us"])]
        pick = sorted(rows, key=lambda d: d["us"])[0]["config"]
        rpick = rank_r[0]
        r_on = {d["config"]: d["us"] for d in rows}
        print(f"   the randn pick ({rpick}) on {data}: {100 * (r_on[rpick] / r_on[pick] - 1):+.1f}% against the {data} pick")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--suffix" in args:
        i = args.index("--suffix")
        SUFFIX = args[i + 1]
        del args[i:i + 2]
    for out in args:
        groups = by_data(out)
        if len(groups) > 1:
            print(f"== {out.rstrip('/').split('/')[-1]}")
            data_report(out)
            for data, rows in groups.items():
                r = compare(out, rows)
                print(f"   [{data}] cycles pick {r['cycles_pick']['config']} is {r['cycles_pick_penalty_pct']:+.1f}% "
                      f"slower than the time pick {r['time_pick']['config']} with no cap")
            continue
        r = compare(out)
        t, c = r["time_pick"], r["cycles_pick"]
        print(f"== {r['group']}")
        print(f"   no-cap pick : {t['config']:26s} {t['us']:9.2f} us at {t['clk']:.0f} MHz")
        print(f"   cycles pick : {c['config']:26s} {c['us']:9.2f} us at {c['clk']:.0f} MHz "
              f"-> {r['cycles_pick_penalty_pct']:+.1f}% slower with no cap; the no-cap pick takes "
              f"{r['time_pick_cycles_penalty_pct']:+.1f}% more cycles")
        print(f"   top 5 by time  : {r['top_time']}")
        print(f"   top 5 by cycles: {r['top_cycles']}")
        json.dump(r, open(out.rstrip('/') + "/compare.json", "w"), indent=1, default=float)
