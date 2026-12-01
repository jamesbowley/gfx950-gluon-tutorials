"""Phase 0 of the stopping-time study: does an event after every (>= 4 ms) replay change the time?

Per kernel (one process): build, capture the graph, 2 s of untimed replays, then WINDOWS windows of
R replays (R: about 1 s), alternately with an event after every replay ("on") and without
("off": one event pair around the window, and an untimed event every 64 replays only to bound the
queue). The order is ABBA within each block of 4, so a slow drift adds nothing to the difference.
Each window ends with a wait on its last event (a few us of idle, the same for both).

    HIP_VISIBLE_DEVICES=4 python3 stop_event_ab.py          # ~8 min -> results/stop/event_ab/
    python3 stop_event_ab.py --summary
"""

import argparse
import glob
import json
import os

import numpy as np

import stop_common as sc

OUT = os.path.join(sc.RESULTS, "event_ab")
WINDOWS = 40
WINDOW_S = 1.0
WARM_S = 2.0
ABBA = [True, False, False, True]


def worker(spec):
    import torch
    from timing_common import boundary
    launchers, info = sc.build(spec["kernel"])
    g, n, t = sc.graph(launchers)
    R = max(1, int(round(WINDOW_S * 1e6 / (n * t))))
    boundary.run(g, WARM_S, events=False)
    torch.cuda.synchronize()
    wins = []
    for i in range(spec["windows"]):
        on = ABBA[i % 4]
        r = boundary.run(g, None, events=on, replays=R)
        wins.append(dict(on=on, replays=R, us_per_replay=r["total_us"] / R, us=r["total_us"] / (R * n)))
    sc.save_json(os.path.join(spec["out"], spec["tag"] + ".json"),
                 dict(spec, info=info, n=n, replays=R * spec["windows"], windows=wins, env=sc.environment()))


def describe(m):
    on = np.mean([w["us"] for w in m["windows"] if w["on"]])
    off = np.mean([w["us"] for w in m["windows"] if not w["on"]])
    return f"{m['kernel']}: {m['replays']} replays, on {on:.4f} us, off {off:.4f} us ({100 * (on / off - 1):+.3f}%)"


def summary(out):
    f = sc.fmt
    rows = []
    for k in sc.KERNELS:
        p = os.path.join(out, k + ".json")
        if not os.path.exists(p):
            continue
        m = json.load(open(p))
        w = m["windows"]
        on = np.array([x["us_per_replay"] for x in w if x["on"]])
        off = np.array([x["us_per_replay"] for x in w if not x["on"]])
        d = on - off  # paired: the windows of one ABBA block, in order
        ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        rows.append([k, m["n"], m["windows"][0]["replays"], f(off.mean() / m["n"], ".4f"), f(on.mean() / m["n"], ".4f"),
                     f(100 * d.mean() / off.mean(), "+.3f"), f(100 * ci / off.mean(), ".3f"), f(d.mean(), "+.2f"),
                     f(100 * off.std(ddof=1) / off.mean(), ".3f")])
    L = ["# An event after every replay against none", "",
         f"{WINDOWS} windows of about {WINDOW_S:g} s per kernel, alternately with an event after every replay (on) and "
         "without (off), ABBA order, after 2 s of warm-up. Difference: on minus off, paired within blocks; "
         "95% CI over the pairs. us per event: the difference per replay.", ""]
    L += sc.md_table(["kernel", "dispatches per replay", "replays per window", "off us", "on us", "on - off %",
                      "95% CI %", "us per event", "window SD (off) %"], rows)
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    print(txt)


def main():
    spec = sc.worker_spec()
    if spec is not None:
        return worker(spec)
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default=",".join(sc.KERNELS))
    ap.add_argument("--windows", type=int, default=WINDOWS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary(a.out)
    specs = [dict(tag=k, kernel=k, windows=a.windows) for k in a.kernels.split(",")]
    sc.run_specs(__file__, specs, a.out, describe=describe)
    summary(a.out)


if __name__ == "__main__":
    main()
