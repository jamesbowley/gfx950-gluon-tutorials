"""Level shifts in long runs, and what else changed when they happened.

CPU only. Reads result directories of stop_long, stop_consistency or stop_start runs:

    python3 stop_shifts.py long900 long1800 start/alone start/busy     # -> shifts/summary.md, .json, shifts.png

Detection, on the run's 1 s means of time per dispatch (time: s since the first replay's start;
stop_consistency runs: the kernel's segment):
- D(t) = mean over [t, t + 60 s) / mean over [t - 60 s, t) - 1, for every whole second t from 60 s;
- a shift is a local peak of |D| (none other within 60 s) with |D| >= 0.2% and |D| >= 4 SE, where
  SE = SD of 10 s block means / sqrt(3) (the SE of a difference of two 60 s means of 6 nearly
  independent blocks), the SD estimated robustly from neighbouring blocks' differences so the
  shifts themselves do not inflate it;
- sharpness: the same difference over 20 s windows divided by D: about 1 for a step, 1/3 for a
  steady ramp ("ramp" below 0.5);
- duration: until the next shift in the run, or to its end.

Per shift, every sampler channel's change across it (mean over 30 s after minus 30 s before), in
units of how much that channel's 30 s change varies over the run (robust SD of the same
difference at every second): a channel that moved with the timing scores well above 2. A slower
dispatch by itself lowers GB/s and W in proportion, so DRAM bytes and energy per dispatch (the
channel times the 1 s mean time) are added: those move only if the work per dispatch changed.
Where a node log covers the shift (results/stop/logs/node*.log, written by the chain scripts), the
records within NODE_WINDOW_S of it are checked for processes holding memory on a GPU the runs did
not use appearing or leaving, a change in the 1-minute load average, and those GPUs' power changing.
"""

import argparse
import glob
import json
import os
import re

import numpy as np

import stop_bounds as sb
import stop_common as sc

OUT = os.path.join(sc.RESULTS, "shifts")
LOGS = os.path.join(sc.RESULTS, "logs")
HALF_S = 60
MIN_SHIFT_PCT = 0.2
MIN_Z = 4.0
SHARP_S = 20
CHANNEL_S = 30
NODE_WINDOW_S = 30.0
MIN_RUN_S = 3 * HALF_S
LOAD_CHANGE = 1.0
POWER_CHANGE_W = 100.0


def robust_sd(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) > 2 else float("nan")


def window_diff(q, h):
    """mean(q[t:t+h]) - mean(q[t-h:t]) for t = h .. len(q) - h (NaN-free q)."""
    c = np.concatenate([[0.0], np.cumsum(q)])
    t = np.arange(h, len(q) - h + 1)
    return t, (c[t + h] - c[t]) / h - (c[t] - c[t - h]) / h


# ---------------------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------------------
def detect(q):
    """Shifts in a series of 1 s means (q[i]: second i). Returns (shifts, se %)."""
    n = len(q)
    q10 = np.nanmean(q[:n // 10 * 10].reshape(-1, 10), axis=1)
    sd10 = robust_sd(np.diff(q10)) / np.sqrt(2)
    t, d = window_diff(q, HALF_S)
    before = np.array([q[i - HALF_S:i].mean() for i in t])
    D = 100 * d / before
    se = 100 * sd10 / np.sqrt(3) / np.nanmean(q)
    ok = (np.abs(D) >= MIN_SHIFT_PCT) & (np.abs(D) >= MIN_Z * se)
    shifts, cand = [], np.where(ok)[0]
    taken = np.zeros(len(D), bool)
    for i in cand[np.argsort(-np.abs(D[cand]))]:
        if taken[max(0, i - HALF_S):i + HALF_S + 1].any():
            continue
        taken[i] = True
        ti = int(t[i])
        d20 = 100 * (q[ti:ti + SHARP_S].mean() / q[ti - SHARP_S:ti].mean() - 1)
        shifts.append(dict(t=ti, size=float(D[i]), z=float(abs(D[i]) / se), sharpness=float(d20 / D[i])))
    shifts.sort(key=lambda s: s["t"])
    for s, nxt in zip(shifts, shifts[1:] + [None]):
        s["duration"] = float((nxt["t"] if nxt else n) - s["t"])
        s["to_end"] = nxt is None
        s["kind"] = "step" if s["sharpness"] >= 0.5 else "ramp"
    return shifts, float(se)


def channels(pm, t0, T):
    """1 s means (second i of the timing) of every sampler channel."""
    tp = pm["t_s"] - t0
    out = {}
    for k, v in pm.items():
        if k in ("t_s", "ticks") or not hasattr(v, "shape") or v.ndim == 0 or v.shape[0] != len(tp):
            continue
        v = v.astype(np.float64)
        if v.ndim == 1:
            out[k] = sb.bins(tp, v, 0, T)
            continue
        cols = [j for j in range(v.shape[1]) if np.isfinite(v[:, j]).any()]
        for j in cols:
            out[f"{k}[{j}]"] = sb.bins(tp, v[:, j], 0, T)
        with np.errstate(all="ignore"):
            out[f"{k} max"] = sb.bins(tp, np.nanmax(v, axis=1), 0, T)
            out[f"{k} min"] = sb.bins(tp, np.nanmin(v, axis=1), 0, T)
    return out


def per_dispatch(ch, q):
    """Channels normalised by the time per dispatch, which move only if the work per dispatch does
    (a slower dispatch alone lowers GB/s and W in proportion)."""
    for k, scale, name in (("dram_gbps", 1e-3, "DRAM MB per dispatch"), ("socket_w", 1e-3, "socket mJ per dispatch"),
                           ("hbm_w", 1e-3, "HBM mJ per dispatch"), ("xcd_w", 1e-3, "XCD mJ per dispatch")):
        if k in ch:
            ch[name] = ch[k] * q * scale


def channel_changes(ch, ti):
    res = {}
    for k, q in ch.items():
        if not np.isfinite(q).all() or np.std(q) == 0:
            continue
        t, d = window_diff(q, CHANNEL_S)
        s = robust_sd(d)
        if not s > 0.1 * np.std(d):  # a channel that is constant most of the time
            s = float(np.std(d))
        j = np.searchsorted(t, ti)
        if j >= len(t) or not s > 0:
            continue
        res[k] = dict(change=float(d[j]), z=float((d[j] - np.median(d)) / s))
    return res


# ---------------------------------------------------------------------------------------
# node logs
# ---------------------------------------------------------------------------------------
UNITS = {"B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "KIB": 2 ** 10, "MIB": 2 ** 20, "GIB": 2 ** 30}


def parse_node_log(path):
    """Records of a chain's node log: dict(t, load1, procs {amd-smi gpu: {'pid name': bytes}},
    power {amd-smi gpu: W}), plus the amd-smi gpu -> BDF map from its header. A process that uses
    any GPU is listed on all of them, with memory only on the ones it allocated on."""
    txt = open(path, errors="replace").read()
    bdf = {int(g): b for g, b in re.findall(r"GPU: (\d+)\n\s+BDF: (\S+)", txt.split("\n=== ", 1)[0])}
    recs = []
    for block in re.split(r"^=== ", txt, flags=re.M)[1:]:
        lines = block.splitlines()
        try:
            t = float(lines[0].split()[0])
        except (ValueError, IndexError):
            continue
        load = float(lines[1].split()[0]) if len(lines) > 1 and lines[1][:1].isdigit() else float("nan")
        procs, power, gpu, name, pid = {}, {}, None, None, None
        for ln in lines[2:]:
            s = ln.strip()
            m = re.match(r"GPU: (\d+)", s)
            if m:
                gpu = int(m.group(1))
                procs.setdefault(gpu, {})
            elif s.startswith("NAME:"):
                name = s.split(":", 1)[1].strip()
            elif s.startswith("PID:") and gpu is not None:
                pid = f"{s.split(':', 1)[1].strip()} {name}"
                procs[gpu][pid] = 0.0
            elif s.startswith("MEM_USAGE:") and gpu is not None and pid is not None:
                v = s.split(":", 1)[1].split()
                try:
                    procs[gpu][pid] = float(v[0]) * UNITS.get(v[1].upper(), 1)
                except (ValueError, IndexError):
                    pass
            elif s.startswith("SOCKET_POWER:") and gpu is not None:
                try:
                    power[gpu] = float(s.split(":", 1)[1].split()[0])
                except ValueError:
                    pass
        recs.append(dict(t=t, load1=load, procs=procs, power=power))
    return dict(path=path, bdf=bdf, recs=recs)


def node_events(logs, wall, own_bdfs):
    """What changed in the node logs within NODE_WINDOW_S of wall-clock time `wall`."""
    ev = []
    for lg in logs:
        rs = [r for r in lg["recs"] if wall - NODE_WINDOW_S - 15 <= r["t"] <= wall + NODE_WINDOW_S + 15]
        own = {g for g, b in lg["bdf"].items() if b in own_bdfs}
        for a, b in zip(rs, rs[1:]):
            if b["t"] < wall - NODE_WINDOW_S or a["t"] > wall + NODE_WINDOW_S:
                continue
            at = f"{b['t'] - wall:+.0f} s"
            for g in sorted((set(a["procs"]) | set(b["procs"])) - own):
                pa = {p for p, mem in a["procs"].get(g, {}).items() if mem > 0}
                pb = {p for p, mem in b["procs"].get(g, {}).items() if mem > 0}
                for p in sorted(pb - pa):
                    ev.append(f"{at}: process {p} ({b['procs'][g][p] / 1e9:.1f} GB) appeared on amd-smi GPU {g} "
                              f"({lg['bdf'].get(g, '?')})")
                for p in sorted(pa - pb):
                    ev.append(f"{at}: process {p} left amd-smi GPU {g} ({lg['bdf'].get(g, '?')})")
            if abs(b["load1"] - a["load1"]) >= LOAD_CHANGE:
                ev.append(f"{at}: load average {a['load1']:.2f} -> {b['load1']:.2f}")
            for g in sorted(set(a["power"]) & set(b["power"]) - own):
                if abs(b["power"][g] - a["power"][g]) >= POWER_CHANGE_W:
                    ev.append(f"{at}: amd-smi GPU {g} ({lg['bdf'].get(g, '?')}) power {a['power'][g]:.0f} -> "
                              f"{b['power'][g]:.0f} W")
        if rs:
            return ev, os.path.basename(lg["path"])
    return ev, None


# ---------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------
def analyse(d, tag, logs, own_bdfs):
    m, r = sc.load_replays(d, tag)
    if np.ndim(m["n"]) > 0:
        s = r["seg"] == 1
        r = {k: v[s] for k, v in r.items()}
    t0 = float(r["start_s"][0])
    te = r["end_s"] - t0
    T = float(np.floor(te[-1]))
    if T < MIN_RUN_S:
        return None
    q = sb.bins(te, r["us"], 0, T)
    if not np.isfinite(q).all():
        q = np.where(np.isfinite(q), q, np.nanmean(q))
    shifts, se = detect(q)
    ch = channels(sc.load_pm(os.path.join(d, tag + "_pm.npz")), t0, T) if shifts else {}
    per_dispatch(ch, q)
    for s in shifts:
        s["channels"] = channel_changes(ch, s["t"])
        s["wall"] = m["wall_start"] + s["t"] if m.get("wall_start") is not None else None
        s["node"], s["node_log"] = node_events(logs, s["wall"], own_bdfs) if s["wall"] else ([], None)
    steady = float(q[-int(sc.STEADY_S):].mean())
    return dict(dir=sb.label(d), tag=tag, kernel=m["kernel"], bdf=m["bdf"], seconds=T, se=se, shifts=shifts,
                q10=(100 * (np.nanmean(q[:len(q) // 10 * 10].reshape(-1, 10), axis=1) / steady - 1)).tolist())


def summary(dirs, out, log_glob):
    logs = [parse_node_log(p) for p in sorted(glob.glob(log_glob))]
    runs = []
    for d in dirs:
        dd = sb.resolve(d)
        tags = sb.run_tags(dd)
        own = {json.load(open(os.path.join(dd, t + ".json")))["bdf"] for t in tags}
        for tag in tags:
            x = analyse(dd, tag, logs, own)
            if x is not None:
                runs.append(x)
    if not runs:
        raise SystemExit("no runs long enough")
    f = sc.fmt
    L = ["# Level shifts", "",
         f"Directories: {', '.join(sb.label(d) for d in dirs)}. {len(runs)} runs of at least {MIN_RUN_S} s. "
         f"Node logs: {', '.join(os.path.basename(lg['path']) for lg in logs) or 'none'}.", "",
         f"A shift: a local peak of the difference between the 60 s means after and before a second, at least "
         f"{MIN_SHIFT_PCT}% and {MIN_Z:g} SE (positive: slower after). Sharpness: the 20 s difference / the 60 s one "
         "(step about 1, ramp about 1/3). Channels: the 30 s after minus 30 s before change, in robust SDs of that "
         "channel's 30 s change over the run; listed if at least 3.", ""]
    tab = []
    for x in runs:
        for s in x["shifts"]:
            top = sorted(((k, v) for k, v in s["channels"].items() if abs(v["z"]) >= 3), key=lambda kv: -abs(kv[1]["z"]))
            chs = ", ".join(f"{k} {v['change']:+.3g} ({v['z']:+.1f})" for k, v in top[:6]) or "none"
            node = "; ".join(s["node"]) if s["node"] else ("nothing" if s["node_log"] else "no log")
            tab.append([f"{x['dir']}/{x['tag']}", x["bdf"][5:7], f"{s['t']}", f(s["size"], "+.2f"), f(s["z"], ".1f"),
                        f"{s['sharpness']:.2f} {s['kind']}", f"{s['duration']:.0f}" + (" (end)" if s["to_end"] else ""),
                        chs, node])
    L += sc.md_table(["run", "bus", "t s", "size %", "z", "sharpness", "duration s",
                      "channels that moved (change, z)", "node"], tab)
    L += ["", "## Runs without a shift", ""]
    L += [", ".join(f"{x['dir']}/{x['tag']} (SE {x['se']:.3f}%)" for x in runs if not x["shifts"]) or "none"]
    L += ["", "## How often each channel moved with a step", "",
          "Over the shifts of kind step: how many had |z| >= 3 in that channel, and the median z (signed by the "
          "direction of the time shift, so a channel that always rises when time rises has a positive median).", ""]
    steps = [s for x in runs for s in x["shifts"] if s["kind"] == "step"]
    keys = sorted({k for s in steps for k in s["channels"]})
    tab = []
    for k in keys:
        z = np.array([np.sign(s["size"]) * s["channels"][k]["z"] for s in steps if k in s["channels"]])
        tab.append([k, f"{int((np.abs(z) >= 3).sum())} / {len(z)}", f"{np.median(z):+.1f}"])
    tab.sort(key=lambda r: -int(r[1].split()[0]))
    L += sc.md_table(["channel", "steps with abs z >= 3", "median signed z"], tab)
    os.makedirs(out, exist_ok=True)
    txt = "\n".join(L) + "\n"
    open(os.path.join(out, "summary.md"), "w").write(txt)
    json.dump(dict(dirs=dirs, runs=[{k: v for k, v in x.items() if k != "q10"} for x in runs]),
              open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(txt)
    plot(out, runs)


def plot(out, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [x for x in runs if x["shifts"]][:24]
    if not xs:
        return
    cols = 3
    rows = -(-len(xs) // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(5.5 * cols, 2.6 * rows), squeeze=False)
    for ax, x in zip(axs.flat, xs):
        q = np.array(x["q10"])
        ax.plot(np.arange(len(q)) * 10 + 5, q, "-", lw=0.9)
        for s in x["shifts"]:
            ax.axvline(s["t"], color="r" if s["kind"] == "step" else "orange", lw=0.8, ls="--")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{x['dir']}/{x['tag']}", fontsize=8)
        ax.set_xlabel("s", fontsize=7)
        ax.set_ylabel("10 s mean vs last 60 s (%)", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    for ax in list(axs.flat)[len(xs):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "shifts.png"), dpi=100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="result directories (relative to results/stop, or absolute)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--node-logs", default=os.path.join(LOGS, "node*.log"))
    a = ap.parse_args()
    summary(a.dirs, a.out, a.node_logs)


if __name__ == "__main__":
    main()
