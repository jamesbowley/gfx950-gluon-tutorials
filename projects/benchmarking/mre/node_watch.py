"""Watch what else happens on the node while a benchmark runs, from inside the container.

Only cheap sysfs / procfs reads (no amd-smi, nothing that queries a GPU):
- every TICK_S: the processes that hold a GPU context (/sys/class/kfd/kfd/proc: host PIDs, also of other users;
  their names are not visible from the container), and host-wide counters from /proc/stat (processes started,
  context switches, processes running, CPU time);
- every second: each such process's VRAM per GPU and how long its queues were evicted (bookkeeping files only),
  each GPU's used VRAM, the load average, and memory-management counters from /proc/vmstat.
A process that appears or disappears, or whose VRAM changes, is logged as an event with its wall-clock time.

    python3 node_watch.py --out results/stop/longsets5/watch &      # stop it with SIGINT or SIGTERM
    python3 node_watch.py --analyse results/stop/longsets5          # steps of the runs there against the watch
"""

import argparse
import glob
import json
import os
import signal
import time

import numpy as np

KFD = "/sys/class/kfd/kfd/proc"
TICK_S = 0.05
VMSTAT = ["pgfault", "pgmajfault", "numa_pte_updates", "numa_pages_migrated", "pgmigrate_success", "compact_stall",
          "compact_migrate_scanned", "thp_collapse_alloc", "thp_fault_alloc", "pgscan_kswapd", "pgsteal_kswapd", "pswpin", "pswpout",
          "nr_dirty", "nr_writeback", "pgpgin", "pgpgout"]
STAT = ["processes", "ctxt", "procs_running", "procs_blocked"]


def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def _stat():
    d = {}
    for ln in _read("/proc/stat").splitlines():
        p = ln.split()
        if p[0] == "cpu":
            d["cpu_busy"] = sum(int(x) for x in p[1:4]) + sum(int(x) for x in p[6:9])
            d["cpu_idle"] = int(p[4])
            d["cpu_iowait"] = int(p[5])
        elif p[0] in STAT:
            d[p[0]] = int(p[1])
    return d


def _proc_detail(pid):
    base = os.path.join(KFD, pid)
    vram, ev = {}, 0
    for f in glob.glob(os.path.join(base, "vram_*")):
        v = _read(f).strip()
        if v.isdigit() and int(v):
            vram[os.path.basename(f)[5:]] = int(v)
    for f in glob.glob(os.path.join(base, "stats_*", "evicted_ms")):
        v = _read(f).strip()
        if v.isdigit():
            ev += int(v)
    try:
        q = len(os.listdir(os.path.join(base, "queues")))
    except OSError:
        q = 0
    return vram, ev, q


CHECKPOINT_S = 300.0


def _save(out, fast, slow, events, cards):
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, fast=np.array(fast, dtype=np.float64), slow=np.array(slow, dtype=np.float64),
                        fast_cols=np.array(["t", "kfd_processes"] + STAT + ["cpu_busy", "cpu_idle", "cpu_iowait"]),
                        slow_cols=np.array(["t", "load1"] + VMSTAT + ["vram_used_" + c.split("/")[-2][5:7] for c in cards]))
    os.replace(tmp, out + ".npz")
    json.dump(events, open(out + "_events.json.tmp", "w"))
    os.replace(out + "_events.json.tmp", out + "_events.json")


def watch(out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    stop = []
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda *a: stop.append(1))
    last_ck = time.time()
    cards = sorted(glob.glob("/sys/bus/pci/devices/*/mem_info_vram_used"))
    fast, slow, events = [], [], []
    known, detail = set(), {}
    nxt, nxt_slow = time.time(), time.time()
    while not stop:
        t = time.time()
        try:
            pids = set(os.listdir(KFD))
        except OSError:
            pids = set()
        for p in pids - known:
            events.append(dict(t=t, kind="appeared", pid=p))
        for p in known - pids:
            events.append(dict(t=t, kind="left", pid=p, last=detail.pop(p, None)))
        known = pids
        s = _stat()
        fast.append([t, len(pids)] + [s.get(k, 0) for k in STAT] + [s.get("cpu_busy", 0), s.get("cpu_idle", 0), s.get("cpu_iowait", 0)])
        if t >= nxt_slow:
            nxt_slow += 1.0
            for p in pids:
                vram, ev, q = _proc_detail(p)
                old = detail.get(p)
                if old is None or old["vram"] != vram or old["queues"] != q or old["evicted_ms"] != ev:
                    events.append(dict(t=t, kind="state", pid=p, vram=vram, queues=q, evicted_ms=ev))
                detail[p] = dict(vram=vram, queues=q, evicted_ms=ev)
            vm = {}
            for ln in _read("/proc/vmstat").splitlines():
                k, _, v = ln.partition(" ")
                if k in VMSTAT:
                    vm[k] = int(v)
            la = _read("/proc/loadavg").split()
            slow.append([t, float(la[0]) if la else 0.0] + [vm.get(k, 0) for k in VMSTAT]
                        + [int(_read(c).strip() or 0) for c in cards])
        if t - last_ck >= CHECKPOINT_S:
            _save(out, fast, slow, events, cards)
            last_ck = t
        nxt += TICK_S
        time.sleep(max(0.0, nxt - time.time()))
    _save(out, fast, slow, events, cards)


def analyse(run_dir):
    import itertools
    import stop_common as sc
    import stop_longsets as sl
    z = np.load(os.path.join(run_dir, "watch.npz"))
    ev = json.load(open(os.path.join(run_dir, "watch_events.json")))
    fast, fc = z["fast"], list(z["fast_cols"])
    slow, scol = z["slow"], list(z["slow_cols"])
    runs = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "*_replays.npz"))):
        tag = os.path.basename(p)[:-12]
        m, st = sl.steps_wall(run_dir, tag)
        runs[f"{m['kernel']}@{m['bdf'][5:7]}{'' if m.get('sampler', True) else ' (no sampler)'}"] = (m, st)
    w0 = min(m["wall_start"] for m, _ in runs.values())
    w1 = max(m["wall_end"] for m, _ in runs.values())
    ours = {str(m.get("pid")) for m, _ in runs.values()}
    L = ["# Level shifts against what else happened on the node", "",
         f"Runs in {os.path.basename(run_dir)}: {len(runs)}, {w1 - w0:.0f} s. Times in s after the first run's start. "
         "Steps as in stop_longsets.py --summary, their time refined to the best split within 45 s.", "", "## Steps per run", ""]
    L += sc.md_table(["run", "steps", "times (size %)"],
                     [[k, len(st), ", ".join(f"{w - w0:.0f} ({s:+.2f})" for w, s in st)] for k, (m, st) in runs.items()])
    hits, exp = [], 0.0
    for (ka, (_, sa)), (kb, (_, sb)) in itertools.combinations(runs.items(), 2):
        hits += [(ka, kb, wa - w0, wb - w0, za, zb) for wa, za in sa for wb, zb in sb if abs(wa - wb) <= 4]
        exp += len(sa) * len(sb) * 8.0 / max(1.0, w1 - w0 - 200)
    L += ["", f"## Steps on two GPUs within 4 s of each other: {len(hits)} (about {exp:.1f} expected by chance)", ""]
    L += [f"- {a} at {ta:.0f} s ({za:+.2f}%) and {b} at {tb:.0f} s ({zb:+.2f}%)" for a, b, ta, tb, za, zb in hits]
    # processes with a GPU context during the runs
    life = {}
    for e in ev:
        d = life.setdefault(e["pid"], dict(first=e["t"], last=e["t"], vram=0, queues=0))
        d["last"] = e["t"]
        if e["kind"] == "state":
            d["vram"] = max(d["vram"], sum(e["vram"].values()))
            d["queues"] = max(d["queues"], e["queues"])
        if e["kind"] == "appeared":
            d["first"] = e["t"]
            d["appeared"] = True
        if e["kind"] == "left":
            d["left"] = True
    inside = {p: d for p, d in life.items() if d["last"] >= w0 and d["first"] <= w1}
    brief = [d for d in inside.values() if d.get("appeared") and d.get("left") and d["last"] - d["first"] < 3 and d["vram"] == 0]
    other = {p: d for p, d in inside.items() if d not in brief}
    L += ["", "## Processes with a GPU context during the runs", "",
          f"- short-lived (under 3 s), holding no memory: {len(brief)}"
          + (f"; seconds past each 10 s at which they appeared: median {np.median([d['first'] % 10 for d in brief]):.2f}, "
             f"from {min(d['first'] % 10 for d in brief):.2f} to {max(d['first'] % 10 for d in brief):.2f}" if brief else ""),
          f"- others: {len(other)} (ours among them: the runs' workers, and this watcher's parent shell has none)"]
    for p, d in sorted(other.items(), key=lambda kv: kv[1]["first"]):
        L.append(f"  - pid {p}: from {d['first'] - w0:.0f} s to {d['last'] - w0:.0f} s{'' if d.get('left') else ' (still there)'}, "
                 f"up to {d['vram'] / 2 ** 30:.1f} GiB, {d['queues']} queues")
    # for each step: what the watch saw within 5 s
    t = fast[:, 0]
    rate = lambda col: np.gradient(fast[:, fc.index(col)], t)
    forks, ctxt = rate("processes"), rate("ctxt")
    run_q = fast[:, fc.index("procs_running")]
    busy = np.gradient(fast[:, fc.index("cpu_busy")], t)

    def zs(v, w):
        s = (t >= w - 5) & (t <= w + 5)
        base = (t >= w0) & (t <= w1)
        return (v[s].mean() - v[base].mean()) / (v[base].std() / np.sqrt(max(1, s.sum() / 200))) if s.any() else float("nan")

    ev_t = sorted((e["t"], e["kind"], e["pid"]) for e in ev if e["kind"] in ("appeared", "left") and life[e["pid"]] not in brief)
    rows = []
    for k, (m, st) in runs.items():
        for w, size in st:
            near = [f"{kind} {pid} at {te - w:+.1f} s" for te, kind, pid in ev_t if abs(te - w) <= 10]
            rows.append([k, f"{w - w0:.0f}", f"{size:+.2f}", "; ".join(near) or "none",
                         f"{zs(forks, w):+.1f}", f"{zs(ctxt, w):+.1f}", f"{zs(run_q, w):+.1f}", f"{zs(busy, w):+.1f}"])
    L += ["", "## Each step: other processes arriving or leaving within 10 s, and host activity within 5 s", "",
          "Host activity as z-scores against the whole run (processes started per s, context switches per s, processes running, CPU busy).", ""]
    L += sc.md_table(["run", "step at s", "size %", "process events", "forks z", "ctxt z", "running z", "cpu z"], rows)
    txt = "\n".join(L) + "\n"
    open(os.path.join(run_dir, "watch.md"), "w").write(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="watch until SIGINT / SIGTERM; writes <out>.npz and <out>_events.json")
    ap.add_argument("--analyse", help="a stop_longsets result directory holding watch.npz")
    a = ap.parse_args()
    if a.analyse:
        return analyse(a.analyse)
    watch(a.out)


if __name__ == "__main__":
    main()
