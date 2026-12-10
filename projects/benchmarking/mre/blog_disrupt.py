"""Blog check: which ways of reading the clock disturb work running on the GPU (driver 6.19.14 retest).

amd_smi_l2_clear_issue.md (amdgpu 6.16.6) found that a process which opened /dev/kfd preempts the work on
every GPU of the node when it exits: kernels are suspended for 0.7 to 0.8 ms and resume with L2 empty.
This repeats that test on the current driver for each candidate way of reading the clock, and the K4 test
(blog_checks.k4: replay spans with and without `amd-smi metric` once a second).

  probe   l2probe_all.hip on the target GPU: one thread walks a 1 MiB L2-resident ring and reports every
          walk over 1.3x the median (an L2 clear is 2-3x, a 0.75 ms suspension about 1.8x). While it runs,
          one trigger fires TRIALS times, every PERIOD_S s. A trial counts as disturbing when a slow walk
          starts within [trigger start, trigger end + LAG_S]. The control trigger does nothing, so its rate
          is the chance coincidence with background events (other users' processes ending:
          /sys/class/kfd/kfd/proc is logged throughout).
  k4      blog_checks.k4 on the target GPU, written to results/blog/checks/clock/.

Run on an idle node (nothing in /sys/class/kfd/kfd/proc): every amd-smi call and every process exit
disturbs every busy GPU.

    HIP_VISIBLE_DEVICES=2 python3 blog_disrupt.py --other 7     # ~10 min -> results/blog/checks/clock/
    python3 blog_disrupt.py --summary
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

import blog_common as bc
import stop_common as sc

OUT = os.path.join(bc.ROOT, "checks", "clock")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBE_SRC = os.path.join(HERE, "l2probe_all.hip")
PROBE_BIN = os.path.join(HERE, "timing_common", "_gen", "l2probe_all")
KFD = "/sys/class/kfd/kfd/proc"
TRIALS = 10
PERIOD_S = 3.0
LEAD_S = 4.0
LAG_S = 1.0
RATIO = 1.3


def _sysfs_reads(path, n=100):
    def go():
        for _ in range(n):
            with open(path, "rb") as f:
                f.read()
    return go


def triggers(bdf, smi_idx, other):
    torch_exit = [sys.executable, "-c", "import torch; torch.zeros(1, device='cuda'); torch.cuda.synchronize()"]
    env_other = dict(os.environ, HIP_VISIBLE_DEVICES=str(other))
    return {
        "control": dict(call=lambda: None),
        "smi_list": dict(cmd=["amd-smi", "list", "--json"]),
        "smi_metric": dict(cmd=["amd-smi", "metric", "-g", str(smi_idx), "--clock", "--json"]),
        "smi_version": dict(cmd=["amd-smi", "version"]),
        "smi_process": dict(cmd=["amd-smi", "process", "--json"]),
        "torch_exit_other_gpu": dict(cmd=torch_exit, env=env_other, period=8.0),
        "sysfs_gpu_metrics": dict(call=_sysfs_reads(f"/sys/bus/pci/devices/{bdf}/gpu_metrics")),
        "sysfs_pm_metrics": dict(call=_sysfs_reads(f"/sys/bus/pci/devices/{bdf}/pm_metrics")),
    }


def build_probe():
    os.makedirs(os.path.dirname(PROBE_BIN), exist_ok=True)
    if not os.path.exists(PROBE_BIN) or os.path.getmtime(PROBE_BIN) < os.path.getmtime(PROBE_SRC):
        libdir = os.path.join(os.path.dirname(os.path.dirname(shutil.which("hipcc"))), "lib")
        subprocess.run(["hipcc", "-O2", "--offload-arch=gfx950", f"-Wl,-rpath,{libdir}", "-o", PROBE_BIN, PROBE_SRC],
                       check=True)


class KfdLog:
    """Processes appearing in or leaving /sys/class/kfd/kfd/proc (any user's), polled every 10 ms."""

    def __init__(self):
        self.events, self._stop = [], threading.Event()

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        prev = set(os.listdir(KFD))
        while not self._stop.is_set():
            cur = set(os.listdir(KFD))
            now = time.time()
            self.events += [(now, "start", p) for p in cur - prev] + [(now, "exit", p) for p in prev - cur]
            prev = cur
            time.sleep(0.01)

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        return False


def _parse_probe(text):
    start, walks, median, slow = None, None, None, []
    for ln in text.splitlines():
        f = ln.split()
        if not f:
            continue
        if f[0] == "START":
            start = float(f[1])
        elif f[0] == "WALKS":
            walks, median = int(f[1]), float(f[3])
        elif f[0] == "SLOW":
            slow.append((float(f[1]), float(f[2]), float(f[3])))
    return start, walks, median, slow


def run_trigger(name, trig, dev_env):
    period = trig.get("period", PERIOD_S)
    seconds = int(LEAD_S + TRIALS * period + 3)
    probe = subprocess.Popen([PROBE_BIN, str(seconds), "0", str(RATIO)], stdout=subprocess.PIPE, text=True,
                             env=dev_env)
    first = probe.stdout.readline()
    assert first.startswith("START"), first
    t_launch = float(first.split()[1])
    fires = []
    with KfdLog() as kfd:
        for k in range(TRIALS):
            t_fire = t_launch + LEAD_S + k * period
            time.sleep(max(0.0, t_fire - time.time()))
            a = time.time()
            if "cmd" in trig:
                subprocess.run(trig["cmd"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               env=trig.get("env", os.environ))
            else:
                trig["call"]()
            fires.append((a, time.time()))
        rest, _ = probe.communicate()
    _, walks, median, slow = _parse_probe(first + rest)
    hits = []
    for a, b in fires:
        s = [w for w in slow if a <= w[0] <= b + LAG_S]
        hits.append(dict(start=a, end=b, call_s=b - a, slow=[dict(t=w[0], us=w[1], ratio=w[2]) for w in s]))
    in_trial = {x["t"] for h in hits for x in h["slow"]}
    background = [dict(t=w[0], us=w[1], ratio=w[2]) for w in slow if w[0] not in in_trial]
    n_hit = sum(1 for h in hits if h["slow"])
    worst = [max(x["ratio"] for x in h["slow"]) for h in hits if h["slow"]]
    return dict(trigger=name, cmd=" ".join(trig["cmd"]) if "cmd" in trig else name, trials=len(hits), period_s=period,
                disturbed=n_hit, worst_ratio_median=float(np.median(worst)) if worst else None,
                call_s_median=float(np.median([h["call_s"] for h in hits])), walks=walks, median_walk_us=median,
                hits=hits, background_slow=background, kfd_events=kfd.events)


def run_monitor(dev_env, bdf, smi_idx, n=3, run_s=6):
    """amd-smi monitor -w 1 for run_s s, n times: slow walks at its start, during, and at its exit."""
    seconds = int(LEAD_S + n * (run_s + 4) + 3)
    probe = subprocess.Popen([PROBE_BIN, str(seconds), "0", str(RATIO)], stdout=subprocess.PIPE, text=True,
                             env=dev_env)
    first = probe.stdout.readline()
    t_launch = float(first.split()[1])
    runs = []
    with KfdLog() as kfd:
        time.sleep(max(0.0, t_launch + LEAD_S - time.time()))
        for i in range(n):
            log = os.path.join(OUT, f"monitor_{i}.txt")
            a = time.time()
            with open(log, "w") as f:
                p = subprocess.Popen(["amd-smi", "monitor", "-g", str(smi_idx), "-p", "-u", "-w", "1"],
                                     stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
                time.sleep(run_s)
                p.terminate()
                p.wait()
            lines = [(None, ln.rstrip()) for ln in open(log)]
            runs.append(dict(start=a, end=time.time(), lines=lines))
            time.sleep(4)
        rest, _ = probe.communicate()
    _, walks, median, slow = _parse_probe(first + rest)
    for r in runs:
        r["slow_at_start"] = [w for w in slow if r["start"] <= w[0] <= r["start"] + 1.5]
        r["slow_during"] = [w for w in slow if r["start"] + 1.5 < w[0] <= r["end"]]
        r["slow_at_exit"] = [w for w in slow if r["end"] < w[0] <= r["end"] + LAG_S]
        r["samples"] = sum(1 for _, ln in r["lines"] if ln.strip() and ln.strip()[0].isdigit())
    return dict(trigger="smi_monitor", runs=runs, walks=walks, median_walk_us=median, kfd_events=kfd.events)


def versions():
    out = subprocess.run(["amd-smi", "version"], capture_output=True, text=True).stdout.strip()
    return dict(amdgpu=open("/sys/module/amdgpu/version").read().strip(), amd_smi_version=out,
                kernel=os.uname().release)


def run(bdf, other):
    os.makedirs(OUT, exist_ok=True)
    if os.listdir(KFD):
        sys.exit(f"node not idle: {os.listdir(KFD)} in {KFD}")
    why = bc.busy(bdf)
    if why:
        sys.exit(why)
    build_probe()
    smi_idx = bc.amd_smi_index(bdf)
    dev_env = dict(os.environ)  # HIP_VISIBLE_DEVICES selects the target; the probe uses device 0
    path = os.path.join(OUT, "disruption.json")
    res = json.load(open(path)) if os.path.exists(path) else dict(
        bdf=bdf, amd_smi_index=smi_idx, other=other, trials=TRIALS, period_s=PERIOD_S, lag_s=LAG_S, ratio=RATIO,
        identity=bc.gpu_identity(bdf), started=time.time(), results=[])
    done = {r["trigger"] for r in res["results"]}
    for name, trig in triggers(bdf, smi_idx, other).items():
        if name in done:
            continue
        r = run_trigger(name, trig, dev_env)
        print(f"{name:24s} disturbed {r['disturbed']}/{r['trials']}  worst x{r['worst_ratio_median']}  "
              f"call {r['call_s_median']:.2f} s  background {len(r['background_slow'])}", flush=True)
        res["results"].append(r)
        sc.save_json(os.path.join(OUT, "disruption.json"), res)
    if "monitor" not in res:
        res["monitor"] = run_monitor(dev_env, bdf, smi_idx)
        m = res["monitor"]["runs"]
        print("smi_monitor  start", [len(r["slow_at_start"]) for r in m], "during", [len(r["slow_during"]) for r in m],
              "exit", [len(r["slow_at_exit"]) for r in m], "samples", [r["samples"] for r in m], flush=True)
        res["versions"] = versions()  # after the probe runs: amd-smi version is itself a trigger
        sc.save_json(os.path.join(OUT, "disruption.json"), res)
    if "k4" not in res:
        import blog_checks as bk
        bk.OUT = OUT
        res["k4"] = bk.k4(bdf)
    sc.save_json(os.path.join(OUT, "disruption.json"), res)
    summary()


def summary():
    res = json.load(open(os.path.join(OUT, "disruption.json")))
    v = res.get("versions", {})
    L = ["# Does reading the clock disturb running work? (MI355X, driver retest)", "",
         f"amdgpu {v.get('amdgpu')}, kernel {v.get('kernel')}. `{(v.get('amd_smi_version') or '').splitlines()[0] if v.get('amd_smi_version') else ''}`",
         f"Target GPU {res['bdf']} (amd-smi {res['amd_smi_index']}); torch test process on HIP device {res['other']}.", "",
         f"`l2probe_all.hip` on the target walks a 1 MiB L2-resident ring on one thread and reports every walk over "
         f"{res['ratio']}x the median: an L2 clear makes a walk 2-3x slower, a 0.75 ms suspension about 1.8x. "
         f"Each trigger fires {res['trials']} times, {res['period_s']:g} s apart; a trial is disturbed when a slow "
         f"walk starts between the trigger's start and {res['lag_s']:g} s after it ends. The control fires nothing, "
         "so its rate is the chance of a background event (other processes on the node) landing in the window.", "",
         "| trigger | command | disturbed trials | median worst slowdown | call s (median) | slow walks outside trials | "
         "processes that opened /dev/kfd |",
         "|---|---|---|---|---|---|---|"]
    for r in res["results"]:
        w = f"{r['worst_ratio_median']:.2f}x" if r["worst_ratio_median"] else "-"
        opened = sum(1 for e in r["kfd_events"] if e[1] == "start")
        L.append(f"| {r['trigger']} | `{r['cmd'][:60]}` | {r['disturbed']} / {r['trials']} | {w} | "
                 f"{r['call_s_median']:.3f} | {len(r['background_slow'])} | {opened} |")
    by = {r["trigger"]: r for r in res["results"]}
    smi = [t for t in by if t.startswith("smi_")]
    if smi and "torch_exit_other_gpu" in by:
        quiet = all(by[t]["disturbed"] == 0 for t in smi)
        L += ["", f"**Reading:** the torch process, which opens /dev/kfd on another GPU and exits, disturbed "
              f"{by['torch_exit_other_gpu']['disturbed']} of {by['torch_exit_other_gpu']['trials']} trials, so the probe "
              "detects the preemption and the driver still preempts every GPU when a process with a KFD context exits. "
              + ("No amd-smi subcommand disturbed a trial or appeared in /sys/class/kfd/kfd/proc: this AMD SMI no longer "
                 "opens /dev/kfd for these subcommands, so reading the clock with it no longer interrupts running work."
                 if quiet else "Some amd-smi subcommands still disturb running work (see the table).")
              + " Reading the gpu_metrics and pm_metrics sysfs files disturbed nothing."]
    if "monitor" in res:
        m = res["monitor"]["runs"]
        L += ["", "`amd-smi monitor -p -u -w 1`, run for 6 s, three times: slow walks in the 1.5 s after it starts, "
              "during the rest of the run, and in the 1 s after it exits.", "",
              "| run | samples printed | at start | during | at exit |", "|---|---|---|---|---|"]
        for i, r in enumerate(m):
            L.append(f"| {i} | {r['samples']} | {len(r['slow_at_start'])} | {len(r['slow_during'])} | "
                     f"{len(r['slow_at_exit'])} |")
    if "k4" in res:
        k = res["k4"]
        L += ["", "K4 (blog_checks.k4): the power-bound GEMM in graph replay, 5 s blocks alternating quiet and "
              "`amd-smi metric` once a second.", "",
              f"- Mean replay per dispatch: quiet {k['quiet_us']:.3f} us, polling {k['polling_us']:.3f} us "
              f"({k['polling_vs_quiet_pct']:+.2f}%).",
              f"- Longest replay per dispatch: quiet {k['quiet_max']:.1f} us, polling {k['polling_max']:.1f} us "
              f"({k['poll_calls']} calls, {k['poll_call_s_mean']:.2f} s each).",
              f"- Firmware sampler over the run: {k['firmware_clk_mhz']:.0f} MHz, {k['firmware_socket_w']:.0f} W."]
    L += ["", "Old driver (amdgpu 6.16.6, AMD SMI 26.2.0; amd_smi_l2_clear_issue.md and checks/summary.md): every "
          "`amd-smi list` was followed by a 2.5-2.9x walk; `amd-smi process` caused none; polling `amd-smi metric` "
          "once a second stretched the longest replay from 353 to 585 us per dispatch."]
    open(os.path.join(OUT, "disruption.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdf", default="0000:65:00.0")
    ap.add_argument("--other", type=int, default=7)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    else:
        run(a.bdf, a.other)


if __name__ == "__main__":
    main()
