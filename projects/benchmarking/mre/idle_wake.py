"""What takes an idle GPU out of its deep idle state (clock ~503 or ~1,405 MHz by firmware; entered about 5 s
after the last work, from 2,400 MHz).

A holder process keeps a context on GPU `ours`, as a benchmark between runs does, and the 1 ms sampler
records it. Each trigger waits for ours to be in deep idle (power_limit.wait_deep_idle), then does one
thing elsewhere; a wake is the clock rising above WAKE_MHZ within WINDOW_S after it:
  none          nothing (the control)
  import        a new process imports torch (HIP_VISIBLE_DEVICES=other), no GPU initialisation
  hip_init      a new process with HIP_VISIBLE_DEVICES=other allocates a tensor and synchronises
  rocr_init     the same with ROCR_VISIBLE_DEVICES=other instead
  load          a process already holding a context on `other` runs a GEMM there for LOAD_S
  smi_one       amd-smi metric -p on the other GPU
  smi_all       amd-smi metric -p on every GPU
  exit          the process with the context on `other` exits (last)
Processes that appear or disappear in /sys/class/kfd/kfd/proc (any user's) are logged throughout, so
wakes not caused by a trigger can be matched to them.

    python3 idle_wake.py --ours 2 --other 7          # ~5 min -> results/stop/power_limit/wake/
    python3 idle_wake.py --summary
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

import power_limit as pl
import stop_common as sc
from timing_common import pm_sampler as pm

OUT = os.path.join(pl.OUT, "wake")
KFD = "/sys/class/kfd/kfd/proc"
WAKE_MHZ = 2000  # between the deep (503 or 1,405 MHz, by firmware) and the shallow (2,400 MHz) idle state
WINDOW_S = 3.0
LOAD_S = 2.0
REPS = 2
TRIGGERS = ["none", "import", "hip_init", "rocr_init", "load", "smi_one", "smi_all"]

HOLDER = """
import sys, torch
x = torch.ones(1, device='cuda'); torch.cuda.synchronize()
print('ready', flush=True)
for line in sys.stdin:
    if line.strip() == 'exit':
        break
"""

LOADER = """
import sys, time, torch
sys.path.insert(0, {here!r})
import stop_common as sc
launchers, _ = sc.build('gemm_pb')
g, n, t = sc.graph(launchers)
torch.cuda.synchronize()
print('ready', flush=True)
for line in sys.stdin:
    cmd = line.split()
    if cmd[0] == 'run':
        t_end = time.monotonic() + float(cmd[1])
        while time.monotonic() < t_end:
            g.replay()
        torch.cuda.synchronize()
        print('done', flush=True)
    elif cmd[0] == 'exit':
        break
"""

INIT = "import torch; x = torch.ones(1, device='cuda'); torch.cuda.synchronize()"


def smi_index(bdf):
    out = subprocess.run(["amd-smi", "list"], capture_output=True, text=True).stdout
    gpu = None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("GPU:"):
            gpu = int(s.split()[1])
        elif s.startswith("BDF:") and s.split()[1].lower() == bdf.lower():
            return gpu
    raise RuntimeError(f"{bdf} not in amd-smi list")


def kfd_watch(stop, events, t_ref):
    prev = set()
    while not stop.is_set():
        try:
            cur = set(os.listdir(KFD))
        except OSError:
            cur = prev
        t = (time.monotonic_ns() - t_ref) / 1e9
        events += [dict(t_s=t, pid=p, what="appear") for p in sorted(cur - prev)]
        events += [dict(t_s=t, pid=p, what="disappear") for p in sorted(prev - cur)]
        prev = cur
        time.sleep(0.01)


def run(ours, other):
    os.makedirs(OUT, exist_ok=True)
    bdfs = pm.bdfs_of_visible_devices()
    b_ours, b_other = bdfs[ours], bdfs[other]
    idx_other = smi_index(b_other)
    env = {k: v for k, v in os.environ.items() if k not in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}
    hip_other = dict(env, HIP_VISIBLE_DEVICES=str(other))
    py = lambda code, e: subprocess.run([sys.executable, "-c", code], env=e, cwd=sc.HERE, capture_output=True, text=True)
    holder = subprocess.Popen([sys.executable, "-c", HOLDER], env=dict(env, HIP_VISIBLE_DEVICES=str(ours)),
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "ready"
    loader = subprocess.Popen([sys.executable, "-c", LOADER.format(here=sc.HERE)], env=hip_other,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert loader.stdout.readline().strip() == "ready"
    t_ref = time.monotonic_ns()
    events, trig = [], []
    stop = threading.Event()
    th = threading.Thread(target=kfd_watch, args=(stop, events, t_ref), daemon=True)
    th.start()
    rel = lambda: (time.monotonic_ns() - t_ref) / 1e9

    def act(name):
        if name == "import":
            py("import torch", hip_other)
        elif name == "hip_init":
            py(INIT, hip_other)
        elif name == "rocr_init":
            py(INIT, dict(env, ROCR_VISIBLE_DEVICES=str(other)))
        elif name == "load":
            loader.stdin.write(f"run {LOAD_S}\n")
            loader.stdin.flush()
            assert loader.stdout.readline().strip() == "done"
        elif name == "smi_one":
            subprocess.run(["amd-smi", "metric", "-p", "-g", str(idx_other)], capture_output=True)
        elif name == "smi_all":
            subprocess.run(["amd-smi", "metric", "-p"], capture_output=True)
        elif name == "exit":
            loader.stdin.write("exit\n")
            loader.stdin.flush()
            loader.wait()

    order = [t for _ in range(REPS) for t in TRIGGERS] + ["exit"]
    with pm.PmSampler(b_ours, os.path.join(OUT, "ours_pmraw.npz")):
        for name in order:
            w = pl.wait_deep_idle(b_ours, max_s=120)
            t0 = rel()
            act(name)
            t1 = rel()
            trig.append(dict(name=name, t0_s=t0, t1_s=t1, deep_before=w))
            print(f"{name:10s} at {t0:7.2f} s (took {t1 - t0:.2f} s); waited {w['waited_s']:.1f} s for deep idle, "
                  f"{w['wakes']} wakes while waiting", flush=True)
            time.sleep(WINDOW_S)
        time.sleep(1.0)
    stop.set()
    th.join()
    holder.stdin.write("exit\n")
    holder.stdin.flush()
    holder.wait()
    sc.compact_pm(os.path.join(OUT, "ours_pmraw.npz"), os.path.join(OUT, "ours_pm.npz"), t_ref)
    json.dump(dict(ours=ours, other=other, bdf_ours=b_ours, bdf_other=b_other, smi_other=idx_other, triggers=trig,
                   kfd_events=events, holder_pid=holder.pid, loader_pid=loader.pid),
              open(os.path.join(OUT, "wake.json"), "w"), indent=1)


def summary():
    m = json.load(open(os.path.join(OUT, "wake.json")))
    p = sc.load_pm(os.path.join(OUT, "ours_pm.npz"))
    t, c = p["t_s"], p["clk_mhz"].mean(axis=1)
    up = np.flatnonzero((c[1:] > WAKE_MHZ) & (c[:-1] <= WAKE_MHZ)) + 1   # windows where a wake starts
    wakes = t[up]
    rows = []
    for tr in m["triggers"]:
        s = (wakes >= tr["t0_s"]) & (wakes <= tr["t1_s"] + WINDOW_S)
        rows.append(dict(name=tr["name"], woke=bool(s.any()),
                         latency_ms=float((wakes[s][0] - tr["t0_s"]) * 1e3) if s.any() else float("nan"),
                         took_s=tr["t1_s"] - tr["t0_s"]))
    own = {str(m["holder_pid"]), str(m["loader_pid"])}
    unexplained = []
    for w in wakes:
        if any(tr["t0_s"] - 0.05 <= w <= tr["t1_s"] + WINDOW_S for tr in m["triggers"]):
            continue
        near = [e for e in m["kfd_events"] if abs(e["t_s"] - w) < 1.0 and e["pid"] not in own]
        unexplained.append(dict(t_s=float(w), kfd=[f"{e['what']} {e['pid']} at {e['t_s'] - w:+.2f} s" for e in near]))
    L = ["# What wakes a GPU from deep idle", "",
         f"Ours: HIP {m['ours']} ({m['bdf_ours']}), holding a context and idle. Other: HIP {m['other']} "
         f"({m['bdf_other']}, amd-smi {m['smi_other']}). Wake: the clock of ours (mean of XCDs, 1 ms) rising above "
         f"{WAKE_MHZ} MHz within {WINDOW_S:g} s of the trigger; each trigger starts from deep idle.", ""]
    L += sc.md_table(["trigger", "runs", "woke", "latency after the trigger starts (ms)", "trigger took (s)"],
                     [[n, sum(r["name"] == n for r in rows), sum(r["woke"] for r in rows if r["name"] == n),
                       ", ".join(sc.fmt(r["latency_ms"], ".0f") for r in rows if r["name"] == n),
                       ", ".join(f"{r['took_s']:.2f}" for r in rows if r["name"] == n)]
                      for n in dict.fromkeys(r["name"] for r in rows)])
    L += ["", f"## Wakes outside the triggers ({len(unexplained)})", "",
          "With the KFD processes (any user) that appeared or disappeared within 1 s.", ""]
    L += [f"- {u['t_s']:.2f} s: " + ("; ".join(u["kfd"]) if u["kfd"] else "no KFD process event within 1 s")
          for u in unexplained]
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "summary.md"), "w").write(txt)
    print(txt)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(16, 4.5))
    ax.plot(t, c, color="tab:purple", lw=0.6, label="clock of ours (mean of XCDs, 1 ms)")
    for i, tr in enumerate(m["triggers"]):
        ax.axvspan(tr["t0_s"], tr["t1_s"] + 0.05, color=f"C{i % 10}", alpha=0.25)
        ax.text(tr["t0_s"], 2550, tr["name"], rotation=90, fontsize=7, va="bottom")
    ke = [e for e in m["kfd_events"] if e["pid"] not in own]
    ax.plot([e["t_s"] for e in ke], [450] * len(ke), "kv", ms=4, label="another process opens or closes a GPU context")
    ax.set(xlabel="s", ylabel="MHz", ylim=(300, 2900),
           title="what takes the GPU out of deep idle: triggers (shaded) and other processes' GPU contexts (triangles)")
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "wake.png"), dpi=100)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", type=int, default=2)
    ap.add_argument("--other", type=int, default=7)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    OUT = a.out
    if not a.summary:
        run(a.ours, a.other)
    summary()


if __name__ == "__main__":
    main()
