"""Blog sweep, the checks K1 to K8 of the post: can each be done with public tools, and what does it read?

  k1   the empty kernel's time with this harness: graphs of at least 4 ms with one event pair, and a plain
       loop with one event pair (the post's K1 expects the dispatch floor, about 1.55 us back to back)
  k2   rocprofv3 counters for memory traffic on the 64 MiB read: which exist on this GPU (rocprofv3 -L), and
       their value per dispatch against the bytes the kernel reads, on a cold rotating ring and on one set of
       buffers replayed (warm), one rocprofv3 pass per counter
  k4   amd-smi during a power-bound GEMM run: how long one `amd-smi metric` call takes and what it reports,
       what `amd-smi monitor` offers, and what polling amd-smi costs the run (it opens /dev/kfd, which
       pauses every GPU of the node): 5 s blocks with and without a call every POLL_S, alternating
  k6   the idle share of a traced region, from traces already recorded: the plain loops of blog_tools (trace)
       and the graph replays of blog_profiler (trace), as sum of kernel durations against the traced span

Run only while no other experiment is running on the node (k2 and k4 open /dev/kfd).

    HIP_VISIBLE_DEVICES=6 python3 blog_checks.py            # about 15 min -> results/blog/checks/
    python3 blog_checks.py --summary
"""

import argparse
import csv
import glob
import gzip
import json
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np

import blog_common as bc
import stop_common as sc

OUT = os.path.join(bc.ROOT, "checks")
POLL_S = 1.0
K2_PATTERN = re.compile(r"(TCC_EA0?_RDREQ\w*|TCC_EA0?_WRREQ\w*|FETCH_SIZE|WRITE_SIZE|MALL\w*|\w*DRAM\w*|\w*HBM\w*)")
K2_N = 64


def _ev():
    import torch
    return torch.cuda.Event(enable_timing=True)


def k1():
    import torch
    from timing_common import kernels
    empty, _, _ = kernels.make_empty()
    g, d, _ = sc.graph([empty])
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    res = {}
    a, z = _ev(), _ev()
    reps = 200
    a.record()
    for _ in range(reps):
        g.replay()
    z.record()
    z.synchronize()
    res["graph_us"] = a.elapsed_time(z) * 1e3 / (reps * d)
    n = 20000
    a.record()
    for _ in range(n):
        empty()
    z.record()
    z.synchronize()
    res["loop_us"] = a.elapsed_time(z) * 1e3 / n
    res["dispatches_per_replay"] = d
    return res


K2_UNIT = {"FETCH_SIZE": 1024, "TCC_EA0_RDREQ_DRAM_32B_sum": 32, "TCC_EA0_RDREQ_32B_sum": 32,
           "TCC_EA0_RDREQ_DRAM_sum": 128, "TCC_EA0_RDREQ_sum": 128}
K2_PREFER = ["FETCH_SIZE", "TCC_EA0_RDREQ_DRAM_sum", "TCC_EA0_RDREQ_DRAM_32B_sum", "TCC_EA0_RDREQ_32B_sum",
             "TCC_EA0_RDREQ_sum"]


def k2_list():
    """rocprofv3 -L needs an application to attach to on this version; a one-line torch program does."""
    p = subprocess.run(["rocprofv3", "-L", "--", sys.executable, "-c", "import torch; torch.zeros(1, device='cuda')"],
                       capture_output=True, text=True, timeout=600)
    found = set(re.findall(r"\b\w+\b", p.stdout))
    names = sorted(set(K2_PATTERN.findall(p.stdout)))
    return dict(candidates=names, tested=[c for c in K2_PREFER if c in found], list_bytes=len(p.stdout),
                returncode=p.returncode)


def k2_worker():
    """Under rocprofv3 --pmc: K2_N dispatches of the 64 MiB read on its cold ring, then K2_N on one set."""
    import torch
    from timing_common import rotation
    launchers, info = rotation.build(sc.KERNELS["read64"], seed=0)
    for f in launchers:
        f()
    torch.cuda.synchronize()
    for i in range(K2_N):
        launchers[i % len(launchers)]()
    torch.cuda.synchronize()
    for _ in range(K2_N):
        launchers[0]()
    torch.cuda.synchronize()
    json.dump(dict(bytes=info["bytes"], copies=len(launchers), warmup=len(launchers)), open(os.environ["K2_META"], "w"))


def k2_run(counter, bdf):
    d = os.path.join(OUT, "k2", counter)
    os.makedirs(d, exist_ok=True)
    meta = os.path.join(d, "meta.json")
    cmd = ["rocprofv3", "--pmc", counter, "--output-format", "csv", "-d", d, "-o", "k2", "--",
           sys.executable, os.path.abspath(__file__), "--k2-worker"]
    env = dict(os.environ, K2_META=meta)
    p = subprocess.run(cmd, cwd=sc.HERE, capture_output=True, text=True, env=env, timeout=1800)
    rows = []
    for f in glob.glob(os.path.join(d, "**", "*counter_collection.csv"), recursive=True):
        rows += [r for r in csv.DictReader(open(f)) if r.get("Kernel_Name", "").startswith("read_kernel")]
    if p.returncode or not rows or not os.path.exists(meta):
        return dict(counter=counter, ok=False, returncode=p.returncode, tail=(p.stdout + p.stderr)[-1500:])
    m = json.load(open(meta))
    by = {}
    for r in rows:
        by.setdefault(int(r["Dispatch_Id"]), 0.0)
        by[int(r["Dispatch_Id"])] += float(r["Counter_Value"])
    vals = [by[k] for k in sorted(by)]
    cold, warm = vals[m["warmup"]:m["warmup"] + K2_N], vals[m["warmup"] + K2_N:]
    return dict(counter=counter, ok=True, bytes=m["bytes"], dispatches=len(vals), cold_mean=float(np.mean(cold)),
                warm_mean=float(np.mean(warm)) if warm else None)


def _amd_smi(args, timeout=60):
    t0 = time.perf_counter()
    p = subprocess.run(["amd-smi", *args], capture_output=True, text=True, timeout=timeout)
    return time.perf_counter() - t0, p.returncode, p.stdout, p.stderr


def k4(bdf):
    import torch
    idx = bc.amd_smi_index(bdf)
    res = dict(amd_smi_index=idx)
    dt, rc, so, se = _amd_smi(["metric", "-g", str(idx), "--clock", "--power", "--json"])
    res["metric_call_s"], res["metric_rc"] = dt, rc
    res["metric_output"] = so[:6000] if rc == 0 else (so + se)[-2000:]
    _, rc, so, se = _amd_smi(["monitor", "--help"])
    res["monitor_help"] = (so + se)[:6000]
    from timing_common import rotation
    launchers, _ = rotation.build(sc.KERNELS["gemm_pb"], seed=0)
    g, d, _ = sc.graph(launchers)
    stop = threading.Event()
    calls = []

    def poller():
        while not stop.is_set():
            t, rc, _, _ = _amd_smi(["metric", "-g", str(idx), "--clock", "--power"])
            calls.append((time.monotonic(), t, rc))
            stop.wait(POLL_S)

    blocks = []
    with sc.Recording(OUT, "k4", bdf):
        end = time.monotonic() + 30
        while time.monotonic() < end:   # warm-up
            g.replay()
        torch.cuda.synchronize()
        for b in range(12):
            polling = b % 2 == 1
            th = None
            if polling:
                stop.clear()
                th = threading.Thread(target=poller)
                th.start()
            spans = []
            prev = _ev()
            prev.record()
            t_end = time.monotonic() + 5
            pend = []
            while time.monotonic() < t_end:
                g.replay()
                e = _ev()
                e.record()
                pend.append((prev, e))
                prev = e
                if len(pend) > 4:
                    a, z = pend.pop(0)
                    z.synchronize()
                    spans.append(a.elapsed_time(z) * 1e3 / d)
            for a, z in pend:
                z.synchronize()
                spans.append(a.elapsed_time(z) * 1e3 / d)
            if th:
                stop.set()
                th.join()
            s = np.array(spans[10:])
            blocks.append(dict(polling=polling, us=float(s.mean()), p99=float(np.percentile(s, 99)),
                               max=float(s.max()), replays=int(len(s))))
    q = [b for b in blocks if not b["polling"]]
    p = [b for b in blocks if b["polling"]]
    res.update(blocks=blocks, quiet_us=float(np.mean([b["us"] for b in q])), polling_us=float(np.mean([b["us"] for b in p])),
               quiet_max=float(np.max([b["max"] for b in q])), polling_max=float(np.max([b["max"] for b in p])),
               poll_calls=len(calls), poll_call_s_mean=float(np.mean([c[1] for c in calls])) if calls else None)
    res["polling_vs_quiet_pct"] = 100 * (res["polling_us"] / res["quiet_us"] - 1)
    pm = sc.load_pm(os.path.join(OUT, "k4_pm.npz"))
    res["firmware_clk_mhz"] = float(np.nanmean(pm["clk_mhz"])) if "clk_mhz" in pm else None
    res["firmware_socket_w"] = float(np.nanmean(pm["socket_w"])) if "socket_w" in pm else None
    return res


def _trace_csv(path):
    return list(csv.DictReader(gzip.open(path, "rt")))


def idle_share(rows, name, split_us=1e4):
    ks = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"])) for r in rows if r["Kernel_Name"].startswith(name))
    if len(ks) < 2:
        return None
    ks = np.array(ks, dtype=np.int64)
    gaps = (ks[1:, 0] - ks[:-1, 1]) / 1e3
    inside = gaps < split_us
    busy = ((ks[:, 1] - ks[:, 0]) / 1e3).sum()
    idle = gaps[inside].sum()
    return dict(dispatches=int(len(ks)), idle_share_pct=float(100 * idle / (busy + idle)),
                gap_median_us=float(np.median(gaps[inside])) if inside.any() else None)


def k6():
    res = {}
    for d, pat, label in ((os.path.join(bc.ROOT, "tools"), "*_trace", "plain loop (blog_tools trace)"),
                          (os.path.join(bc.ROOT, "profiler"), "*_trace_r0", "graph replays (blog_profiler trace)")):
        for jf in sorted(glob.glob(os.path.join(d, pat + ".json"))):
            m = json.load(open(jf))
            f = glob.glob(os.path.join(d, "traces", m["tag"], "**", "*kernel_trace.csv.gz"), recursive=True)
            if not f:
                continue
            s = idle_share(_trace_csv(f[0]), m["kernel_name"])
            if s:
                res[m["tag"]] = dict(s, source=label)
    return res


def summary():
    r = json.load(open(os.path.join(OUT, "checks.json")))
    L = ["# The public checks behind K1 to K8 (MI355X)", "", __doc__.split("\n\n")[1], ""]
    if "k1" in r:
        k = r["k1"]
        L += ["## K1: the empty kernel", "",
              f"- Graph replay, one event pair: {k['graph_us']:.3f} us per dispatch ({k['dispatches_per_replay']} per replay).",
              f"- Plain loop, one event pair: {k['loop_us']:.3f} us per launch (the host's launch rate, not the GPU).", ""]
    if "k2" in r:
        k = r["k2"]
        L += ["## K2: memory-traffic counters", "",
              f"{len(k['candidates'])} memory-traffic counters in `rocprofv3 -L`; tested: {', '.join(k.get('tested', []))}. "
              "FETCH_SIZE is in KB; the TCC_EA0_RDREQ counters count requests (the _32B ones count 32-byte units). "
              "Under --pmc every counted dispatch starts with the caches reset (HANDOVER.md), so the warm column "
              "shows what --pmc can see of a warm set.", ""]
        rows = []
        for c in k.get("runs", []):
            if not c["ok"]:
                rows.append([c["counter"], "failed", "", "", "", ""])
                continue
            unit = K2_UNIT.get(c["counter"])
            rows.append([c["counter"], f"{c['cold_mean']:.4g}", sc.fmt(c["warm_mean"], ".4g"), sc.fmt(unit, "g"),
                         sc.fmt(c["cold_mean"] * unit / c["bytes"] if unit else None, ".3f"),
                         sc.fmt(c["warm_mean"] * unit / c["bytes"] if unit and c["warm_mean"] else None, ".3f")])
        L += sc.md_table(["counter", "per dispatch, cold ring", "per dispatch, one set (warm)", "bytes per unit",
                          "cold, bytes / bytes read", "warm, bytes / bytes read"], rows) + [""]
        L += ["**Reading:** every usable counter gives exactly the bytes the kernel reads (1.00), on the cold ring and on "
              "the warm set alike. They count what leaves the L2 towards memory, not what the memory itself serves, and "
              "counter collection resets the caches before each counted dispatch. So no public rocprofv3 counter can "
              "tell a cold measurement from a warm one on this GPU, and the post's K2 has to be a timing check instead "
              "(K3: double the copies and the time does not move). The 128 bytes per request of TCC_EA0_RDREQ is "
              "inferred from the ratio, not documented here.", ""]
    if "k4" in r:
        k = r["k4"]
        L += ["## K4: amd-smi", "",
              "**Reading:** `amd-smi metric` reports the clock per XCD and the socket power; `amd-smi monitor -p -u -w "
              "INTERVAL` repeats it with a whole-second interval. One call costs about 0.26 s of host time and opens "
              "/dev/kfd, which pauses every GPU of the node: polling once a second hardly moves the mean but stretches "
              "single replays. Sample the clock and power at a few points of a long run, not continuously, and never "
              "from inside a short timed region.", "",
              f"- One `amd-smi metric --clock --power` call takes {k['metric_call_s']:.2f} s (exit {k['metric_rc']}).",
              f"- Polling it every {POLL_S:g} s during the power-bound GEMM: {k['polling_vs_quiet_pct']:+.2f}% on the mean "
              f"replay time ({k['poll_calls']} calls, {sc.fmt(k['poll_call_s_mean'], '.2f')} s each); the longest replay "
              f"per dispatch {k['polling_max']:.1f} us polling against {k['quiet_max']:.1f} us quiet.",
              f"- Firmware sampler over the run: {sc.fmt(k['firmware_clk_mhz'], '.0f')} MHz, {sc.fmt(k['firmware_socket_w'], '.0f')} W.",
              "", "`amd-smi metric` output (first part):", "", "```text", k["metric_output"][:2500], "```", "",
              "`amd-smi monitor --help` (first part):", "", "```text", k["monitor_help"][:2500], "```", ""]
    if "k6" in r:
        L += ["## K6: idle share of a traced region", ""]
        L += sc.md_table(["run", "source", "dispatches", "idle share %", "median gap us"],
                         [[t, v["source"], v["dispatches"], f"{v['idle_share_pct']:.1f}", sc.fmt(v["gap_median_us"], ".2f")]
                          for t, v in r["k6"].items()]) + [""]
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="k1,k2,k4,k6")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--k2-worker", action="store_true")
    a = ap.parse_args()
    if a.k2_worker:
        k2_worker()
        return
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "checks.json")
    if not a.summary:
        r = json.load(open(path)) if os.path.exists(path) else {}
        bdf = sc.visible_bdf()
        only = a.only.split(",")
        if "k6" in only:
            r["k6"] = k6()
        if "k1" in only:
            r["k1"] = k1()
        if "k2" in only:
            r["k2"] = k2_list()
            r["k2"]["runs"] = [k2_run(c, bdf) for c in r["k2"]["tested"]]
        if "k4" in only:
            r["k4"] = k4(bdf)
        sc.save_json(path, r)
    summary()


if __name__ == "__main__":
    main()
