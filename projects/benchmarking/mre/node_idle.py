"""Is a GPU (or the node) idle? For the chain scripts.

amd-smi lists every process that uses any GPU against every GPU, with memory only on the ones it
allocated on, so "a process is listed" does not mean "the GPU is busy". A GPU counts as busy here
if its socket power is above --max-w or a process holds more than --max-mib of its memory.

    python3 node_idle.py --gpus 0          # exit 0 if amd-smi GPU 0 is idle now
    python3 node_idle.py --gpus all --wait 600   # block until every GPU has been idle for 600 s
"""

import argparse
import re
import subprocess
import sys
import time

UNITS = {"B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "KIB": 2 ** 10, "MIB": 2 ** 20, "GIB": 2 ** 30}


def _blocks(txt):
    """{amd-smi GPU index: text of its block}."""
    out, gpu = {}, None
    for ln in txt.splitlines():
        m = re.match(r"\s*GPU: (\d+)\s*$", ln)
        if m:
            gpu = int(m.group(1))
            out.setdefault(gpu, "")
        elif gpu is not None:
            out[gpu] += ln + "\n"
    return out


def state():
    """{gpu: (socket W, largest per-process memory in MiB)}."""
    power = _blocks(subprocess.run(["amd-smi", "metric", "--power"], capture_output=True, text=True).stdout)
    procs = _blocks(subprocess.run(["amd-smi", "process"], capture_output=True, text=True).stdout)
    res = {}
    for g, txt in power.items():
        m = re.search(r"SOCKET_POWER: (\d+(?:\.\d+)?) W", txt)
        w = float(m.group(1)) if m else float("nan")
        mem = [float(v) * UNITS[u.upper()] / 2 ** 20
               for v, u in re.findall(r"VRAM_MEM: (\d+(?:\.\d+)?) (\w+)", procs.get(g, ""))]
        res[g] = (w, max(mem, default=0.0))
    return res


def busy(gpus, max_w, max_mib):
    s = state()
    sel = sorted(s) if gpus == "all" else [int(g) for g in gpus.split(",")]
    return [(g, *s[g]) for g in sel if not (s[g][0] <= max_w and s[g][1] <= max_mib)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="all", help="amd-smi indices, comma separated, or all")
    ap.add_argument("--max-w", type=float, default=300.0)
    ap.add_argument("--max-mib", type=float, default=64.0)
    ap.add_argument("--wait", type=float, default=0.0, help="block until idle for this many s in a row")
    ap.add_argument("--poll", type=float, default=15.0)
    a = ap.parse_args()
    if not a.wait:
        b = busy(a.gpus, a.max_w, a.max_mib)
        for g, w, mib in b:
            print(f"amd-smi GPU {g} busy: {w:.0f} W, {mib:.0f} MiB held by one process")
        sys.exit(1 if b else 0)
    since = None
    while True:
        b = busy(a.gpus, a.max_w, a.max_mib)
        now = time.time()
        if b:
            since = None
        elif since is None:
            since = now
        elif now - since >= a.wait:
            print(f"idle for {a.wait:g} s at {time.strftime('%FT%TZ', time.gmtime())}", flush=True)
            return
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
