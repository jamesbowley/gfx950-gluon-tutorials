"""Every GPU's firmware metrics at 10 Hz with wall-clock times, for stop_thermal.py.

Reads /sys/bus/pci/devices/<bdf>/pm_metrics of all GPUs (no root, no HIP), so the idle GPUs serve as thermometers
of the coolant they share with the GPU under test. Per read it keeps the running totals and current values that
stop_thermal.py turns into per-interval power, clock, PPT residency and temperatures. Writes <out>.npz on
SIGINT / SIGTERM, and every CHECKPOINT_S meanwhile (so a crash loses at most that much).

    python3 gpu_thermal_log.py --out results/stop/thermal/gpus &     # stop it with SIGINT
"""

import argparse
import glob
import os
import signal
import time

import numpy as np

from timing_common import pm_sampler as pm

PERIOD_S = 0.1
CHECKPOINT_S = 300.0
SCALAR = ["AccumulationCounter", "Timestamp", "SocketEnergyAcc", "MaxSocketTemperature", "MaxHbmTemperature",
          "MaxVrTemperature", "SocketPower", "SocketPowerLimit", "GfxclkFrequencyLimit", "PptResidencyAcc",
          "SocketThmResidencyAcc", "HbmThmResidencyAcc", "VrThmResidencyAcc", "ProchotResidencyAcc"]
VECTOR = ["GfxclkFrequencyAcc", "GfxBusyAcc", "XcdTemperature", "AidTemperature", "HbmTemperature"]


def save(out, bdfs, wall, mono, rows):
    if not wall:
        return
    d = dict(wall_s=np.array(wall), mono_ns=np.array(mono, dtype=np.int64), bdfs=np.array(bdfs),
             period_s=PERIOD_S, fix=pm.FIX, energy_j=pm.ENERGY_J, ts_s=pm.TS_S)
    for k in SCALAR + VECTOR:
        d[k] = np.array([r[k] for r in rows], dtype=np.uint64 if k.endswith("Acc") or k == "Timestamp" else np.int64)
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, **d)
    os.replace(tmp, out + ".npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="writes <out>.npz")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    paths = sorted(glob.glob("/sys/bus/pci/devices/*/pm_metrics"))
    bdfs = [p.split("/")[-2] for p in paths]
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    wall, mono, rows = [], [], []
    nxt = time.time()
    last_ck = time.time()
    print(f"gpu_thermal_log: {len(bdfs)} GPUs ({', '.join(b[5:7] for b in bdfs)}) every {PERIOD_S} s -> {a.out}.npz", flush=True)
    while not stop:
        t, tm = time.time(), time.monotonic_ns()
        vals = []
        for p in paths:
            with open(p, "rb") as f:
                vals.append(pm.decode(f.read(pm.READ_BYTES)))
        wall.append(t)
        mono.append(tm)
        rows.append({k: [v[k] for v in vals] for k in SCALAR + VECTOR})
        if t - last_ck >= CHECKPOINT_S:
            save(a.out, bdfs, wall, mono, rows)
            last_ck = t
        nxt += PERIOD_S
        time.sleep(max(0.0, nxt - time.time()))
    save(a.out, bdfs, wall, mono, rows)
    print(f"gpu_thermal_log: stopped, {len(wall)} reads", flush=True)


if __name__ == "__main__":
    main()
