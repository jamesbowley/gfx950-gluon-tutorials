"""HBM traffic, busy and clock every 1 ms from the GPU firmware's metrics table (trimmed copy of
mre/timing_common/pm_sampler.py).

The firmware publishes a new MetricsTable_t (version 0x14 on MI355X, 0x15 on MI350X; layout from
drivers/gpu/drm/amd/pm/swsmu/inc/pmfw_if/smu_v13_0_12_pmfw.h in Linux v6.18) every 1 ms at
/sys/bus/pci/devices/<bdf>/pm_metrics: a 16-byte header and the table. No root needed. Its running
totals (...Acc) give exact amounts between two tables; DramBandwidthAcc counts HBM reads and writes.

The sampler runs in its own process, so it doesn't compete with the benchmark's host thread:

    with PmSampler(bdf, "run.npz"):
        ...
    w = windows(load("run.npz"))
    summarize(w, t_from_ns, t_to_ns)
"""

import argparse
import os
import signal
import struct
import subprocess
import sys
import time

import numpy as np

HEADER = struct.Struct("<HHIII")  # structure_size, pad, mp1_ip_version, pmfw_version, pmmetrics_version
FIELDS = [
    ("AccumulationCounter", "Q", 1), ("MaxSocketTemperature", "I", 1), ("MaxVrTemperature", "I", 1),
    ("MaxHbmTemperature", "I", 1), ("MaxSocketTemperatureAcc", "Q", 1), ("MaxVrTemperatureAcc", "Q", 1),
    ("MaxHbmTemperatureAcc", "Q", 1), ("SocketPowerLimit", "I", 1), ("SocketPower", "I", 1),
    ("Timestamp", "Q", 1), ("SocketEnergyAcc", "Q", 1), ("XcdEnergyAcc", "Q", 1), ("AidEnergyAcc", "Q", 1),
    ("HbmEnergyAcc", "Q", 1), ("GfxclkFrequencyLimit", "I", 1), ("FclkFrequency", "I", 1),
    ("UclkFrequency", "I", 1), ("SocclkFrequency", "I", 4), ("VclkFrequency", "I", 4),
    ("DclkFrequency", "I", 4), ("LclkFrequency", "I", 4), ("GfxclkFrequencyAcc", "Q", 8),
    ("MaxLclkDpmRange", "I", 1), ("MinLclkDpmRange", "I", 1), ("XgmiWidth", "I", 1), ("XgmiBitrate", "I", 1),
    ("XgmiReadBandwidthAcc", "Q", 8), ("XgmiWriteBandwidthAcc", "Q", 8), ("SocketGfxBusy", "I", 1),
    ("DramBandwidthUtilization", "I", 1), ("SocketGfxBusyAcc", "Q", 1), ("DramBandwidthAcc", "Q", 1),
    ("MaxDramBandwidth", "I", 1), ("DramBandwidthUtilizationAcc", "Q", 1), ("PcieBandwidthAcc", "Q", 4),
    ("ProchotResidencyAcc", "I", 1), ("PptResidencyAcc", "I", 1), ("SocketThmResidencyAcc", "I", 1),
    ("VrThmResidencyAcc", "I", 1), ("HbmThmResidencyAcc", "I", 1), ("GfxLockXCDMak", "I", 1),
    ("GfxclkFrequency", "I", 8), ("XgmiReadDataSizeAcc", "Q", 8), ("XgmiWriteDataSizeAcc", "Q", 8),
    ("PcieBandwidth", "I", 4), ("PCIeL0ToRecoveryCountAcc", "I", 1), ("PCIenReplayAAcc", "I", 1),
    ("PCIenReplayARolloverCountAcc", "I", 1), ("PCIeNAKSentCountAcc", "I", 1),
    ("PCIeNAKReceivedCountAcc", "I", 1), ("VcnBusy", "I", 4), ("JpegBusy", "I", 40),
    ("PCIeLinkSpeed", "I", 1), ("PCIeLinkWidth", "I", 1), ("GfxBusy", "I", 8), ("GfxBusyAcc", "Q", 8),
    ("PCIeOtherEndRecoveryAcc", "I", 1), ("GfxclkBelowHostLimitPptAcc", "Q", 8),
    ("GfxclkBelowHostLimitThmAcc", "Q", 8), ("GfxclkBelowHostLimitTotalAcc", "Q", 8),
    ("GfxclkLowUtilizationAcc", "Q", 8), ("AidTemperature", "I", 4), ("XcdTemperature", "I", 8),
    ("HbmTemperature", "I", 8),
]
TABLE = struct.Struct("<" + "".join(f"{n}{t}" for _, t, n in FIELDS))
assert TABLE.size == 1284
READ_BYTES = HEADER.size + TABLE.size
FIX = 1024.0  # MHz, %, GB/s fields are x1024


def bdf_of_current_device():
    import torch
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"


def decode(raw):
    hdr = HEADER.unpack_from(raw, 0)
    if hdr[4] not in (0x14, 0x15):
        raise ValueError(f"pmmetrics version {hdr[4]:#x}, this decoder is for 0x14 and 0x15")
    vals = TABLE.unpack_from(raw, HEADER.size)
    out, k = {}, 0
    for name, _, n in FIELDS:
        out[name] = vals[k] if n == 1 else vals[k:k + n]
        k += n
    return out


def sample(bdf, out, period_us=250):
    path = f"/sys/bus/pci/devices/{bdf}/pm_metrics"
    stop = [False]

    def _stop(*_):
        stop[0] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    raws, t0s, t1s = [], [], []
    last = None
    period = period_us * 1e-6
    while not stop[0]:
        t0 = time.monotonic_ns()
        with open(path, "rb") as f:
            raw = f.read(READ_BYTES)
        t1 = time.monotonic_ns()
        counter = raw[HEADER.size:HEADER.size + 8]
        if counter != last:  # keep the first read of each table
            raws.append(raw)
            t0s.append(t0)
            t1s.append(t1)
            last = counter
        rest = period - (time.monotonic_ns() - t0) * 1e-9
        if rest > 0:
            time.sleep(rest)
    np.savez(out, raw=np.frombuffer(b"".join(raws), dtype=np.uint8).reshape(len(raws), READ_BYTES),
             t0_ns=np.array(t0s, dtype=np.int64), t1_ns=np.array(t1s, dtype=np.int64))


class PmSampler:
    """Runs the sampler in its own process for the duration of a with-block."""

    def __init__(self, bdf, out, period_us=250):
        self.out = os.path.abspath(out)
        self.cmd = [sys.executable, "-m", "common.pm_sampler", "--bdf", bdf, "--out", self.out,
                    "--period-us", str(period_us)]

    def __enter__(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = {k: v for k, v in os.environ.items()  # not traced when the caller runs under rocprofv3
               if k != "LD_PRELOAD" and not k.startswith(("ROCP", "ROCPROF", "HSA_TOOLS"))}
        self.p = subprocess.Popen(self.cmd, cwd=here, env=env)
        time.sleep(0.3)  # let it start and see a few tables
        return self

    def __exit__(self, *exc):
        time.sleep(0.05)
        self.p.send_signal(signal.SIGINT)
        self.p.wait(timeout=30)
        return False


def load(path):
    z = np.load(path)
    return dict(tables=[decode(r.tobytes()) for r in z["raw"]], t0_ns=z["t0_ns"], t1_ns=z["t1_ns"])


def windows(rec):
    """Per-window values between consecutive tables (normally 1 ms each): host time of the window
    end (ns, monotonic), busy and clock per XCD, and HBM bandwidth (GB/s, reads and writes)."""
    T = rec["tables"]
    g = lambda name: np.array([t[name] for t in T], dtype=np.float64)
    dcnt = np.diff(g("AccumulationCounter"))
    busy_acc = np.array([t["GfxBusyAcc"] for t in T], dtype=np.float64)
    clk_acc = np.array([t["GfxclkFrequencyAcc"] for t in T], dtype=np.float64)
    return dict(
        host_ns=((rec["t0_ns"] + rec["t1_ns"]) / 2)[1:],
        busy_pct=np.diff(busy_acc, axis=0) / FIX / dcnt[:, None],
        clk_mhz=np.diff(clk_acc, axis=0) / FIX / dcnt[:, None],
        dram_gbps=np.diff(g("DramBandwidthAcc")) / FIX / dcnt,  # matches bytes/time of a 4 GiB read
    )


def summarize(w, t_from_ns=None, t_to_ns=None, min_busy=95.0):
    """Means over the windows inside [t_from, t_to] where every XCD is >= min_busy % busy."""
    m = np.ones(len(w["host_ns"]), bool)
    if t_from_ns is not None:
        m &= w["host_ns"] >= t_from_ns
    if t_to_ns is not None:
        m &= w["host_ns"] <= t_to_ns
    busy = m & (w["busy_pct"].min(axis=1) >= min_busy)
    if not busy.any():
        return dict(windows=int(m.sum()), busy_windows=0)
    return dict(windows=int(m.sum()), busy_windows=int(busy.sum()),
                dram_gbps=float(w["dram_gbps"][busy].mean()),
                clk_mean_mhz=float(w["clk_mhz"][busy].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--period-us", type=float, default=250)
    a = ap.parse_args()
    sample(a.bdf, a.out, a.period_us)


if __name__ == "__main__":
    main()
