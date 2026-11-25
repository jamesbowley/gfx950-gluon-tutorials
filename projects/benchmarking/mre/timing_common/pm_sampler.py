"""1 ms power, clock and busy from the firmware metrics table (pm_metrics), as in section 2.5
of the graph-replay harness study.

The firmware publishes a new MetricsTable_t (version 0x14, smu_v13_0_12, layout from
drivers/gpu/drm/amd/pm/swsmu/inc/pmfw_if/smu_v13_0_12_pmfw.h in Linux v6.18) every 1 ms.
/sys/bus/pci/devices/<bdf>/pm_metrics returns a 16-byte header and the table. No root needed.

Two kinds of fields:
  running totals  (…Acc, AccumulationCounter): differences between two tables are exact totals
  current values  (SocketPower, GfxclkFrequency, GfxclkFrequencyLimit): 0.99/0.01 exponential
                  averages per tick (time constant ~100 ms) - the values amd-smi shows.
Use the running totals. GfxclkFrequencyLimit (the PPT_0 clock limit) has no running total, so
it is recovered per tick by undoing the average where two consecutive tables were read.

Sampler (separate process, so it does not compete with the benchmark's host thread):
    python -m timing_common.pm_sampler --bdf 0000:f5:00.0 --out run.npz [--period-us 250]
  stops on SIGINT/SIGTERM and writes the raw tables plus host monotonic time before/after
  each read (CLOCK_MONOTONIC, the clock of rocprofv3's kernel trace).

    with PmSampler(bdf, "run.npz"):   # starts / stops the process
        ...
    with PmSampler([bdf0, bdf1], "run_{bdf}.npz"):   # one process per GPU
    w = windows(load("run.npz"))      # dict of per-tick arrays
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
ENERGY_J = 2.0 ** -16   # SocketEnergyAcc and friends
FIX = 1024.0            # MHz, %, W and degC fields are x1024
TS_S = 10e-9            # Timestamp unit


def bdf_of_current_device():
    import torch
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"


def bdfs_of_visible_devices(n=None):
    """PCI addresses of HIP devices 0..n-1, queried in a subprocess so this process does not
    initialise HIP. HIP's device order is not rocm-smi's, so never assume index -> bdf."""
    code = ("import torch\n"
            "for i in range(torch.cuda.device_count()):\n"
            "    p = torch.cuda.get_device_properties(i)\n"
            "    print(f'BDF {p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0')\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    bdfs = [l.split()[1] for l in r.stdout.splitlines() if l.startswith("BDF ")]
    return bdfs if n is None else bdfs[:n]


def decode(raw):
    """Raw bytes of one pm_metrics read -> dict of field -> int or tuple."""
    hdr = HEADER.unpack_from(raw, 0)
    if hdr[4] not in (0x14, 0x15):  # 0x15 (MI350X) has the same MetricsTable_t fields as 0x14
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
    hdr = HEADER.unpack_from(raws[0], 0) if raws else (0,) * 5
    np.savez(out, raw=np.frombuffer(b"".join(raws), dtype=np.uint8).reshape(len(raws), READ_BYTES),
             t0_ns=np.array(t0s, dtype=np.int64), t1_ns=np.array(t1s, dtype=np.int64),
             bdf=bdf, pmfw_version=hdr[3], mp1_ip_version=hdr[2])


def out_path(out, bdf):
    """Per-GPU output file: out with {bdf} substituted, else bdf appended before the extension."""
    tag = bdf.replace(":", "_").replace(".", "_")
    if "{bdf}" in out:
        return out.format(bdf=tag)
    root, ext = os.path.splitext(out)
    return f"{root}_{tag}{ext or '.npz'}"


class PmSampler:
    """Run the sampler in its own process for the duration of a with-block.

    bdf is one PCI address (writes to out) or a list of them (one process per GPU, each
    writing to out_path(out, bdf); self.outs maps bdf -> file).
    """

    def __init__(self, bdf, out, period_us=250):
        out = os.path.abspath(out)  # the sampler process runs with cwd set to mre/
        bdfs = [bdf] if isinstance(bdf, str) else list(bdf)
        self.outs = {b: out if isinstance(bdf, str) else out_path(out, b) for b in bdfs}
        self.cmds = [[sys.executable, "-m", "timing_common.pm_sampler", "--bdf", b, "--out", o,
                      "--period-us", str(period_us)] for b, o in self.outs.items()]
        self.out = out

    def __enter__(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = {k: v for k, v in os.environ.items()  # not traced when the caller runs under rocprofv3
               if k != "LD_PRELOAD" and not k.startswith(("ROCP", "ROCPROF", "HSA_TOOLS"))}
        self.ps = [subprocess.Popen(c, cwd=here, env=env) for c in self.cmds]
        self.p = self.ps[0]
        time.sleep(0.3)  # let it start and see a few tables
        return self

    def __exit__(self, *exc):
        time.sleep(0.05)
        for p in self.ps:
            p.send_signal(signal.SIGINT)
        for p in self.ps:
            p.wait(timeout=30)
        return False


def load(path):
    z = np.load(path)
    tabs = [decode(r.tobytes()) for r in z["raw"]]
    return dict(tables=tabs, t0_ns=z["t0_ns"], t1_ns=z["t1_ns"])


def windows(rec):
    """Per-window values between consecutive kept tables (normally 1 ms each).

    Returns arrays of length len(tables)-1: host time of the window end (ns, monotonic, the
    midpoint of the read that returned it), ticks covered, socket/XCD/HBM power (W), clock per
    XCD (MHz, shape [n, 8]), busy per XCD (%), PPT residency (fraction of ticks), DRAM bandwidth
    (GB/s), the smoothed fields, and the PPT_0 clock limit recovered per tick (NaN
    where the previous table was not the immediately preceding one).
    """
    T = rec["tables"]
    g = lambda name: np.array([t[name] for t in T], dtype=np.float64)
    cnt = g("AccumulationCounter")
    ts = g("Timestamp") * TS_S
    dt = np.diff(ts)
    dcnt = np.diff(cnt)
    clk_acc = np.array([t["GfxclkFrequencyAcc"] for t in T], dtype=np.float64)
    busy_acc = np.array([t["GfxBusyAcc"] for t in T], dtype=np.float64)
    lim = g("GfxclkFrequencyLimit") / FIX
    lim_tick = np.full(len(T) - 1, np.nan)
    ok = dcnt == 1
    lim_tick[ok] = (lim[1:][ok] - 0.99 * lim[:-1][ok]) / 0.01
    host_mid = (rec["t0_ns"] + rec["t1_ns"]) / 2
    return dict(
        host_ns=host_mid[1:],
        fw_time_s=ts[1:] - ts[0],
        ticks=dcnt,
        socket_w=np.diff(g("SocketEnergyAcc")) * ENERGY_J / dt,
        xcd_w=np.diff(g("XcdEnergyAcc")) * ENERGY_J / dt,
        aid_w=np.diff(g("AidEnergyAcc")) * ENERGY_J / dt,
        hbm_w=np.diff(g("HbmEnergyAcc")) * ENERGY_J / dt,
        clk_mhz=np.diff(clk_acc, axis=0) / FIX / dcnt[:, None],
        busy_pct=np.diff(busy_acc, axis=0) / FIX / dcnt[:, None],
        ppt_frac=np.diff(g("PptResidencyAcc")) / dcnt,
        dram_gbps=np.diff(g("DramBandwidthAcc")) / FIX / dcnt,  # matches bytes/time of a 4 GiB read
        socket_power_smoothed_w=g("SocketPower")[1:] / FIX,
        gfxclk_smoothed_mhz=np.array([t["GfxclkFrequency"] for t in T], dtype=np.float64)[1:] / FIX,
        ppt0_limit_tick_mhz=lim_tick,
        fclk_mhz=g("FclkFrequency")[1:] / FIX,
        uclk_mhz=g("UclkFrequency")[1:] / FIX,
        max_socket_temp_c=g("MaxSocketTemperature")[1:] / FIX,
        max_hbm_temp_c=g("MaxHbmTemperature")[1:] / FIX,
        power_limit_w=g("SocketPowerLimit")[1:] / FIX,
    )


def summarize(w, t_from_ns=None, t_to_ns=None, min_busy=99.0):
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
                socket_w=float(w["socket_w"][busy].mean()),
                xcd_w=float(w["xcd_w"][busy].mean()), aid_w=float(w["aid_w"][busy].mean()),
                hbm_w=float(w["hbm_w"][busy].mean()),
                clk_mean_mhz=float(w["clk_mhz"][busy].mean()),
                clk_slowest_xcd_mhz=float(w["clk_mhz"][busy].mean(axis=0).min()),
                ppt_frac=float(w["ppt_frac"][busy].mean()),
                dram_gbps=float(w["dram_gbps"][busy].mean()),
                fclk_mhz=float(w["fclk_mhz"][busy].mean()),
                uclk_mhz=float(w["uclk_mhz"][busy].mean()),
                temp_c=float(w["max_socket_temp_c"][busy].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--period-us", type=float, default=250)
    a = ap.parse_args()
    sample(a.bdf, a.out, a.period_us)


if __name__ == "__main__":
    main()
