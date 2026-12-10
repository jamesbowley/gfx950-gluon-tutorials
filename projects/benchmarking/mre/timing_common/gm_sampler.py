"""The public gpu_metrics table (/sys/bus/pci/devices/<bdf>/gpu_metrics), sampled like pm_sampler.

gpu_metrics is the table amd-smi decodes; reading the sysfs file does not open /dev/kfd. Its clocks are
current values (current_gfxclk per XCD, MHz), the firmware's GfxclkFrequency: an exponential average with
a time constant of about 100 ms (pm_sampler), not a running total.

Layouts (drivers/gpu/drm/amd/include/kgd_pp_interface.h, Linux master, 2026-12):
  v1.8  struct gpu_metrics_v1_8, naturally aligned: accumulation_counter at byte 40, firmware_timestamp (10 ns)
        at 288, current_gfxclk[8] (u16) at 296, curr_socket_power (u16, W) at 10.
  v1.9  (amdgpu 6.19 on MI355X) the 4-byte header, a u32 attribute count, then per attribute a u64 encoding
        (unit << 24 | type << 20 | id << 10 | count, AMDGPU_METRICS_ENC_ATTR) followed by `count` values of
        that type, packed. Attribute ids follow enum amdgpu_metrics_attr_id.

    python -m timing_common.gm_sampler --bdf 0000:65:00.0 --out run.npz [--period-us 1000]
    with GmSampler(bdf, "run.npz"): ...
    d = load("run.npz")   # host_ns, fw_ts_s, gfxclk_mhz [n, 8], socket_w
"""

import argparse
import os
import signal
import struct
import subprocess
import sys
import time

import numpy as np

HEADER = struct.Struct("<HBB")  # structure_size, format_revision, content_revision
V18 = dict(accumulation_counter=(40, "<I"), firmware_timestamp=(288, "<Q"), current_gfxclk=(296, "<8H"),
           curr_socket_power=(10, "<H"))


def header(raw):
    size, fmt, content = HEADER.unpack_from(raw, 0)
    return size, fmt, content


V19_TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "Q", 7: "q"}
V19_IDS = dict(curr_socket_power=3, accumulation_counter=9, firmware_timestamp=32, current_gfxclk=33)


def attrs_v19(raw):
    """{attribute id: (unit, values)} of a v1.9 table."""
    (count,) = struct.unpack_from("<I", raw, 4)
    off, out = 8, {}
    for _ in range(count):
        (enc,) = struct.unpack_from("<Q", raw, off)
        off += 8
        unit, typ, aid, n = (enc >> 24) & 0xFF, (enc >> 20) & 0xF, (enc >> 10) & 0x3FF, enc & 0x3FF
        f = V19_TYPES[typ]
        vals = struct.unpack_from(f"<{n}{f}", raw, off)
        off += n * struct.calcsize(f)
        out[aid] = (unit, vals)
    return out


def decode(raw):
    size, fmt, content = header(raw)
    out = {}
    if (fmt, content) == (1, 8):
        for name, (off, f) in V18.items():
            v = struct.unpack_from(f, raw, off)
            out[name] = v[0] if len(v) == 1 else v
        return out
    if (fmt, content) == (1, 9):
        a = attrs_v19(raw)
        for name, aid in V19_IDS.items():
            v = a[aid][1]
            out[name] = v[0] if name != "current_gfxclk" else tuple(v[:8])
        return out
    raise ValueError(f"gpu_metrics v{fmt}.{content}; this decoder is for v1.8 and v1.9")


def sample(bdf, out, period_us=1000):
    path = f"/sys/bus/pci/devices/{bdf}/gpu_metrics"
    stop = [False]

    def _stop(*_):
        stop[0] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    raws, t0s, t1s, last = [], [], [], None
    period = period_us * 1e-6
    reads = 0
    while not stop[0]:
        t0 = time.monotonic_ns()
        with open(path, "rb") as f:
            raw = f.read()
        t1 = time.monotonic_ns()
        reads += 1
        if raw != last:
            raws.append(raw)
            t0s.append(t0)
            t1s.append(t1)
            last = raw
        rest = period - (time.monotonic_ns() - t0) * 1e-9
        if rest > 0:
            time.sleep(rest)
    n = max((len(r) for r in raws), default=0)
    arr = np.zeros((len(raws), n), dtype=np.uint8)
    for i, r in enumerate(raws):
        arr[i, :len(r)] = np.frombuffer(r, dtype=np.uint8)
    np.savez(out, raw=arr, t0_ns=np.array(t0s, dtype=np.int64), t1_ns=np.array(t1s, dtype=np.int64),
             reads=reads, bdf=bdf)


def load(path):
    z = np.load(path)
    tabs = [decode(r.tobytes()) for r in z["raw"]]
    host = (z["t0_ns"] + z["t1_ns"]) / 2
    return dict(host_ns=host, fw_ts_s=np.array([t["firmware_timestamp"] for t in tabs], dtype=np.float64) * 10e-9,
                counter=np.array([t["accumulation_counter"] for t in tabs], dtype=np.int64),
                gfxclk_mhz=np.array([t["current_gfxclk"] for t in tabs], dtype=np.float64),
                socket_w=np.array([t["curr_socket_power"] for t in tabs], dtype=np.float64),
                reads=int(z["reads"]), version=header(z["raw"][0].tobytes()) if len(z["raw"]) else None)


class GmSampler:
    def __init__(self, bdf, out, period_us=1000):
        self.out = os.path.abspath(out)
        self.cmd = [sys.executable, "-m", "timing_common.gm_sampler", "--bdf", bdf, "--out", self.out,
                    "--period-us", str(period_us)]

    def __enter__(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.p = subprocess.Popen(self.cmd, cwd=here)
        time.sleep(0.3)
        return self

    def __exit__(self, *exc):
        self.p.send_signal(signal.SIGINT)
        self.p.wait(timeout=60)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--period-us", type=float, default=1000)
    a = ap.parse_args()
    sample(a.bdf, a.out, a.period_us)


if __name__ == "__main__":
    main()
