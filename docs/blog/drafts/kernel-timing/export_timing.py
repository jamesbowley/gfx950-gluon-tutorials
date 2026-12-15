"""Compact, CPU-only inputs for Figures 6–7 and the supporting recovery plots.

python export_timing.py --mi455x /path/to/gfx12-gluon-tutorials/projects/benchmarking/mres/results
python export_timing.py --bf16 /path/to/mre/results/blog/bf16_timing

Both GPUs: assign replays by midpoint. Average within each trial
before averaging across trials. The reference always has the same graph size.
"""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[3] / "projects/benchmarking/mre/results/stop/power_limit"
OUT = HERE / "revised-a-figure-1"


def read(path):
    return json.loads(path.read_text())


def average(t, y, edges):
    count = np.histogram(t, edges)[0]
    if not count.all():
        raise ValueError("Missing replay coverage")
    return np.histogram(t, edges, weights=y)[0] / count


def recovery_bins(p, ts, ref, t, us, ref_us, t0):
    """Matched 2 ms bins. Firmware timestamps and phase start are in µs."""
    edges = np.arange(0, 41, 2)
    fw = (ts >= t0) & (ts < t0 + 40000)
    assert (p["ticks"][fw] == 1).all()
    assert np.allclose(p["limit_w"][fw], 1400)
    clk = p["clk_mhz"].mean(1).astype(float)
    watts = p["socket_w"].astype(float)
    ref_clk = clk[ref].mean()
    fw_ms = (ts[fw] - t0) / 1000
    return dict(edges_ms=edges, ref_mhz=ref_clk, ref_w=watts[ref].mean(),
                time_pct=100 * (average(t, us, edges) / ref_us - 1),
                clock_pct=100 * (average(fw_ms, clk[fw], edges) / ref_clk - 1),
                watts=average(fw_ms, watts[fw], edges))


def compact(t, us, ref, cold, plot_probe, launches_per_replay):
    """t in ms, us per launch. Count launches using the actual replay size."""
    pct = 100 * (us / ref - 1)
    end = 40 if cold else 20
    selected = t < end
    window = dict(ref_us=ref, window_us=us[selected].mean(), launches=int(selected.sum()) * launches_per_replay,
                  pct=pct[selected].mean(), first_pct=pct[0], first_us=us[0])
    if cold:
        # Small bins can split corresponding replays across trials. Keep the first
        # replays separate by index, then use common log bins once densely sampled.
        bins = np.geomspace(10, 100, 19)
        early = t < bins[0]
        window.update(early_ms=t[early], early_pct=pct[early], tail_pct=average(t, pct, bins))
    elif plot_probe:
        window["probe_pct"] = average(t, pct, np.arange(51))
    return window


def local(folder, tag, cold, edges, bf16=False, *, plot_clock=False, fine_n=4):
    m = read(folder / f"{tag}.json")
    with np.load(folder / f"{tag}_spans.npz") as z:
        us = z["us"].astype(float)
        seg = z["seg"]
        offset = float(z["start_offset_s"])
        busy = z["busy"] if bf16 else None
    names = np.array([o["name"] for o in m["ops"]])[seg]
    assert (us > 0).all() and m["fine_n"] == fine_n
    phase = "fine_start" if cold else "probe_fine"
    assert all(o["n"] == fine_n for o in m["ops"] if o["name"] in ("ref", phase))
    end = us.cumsum()
    start = end - us
    mid = (start + end) / 2
    probe = names == phase
    t0 = start[probe][0]
    t = (mid[probe] - t0) / 1000
    ref = names == "ref"
    per_launch = us[probe] / fine_n
    row = compact(t, per_launch, us[ref].mean() / fine_n, cold, m.get("gap") == .005, fine_n)
    row.update(tag=tag, ref_s=us[ref].sum() / 1e6)
    if cold:
        full = names == "full"
        ref_full = us[full & (end > end[full][-1] - 60e6)].mean()
        late = (mid >= 1e5) & (probe | full)
        n = np.where(full, m["n_full"], fine_n)
        # A bin at the graph switch can contain both replay sizes.
        pct = 100 * (us / np.where(full, ref_full, row["ref_us"] * fine_n) - 1)
        w = np.histogram(mid[late]/1e6, edges, weights=n[late])[0]
        assert (w > 0).all()
        row["late_pct"] = np.histogram(mid[late]/1e6, edges, weights=(pct*n)[late])[0] / w
        row["full_ref_us"] = ref_full / m["n_full"]
        row["full_n"] = m["n_full"]
    else:
        row.update(gap_ms=m["gap"]*1000, measured_ms=us[names == "idle"].sum()/1000)
    # Figure 7A: align the two local clock traces to the timing probe. Keep
    # the original run boundaries and never infer a clock from a time delta.
    if plot_clock:
        with np.load(folder / f"{tag}_pm.npz") as p:
            ts = (p["t_s"] - offset - p["ticks"] * .0005) * 1e6
            fw = (ts >= t0) & (ts < t0 + 50000)
            assert (p["ticks"][fw] == 1).all()
            clk = p["clk_mhz"].mean(axis=1, dtype=float)
            row["probe_clock_mhz"] = average((ts[fw] - t0) / 1000, clk[fw], np.arange(51))
            row["ref_clock_mhz"] = clk[(ts >= start[ref][0]) & (ts < end[ref][-1])].mean()
    if bf16:
        assert m["dtype"] == m["spec"]["dtype"] == "bfloat16"
        window = probe & (mid < t0 + (100000 if cold else 50000))
        steady = full & (end > end[full][-1] - 60e6) if cold else ref
        with np.load(folder / f"{tag}_pm.npz") as p:
            ts = (p["t_s"] - offset - p["ticks"] * .0005) * 1e6
            samples = (ts >= start[steady][0]) & (ts < end[steady][-1])
            if cold or m["gap"] == .005:
                # Both the timing and clock deltas use the same short-graph
                # baseline, not the long-graph phase used for settling checks.
                short = (ts >= start[ref][0]) & (ts < end[ref][-1])
                row["recovery"] = recovery_bins(p, ts, short, t, per_launch, row["ref_us"], t0)
            if not cold:
                # Compare each pre-pause reference to the last second of long
                # graphs on the same allocation, before the switch in cadence.
                switch = start[ref][0]
                heat = (names == "heat") & (mid >= switch - 1e6)
                heat_fw = (ts >= switch - 1e6) & (ts < switch)
                watts = p["socket_w"]
                row.update(fine_n=fine_n, full_n=m["n_full"], ref_replays=int(ref.sum()),
                           heat_us=us[heat].mean() / m["n_full"],
                           heat_w=float(watts[heat_fw].mean(dtype=float)),
                           heat_ppt_fraction=float(p["ppt_frac"][heat_fw].mean()),
                           ref_w=float(watts[samples].mean(dtype=float)))
            initial = (ts >= t0) & (ts < t0 + (40000 if cold else 20000))
            recovery = (ts >= t0 + 5000) & (ts < t0 + 20000)
            row.update(ppt_fraction=float(p["ppt_frac"][samples].mean()),
                       mean_clock_mhz=float(p["clk_mhz"][samples].mean()),
                       window_ppt_fraction=float(p["ppt_frac"][initial].mean()),
                       window_clock_mhz=float(p["clk_mhz"][initial].mean()),
                       recovery_slowest_mhz=float(p["clk_mhz"][recovery].min(axis=1).mean()),
                       firmware=hex(int(p["pmfw_version"])))
            if cold:
                idle = (ts > t0 - 50000) & (ts < t0 - 1000)
                row["idle_mhz"] = float(p["clk_mhz"][idle].mean())
        row.update(bdf=m["bdf"], late_submissions=int((busy == 0).sum()),
                   late_probe=int((busy[window] == 0).sum()), late_ref=int((busy[ref] == 0).sum()),
                   probe_max_us=us[window].max(), ref_max_us=us[ref].max())
        if cold:
            row["deep_idle"] = m["deep_wait"]["reached"]
            for a in (20, 25):
                mask = full & (mid >= a * 1e6) & (mid < (a + 5) * 1e6)
                row[f"pct_{a}_{a+5}s"] = pct[mask].mean()
        elif not m["gap"]:
            assert busy[probe][0] == 1, f"{tag}: no-pause probe was not queued"
    return row


def remote(record, cold):
    key, ref = ("early", "ref_fine_us_per_kernel") if cold else ("probe", "pre_pause_ref_us_per_kernel")
    p = record[key]
    assert set(p["launches"]) == {4}
    mid = (np.array(p["start_ms"]) + p["end_ms"]) / 2
    row = compact(mid, np.array(p["us_per_kernel"]), record[ref], cold, record.get("requested_gap_ms") == 5, 4)
    count = record["ref_fine_replays" if cold else "pre_pause_ref_replays"]
    row.update(tag=record["tag"], ref_s=count * 4 * record[ref] / 1e6)
    if cold:
        row.update(late_pct=record["bins"]["pct"], full_ref_us=record["ref_full_us_per_kernel"])
        np.testing.assert_allclose(row["first_pct"], record["first_replay"]["pct_vs_fine_ref"], atol=1e-6)
    else:
        row.update(gap_ms=record["requested_gap_ms"], measured_ms=record["measured_gap_ms"])
        np.testing.assert_allclose(row["pct"], record["first20"]["pct"], atol=1e-6)
        if row["gap_ms"] == 0:
            assert record["probe_queued_behind_unfinished_replay"]
    return row


def summarize(cold, gap):
    # Align corresponding early replays, with a common time axis for the later bins.
    size = min(len(r["early_ms"]) for r in cold)
    result = dict(first_ms=np.mean([r["early_ms"][:size] for r in cold], axis=0),
                  first_pct=[r["early_pct"][:size] for r in cold],
                  tail_pct=[r["tail_pct"] for r in cold], late_pct=[r["late_pct"] for r in cold],
                  probe_pct=[r["probe_pct"] for r in gap if r["gap_ms"] == 5])
    for row in cold + gap:
        for key in ("early_ms", "early_pct", "tail_pct", "late_pct", "probe_pct"):
            row.pop(key, None)
    return dict(result, cold=cold, gap=gap)


def save(path, data):
    def pack(v):
        return v.round(7).tolist()
    path.write_text(json.dumps(data, default=pack, allow_nan=False, indent=1) + "\n")
    print(path)


def fp16(root):
    six, seven = (read(root / f"blog_figure{i}_mi450.json") for i in (6, 7))
    for d in (six, seven):
        assert all(p["ifwi"]["name"] == "AMD MI455X" for p in d["identity"]["processes"].values())
        assert d["kernel"]["spec"].get("dtype", "float16") == "float16"
    edges = np.array([*six["bins"]["t_lo_s"], six["bins"]["t_hi_s"][-1]])
    gaps = [g["requested_gap_ms"] for g in seven["by_gap"]]
    cold = [local(SOURCE, f"cold_deep_r{i}", True, edges) for i in range(3)]
    gap = [local(SOURCE, f"gap{g/1000:g}_r{i}", False, edges, plot_clock=g == 5)
           for g in gaps for i in range(3)]
    other_cold = [remote(r, True) for r in six["runs"]]
    other_gap = [remote(r, False) for r in seven["trials"]]
    assert len(other_cold) == 3 and all(sum(r["gap_ms"] == g for r in other_gap) == 3 for g in gaps)
    save(OUT / "timing_fp16.json", dict(edges_s=edges, sources=[six["source"], seven["source"]],
                                       MI355X=summarize(cold, gap), MI455X=summarize(other_cold, other_gap)))


def bf16(root):
    edges = np.geomspace(.1, 10**2.5, 141)
    results = dict(edges_s=edges)
    trials = [(g, i) for g in (0, 1, 2, 3, 4, 5, 10, 20) for i in range(6 if 2 <= g <= 5 else 3)]
    for kernel in ("glm5_m64", "gemm_pb"):
        cold = [local(root/"cold", f"{kernel}_cold_r{i}", True, edges, True) for i in range(3)]
        skinny = kernel == "glm5_m64"
        folder = root / ("gap64" if skinny else "gap")
        gap = [local(folder, f"{kernel}_gap{g}ms_r{i}", False, edges, True,
                     plot_clock=skinny and g == 5, fine_n=64 if skinny else 4) for g, i in trials]
        results[kernel] = summarize(cold, gap)
        if skinny:
            # Preserve the original four-launch sweep as a separate control.
            results[kernel]["gap4"] = [
                local(root/"gap", r["tag"], False, edges, True, plot_clock=r["gap_ms"] == 5)
                for r in gap
            ]
        # Keep the main sweep intact; report any remeasurements alongside it.
        for kind, rows in (("cold", cold), ("gap", gap)):
            path = root / f"{kind}_retry"
            if path.exists():
                key = "gap4_retry" if skinny and kind == "gap" else f"{kind}_retry"
                results[kernel][key] = [
                    local(path, r["tag"], kind == "cold", edges, True) for r in rows
                    if (path / f"{r['tag']}.json").exists()
                ]
    save(root / "summary.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mi455x", type=Path)
    source.add_argument("--bf16", type=Path)
    args = parser.parse_args()
    if args.mi455x:
        fp16(args.mi455x)
    else:
        bf16(args.bf16)
