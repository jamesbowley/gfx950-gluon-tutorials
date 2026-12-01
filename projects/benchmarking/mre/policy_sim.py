"""Which replacement policy gives the measured survival curves?

A set-associative cache of 256 MiB, scaled down to S sets x A ways (one simulated line per
256 MiB / (S * A); with linear set indexing contiguous streams load every set equally, so each set
sees the same pattern as in the full cache), fed the exact access sequence of each experiment:
pairs of (probe set j % N read REUSE times, the later passes shifted by one line; a filler window
that is never reused), and the rotating rings of rot_read.py (forward and alternating order).

Policies:
  lru        least recently used
  random     random victim
  plru       tree pseudo-LRU
  srrip_hp   static RRIP: insert at max-1, hit -> 0 (hit priority)
  srrip_fp   static RRIP, hit -> rrpv - 1 (frequency priority: more hits, more protection)
  brrip      bimodal RRIP: insert at max, at max-1 with probability eps
  drrip      set dueling between srrip_hp and brrip (32 leader sets each per 1024)
  bip        LRU with bimodal insertion: at the LRU end, at MRU with probability eps
  dip        set dueling between lru and bip

    python policy_sim.py --fit --runs results/mi355x/survival/runs --out results/mi355x/survival/sim
    python policy_sim.py --check
"""

import argparse
import itertools
import json
import math
import multiprocessing as mp
import os

import numba
import numpy as np

CAP_MIB = 256
POLICIES = ["lru", "random", "plru", "srrip_hp", "srrip_fp", "brrip", "drrip", "bip", "dip"]
PID = {p: i for i, p in enumerate(POLICIES)}
RRIP = {"srrip_hp", "srrip_fp", "brrip", "drrip"}
BIMODAL = {"brrip", "drrip", "bip", "dip"}


@numba.njit(cache=True)
def _rrip_victim(rrpv, s, A, maxr):
    while True:
        for w in range(A):
            if rrpv[s, w] >= maxr:
                return w
        for w in range(A):
            rrpv[s, w] += 1


@numba.njit(cache=True)
def _plru_touch(bits, s, A, w):
    node, lo, hi = 0, 0, A
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if w < mid:
            bits[s, node] = 1  # point away: to the right half
            node, hi = 2 * node + 1, mid
        else:
            bits[s, node] = 0
            node, lo = 2 * node + 2, mid


@numba.njit(cache=True)
def _plru_victim(bits, s, A):
    node, lo, hi = 0, 0, A
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if bits[s, node] == 0:
            node, hi = 2 * node + 1, mid
        else:
            node, lo = 2 * node + 2, mid
    return lo


@numba.njit(cache=True)
def simulate(addr, setidx, probe, S, A, pol, bits, eps, ins_off, seed, start):
    """Probe misses and probe accesses from index `start` on. RRIP inserts at maxr - ins_off."""
    np.random.seed(seed)
    tags = np.full((S, A), -1, np.int64)
    stamp = np.zeros((S, A), np.int64)
    rrpv = np.zeros((S, A), np.int64)
    tree = np.zeros((S, max(1, A - 1)), np.int8)
    maxr = (1 << bits) - 1
    ins = max(0, maxr - ins_off)
    psel = 512
    misses, acc = 0, 0
    for i in range(addr.shape[0]):
        a, s = addr[i], setidx[i]
        # effective policy of this set (set dueling)
        p = pol
        leader = 0
        if pol == 6 or pol == 8:
            m = s % 32
            if m == 0:
                leader = 1
            elif m == 1:
                leader = 2
            if pol == 6:
                p = 3 if (leader == 1 or (leader == 0 and psel < 512)) else 5
            else:
                p = 0 if (leader == 1 or (leader == 0 and psel < 512)) else 7
        hit = -1
        for w in range(A):
            if tags[s, w] == a:
                hit = w
                break
        count = i >= start and probe[i]
        if count:
            acc += 1
        if hit >= 0:
            if p == 0 or p == 7:
                stamp[s, hit] = i + 1
            elif p == 2:
                _plru_touch(tree, s, A, hit)
            elif p == 4:
                if rrpv[s, hit] > 0:
                    rrpv[s, hit] -= 1
            elif p == 3 or p == 5:
                rrpv[s, hit] = 0
            continue
        if count:
            misses += 1
        if leader == 1 and psel < 1023:
            psel += 1
        elif leader == 2 and psel > 0:
            psel -= 1
        v = -1
        for w in range(A):
            if tags[s, w] < 0:
                v = w
                break
        if v < 0:
            if p == 0 or p == 7:
                v = 0
                for w in range(1, A):
                    if stamp[s, w] < stamp[s, v]:
                        v = w
            elif p == 1:
                v = np.random.randint(A)
            elif p == 2:
                v = _plru_victim(tree, s, A)
            else:
                v = _rrip_victim(rrpv, s, A, maxr)
        tags[s, v] = a
        if p == 0:
            stamp[s, v] = i + 1
        elif p == 7:
            if np.random.random() < eps:
                stamp[s, v] = i + 1
            else:
                lo = stamp[s, 0]
                for w in range(1, A):
                    if w != v and stamp[s, w] < lo:
                        lo = stamp[s, w]
                stamp[s, v] = lo - 1
        elif p == 2:
            _plru_touch(tree, s, A, v)
        elif p == 3 or p == 4:
            rrpv[s, v] = ins
        elif p == 5:
            rrpv[s, v] = ins if np.random.random() < eps else maxr
    return misses, acc


def set_index(addr, S, index):
    if index == "linear":
        return addr % S
    h = (addr.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    return (h % np.uint64(S)).astype(np.int64)


def survival_seq(r_mib, n, w_mib, reuse, line_mib, warm_x=8, meas_x=16, hot_start=False):
    """Access sequence of cache_survival.py and the index where measurement starts. hot_start:
    first 8 visits per set with no filler, so the probe starts cached and already hit."""
    rl, wl = max(1, round(r_mib / line_mib)), round(w_mib / line_mib)
    fb = n * rl
    pair = rl * reuse + wl
    cap = CAP_MIB / line_mib
    warm = max(int(math.ceil(warm_x * cap / pair)), 6 * n)
    meas = max(int(math.ceil(meas_x * cap / pair)), 20 * n)
    seq = []
    base = np.arange(rl)
    pre = 0
    if hot_start:
        for j in range(8 * n):
            seq.append(base + (j % n) * rl)
            pre += rl
    for j in range(warm + meas):
        k = j % n
        for p in range(reuse):
            seq.append((base + p) % rl + k * rl)
        if wl:
            seq.append(fb + (j % 32) * wl + np.arange(wl))
    addr = np.concatenate(seq).astype(np.int64)
    probe = addr < fb
    return addr, probe, pre + warm * pair


def mixed_seq(a_mib, b_mib, c_mib, n, reuse_a, line_mib, order="a_first", warm_x=8, meas_x=16):
    """mixed_rotation.py: N sets of (A read reuse_a times, later passes shifted a line; B once;
    C once), every part walked first line to last. Writes are treated as accesses that allocate."""
    al, bl, cl = (round(x / line_mib) for x in (a_mib, b_mib, c_mib))
    d = al + bl + cl
    cap = CAP_MIB / line_mib
    visits = max(int(math.ceil((warm_x + meas_x) * cap / d)), 30 * n)
    seq = []
    for j in range(visits):
        k = j % n
        base = k * d
        pa = [base + (np.arange(al) + p) % al for p in range(reuse_a)] if al else []
        pb = [base + al + np.arange(bl)] if bl else []
        pc = [base + al + bl + np.arange(cl)] if cl else []
        seq += (pa + pb + pc) if order == "a_first" else (pb + pc + pa)
    addr = np.concatenate(seq).astype(np.int64)
    start = int(len(addr) * warm_x / (warm_x + meas_x))
    return addr, np.ones(len(addr), bool), start


def predict_mixed(cfg, a_mib, b_mib, c_mib, n, reuse_a=3, order="a_first"):
    """Fraction of each visit's D still served from cache (later passes of A excluded, as measured)."""
    addr, probe, start = mixed_seq(a_mib, b_mib, c_mib, n, reuse_a, line_mib(cfg), order)
    miss_frac = run((addr, probe, start), cfg)
    d = a_mib + b_mib + c_mib
    acc_per_visit = a_mib * reuse_a + b_mib + c_mib
    return 1 - miss_frac * acc_per_visit / d


def ring_seq(d_mib, r, order, line_mib, warm_x=8, meas_x=16):
    """rot_read.py's ring: dispatch i covers (i * d) mod s, reversed on odd laps for 'alt'."""
    d = max(4, round(d_mib / line_mib))
    s = int(round(r * d))
    m = 2 * s if order == "alt" else s
    period = m // math.gcd(m, d)
    cap = CAP_MIB / line_mib
    reps = max(1, int(math.ceil((warm_x + meas_x) * cap / (period * d))))
    sched = [((i * d) % s, (i * d // s) % 2 if order == "alt" else 0) for i in range(period)]
    seq = []
    cc = np.arange(d)
    for _ in range(reps):
        for base, rev in sched:
            seq.append((base + (cc[::-1] if rev else cc)) % s)
    addr = np.concatenate(seq).astype(np.int64)
    start = int(len(addr) * warm_x / (warm_x + meas_x))
    return addr, np.ones(len(addr), bool), start


def run(seq, cfg, seed=0):
    addr, probe, start = seq
    S, A = cfg["S"], cfg["A"]
    m, a = simulate(addr, set_index(addr, S, cfg["index"]), probe, S, A, PID[cfg["policy"]],
                    cfg.get("bits", 2), cfg.get("eps", 1 / 32), cfg.get("ins_off", 1), seed, start)
    return m / a


def line_mib(cfg):
    return CAP_MIB / (cfg["S"] * cfg["A"])


def predict_survival(cfg, r_mib, n, reuse, gap, hot_start=False):
    """Probe misses per R (as measured: later passes count, but only misses reach HBM)."""
    w = gap / n - r_mib
    if w < -1e-9:
        return None
    return reuse * run(survival_seq(r_mib, n, max(0.0, w), reuse, line_mib(cfg), hot_start=hot_start), cfg)


def predict_band(cfg, r_mib, n, reuse, gap):
    """(cold start, hot start): a bistable policy can settle in either."""
    c = predict_survival(cfg, r_mib, n, reuse, gap)
    if c is None:
        return None
    return c, predict_survival(cfg, r_mib, n, reuse, gap, hot_start=True)


def configs():
    out = []
    for pol in POLICIES:
        for A in (4, 8, 16, 32):
            for index in ("linear", "hash"):
                bits_l = (2, 3) if pol in RRIP else (2,)
                ins_l = (1, 2, 3) if pol in RRIP else (1,)
                eps_l = (1 / 16, 1 / 32, 1 / 64) if pol in BIMODAL else (1 / 32,)
                for bits, ins_off, eps in itertools.product(bits_l, ins_l, eps_l):
                    out.append(dict(policy=pol, A=A, S=4096 // A, index=index, bits=bits, ins_off=ins_off, eps=eps))
    return out


def _fit_one(args):
    """Error of a point: distance from the measured value to the band [cold start, hot start];
    a primed (hysteresis) point is compared with the start it was primed into."""
    cfg, targets = args
    err, pred = [], []
    for (r, n, reuse, gap, meas, prime) in targets:
        c, h = predict_band(cfg, r, n, reuse, gap)
        pred.append((c, h))
        if prime is None:
            lo, hi = min(c, h), max(c, h)
            err.append(0.0 if lo <= meas <= hi else min(abs(meas - lo), abs(meas - hi)))
        else:
            err.append(abs(meas - (h if prime < gap else c)))
    err = np.array(err)
    return dict(cfg=cfg, rmse=float(np.sqrt(np.mean(err**2))), max_err=float(np.max(err)), pred=pred)


def name(cfg):
    s = f"{cfg['policy']} A={cfg['A']} {cfg['index']}"
    if cfg["policy"] in RRIP:
        s += f" {cfg['bits']}-bit, insert at max-{cfg.get('ins_off', 1)}"
    if cfg["policy"] in BIMODAL:
        s += f" eps=1/{round(1 / cfg['eps'])}"
    return s


def _band_one(cfg, r, n, reuse, g):
    return predict_band(cfg, r, n, reuse, g)


def fit(runs, out, procs=64):
    import survival_data
    pts, _ = survival_data.points(runs)
    read = [p for p in pts if p["kind"] == "read"]
    cur = survival_data.curves(read)
    targets = [(r, n, reuse, g, m, None) for (kind, r, n, reuse), c in cur.items() for g, m, *_ in c]
    for ((kind, prime), r, n, reuse), c in survival_data.curves(read, primed=True).items():
        targets += [(r, n, reuse, g, m, prime) for g, m, *_ in c]
    cfgs = configs()
    with mp.Pool(procs) as pool:
        res = pool.map(_fit_one, [(c, targets) for c in cfgs])
    res.sort(key=lambda x: x["rmse"])
    best = {}
    for r in res:
        best.setdefault(r["cfg"]["policy"], r)
    # smooth bands of the best configuration of each policy, on each measured configuration
    grid = sorted(set(list(range(128, 401, 4)) + [416, 448, 480, 512, 576, 640]))
    jobs = [(b["cfg"], r, n, reuse, g) for b in best.values() for (kind, r, n, reuse) in cur for g in grid]
    with mp.Pool(procs) as pool:
        vals = pool.starmap(_band_one, jobs)
    curves = {}
    for (cfg, r, n, reuse, g), v in zip(jobs, vals):
        if v is not None:
            curves.setdefault(cfg["policy"], {}).setdefault(f"{r:g},{n},{reuse}", []).append((g, v[0], v[1]))
    os.makedirs(out, exist_ok=True)
    json.dump(dict(targets=targets, best_pred=res[0]["pred"],
                   ranking=[dict(name=name(r["cfg"]), cfg=r["cfg"], rmse=r["rmse"],
                                                  max_err=r["max_err"]) for r in res],
                   best={p: dict(name=name(b["cfg"]), cfg=b["cfg"], rmse=b["rmse"], max_err=b["max_err"])
                         for p, b in best.items()},
                   curves=curves), open(os.path.join(out, "fit.json"), "w"), indent=1)
    L = ["Replacement policies fitted to the measured survival curves (read filler, all R, N and read counts, and "
         "the primed points): RMS and worst error of the miss fraction over all measured points, where a point "
         "inside the band between a cold-start and a hot-start simulation counts as no error. Best configuration "
         "of each policy, then the 10 best overall.", "",
         "| policy (best configuration) | RMS error | worst error |", "|---|---|---|"]
    for p, b in sorted(best.items(), key=lambda kv: kv[1]["rmse"]):
        L.append(f"| {name(b['cfg'])} | {b['rmse']:.3f} | {b['max_err']:.3f} |")
    L += ["", "| rank | configuration | RMS error | worst error |", "|---|---|---|---|"]
    for i, r in enumerate(res[:10]):
        L.append(f"| {i + 1} | {name(r['cfg'])} | {r['rmse']:.3f} | {r['max_err']:.3f} |")
    open(os.path.join(out, "fit.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return best


def rings(out, ring_cases, procs=64):
    """Predicted HBM/D of the read rings for the best configuration of each policy (fit.json)."""
    best = json.load(open(os.path.join(out, "fit.json")))["best"]
    jobs = [(b["cfg"], d, r, o) for b in best.values() for d, r, o in ring_cases]
    with mp.Pool(procs) as pool:
        vals = pool.starmap(_ring_one, jobs)
    res = {}
    for (cfg, d, r, o), v in zip(jobs, vals):
        res.setdefault(cfg["policy"], []).append(dict(d_mib=d, r=r, order=o, miss=v))
    json.dump(res, open(os.path.join(out, "rings.json"), "w"), indent=1)
    return res


def _ring_one(cfg, d, r, order):
    return run(ring_seq(d, r, order, line_mib(cfg)), cfg)


def check():
    base = dict(A=16, S=256, index="linear", bits=2, eps=1 / 32)
    for pol in POLICIES:
        cfg = dict(base, policy=pol)
        v = [predict_band(cfg, 64, 2, u, g) for u, g in ((1, 240), (1, 288), (1, 320), (2, 320), (3, 320))]
        print(f"{pol:9s} " + "  ".join(f"{k} {c:.2f}/{h:.2f}" for k, (c, h) in
                                        zip(("x1@240", "x1@288", "x1@320", "x2@320", "x3@320"), v)) + "  (cold/hot start)")
    lru = dict(base, policy="lru")
    assert predict_survival(lru, 64, 2, 1, 240) < 0.01 and predict_survival(lru, 64, 2, 1, 272) > 0.99


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--rings", action="store_true", help="simulate the rot_read.py rings with the fitted policies")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--runs", default="results/mi355x/survival/runs")
    ap.add_argument("--out", default="results/mi355x/survival/sim")
    ap.add_argument("--procs", type=int, default=64)
    a = ap.parse_args()
    if a.check:
        return check()
    if a.fit:
        fit(a.runs, a.out, a.procs)
    if a.rings:
        import survival_plot
        cases = sorted({(d, r, o) for (d, o, r) in survival_plot.ring_rows()})
        rings(a.out, cases, a.procs)


if __name__ == "__main__":
    main()
