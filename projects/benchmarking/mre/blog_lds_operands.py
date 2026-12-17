"""MI355X: separate MFMA operand data from deleting LDS operand reads.

export ROCR_VISIBLE_DEVICES=2
out=results/blog/lds_operands_dec16
python3 blog_lds_operands.py --out "$out" --suffix _free --conds full,no_lds,loop_no_lds,seed_full,seed_zero,seed_repeat,seed_zero_tail,seed_repeat_tail,periodic_full,periodic_seed_full,periodic_seed_repeat
python3 blog_lds_operands.py --out "$out" --probe
python3 blog_lds_operands.py --out "$out" --seed 2 --suffix _special --conds full,no_lds,seed_repeat,seed_zero,seed_finite,seed_nan

Run in a fresh output directory for each externally selected clock policy. The
seed variants are pinned to the exact BF16 binary used by blog_strip.py.
"""
import sys
from pathlib import Path

import blog_common as bc

NORMAL = ["full", "no_lds", "loop_no_lds", "seed_full", "seed_zero", "seed_repeat",
          "seed_zero_tail", "seed_repeat_tail", "seed_finite", "seed_nan"]
PERIODIC = ["full", "seed_full", "seed_repeat"]
GROUPS = {"operands": dict(conds=NORMAL + ["periodic_" + k for k in PERIODIC], baseline="full",
                            label="4096 × 4096 × 8192 BF16, 256×256 tile. Only compare within a given input family.")}


def build(spec):
    import torch
    from timing_common import ablate, kernels

    conds, checks = [], {}
    dtype = torch.bfloat16

    def panel(seed, periodic):
        torch.manual_seed(seed)
        if periodic:
            # Every 16-row group sees the same data, and every 64-wide K
            # slice repeats. The loop can reuse its operands without error.
            return torch.randn((16, 64), dtype=dtype, device="cuda").repeat(256, 128)
        return torch.randn((4096, 8192), dtype=dtype, device="cuda")

    for prefix, family in [("", NORMAL), ("periodic_", PERIODIC)]:
        names = [k for k in family if prefix + k in spec["conds"]]
        if not names:
            continue
        launches = {name: [] for name in names}
        variants = [k for k in names if k != "full"]
        for j in range(32):
            seed = 1_000_003 * spec["seed"] + j
            a, b = panel(seed, bool(prefix)), panel(seed + 1009, bool(prefix))
            c = torch.empty((4096, 4096), dtype=dtype, device="cuda")
            full, check, info = kernels.make_skinny(8192, 4096, 4096, (256, 256), dtype=dtype,
                                                    x=a, w=b, y=c, variants=variants)
            if j == 0:
                check()
            if prefix or j == 0:
                full()
                expected = c.clone()
            for name in names:
                fn = full if name == "full" else info["variants"][name]
                if (name == "seed_full" and (prefix or j == 0)) or (prefix and name == "seed_repeat"):
                    c.fill_(float("nan"))
                    fn()
                    if not torch.equal(expected, c):
                        raise RuntimeError(f"{prefix}{name}: output differs from original at copy {j}")
                    checks[prefix + name] = j + 1
                launches[name].append(fn)
        for name, fs in launches.items():
            conds.append(bc.graph_cond(prefix + name, fs, meta=dict(copies=32, dtype="bfloat16")))
    return conds, dict(ablate=ablate.report(), exact_output_checks=checks)


def probe():
    """Classify BF16 operands after the hot loop, in separate, untimed launches."""
    import torch
    from timing_common import ablate, graph_time, kernels

    parser = bc.arg_parser("lds_operands")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    bdf = bc.sc.visible_bdf()
    if bc.busy(bdf):
        raise RuntimeError(f"{bdf} is busy")
    torch.manual_seed(args.seed)
    a, b = [torch.randn((4096, 8192), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    c = torch.zeros((4096, 4096), dtype=a.dtype, device=a.device)
    work = torch.empty_like(c)
    keys = ["no_lds", "loop_no_lds", "seed_zero", "seed_repeat", "seed_full", "seed_finite", "seed_nan"]
    full, check, prev = kernels.make_skinny(8192, 4096, 4096, (256, 256), dtype=a.dtype, x=a, w=b, y=work,
                                            variants=keys)
    _, _, info = kernels.make_skinny(8192, 4096, 4096, (256, 256), dtype=a.dtype, x=a, w=b, y=c,
                                     variants=["count_nonzero_" + k for k in keys])
    check()
    total = info["grid"] * 256 * 128 * 2
    counter = c.view(torch.int32)[0, :3]

    def classify():
        nz, exp, special = counter.tolist()
        assert 0 <= special <= exp <= nz <= total
        return dict(zero=total - nz, subnormal=nz - exp, normal=exp - special, nonfinite=special)

    counts = {}
    # The probe uses a separate output. Reset its counter BEFORE the preceding
    # arithmetic so no memset or unrelated dispatch intervenes.
    for before in ["full", "no_lds", "seed_zero", "seed_repeat"]:
        preceding = full if before == "full" else prev["variants"][before]
        counts[before] = {}
        for key in keys:
            fn = info["variants"]["count_nonzero_" + key]
            graph = graph_time._graph([preceding] * 31 + [fn], 32)
            values = []
            for _ in range(8):
                counter.zero_()
                graph.replay()
                values.append(classify())
            if key == "seed_zero":
                assert all(row["zero"] == total for row in values)
            if key in ("seed_full", "seed_repeat", "seed_finite"):
                assert all(row["normal"] > .99 * total for row in values)
            if key == "seed_nan":
                assert all(row["nonfinite"] == total * 90 // 128 for row in values)
            counts[before][key] = values
            print(before, "then", key, "mean fractions", {k: sum(v[k] for v in values) / (8 * total)
                                                       for k in values[0]}, flush=True)
    # Check sign handling, both packed halves and the exponent masks against known inputs.
    for tensor in (a, b):
        tensor.view(torch.int16).view(-1, 4)[:] = torch.tensor([-32768, 1, 0x3f80, 0x7f80],
                                                              dtype=torch.int16, device="cuda")
    counter.zero_()
    info["variants"]["count_nonzero_seed_repeat"]()
    calibration = classify()
    assert all(n == total // 4 for n in calibration.values()), calibration
    out = Path(args.out) / "probe"
    out.mkdir(parents=True, exist_ok=True)
    bc.sc.save_json(str(out / f"classes{args.suffix}.json"), dict(bdf=bdf, binary=ablate.OPERAND_BINARY,
                    seed=args.seed, total=total, calibration=calibration, counts=counts))


def contrasts(group, run, summary):
    """Compare within the same blocks of a round, with the appropriate baseline for each question."""
    pairs = [("seed_full", "full"), ("seed_zero", "seed_repeat"), ("seed_zero_tail", "seed_repeat_tail"),
             ("seed_repeat", "seed_full"), ("periodic_seed_full", "periodic_full"),
             ("periodic_seed_repeat", "periodic_seed_full"), ("seed_nan", "seed_finite"),
             ("seed_finite", "seed_repeat")]
    lines = ["### Paired contrasts", "", "Mean ± 95% half-width across rounds. Clock is the slowest die's.", ""]
    rows = bc.block_rows(*bc.load(run["out"], run["tag"]))
    by = {(r["cond"], r["round"]): r for r in rows if r["round"] >= 0}
    entries = []
    for test, ref in pairs:
        if test not in summary or ref not in summary:
            continue
        entry = [test, ref]
        for field in ["clk_slowest_mhz", "socket_w", "us"]:
            deltas = []
            for i in range(run["rounds"]):
                x, y = by[test, i][field], by[ref, i][field]
                deltas.append(100 * (x / y - 1) if field == "us" else x - y)
            avg, ci = bc._tci(deltas)
            entry.append(f"{avg:+.2f} ± {ci:.2f}")
        entries.append(entry)
    return lines + bc.sc.md_table(["Test", "Reference", "Clock Δ MHz", "Power Δ W", "Time Δ %"], entries) + [""]


if __name__ == "__main__":
    if "--probe" in sys.argv:
        probe()
        sys.exit(0)
    bc.main(__file__, "lds_operands", GROUPS, build, "MI355X: LDS reads and BF16 operand data",
            extra=contrasts,
            intro=["All timed variants retain global copies, MFMAs, waits and output stores. The main table uses mean-clock cycles.",
                   "seed_full keeps all reads; seed_zero/repeat keep the initial operand loads and skip the loop's 64 reads.",
                   "The _tail versions also skip 48 trailing operand reads. Only the periodic comparison holds the math fixed.",
                   "seed_nan forces quiet NaNs in 90 of 128 operand registers; seed_finite differs only in exponent bits.",
                   "Use the paired contrasts below the plot for comparisons within the periodic input family."])
