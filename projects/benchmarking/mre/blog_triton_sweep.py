"""Blog sweep: AITER's Triton a16w16 GEMM, every config around the one AITER picks for a shape.

BF16 x (M, K) @ w.T with w (N, K) for each shape in SHAPES; PICKED is the config AITER's own lookup
returns for the shape (a tuned file for every shape here). The neighbourhood: every BLOCK_SIZE_M x
BLOCK_SIZE_N x BLOCK_SIZE_K x num_stages combination with the other keys as picked, plus one-at-a-time
changes of waves_per_eu, GROUP_SIZE_M, num_warps and matrix_instr_nonkdim. All configs of a shape
share one set of rotating inputs (COPIES of x and w) and run in one process with the paired-block
protocol of blog_common (baseline: the picked config). The clock mode is whatever was set by hand;
name runs with --suffix.

    PYTHONPATH=<aiter> python3 blog_triton_sweep.py --compile --groups llama70b_qkv_m2048
    HIP_VISIBLE_DEVICES=2 PYTHONPATH=<aiter> python3 blog_triton_sweep.py --groups llama70b_qkv_m2048 --block-s 2 --rounds 3
"""

import itertools
import json
import os
import sys

import blog_common as bc

SHAPES = {
    "llama70b_down_m4096": dict(M=4096, N=8192, K=28672, label="Llama-3-70B down projection"),
    "llama70b_qkv_m2048": dict(M=2048, N=10240, K=8192, label="Llama-3-70B QKV projection"),
    "qwen3_14b_down_m4096": dict(M=4096, N=5120, K=17408, label="Qwen3-14B down projection"),
    "llama70b_gateup_m4096": dict(M=4096, N=57344, K=8192, label="Llama-3-70B gate+up projection"),
    "llama8b_o_m4096": dict(M=4096, N=4096, K=4096, label="Llama-3-8B o projection"),
    # a squared-ReLU FFN: every config on normal activations and on the activations after the
    # squared ReLU (90% zeros); the weights stay normal
    "nh56_down_m4096": dict(M=4096, N=8192, K=32768, data=("randn", "relu2_90"), label="Nemotron-H-56B down projection"),
    "nh56_down_m8192": dict(M=8192, N=8192, K=32768, data=("randn", "relu2_90"), label="Nemotron-H-56B down projection"),
    # BF16 GEMMs of current models that AITER ships tuned tables for (model_configs/*_bf16_tuned_gemm.csv)
    "k3_latent_input_m2048": dict(M=2048, N=6016, K=7168, label="Kimi K3 latent input projection"),
    "k3_routed_latent_m8192": dict(M=8192, N=3584, K=7168, label="Kimi K3 routed latent projection"),
    "k3_n20480_k7168_m8192": dict(M=8192, N=20480, K=7168, label="Kimi K3 BF16 GEMM N 20480 x K 7168"),
    "k3_n7168_k35840_m8192": dict(M=8192, N=7168, K=35840, label="Kimi K3 BF16 GEMM N 7168 x K 35840"),
    "dsv4_lm_head_m4096": dict(M=4096, N=129280, K=4096, label="DeepSeek V4 LM head"),
    "dsv4_n2048_k7168_m8192": dict(M=8192, N=2048, K=7168, label="DeepSeek V4 BF16 GEMM N 2048 x K 7168"),
}
COPIES = dict(x=4, w=4, y=8)
HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps", "num_stages", "waves_per_eu",
        "matrix_instr_nonkdim", "cache_modifier", "NUM_KSPLIT", "SPLITK_BLOCK_SIZE")


def picked(group):
    """AITER's config for the shape (its lookup also adds the split-K keys)."""
    from aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w16 import _get_config
    s = SHAPES[group]
    cfg, _ = _get_config(s["M"], s["N"], s["K"])
    return {k: cfg[k] for k in KEYS if k in cfg}


def feasible_path(group):
    return os.path.join(HERE, "results", "blog", f"triton_sweep_feasible_{group}.json")


TORCH = dict(backend="torch")   # torch.matmul (hipBLASLt), one of the libraries AITER's BF16 tables pick


def name(cfg):
    if cfg.get("backend") == "torch":
        return "torch_native"
    return (f"m{cfg['BLOCK_SIZE_M']}n{cfg['BLOCK_SIZE_N']}k{cfg['BLOCK_SIZE_K']}s{cfg['num_stages']}"
            f"w{cfg['num_warps']}e{cfg['waves_per_eu']}g{cfg['GROUP_SIZE_M']}i{cfg['matrix_instr_nonkdim']}")


def neighbourhood(base):
    cfgs = [dict(base, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk, num_stages=st)
            for bm, bn, bk, st in itertools.product((128, 256), (128, 256), (32, 64, 128), (1, 2, 3, 4))]
    for key, values in dict(waves_per_eu=(0, 1, 2, 4), GROUP_SIZE_M=(1, 4, 8, 16), num_warps=(4, 8),
                            matrix_instr_nonkdim=(16, 32)).items():
        cfgs += [dict(base, **{key: v}) for v in values]
    return {name(c): c for c in cfgs + [TORCH]}


def tensors(shape, seed=0, data="randn"):
    import torch

    from timing_common.rotation import fill
    M, N, K = shape["M"], shape["N"], shape["K"]
    torch.manual_seed(seed)
    xs = [fill("A", (M, K), torch.bfloat16, data) for _ in range(COPIES["x"])]
    ws = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16) for _ in range(COPIES["w"])]
    ys = [torch.empty(M, N, device="cuda", dtype=torch.bfloat16) for _ in range(COPIES["y"])]
    return xs, ws, ys


def cond_names(group):
    """(condition name, data, config name) of every condition of the group; the first is the baseline."""
    f = feasible(group)
    data = SHAPES[group].get("data", ("randn",))
    configs = [f["picked"]] + [c for c in f["ok"] if c != f["picked"]] if f["picked"] else []
    if len(data) == 1:
        return [(c, data[0], c) for c in configs]
    return [(f"{d}:{c}", d, c) for d in data for c in configs]


def launchers(cfg, xs, ws, ys):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16
    period = max(COPIES.values())
    if cfg.get("backend") == "torch":
        return [lambda x=xs[j % len(xs)], w=ws[j % len(ws)], y=ys[j % len(ys)]: torch.matmul(x, w.T, out=y)
                for j in range(period)]
    return [lambda x=xs[j % len(xs)], w=ws[j % len(ws)], y=ys[j % len(ys)]:
            gemm_a16w16(x, w, y=y, config=cfg) for j in range(period)]


def compile_pass(group):
    import torch
    base = picked(group)
    xs, ws, ys = tensors(SHAPES[group])
    ref = (xs[0].float() @ ws[0].float().T)
    ok, bad = {}, {}
    for n, cfg in neighbourhood(base).items():
        try:
            launchers(cfg, xs, ws, ys)[0]()
            torch.cuda.synchronize()
            err = (ys[0].float() - ref).abs().max().item() / ref.abs().max().item()
            if err > 0.02:
                raise RuntimeError(f"relative error {err:.3g}")
            ok[n] = cfg
        except Exception as e:  # noqa: BLE001 (resource limits, compile errors)
            bad[n] = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
        print(n, "ok" if n in ok else bad[n], flush=True)
    path = feasible_path(group)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(dict(shape=SHAPES[group], picked=name(base), picked_config=base, ok=ok, failed=bad), open(path, "w"), indent=1)
    print(f"{group}: {len(ok)} feasible, {len(bad)} failed -> {path}")


def feasible(group):
    path = feasible_path(group)
    return json.load(open(path)) if os.path.exists(path) else dict(ok={}, picked=None)


GROUPS = {g: dict(conds=[n for n, _, _ in cond_names(g)],
                  baseline=cond_names(g)[0][0] if cond_names(g) else None,
                  label=f"{s['label']}: M {s['M']} x N {s['N']} x K {s['K']}, BF16, AITER Triton a16w16; "
                        f"picked {feasible(g)['picked']}" + (f"; inputs {', '.join(s['data'])}" if "data" in s else "") + ".")
          for g, s in SHAPES.items()}


def build(spec):
    import torch
    group = spec["group"]
    f = feasible(group)
    names = {n: (d, c) for n, d, c in cond_names(group)}
    data = sorted({names[n][0] for n in spec["conds"]})
    xs = {d: tensors(SHAPES[group], spec["seed"], d)[0] for d in data}
    _, ws, ys = tensors(dict(SHAPES[group], M=1), spec["seed"])
    ys = [torch.empty(SHAPES[group]["M"], SHAPES[group]["N"], device="cuda", dtype=torch.bfloat16)
          for _ in range(COPIES["y"])]
    conds = []
    for n in spec["conds"]:
        d, c = names[n]
        conds.append(bc.graph_cond(n, launchers(f["ok"][c], xs[d], ws, ys), meta=dict(config=f["ok"][c], data=d)))
    return conds, dict(shape=SHAPES[group], picked=f["picked"], copies=COPIES)


if __name__ == "__main__":
    if "--compile" in sys.argv:
        compile_pass(sys.argv[sys.argv.index("--groups") + 1])
    else:
        bc.main(__file__, "triton_sweep", GROUPS, build, "AITER Triton a16w16: configs around the picked one (MI355X)",
                intro=["Picked: AITER's own config for the shape. Names: m/n/k tile, s stages, w warps, "
                       "e waves_per_eu, g GROUP_SIZE_M, i matrix_instr_nonkdim."],
                label="config")
