"""Offline vLLM phases with 1 ms power/clock sampling.

Runs decode at several batch sizes and prefill-only at several prompt lengths through the
LLM API, with the pm_metrics sampler running for the whole process. Each phase is preceded
by an idle gap and repeats its generate() call until it has lasted at least --min-s seconds.
phases.json holds the CLOCK_MONOTONIC start/end of every phase, matching the sampler's
host_ns, plus the vLLM settings and the aiter environment.

    VLLM_ROCM_USE_AITER=1 HIP_VISIBLE_DEVICES=4 python phases.py --out results/qwen3_aiter
    python phases.py --out results/qwen3_noaiter --phases decode_b32,prefill_8k   # with AITER=0
"""

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "mre"))
from timing_common import pm_sampler as pm  # noqa: E402

DECODE_BATCHES = (1, 8, 32, 128, 256)
DECODE_IN, DECODE_OUT = 128, 1024
PREFILL_LENS = (2048, 8192, 32768)


def phase_list():
    out = [dict(name=f"decode_b{b}", kind="decode", batch=b, prompt_len=DECODE_IN,
                max_tokens=DECODE_OUT) for b in DECODE_BATCHES]
    for L in PREFILL_LENS:
        # enough prompts per call that one call is many full-size steps
        out.append(dict(name=f"prefill_{L // 1024}k", kind="prefill", batch=max(8, 262144 // L),
                        prompt_len=L, max_tokens=1))
    return out


def prompts(rng, n, length, vocab):
    # fresh random tokens every call, so nothing is served from the prefix cache
    return [{"prompt_token_ids": [rng.randrange(1000, vocab) for _ in range(length)]}
            for _ in range(n)]


def run_phase(llm, sp_cls, ph, rng, vocab, min_s, max_calls=None):
    sp = sp_cls(max_tokens=ph["max_tokens"], ignore_eos=True, temperature=0.0, detokenize=False)
    calls, tokens_in, tokens_out = 0, 0, 0
    t0 = time.monotonic_ns()
    while True:
        ps = prompts(rng, ph["batch"], ph["prompt_len"], vocab)
        outs = llm.generate(ps, sp, use_tqdm=False)
        calls += 1
        tokens_in += ph["batch"] * ph["prompt_len"]
        tokens_out += sum(len(o.outputs[0].token_ids) for o in outs)
        if (time.monotonic_ns() - t0) * 1e-9 >= min_s or (max_calls and calls >= max_calls):
            break
    t1 = time.monotonic_ns()
    return dict(t_start_ns=t0, t_end_ns=t1, duration_s=(t1 - t0) * 1e-9, calls=calls,
                tokens_in=tokens_in, tokens_out=tokens_out)


def engine_settings(llm):
    try:
        c = llm.llm_engine.vllm_config
    except AttributeError:
        return {}
    s = dict(dtype=str(c.model_config.dtype), max_model_len=c.model_config.max_model_len,
             max_num_batched_tokens=c.scheduler_config.max_num_batched_tokens,
             max_num_seqs=c.scheduler_config.max_num_seqs,
             chunked_prefill=getattr(c.scheduler_config, "enable_chunked_prefill", None),
             prefix_caching=getattr(c.cache_config, "enable_prefix_caching", None),
             enforce_eager=c.model_config.enforce_eager,
             cudagraph_mode=str(getattr(c.compilation_config, "cudagraph_mode", None)),
             cudagraph_capture_sizes=list(getattr(c.compilation_config, "cudagraph_capture_sizes",
                                                  None) or []),
             attention_backend=str(getattr(getattr(c, "attention_config", None), "backend", None)))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--bdf", default="", help="PCI address(es), comma separated; default: the "
                    "first --tp visible HIP devices (HIP order differs from rocm-smi order)")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--phases", default="", help="comma-separated subset of phase names")
    ap.add_argument("--min-s", type=float, default=10.0)
    ap.add_argument("--idle-s", type=float, default=3.0)
    ap.add_argument("--max-num-batched-tokens", type=int, default=max(PREFILL_LENS))
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--attention-backend", default="",
                    help="e.g. ROCM_AITER_FA; default: vLLM's choice (ROCM_ATTN on gfx950)")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    import vllm

    phases = phase_list()
    if a.phases:
        keep = set(a.phases.split(","))
        phases = [p for p in phases if p["name"] in keep]
        if not phases:
            sys.exit(f"no phases match {a.phases}")
    os.makedirs(a.out, exist_ok=True)
    bdfs = a.bdf.split(",") if a.bdf else pm.bdfs_of_visible_devices(a.tp)
    print("sampling", bdfs, flush=True)
    max_len = max(p["prompt_len"] + p["max_tokens"] for p in phases) + 16

    llm = LLM(model=a.model, tensor_parallel_size=a.tp, dtype="bfloat16", max_model_len=max_len,
              max_num_batched_tokens=a.max_num_batched_tokens, max_num_seqs=256,
              enable_prefix_caching=False, gpu_memory_utilization=a.gpu_memory_utilization,
              seed=0, attention_config={"backend": a.attention_backend} if a.attention_backend else None)
    vocab = llm.get_tokenizer().vocab_size
    rng = random.Random(0)

    meta = dict(model=a.model, tp=a.tp, bdfs=bdfs, vllm_version=vllm.__version__,
                settings=engine_settings(llm),
                env={k: v for k, v in os.environ.items()
                     if k.startswith(("VLLM_ROCM_USE_AITER", "AITER", "HIP_VISIBLE", "VLLM_"))},
                min_s=a.min_s, idle_s=a.idle_s, phases=[])

    if not a.no_warmup:
        # aiter JIT-compiles kernels on first use of a shape; keep that out of the phases
        tw = time.monotonic()
        for ph in phases:
            w = dict(ph, max_tokens=min(ph["max_tokens"], 32), batch=min(ph["batch"], 64))
            run_phase(llm, SamplingParams, w, rng, vocab, min_s=0, max_calls=1)
        meta["warmup_s"] = time.monotonic() - tw
        print(f"warm-up {meta['warmup_s']:.1f} s", flush=True)

    npz = os.path.join(a.out, "pm.npz" if len(bdfs) == 1 else "pm_{bdf}.npz")
    sampler = pm.PmSampler(bdfs[0] if len(bdfs) == 1 else bdfs, npz)
    with sampler:
        for ph in phases:
            ti = time.monotonic_ns()
            time.sleep(a.idle_s)
            meta["phases"].append(dict(name=f"idle_before_{ph['name']}", kind="idle",
                                       t_start_ns=ti, t_end_ns=time.monotonic_ns()))
            r = run_phase(llm, SamplingParams, ph, rng, vocab, a.min_s)
            rec = dict(ph, **r)
            rec["out_tok_per_s"] = r["tokens_out"] / r["duration_s"]
            rec["in_tok_per_s"] = r["tokens_in"] / r["duration_s"]
            meta["phases"].append(rec)
            print(f"{ph['name']:12s} {r['duration_s']:6.1f} s  {r['calls']} calls  "
                  f"in {rec['in_tok_per_s']:9.0f} tok/s  out {rec['out_tok_per_s']:8.0f} tok/s",
                  flush=True)
    meta["pm_files"] = {b: os.path.basename(o) for b, o in sampler.outs.items()}
    with open(os.path.join(a.out, "phases.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
