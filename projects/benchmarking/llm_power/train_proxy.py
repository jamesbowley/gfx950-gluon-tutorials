"""Training proxy: forward, backward and AdamW on a truncated Qwen3-MoE stack, with 1 ms
power/clock sampling, for comparison with the vLLM prefill phases.

Plain torch, random weights and random tokens, the model's real layer dimensions (read from
the Hugging Face config) but only --layers layers. Attention is SDPA (flash, causal, GQA)
with Qwen3's per-head q/k RMSNorm and RoPE. Experts run as two torch._grouped_mm calls over
tokens sorted by expert, not a per-expert loop. Each phase is one sequence length at
--tokens tokens per step, as in the prefill phases.

    HIP_VISIBLE_DEVICES=4 python train_proxy.py --out results/qwen3_train
"""

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "mre"))
from timing_common import pm_sampler as pm  # noqa: E402


def rope(x, cos, sin):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.nh, self.nkv, self.hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        h = c.hidden_size
        self.qkv = nn.Linear(h, (self.nh + 2 * self.nkv) * self.hd, bias=False)
        self.o = nn.Linear(self.nh * self.hd, h, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.hd))
        self.k_norm = nn.Parameter(torch.ones(self.hd))
        self.eps = c.rms_norm_eps

    def forward(self, x, cos, sin):
        b, s, _ = x.shape
        q, k, v = self.qkv(x).split([self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], -1)
        q = F.rms_norm(q.view(b, s, self.nh, self.hd), (self.hd,), self.q_norm, self.eps)
        k = F.rms_norm(k.view(b, s, self.nkv, self.hd), (self.hd,), self.k_norm, self.eps)
        q, k = rope(q.transpose(1, 2), cos, sin), rope(k.transpose(1, 2), cos, sin)
        v = v.view(b, s, self.nkv, self.hd).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.o(o.transpose(1, 2).reshape(b, s, -1))


class MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, i, e = c.hidden_size, c.moe_intermediate_size, c.num_experts
        self.e, self.k, self.i = e, c.num_experts_per_tok, i
        self.norm_topk = getattr(c, "norm_topk_prob", True)
        self.router = nn.Linear(h, e, bias=False)
        self.w_gate_up = nn.Parameter(torch.empty(e, h, 2 * i))
        self.w_down = nn.Parameter(torch.empty(e, i, h))

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        probs = self.router(x).float().softmax(-1)
        w, idx = probs.topk(self.k, dim=-1)
        if self.norm_topk:
            w = w / w.sum(-1, keepdim=True)
        flat = idx.flatten()
        order = flat.argsort(stable=True)
        tok = order // self.k
        offs = torch.bincount(flat, minlength=self.e).cumsum(0).to(torch.int32)
        h = torch._grouped_mm(x[tok], self.w_gate_up, offs=offs)
        g, u = h.chunk(2, dim=-1)
        y = torch._grouped_mm(F.silu(g) * u, self.w_down, offs=offs)
        y = y * w.flatten()[order, None].to(y.dtype)
        return torch.zeros_like(x).index_add_(0, tok, y).view(shape)


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(c.hidden_size, c.rms_norm_eps), nn.RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.attn, self.moe = Attention(c), MoE(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.moe(self.n2(x))


class Model(nn.Module):
    def __init__(self, c, layers):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(Layer(c) for _ in range(layers))
        self.norm = nn.RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)

    def rope_tables(self, s, device):
        hd = self.c.head_dim
        theta = getattr(self.c, "rope_theta", None) or (self.c.rope_parameters or {})["rope_theta"]
        inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
        f = torch.outer(torch.arange(s, device=device).float(), inv)
        f = torch.cat((f, f), -1)
        return f.cos().to(torch.bfloat16), f.sin().to(torch.bfloat16)

    def forward(self, ids, targets):
        cos, sin = self.rope_tables(ids.shape[1], ids.device)
        x = self.emb(ids)
        for l in self.layers:
            x = l(x, cos, sin)
        logits = self.head(self.norm(x))
        return F.cross_entropy(logits.view(-1, logits.shape[-1]).float(), targets.view(-1))


def init_(m):
    for n, p in m.named_parameters():
        if p.dim() >= 2:
            nn.init.normal_(p, std=0.02)


def step_flops(c, layers, b, s):
    """Model FLOPs per training step: 6 x active params x tokens + causal attention."""
    h, i, k = c.hidden_size, c.moe_intermediate_size, c.num_experts_per_tok
    attn_p = h * (c.num_attention_heads + 2 * c.num_key_value_heads) * c.head_dim + c.num_attention_heads * c.head_dim * h
    moe_p = h * c.num_experts + k * 3 * h * i
    active = layers * (attn_p + moe_p) + h * c.vocab_size
    attn = layers * 4 * b * s * s * c.num_attention_heads * c.head_dim / 2  # QK^T and PV, causal
    return 6 * active * b * s + 3 * attn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--tokens", type=int, default=32768, help="tokens per step")
    ap.add_argument("--seq-lens", default="2048,8192,32768")
    ap.add_argument("--min-s", type=float, default=10.0)
    ap.add_argument("--idle-s", type=float, default=3.0)
    ap.add_argument("--bdf", default="")
    a = ap.parse_args()

    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(a.model)
    if not getattr(c, "head_dim", None):
        c.head_dim = c.hidden_size // c.num_attention_heads
    dev = torch.device("cuda")
    bdf = a.bdf or pm.bdf_of_current_device()
    print("sampling", bdf, flush=True)

    torch.manual_seed(0)
    with torch.device(dev):
        model = Model(c, a.layers).to(torch.bfloat16)
    init_(model)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, foreach=True)

    def step(b, s):
        ids = torch.randint(0, c.vocab_size, (b, s), device=dev)
        loss = model(ids, torch.randint(0, c.vocab_size, (b, s), device=dev))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss

    os.makedirs(a.out, exist_ok=True)
    seqs = [int(x) for x in a.seq_lens.split(",")]
    for s in seqs:  # warm-up: allocator, kernel selection, optimizer state
        b = max(1, a.tokens // s)
        for _ in range(2):
            step(b, s)
    torch.cuda.synchronize()
    print(f"params {n_params / 1e9:.2f} B, peak mem {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB",
          flush=True)

    meta = dict(model=a.model, kind="train_proxy", layers=a.layers, params=n_params, bdfs=[bdf],
                torch_version=torch.__version__, tokens_per_step=a.tokens,
                settings=dict(dtype="bfloat16", optimizer="AdamW foreach, bf16 states",
                              attention="SDPA causal GQA", experts="torch._grouped_mm"),
                env={k: v for k, v in os.environ.items() if k.startswith("HIP_VISIBLE")},
                peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30, phases=[])
    with pm.PmSampler(bdf, os.path.join(a.out, "pm.npz")):
        for s in seqs:
            b = max(1, a.tokens // s)
            ti = time.monotonic_ns()
            time.sleep(a.idle_s)
            meta["phases"].append(dict(name=f"idle_before_train_{s // 1024}k", kind="idle",
                                       t_start_ns=ti, t_end_ns=time.monotonic_ns()))
            t0 = time.monotonic_ns()
            n = 0
            while True:
                step(b, s)
                n += 1
                if n % 2 == 0:
                    torch.cuda.synchronize()
                    if (time.monotonic_ns() - t0) * 1e-9 >= a.min_s:
                        break
            t1 = time.monotonic_ns()
            dur = (t1 - t0) * 1e-9
            fl = step_flops(c, a.layers, b, s)
            rec = dict(name=f"train_{s // 1024}k", kind="train", batch=b, seq_len=s, steps=n,
                       t_start_ns=t0, t_end_ns=t1, duration_s=dur, step_ms=1e3 * dur / n,
                       in_tok_per_s=n * b * s / dur, model_tflops=fl * n / dur / 1e12)
            meta["phases"].append(rec)
            print(f"{rec['name']:10s} b={b:2d} {n:3d} steps {rec['step_ms']:7.1f} ms/step  "
                  f"{rec['in_tok_per_s']:8.0f} tok/s  {rec['model_tflops']:5.0f} TFLOP/s", flush=True)
    meta["pm_files"] = {bdf: "pm.npz"}
    with open(os.path.join(a.out, "phases.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
