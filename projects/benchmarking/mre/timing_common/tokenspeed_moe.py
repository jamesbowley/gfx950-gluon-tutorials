"""tokenspeed's gfx950 BF16 MoE prefill route GEMMs, as shipped and with masked padding rows.

``tokenspeed_kernel_amd.ops.gfx950.moe.fp16.routes_prefill`` packs each local expert's routes into
256-row tiles plus at most one 128-row remainder tile. The rows past a tile's route count load
token 0 (stage 1) or route 0 (stage 2), compute results nobody keeps, and the masked stores drop
them. The masked copy passes a row mask to every load of A in ``_grouped_tile``, so those rows are
zero-filled in LDS instead (a masked buffer_load_to_shared moves the lane's source offset out of
bounds). The stored rows are the same.

tokenspeed imports its own Triton build (``tokenspeed_triton``); here that name is an alias of the
installed Triton, set up before the kernel module is imported.
"""

import importlib
import os
import re
import sys
import types

from timing_common.hinted import _close_paren

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "_gen")
TOKENSPEED_REPO = os.environ.get("TOKENSPEED_REPO", os.path.abspath(os.path.join(HERE, "../../../../../tokenspeed")))
AMD_PY = os.path.join(TOKENSPEED_REPO, "tokenspeed-kernel-amd/python")
MOD = "tokenspeed_kernel_amd.ops.gfx950.moe.fp16.routes_prefill"
SRC = os.path.join(AMD_PY, *MOD.split(".")) + ".py"

SIG = "    a_top_offsets,\n    a_bot_offsets,\n    right_delta,\n"
SIG_MASKED = "    a_top_offsets,\n    a_bot_offsets,\n    a_top_mask,\n    a_bot_mask,\n    right_delta,\n"
MASK_ARGS = ("(r < num_rows)[:, None] & (k >= 0)[None, :],\n            "
             "(r + HALF_M < num_rows)[:, None] & (k >= 0)[None, :],\n            ")


def _alias_triton():
    import triton
    import triton.experimental.gluon.language._core  # noqa: F401
    import triton.language.core  # noqa: F401
    for name in ("", ".language", ".language.core", ".experimental", ".experimental.gluon",
                 ".experimental.gluon.language", ".experimental.gluon.language._core"):
        sys.modules.setdefault("tokenspeed_triton" + name, sys.modules["triton" + name])
    if "tokenspeed_kernel_amd" not in sys.modules:
        pkg = types.ModuleType("tokenspeed_kernel_amd")
        pkg.__path__ = [os.path.join(AMD_PY, "tokenspeed_kernel_amd")]
        sys.modules["tokenspeed_kernel_amd"] = pkg


def _mask_tile_loads(src):
    """Add the row masks to the loads of A inside _grouped_tile."""
    start = src.index("def _grouped_tile(")
    end = src.index("\n@gluon.jit", start)
    body = src[start:end]
    out, pos, n = [], 0, 0
    for m in re.finditer(r"buffer_load_to_shared\(", body):
        j = _close_paren(body, m.end() - 1)
        call = body[m.end():j]
        half = "top" if "smem_a_top" in call else "bot" if "smem_a_bot" in call else None
        if half is None:
            continue
        stem = call.rstrip()
        out.append(body[pos:m.end()] + stem.rstrip(",") + f", mask=a_{half}_mask" + call[len(stem):])
        pos = j
        n += 1
    out.append(body[pos:])
    return src[:start] + "".join(out) + src[end:], n


def _mask_call_sites(src):
    """Pass the row masks as the 5th and 6th arguments of every _grouped_tile call."""
    out, pos, n = [], 0, 0
    for m in re.finditer(r"(?<!def )_grouped_tile\(", src):
        j = _close_paren(src, m.end() - 1)
        depth, args_end, count = 0, None, 0
        for i in range(m.end(), j):
            c = src[i]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            elif c == "," and depth == 0:
                count += 1
                if count == 4:
                    args_end = i + 1
                    break
        assert args_end is not None, "a _grouped_tile call with fewer than five arguments"
        ws = re.match(r"\s*", src[args_end:]).group(0)
        out.append(src[pos:args_end] + ws + MASK_ARGS.rstrip())
        pos = args_end
        n += 1
    out.append(src[pos:])
    return "".join(out), n


def generate(name="routes_prefill_masked.py"):
    src = open(SRC).read()
    assert src.count(SIG) == 1, "the _grouped_tile signature is not where expected"
    src = src.replace(SIG, SIG_MASKED)
    src, loads = _mask_tile_loads(src)
    assert loads == 8, f"masked {loads} loads of A, expected 8"
    src, calls = _mask_call_sites(src)
    assert calls == 2, f"changed {calls} _grouped_tile calls, expected 2"
    os.makedirs(GEN, exist_ok=True)
    path = os.path.join(GEN, name)
    open(path, "w").write(src)
    return path


def load(masked=False):
    """The routes_prefill module, as shipped or masked."""
    _alias_triton()
    if not masked:
        return importlib.import_module(MOD)
    name = MOD + "_masked"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, generate())
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
