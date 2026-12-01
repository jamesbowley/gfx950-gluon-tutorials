"""Copies of the two GEMM kernels with the global-memory cache hints as constexpr parameters.

The source of the tutorial's v9 kernel and of AITER's gfx950 a16w16 kernel is patched at import:
two parameters LOAD_CACHE and STORE_CACHE are added after GROUP_SIZE_M, every
``buffer_load_to_shared(...)`` gets ``cache_modifier=LOAD_CACHE`` and every ``buffer_store(...)``
gets ``cache=STORE_CACHE``. Both default to "" (no hint), which is what the originals use. The
patched files are written to ``_gen/`` (Gluon reads the kernel source from its file).

split_b=True (AITER kernel only) adds a third parameter LOAD_CACHE_B: the loads into the B buffers
(``smemB_*``) get it, the loads of A keep LOAD_CACHE.
"""

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "_gen")


def _close_paren(src, i):
    depth = 0
    for j in range(i, len(src)):
        if src[j] == "(":
            depth += 1
        elif src[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    raise ValueError("unbalanced")


def _add_kwarg(src, call, kwarg):
    """kwarg: the text to add to every call, or a function of the call's text returning it."""
    out, pos, n = [], 0, 0
    for m in re.finditer(re.escape(call) + r"\(", src):
        j = _close_paren(src, m.end() - 1)
        body = src[pos:j].rstrip()
        sep = " " if body.endswith(",") else ", "
        out.append(body + sep + (kwarg(src[m.end():j]) if callable(kwarg) else kwarg))
        pos = j
        n += 1
    out.append(src[pos:])
    return "".join(out), n


def patch(src, kernel_name, split_b=False):
    i = src.index(f"def {kernel_name}(")
    j = src.index("GROUP_SIZE_M: gl.constexpr,", i) + len("GROUP_SIZE_M: gl.constexpr,")
    extra = " LOAD_CACHE_B: gl.constexpr," if split_b else ""
    src = src[:j] + " LOAD_CACHE: gl.constexpr, STORE_CACHE: gl.constexpr," + extra + src[j:]
    nb = [0]

    def load_kw(call):
        if split_b and "smemB" in call:
            nb[0] += 1
            return "cache_modifier=LOAD_CACHE_B"
        return "cache_modifier=LOAD_CACHE"

    src, nl = _add_kwarg(src, "buffer_load_to_shared", load_kw)
    src, ns = _add_kwarg(src, "buffer_store", "cache=STORE_CACHE")
    assert nl > 0 and ns > 0, (nl, ns)
    assert not split_b or 0 < nb[0] < nl, (nb[0], nl)
    return src


def generate(path, kernel_name, out_name, split_b=False):
    os.makedirs(GEN, exist_ok=True)
    src = patch(open(path).read(), kernel_name, split_b=split_b)
    out = os.path.join(GEN, out_name)
    if not os.path.exists(out) or open(out).read() != src:
        with open(out, "w") as f:
            f.write(src)
    return out
