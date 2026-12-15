"""A copy of AITER's gfx950 a16w16 kernel that masks a ragged M instead of clamping it.

The original clamps the rows of a ragged last M tile to the matrix edge: the rows past M load
duplicates of the last row, compute results nobody keeps, and the masked store drops them. This
copy leaves the rows unclamped and passes a row mask to every load of A, so the rows past M are
zero-filled in LDS (a masked buffer_load_to_shared moves the lane's source offset out of bounds and
the hardware writes zeros). The stores are masked as before, so the results are the same. Only
the M side changes; a ragged N still clamps. Written to ``_gen/`` (Gluon reads the kernel source
from its file).
"""

import os
import re

from timing_common.hinted import _close_paren

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "_gen")

CLAMP = """    if not EVEN_M:
        rows_top = gl.minimum(rows_top, M - 1 - pid_m * BLOCK_M)
        rows_bot = gl.minimum(rows_bot, M - 1 - pid_m * BLOCK_M)
"""
MASKS = """    mask_a_top = None
    mask_a_bot = None
    if not EVEN_M:
        rows_left = M - pid_m * BLOCK_M
        mask_a_top = (rows_top[:, None] < rows_left) & (offs_ak[None, :] >= 0)
        mask_a_bot = (rows_bot[:, None] < rows_left) & (offs_ak[None, :] >= 0)
"""


def _mask_loads(src):
    out, pos, n = [], 0, 0
    for m in re.finditer(r"buffer_load_to_shared\(", src):
        j = _close_paren(src, m.end() - 1)
        body = src[m.end():j]
        half = "top" if "smemA_top" in body else "bot" if "smemA_bot" in body else None
        if half is None:
            continue
        if "mask=mask_a" in body:
            new = body.replace("mask=mask_a", f"mask=mask_a if mask_a_{half} is None else mask_a & mask_a_{half}")
        else:
            stem = body.rstrip()
            new = stem.rstrip(",") + f", mask=mask_a_{half}" + body[len(stem):]
        out.append(src[pos:m.end()] + new)
        pos = j
        n += 1
    out.append(src[pos:])
    return "".join(out), n


def generate(src_path, name="gemm_a16w16_masked_m.py"):
    src = open(src_path).read()
    assert src.count(CLAMP) == 1, "the M clamp is not where expected"
    src = src.replace(CLAMP, MASKS)
    src, n = _mask_loads(src)
    assert n >= 8, f"masked only {n} loads of A"
    os.makedirs(GEN, exist_ok=True)
    path = os.path.join(GEN, name)
    open(path, "w").write(src)
    return path
