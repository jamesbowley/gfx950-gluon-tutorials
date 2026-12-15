"""Ablation by deleting instructions from a compiled kernel (blog sweep, mistake 11).

The kernel is compiled once as usual. Its AMDGCN is edited by deleting whole instruction lines,
then reassembled and linked by Triton's own last step (HIPBackend.make_hsaco), and the new code
object is loaded as a copy of the CompiledKernel (same launcher, metadata, register counts and LDS
size). Everything else is unchanged: scheduling, the MFMAs, every s_waitcnt, s_barrier and the loop
control. A wait for a deleted load has nothing to wait for and passes at once; an MFMA whose operand
read was deleted reads whatever its registers hold, and one whose LDS tile was not refilled reads
what is left in LDS. Only the unedited kernel's results are correct.

Variants:
  full          the kernel as compiled
  reassembled   nothing deleted, through the same assemble-and-load path (a control for that path)
  no_global     every buffer_load_* ... lds deleted (the async copies from global memory into LDS)
  no_lds        every ds_read* before the epilogue's first ds_write deleted (the MFMA operand reads;
                the epilogue's layout change through LDS is kept)
  mfma_only     both
  loop_no_global    only the main loop's async copies deleted: the prologue's fill LDS with the real first
                    tiles, so the loop's MFMAs read real data (MI450's "no loop loads")
  loop_mfma_only    the main loop's async copies and LDS reads deleted (the loop's operand registers are
                    then not refilled: they hold whatever they held)
  loop_no_lds       only the main loop's LDS reads deleted: the async copies still run, and the loop's
                    MFMAs reuse the operand registers the prologue filled with the real first tiles
  no_global_rand    no_global, plus a fill of the workgroup's LDS with pseudo-random finite FP16 values at
                    kernel entry (lds_fill): the same loads deleted as no_global, but the MFMAs read
                    random operands instead of stale ones.
  full_fill         the full kernel with the same LDS fill added (its loads then overwrite it): the control
                    that measures what the fill costs. These two are the only variants with instructions added.

    launch = ablate.launcher(kern, args, kw, grid, "mfma_only")   # kern: the JIT function
    ablate.report()     # {variant: deleted lines, opcode counts, ISA check} of everything built

Files per variant in _gen/ablate/: <kernel>_<hash>_<variant>.amdgcn, .hsaco and .json (the deleted
lines, opcode counts of the edited source and of the disassembled code object, and the check that
the disassembly equals the original's minus the deleted instructions).
"""

import atexit
import collections
import copy
import difflib
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "_gen", "ablate")
VARIANTS = ("full", "reassembled", "no_global", "no_lds", "mfma_only", "loop_no_global", "loop_mfma_only",
            "loop_no_lds", "no_global_rand", "full_fill")
DELETES = dict(full=(), reassembled=(), no_global=("global",), no_lds=("lds",), mfma_only=("global", "lds"),
               loop_no_global=("loop_global",), loop_mfma_only=("loop_global", "loop_lds"),
               loop_no_lds=("loop_lds",), no_global_rand=("global",), full_fill=())
FILLS_LDS = ("no_global_rand", "full_fill")
_ENTRY = re.compile(r"^\.LBB0_0:")
_LOOP = re.compile(r"^(\.LBB\d+_\d+):.*Loop Header")
COUNTED = ("v_mfma", "ds_read", "ds_write", "buffer_load", "buffer_store", "s_waitcnt", "s_barrier", "s_nop")
_GLOBAL = re.compile(r"^\s*buffer_load_\w+\s.*\blds\b")
_LDS = re.compile(r"^\s*ds_read\w*\s")
_DSW = re.compile(r"^\s*ds_write\w*\s")
_cache = {}
_report = {}


def loop_range(lines):
    """(first, last) line index of the main loop: its header label to the branch back to it."""
    for i, ln in enumerate(lines):
        m = _LOOP.match(ln)
        if m:
            back = re.compile(r"^\s*s_cbranch_\w+\s+" + re.escape(m.group(1)) + r"\s*$")
            j = next(j for j in range(i + 1, len(lines)) if back.match(lines[j]))
            return i, j
    raise ValueError("no loop header in the AMDGCN")


def strip(asm, variant):
    """(edited AMDGCN, deleted lines as (line number, text)). The loop_ kinds delete only inside the main
    loop, so the prologue still fills LDS and the operand registers with the real input tiles."""
    kinds = DELETES[variant]
    lines = asm.split("\n")
    end = next((i for i, ln in enumerate(lines) if _DSW.match(ln)), len(lines))
    lo, hi = loop_range(lines) if any(k.startswith("loop_") for k in kinds) else (-1, -1)
    keep, gone = [], []
    for i, ln in enumerate(lines):
        in_loop = lo < i < hi
        if (("global" in kinds and _GLOBAL.match(ln)) or ("lds" in kinds and i < end and _LDS.match(ln))
                or ("loop_global" in kinds and in_loop and _GLOBAL.match(ln))
                or ("loop_lds" in kinds and in_loop and _LDS.match(ln))):
            gone.append((i + 1, ln.strip()))
        else:
            keep.append(ln)
    return "\n".join(keep), gone


def lds_fill(shared_bytes):
    """AMDGCN lines that fill the workgroup's LDS with pseudo-random FP16 values. Each of the workgroup's 256
    threads (v0: its local id) hashes four words once, forces every half to a finite FP16 of magnitude 0.5 to 2,
    then writes 16 bytes per pass, changing sign and mantissa bits between passes: 4 KiB per pass and no wait
    for each write, so the fill costs little (the full_fill variant measures it). Uses s20 to s24 and v1 to
    v6, dead at entry."""
    passes = -(-shared_bytes // 4096)   # writes past the allocation are dropped
    L = ["\ts_mov_b32 s20, 0", "\ts_mov_b32 s21, 0x87ff87ff", "\ts_mov_b32 s22, 0x38003800",
         "\ts_mov_b32 s23, 0x9e3779b1", "\tv_mov_b32 v6, 0x85ebca6b"]
    for k in range(4):
        d = f"v{2 + k}"
        L += [f"\tv_add_u32 v1, {0x1001 * (k + 1):#x}, v0", f"\tv_mul_lo_u32 {d}, v1, v6", f"\tv_lshrrev_b32 v1, 15, {d}",
              f"\tv_xor_b32 {d}, {d}, v1", f"\tv_mul_lo_u32 {d}, {d}, v6", f"\tv_lshrrev_b32 v1, 13, {d}",
              f"\tv_xor_b32 {d}, {d}, v1", f"\tv_and_b32 {d}, s21, {d}", f"\tv_or_b32 {d}, s22, {d}"]
    L += [".Llds_fill:", "\ts_mul_i32 s23, s23, 0x19660d", "\ts_add_u32 s23, s23, 0x3c6ef35f",
          "\ts_and_b32 s24, s23, s21"]
    L += [f"\tv_xor_b32 v{2 + k}, s24, v{2 + k}" for k in range(4)]
    L += ["\tv_add_u32 v1, s20, v0", "\tv_lshlrev_b32 v1, 4, v1", "\ts_waitcnt lgkmcnt(7)",
          "\tds_write_b128 v1, v[2:5]", "\ts_add_u32 s20, s20, 0x100", f"\ts_cmp_lt_u32 s20, {passes * 256:#x}",
          "\ts_cbranch_scc1 .Llds_fill", "\ts_waitcnt lgkmcnt(0)", "\ts_barrier"]
    return L


def insert_fill(asm, shared_bytes):
    lines = asm.split("\n")
    i = next(i for i, ln in enumerate(lines) if _ENTRY.match(ln))
    fill = lds_fill(shared_bytes)
    return "\n".join(lines[:i + 1] + fill + lines[i + 1:]), [ln.strip() for ln in fill if _is_inst(ln.strip())]


def _is_inst(s):
    return bool(s) and not s.startswith((".", ";", "//")) and not s.endswith(":") and s[0].isalpha()


def counts(insts):
    """Opcode counts of a list of instruction texts, by the prefixes in COUNTED, and the total."""
    c = collections.Counter()
    for s in insts:
        op = s.split()[0]
        for p in COUNTED:
            if op.startswith(p):
                c[p] += 1
        c["total"] += 1
    return dict(c)


def source_insts(asm):
    return [ln.strip() for ln in asm.split("\n") if _is_inst(ln.strip())]


def _objdump():
    cands = glob.glob(os.path.join(sys.prefix, "lib/python3*/site-packages/_rocm_sdk_*/lib/llvm/bin/llvm-objdump"))
    cands += ["/opt/rocm/llvm/bin/llvm-objdump"]
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("llvm-objdump")


def disasm(hsaco, arch):
    """Instructions of the code object as (opcode, operands); operands of branches dropped (their
    targets move when lines are deleted)."""
    with tempfile.NamedTemporaryFile(suffix=".hsaco") as f:
        f.write(hsaco)
        f.flush()
        out = subprocess.run([_objdump(), "-d", "--no-show-raw-insn", f"--mcpu={arch}", f.name],
                             capture_output=True, text=True, check=True).stdout
    res = []
    for ln in out.splitlines():
        s = ln.split("//")[0].strip()
        if not s or s.endswith(":") or not s[0].isalpha() or s.startswith("Disassembly") or "file format" in s:
            continue
        op, _, rest = s.partition(" ")
        res.append((op, "" if op.startswith(("s_cbranch", "s_branch")) else " ".join(rest.split())))
    return res


def variant_kernel(ck, variant):
    """A CompiledKernel running `variant` of ck's code (ck itself for full)."""
    key = (ck.hash, variant)
    if key in _cache:
        return _cache[key]
    from triton.backends.amd.compiler import HIPBackend
    arch = ck.metadata.target.arch
    os.makedirs(GEN, exist_ok=True)
    base = os.path.join(GEN, f"{ck.name}_{ck.hash[:12]}_{variant}")
    asm0 = ck.asm["amdgcn"]
    added = []
    if variant == "full":
        v, asm, gone, hsaco = ck, asm0, [], ck.kernel
    else:
        asm, gone = strip(asm0, variant)
        added = []
        if variant in FILLS_LDS:
            asm, added = insert_fill(asm, ck.metadata.shared)
        hsaco = HIPBackend.make_hsaco(asm, {}, types.SimpleNamespace(arch=arch))
        v = copy.copy(ck)
        v.asm = copy.copy(ck.asm)
        v.asm["amdgcn"] = asm
        v.asm["hsaco"] = hsaco
        v.kernel = hsaco
        v.module = v.function = v._run = None
        v._module_pid = None
    open(base + ".amdgcn", "w").write(asm)
    open(base + ".hsaco", "wb").write(hsaco)
    d0, d1 = disasm(ck.kernel, arch), disasm(hsaco, arch)
    deleted = []
    for _, text in gone:
        op, _, rest = text.split("//")[0].split(";")[0].strip().partition(" ")
        deleted.append((op, " ".join(rest.split())))
    # align the two code objects: every difference must be a deletion, and the deleted instructions must be
    # exactly the deleted lines (identical lines elsewhere, e.g. the prologue's copies of the loop's loads,
    # make a first-occurrence match ambiguous)
    if added:  # added code moves the alignment padding (s_nop) after it: compare without the padding
        d0 = [x for x in d0 if x[0] != "s_nop"]
        d1 = [x for x in d1 if x[0] != "s_nop"]
    sm = difflib.SequenceMatcher(None, d0, d1, autojunk=False)
    ops = sm.get_opcodes()
    removed = [d0[i] for tag, i1, i2, _, _ in ops if tag == "delete" for i in range(i1, i2)]
    inserted = [d1[j] for tag, _, _, j1, j2 in ops if tag == "insert" for j in range(j1, j2)]
    only_deletions = all(tag in ("equal", "delete") or (added and tag == "insert") for tag, *_ in ops)
    # an added LDS fill must appear as one run of exactly its instructions (opcodes compared)
    fill_ok = [re.sub(r"_e(32|64)$", "", o) for o, _ in inserted] == [a.split()[0] for a in added]
    same = only_deletions and fill_ok and collections.Counter(removed) == collections.Counter(deleted)
    expect = d1 if same else None
    unmatched = sum((collections.Counter(deleted) - collections.Counter(removed)).values())
    rep = dict(variant=variant, kernel=ck.name, hash=ck.hash, arch=arch, deleted_lines=len(gone),
               added_lines=len(added), added=added, lds_bytes=int(ck.metadata.shared),
               deleted=[f"{n}: {t}" for n, t in gone], source_counts=counts(source_insts(asm)),
               source_counts_full=counts(source_insts(asm0)),
               code_object_counts=counts([f"{o} {r}" for o, r in d1]),
               code_object_counts_full=counts([f"{o} {r}" for o, r in d0]),
               isa_check=dict(identical_apart_from_deleted=expect == d1, unmatched_deletions=unmatched,
                              code_object_instructions=len(d1), full_instructions=len(d0)),
               files=dict(amdgcn=base + ".amdgcn", hsaco=base + ".hsaco"))
    json.dump(rep, open(base + ".json", "w"), indent=1)
    if not rep["isa_check"]["identical_apart_from_deleted"]:
        raise RuntimeError(f"{variant}: the code object is not the original minus the deleted instructions "
                           f"({len(d0)} -> {len(d1)} instructions, {unmatched} deletions not found); see {base}.json")
    _report[variant] = {k: v_ for k, v_ in rep.items() if k != "deleted"}
    _cache[key] = v
    return v


def launcher(kern, args, kw, grid, variant):
    """launch() of `variant` of the JIT function kern on args/kw (compiled for them if needed)."""
    import torch
    ck = kern.warmup(*args, grid=grid, **kw)
    v = variant_kernel(ck, variant)
    binder = kern.device_caches[torch.cuda.current_device()][4]
    vals = tuple(binder(*args, **kw)[0].values())
    g = (grid[0], grid[1] if len(grid) > 1 else 1, grid[2] if len(grid) > 2 else 1)
    run = v[g]

    def launch():
        run(*vals)

    return launch


def report():
    return dict(_report)


@atexit.register
def _forget_modules():
    # the copies' modules are released with the process; unloading them during interpreter
    # shutdown fails once Triton's knobs are gone
    for v in _cache.values():
        v.module = None
