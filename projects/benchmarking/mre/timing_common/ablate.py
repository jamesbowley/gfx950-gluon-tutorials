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
  loop_no_lds       only the main loop's LDS reads deleted. The prologue may not define all operands.
  seed_full         first-tile VGPR setup control with normal LDS reads
  seed_repeat       remove loop LDS reads, repeat BF16 values taken from the first tile
  seed_zero         same instructions as seed_repeat, with zero rather than pass-through masks
  seed_finite, seed_nan   identical setup except the exponent bits in 90/128 operand VGPRs
  seed_repeat_tail, seed_zero_tail   also remove operand reads after the loop, keeping the epilogue
  count_nonzero_<variant>   untimed BF16 control: aggregate counts of loop operand classes in C
  no_global_rand    no_global, plus a fill of the workgroup's LDS with pseudo-random finite FP16 values at
                    kernel entry (lds_fill): the same loads deleted as no_global, but the MFMAs read
                    random operands instead of stale ones.
  full_fill         the full kernel with the same LDS fill added (its loads then overwrite it): the control
                    that measures what the fill costs.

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
SEEDS = ("seed_full", "seed_repeat", "seed_zero", "seed_repeat_tail", "seed_zero_tail", "seed_finite", "seed_nan")
OPERAND_BINARY = "96fd6e17ccd74f60d0af2c0b29e6acfafe92485a686619282c45b298ecf3b850"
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
    """(edited AMDGCN, deleted lines as (line number, text)). The loop_ kinds keep the prologue."""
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


def seed_operands(asm, variant, kernel_hash):
    """Controls for one archived gfx950 BF16 binary. Do not guess at register liveness on a new build."""
    if kernel_hash != OPERAND_BINARY:
        raise ValueError("operand register map is specific to the December BF16 gemm_pb binary")
    lines = asm.split("\n")
    lo, hi = loop_range(lines)
    end = next(i for i, ln in enumerate(lines) if _DSW.match(ln))
    reads = [i for i, ln in enumerate(lines[:end]) if _LDS.match(ln)]
    assert len(reads) == 128 and sum(i < lo for i in reads) == 16 and sum(lo < i < hi for i in reads) == 64
    # The prologue's 16 ds_read_b128 instructions fill v40:71 and v72:103. Reuse the
    # respective panels for v136:167 and v104:135, then mask the original registers
    # in place. No global addresses, accumulators or loop counters use this range.
    mask = "0" if "zero" in variant else "-1"
    # Pair 128-bit chunks by LDS offset order, not register number: the B-right
    # layout interleaves the two K halves (v136, v144, v140, v152, ...).
    def chunks(indices):
        return [int(re.search(r"ds_read_b128 v\[(\d+):", lines[i])[1]) for i in indices]

    srcs = chunks(reads[:16])
    dsts = chunks(reads[24:32]) + chunks(reads[16:24])
    pairs = [(dst + i, src + i) for dst, src in zip(dsts, srcs) for i in range(4)]
    pairs += [(i, i) for i in range(40, 104)]
    assert sorted(dst for dst, _ in pairs) == list(range(40, 168))
    setup = ["s_waitcnt lgkmcnt(0)"]
    for dst, src in pairs:
        if variant in ("seed_finite", "seed_nan") and (dst - 40) * 73 % 128 < 90:
            # Synthetic 70.3125% fraction, NOT a reconstruction of the stale values.
            # In both controls set the high fraction bit. In the NaN case also
            # set all eight exponent bits. Both masks encode as 32-bit literals.
            bits = "0x7fc07fc0" if variant == "seed_nan" else "0x00400040"
            setup.append(f"v_or_b32 v{dst}, {bits}, v{src}")
        else:
            setup.append(f"v_and_b32 v{dst}, {mask}, v{src}")
    stop = end if variant.endswith("_tail") else hi
    remove = {i for i in reads if lo < i < stop and variant != "seed_full"}
    gone = [(i + 1, lines[i].strip()) for i in sorted(remove)]
    kept = [ln for i, ln in enumerate(lines) if i not in remove]
    kept[lo:lo] = ["\t" + inst for inst in setup]
    return "\n".join(kept), gone, setup


def count_nonzero(asm):
    """Untimed diagnostic after the loop. Only aggregate counts leave the GPU.

    In OPERAND_BINARY, s[6:7] still points to the start of C at loop exit. C must
    be zeroed before each probe. Count both BF16 halves, ignoring the sign of zero.
    This is a snapshot of the loop operands, not an instruction-weighted count.
    """
    lines = asm.split("\n")
    lo, hi = loop_range(lines)
    regs = {i for ln in lines[lo:hi] if "v_mfma_" in ln
            for start, stop in re.findall(r"v\[(\d+):(\d+)\]", ln) for i in range(int(start), int(stop) + 1)}
    assert regs == set(range(40, 168))
    code = ["s_waitcnt vmcnt(0) lgkmcnt(0)", "v_mov_b32 v168, 0", "v_mov_b32 v170, 0", "v_mov_b32 v171, 0"]
    for reg in sorted(regs):
        for shift in (0, 16):
            # Count |bits| != 0, exponent != 0, and exponent == 255 (NaN or infinity).
            code += [f"v_bfe_u32 v169, v{reg}, {shift}, 15", "v_min_u32 v169, 1, v169",
                     "v_add_u32 v168, v169, v168", f"v_bfe_u32 v169, v{reg}, {shift + 7}, 8",
                     "v_min_u32 v172, 1, v169", "v_add_u32 v170, v172, v170",
                     "v_max_u32 v169, 254, v169", "v_and_b32 v169, 1, v169", "v_add_u32 v171, v169, v171"]
    for offset, reg in enumerate((168, 170, 171)):
        code += [f"v_mov_b32 v169, {offset * 4}", f"global_atomic_add v169, v{reg}, s[6:7]"]
    code += ["s_waitcnt vmcnt(0)", "s_endpgm"]
    lines[hi + 1:hi + 1] = ["\t" + inst for inst in code]
    return "\n".join(lines), code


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
    probe = variant.startswith("count_nonzero_")
    if probe:
        if ck.hash != OPERAND_BINARY:
            raise ValueError("operand probe requires the December BF16 gemm_pb binary")
        ck = variant_kernel(ck, variant.removeprefix("count_nonzero_"))
    os.makedirs(GEN, exist_ok=True)
    base = os.path.join(GEN, f"{ck.name}_{ck.hash[:12]}_{variant}")
    asm0 = ck.asm["amdgcn"]
    added = []
    if variant == "full":
        v, asm, gone, hsaco = ck, asm0, [], ck.kernel
    else:
        if probe:
            asm, added = count_nonzero(asm0)
            gone = []
        elif variant in SEEDS:
            asm, gone, added = seed_operands(asm0, variant, ck.hash)
        else:
            asm, gone = strip(asm0, variant)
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
    # Check the added instructions separately from the deleted ones.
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
