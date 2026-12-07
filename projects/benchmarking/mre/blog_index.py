"""Bookkeeping for the blog sweep (CPU only).

    python3 blog_index.py --isa        # copy the ablation variants' AMDGCN, code objects and reports into ablation/isa/
    python3 blog_index.py --manifest   # results/blog/MANIFEST.md: every file kept, its size and sha256

The raw files (.npz, traces, .hsaco) are not committed; the manifest lets a copy kept elsewhere be checked.
"""

import argparse
import glob
import hashlib
import os
import shutil

import blog_common as bc


def isa():
    from timing_common import ablate
    dst = os.path.join(bc.ROOT, "ablation", "isa")
    os.makedirs(dst, exist_ok=True)
    n = 0
    for f in glob.glob(os.path.join(ablate.GEN, "*")):
        shutil.copy2(f, dst)
        n += 1
    print(f"{n} files -> {dst}")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest():
    rows, total = [], 0
    for f in sorted(glob.glob(os.path.join(bc.ROOT, "**", "*"), recursive=True)):
        if not os.path.isfile(f) or os.path.basename(f) == "MANIFEST.md":
            continue
        s = os.path.getsize(f)
        total += s
        rows.append(f"| `{os.path.relpath(f, bc.ROOT)}` | {s:,} | `{sha(f)}` |")
    L = ["# Files of the blog sweep", "", f"{len(rows)} files, {total / 1e9:.2f} GB, under `mre/results/blog/`. Raw data "
         "(.npz, traces/, .hsaco) stays on the machine it was measured on; everything else is committed.", "",
         "| file | bytes | sha256 |", "|---|---|---|"] + rows
    open(os.path.join(bc.ROOT, "MANIFEST.md"), "w").write("\n".join(L) + "\n")
    print(f"{len(rows)} files, {total / 1e9:.2f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--isa", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    a = ap.parse_args()
    if a.isa:
        isa()
    if a.manifest:
        manifest()
