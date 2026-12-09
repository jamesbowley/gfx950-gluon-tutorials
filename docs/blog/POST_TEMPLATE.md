# ROCm Blogs post template: Gluon FlashAttention on gfx950

A ready-to-fill draft of this repository's next ROCm Blogs post, following
[`STYLE_GUIDE.md`](STYLE_GUIDE.md). It is written for the topic the guide recommends —
**compute-bound FlashAttention forward on MI355X**, from
[`kernels/attention/`](../../kernels/attention/README.md) — which is the first follow-up the
[May 2026 GEMM post](reference_posts/software-tools-optimization/gluon-gemm-tutorial/README.md)
promised. The front matter and the license, Summary and Disclaimers blocks come from the official
scaffold ([`create_blog_post.py`](reference_posts/_authoring_rules/scripts/create_blog_post.py));
the body is a first-principles shape (STYLE_GUIDE §3) mapped onto the attention README.

## How to use it

1. Open the blog-creation issue on ROCm/rocm-blogs with the metadata below; it creates the
   directory (`blogs/software-tools-optimization/gluon-fmha-gfx950/`) and a PR.
2. Replace the generated `README.md` with the template body (everything inside the fence below).
3. Copy the figures listed in the mapping table into the post's `images/` folder, renamed
   `figure-N-slug.svg`, and add a thumbnail named `gluon-fmha-gfx950-thumbnail.png`.
4. Fill every `TODO`, then delete every `<!-- WRITE: … -->` comment. The comments carry the
   guidance for each section and point at the source material.
5. Start legal review of the performance claims as soon as the Results table is final.

## Where the material comes from

| Post section | Source in this repo | Figures to carry over |
|---|---|---|
| Opening | [`kernels/attention/README.md`](../../kernels/attention/README.md) lines 1–50 | `results.png` (regenerate with [`scripts/plot_fmha_summary.py`](../../scripts/plot_fmha_summary.py)) |
| Three Competitors, Two Issue Ports | README §1 | `issue_mem_stage.svg`, `three_waves.svg`, `issue_dot_stage.svg` |
| The Cycle Budget | README §2 | `budget_fmha_v3.svg` |
| Designing the Loop | README §3–§4; [`docs/warp_pipelining.md`](../warp_pipelining.md) | `pipeline.svg`, `clusters.svg`, `softmax_dag.svg`, `unroll.svg` |
| Lazy Rescaling: `fmha_v3` → `fmha_v4` | README §5; `fmha_v3.py`, `fmha_v4.py` | `budget_balance.svg` |
| Making the Compiler Co-operate | README §6; [`plugins/llir_scheduler/`](../../plugins/llir_scheduler/) | `packed_formation.svg` |
| Results | README §9; [`scripts/fa_kernel_time.py`](../../scripts/fa_kernel_time.py), [`scripts/fly_kernel_time.py`](../../scripts/fly_kernel_time.py) | `results.png`, plus one cropped ATT capture (new) |
| Applying This to Your Own Kernel | README §8; [`docs/mfma_efficiency.md`](../mfma_efficiency.md) | — |
| Try It | README "Building and running" | — |

Leave out README §7 (the LDS burst at the head of a dot cluster): the README itself calls it an
appendix "too subtle to belong in the main line". Link to it instead.

**For a GEMM refresh instead.** Keep the same front matter and ending, switch to the ladder shape
(STYLE_GUIDE §3), and map the body to [`kernels/gemm/README.md`](../../kernels/gemm/README.md)
(intra-wave vs inter-wave, `sched_*.png`, `perf_summary.png`) and the `a16w16` Acts I–IV. Lead
with what changed since May 2026 (1489 → 1600 TFLOPS on FP16, the MFMA scheduler now upstream in
Triton as `schedule_hint="mfma-schedule"`, the 8-wave `inter_wave` kernels), since readers may
remember the old numbers.

---

## The template

````markdown
---
blogpost: true
blog_title: "Where Does the Softmax Go? FlashAttention in Gluon on AMD Instinct MI355X GPUs"
date: "TODO DD Mon YYYY"
author: "TODO First Last, First Last"
thumbnail: 'gluon-fmha-gfx950-thumbnail.png'
tags: "Triton, Gluon, Performance, Optimization, Profiling, Compiler, AI/ML"
category: "Software tools & optimizations"
target_audience: "GPU kernel developers, ML compiler engineers, and performance engineers writing attention kernels for AMD Instinct GPUs"
key_value_propositions: "Learn how to budget and co-schedule softmax vector math with MFMA so a Gluon FlashAttention kernel keeps the matrix pipe busy on MI355X"
language: English
myst:
    html_meta:
        "author": "TODO First Last, First Last"
        "description lang=en": "Learn how a Gluon FlashAttention kernel on AMD Instinct MI355X GPUs hides softmax math behind MFMA to reach 1285 TFLOPS at 89% matrix efficiency."
        "keywords": "Gluon, Triton, FlashAttention, FMHA, softmax, MFMA, VALU, co-execution, warp_pipeline_stage, sched_group_barrier, lazy rescale, gfx950, CDNA 4, MI355X, ROCm, rocprofv3, ATT, kernel optimization"
        "vertical": "Developers, AI"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "ROCm Software, Open-Source Tools"
        "amd_blog_applications": "AI Inference, AI Training"
        "amd_blog_topic_categories": "Software & Ecosystem"
        "amd_blog_authors": "TODO First Last, First Last"
        "property=og:locale": "en_US"
---

<!---
Copyright (c) 2026 Advanced Micro Devices, Inc. (AMD)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
--->

# Where Does the Softmax Go? FlashAttention in Gluon on AMD Instinct MI355X GPUs

<!-- WRITE: No "Introduction" heading. Three or four paragraphs that do four jobs (STYLE_GUIDE §5):
the problem and the result with numbers, a roadmap, the audience, and the terms.
Paragraph 1 — the problem. GEMM has two kinds of instruction competing for a SIMD (MFMA and the
memory ops that feed it); attention has a third, the softmax, which is neither memory nor matrix
work and which the next MFMA chain depends on. End on the question. -->

On an AMD Instinct™ MI355X GPU, a GEMM kernel keeps its matrix pipe busy by running two waves
phase-offset: while one issues MFMA instructions, the other loads the next tiles. FlashAttention
adds a third kind of work between its two matrix products — the softmax's row max, `exp2`, row sum
and accumulator rescale — that is neither matrix nor memory work, and that the next matrix product
depends on. So: where does the third one go?

<!-- WRITE: Paragraph 2 — the result, with the baseline and the efficiency, and a pointer to the test
environment. Numbers from kernels/attention/README.md §9; re-measure on the final pin and date. -->

Answering that question takes our Gluon kernel, `fmha_v4`, to **1285 TFLOPS** at **89.2%** in-loop
MFMA efficiency on a `B=32, S=8192, H=8, D=128` BF16 forward pass, within 1.4% of ROCm/FlyDSL's
tuned kernel (1304 TFLOPS) and from a higher matrix efficiency (89.2% against 84.8%)
[[a]](#gluon-fmha-gfx950-endnote-a). The same source built without our scheduling pass runs at
1171 TFLOPS: the difference is the subject of this post.

<!-- WRITE: Paragraph 3 — roadmap with anchor links, relationship to earlier posts, audience. -->

In this blog, you will learn how the SIMD's issue rules decide where softmax work can hide, how to
turn them into a cycle budget for each MFMA, how lazy rescaling gets a kernel under that budget,
and what the compiler has to be told to keep the schedule. It follows
[From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html),
and builds on the two-wave schedule explained in
[Two Waves, One Stage Apart](https://rocm.blogs.amd.com/software-tools-optimization/triton-warp-pipeline/README.html).
It is for kernel developers and compiler engineers who know the flash-attention algorithm and
want to see how a near-peak implementation is designed. The companion repository,
[`gfx950-gluon-tutorials`](https://github.com/ROCm/gfx950-gluon-tutorials/tree/main/kernels/attention),
is the full tutorial; this post is the map.

<!-- WRITE: Paragraph 4 — terms, once. Triton says warp, AMD says wave; LDS; VGPR; MFMA; VALU;
in-loop MFMA efficiency (define it here or in Results). -->

Triton's API says *warp*; AMD GPUs execute *waves* of 64 lanes, the term used below. MFMA is the
matrix fused multiply-add instruction family; VALU instructions are ordinary vector arithmetic.
TODO: one sentence each for any other term the post relies on.

## Three Competitors, Two Issue Ports

<!-- WRITE: README §1. State the issue rule as one sentence a reader can carry away (STYLE_GUIDE §10),
then the three placements the softmax could take: in the memory stage, in a stage of its own, in
the dot stage with the MFMA. One figure per placement, or one combined figure. -->

```{figure} ./images/figure-1-issue-mem-stage.svg
:align: center
:alt: TODO A full sentence describing what the figure shows and what to notice in it.

**Figure 1. TODO Caption stating the point of the figure.**
```

## The Cycle Budget: What Fits Before the Next MFMA

<!-- WRITE: README §2. Derive the budget before any measurement: cycles of MFMA per loop body, vector
instructions that must issue in its shadow, and the ceiling that follows (fmha_v3: 2048/2240 =
91.4%). This is the "compute the ideal first" step that makes the Results credible. -->

```{figure} ./images/figure-2-budget-fmha-v3.svg
:align: center
:alt: TODO

**Figure 2. TODO**
```

## Designing the Loop

<!-- WRITE: README §3–§4. Four pipeline stages / four clusters, how the softmax is split across
them, and why the loop is unrolled twice (register budget). Link to the warp-pipelining post for
the ping-pong itself rather than re-deriving it. Show the warp_pipeline_stage structure in a short
excerpt (10–20 lines) and say what was omitted. -->

```python
# TODO excerpt from kernels/attention/fmha_v4.py — the stage structure only.
# Prologue, masking and address arithmetic are omitted.
```

```{figure} ./images/figure-3-pipeline.svg
:align: center
:alt: TODO

**Figure 3. TODO**
```

## Lazy Rescaling: From `fmha_v3` to `fmha_v4`

<!-- WRITE: README §5. acc·alpha is 64 vector instructions per tile that are pure overhead whenever
the row max did not move. Show the per-wave skip (gl.map_elementwise) in a short excerpt, the new
budget figure, and the price: a real branch, and rebalancing the two dot clusters by hand.
Keep the README's framing: lazy rescaling frees budget; only scheduling that spends it converts
it into cycles. -->

```{figure} ./images/figure-4-budget-balance.svg
:align: center
:alt: TODO

**Figure 4. TODO**
```

## Making the Compiler Co-operate

<!-- WRITE: README §6. Introduce the scheduling pass in plain words once (what it does, not its
internal name history): vector ops assigned to a specific MFMA's shadow and emitted as a
sched_group_barrier sequence. Keeping each op in its assigned cluster. A schematic ISA excerpt in a
```text fence, labelled as schematic. Drop toolchain pin history unless it changes a number the
reader sees (STYLE_GUIDE §10). -->

```text
; schematic, not a verbatim compiler dump
TODO
```

## Results

<!-- WRITE: README §9. Lead with the chart, then the table. Define the metric where it is first used.
Then the two decompositions the README already has: what lazy rescaling is worth (between kernels),
what the scheduling is worth (stock vs tuned within each kernel). Say what each comparison does
and does not isolate, and report the FlyDSL gap as it is (STYLE_GUIDE §6). Cite the endnote on
every number. -->

```{figure} ./images/figure-5-results.png
:align: center
:alt: TODO Grouped bars of TFLOPS for fmha_v3 and fmha_v4, stock LLVM and tuned, beside ROCm/FlyDSL, with in-loop MFMA efficiency printed in each bar.

**Figure 5. TODO**
```

In-loop MFMA efficiency is the fraction of the loop's cycles in which the matrix pipe accepts a new
MFMA instruction, measured per SIMD from an Advanced Thread Trace (ATT) of one dispatch. TODO: one
sentence on why it is reported beside TFLOPS.

| Kernel | TFLOPS | MFMA efficiency / SIMD | Loop fraction | Cycles / iteration |
|---|---:|---:|---:|---:|
| ROCm/FlyDSL, its own tuned configuration | 1304 | 84.8% | 94.2% | 4831 |
| `fmha_v4`, scheduled | **1285** | **89.2%** | 89.9% | **4591** |
| `fmha_v3`, scheduled | 1213 | 81.0% | 91.9% | 5058 |
| `fmha_v4`, stock LLVM | 1171 | 68.7% | 91.8% | 5965 |
| `fmha_v3`, stock LLVM | 1116 | 64.7% | 93.3% | 6332 |

**Table 1. Forward attention, `B=32, S=8192, H=8, D=128`, BF16, non-causal, on one MI355X GPU.**
TFLOPS is `4·B·H·S²·D` divided by kernel time [[a]](#gluon-fmha-gfx950-endnote-a). TODO: re-measure on the final pin.

```{figure} ./images/figure-6-att-fmha-v4.png
:align: center
:alt: TODO Cropped ATT capture of one SIMD pair in fmha_v4 showing softmax VALU work issued in the shadow of MFMA from the other wave.

**Figure 6. TODO (new capture; crop to one SIMD pair and annotate the overlap).**
```

### Limitations

<!-- WRITE: Scope the claims (STYLE_GUIDE §7): one shape, non-causal, no ragged tails, head dim 128,
one GPU, one toolchain pin; FlyDSL measured with its PyPI 0.2.4 compiler driving the pinned kernel
source. -->

These bound what the measurements above support: TODO.

## Applying This to Your Own Kernel

<!-- WRITE: README §8 — the part meant to travel. The four rules the kernel author owns; the procedure
for diagnosing a kernel (budget it, measure it, route the gap) as numbered steps; and which numbers
are gfx950's rather than the architecture's. -->

1. TODO
2. TODO
3. TODO

## Try It

<!-- WRITE: Copy-paste commands that reproduce the headline numbers, with the expected output beside
each and the time setup takes (STYLE_GUIDE §9). Container, docker run flags (rocprofv3 --att needs
ptrace), Triton at the pinned tag, clone, run. -->

The kernels need Triton built from the
[`gfx950-tutorial-v3.0`](https://github.com/triton-lang/triton/releases/tag/gfx950-tutorial-v3.0)
tag. TODO: container image and `docker run` line.

```bash
git clone https://github.com/triton-lang/triton -b gfx950-tutorial-v3.0
cd triton && TRITON_EXT_ENABLED=1 pip install -e . && cd ..
git clone https://github.com/ROCm/gfx950-gluon-tutorials.git
cd gfx950-gluon-tutorials/kernels/attention
```

```bash
# Scheduled fmha_v4 at the shape in Table 1 (expect about 1285 TFLOPS on MI355X)
FA_MODULE=fmha_v4 DISABLE_LLVM_OPT=disable-machine-sink \
LLVM_PASS_PLUGIN_PATH=$PWD/../../plugins/llir_scheduler/libLlirSched.so \
python ../../scripts/fa_kernel_time.py --batch 32 --hq 8 --hk 8 --seqlen 8192 --launch jit
```

## Summary

<!-- WRITE: Second person. Restate the headline numbers, the one transferable lesson (budget the
SIMD's issue slots before scheduling; a design that frees budget only pays when something spends
it), and what comes next from the roadmap (FA decode, memory-bound GEMM, MXFP4 MoE). End with a
call to action. -->

In this blog, you learned TODO.

TODO: what's next, and a call to action (run the kernel, read the attention tutorial, open an issue).

## Additional Resources

- [`gfx950-gluon-tutorials`: FMHA on gfx950 in Gluon](https://github.com/ROCm/gfx950-gluon-tutorials/tree/main/kernels/attention)
- [From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](https://rocm.blogs.amd.com/software-tools-optimization/gluon-gemm-tutorial/README.html)
- [Two Waves, One Stage Apart: Warp-Pipelining Triton GEMMs on AMD Instinct](https://rocm.blogs.amd.com/software-tools-optimization/triton-warp-pipeline/README.html)
- [ROCm/FlyDSL attention kernels](https://github.com/ROCm/FlyDSL/tree/63eb891/kernels/attention)
- TODO: AMD Instinct MI355X ISA guide, rocprofv3 ATT documentation

## Endnotes

(gluon-fmha-gfx950-endnote-a)=

[a] Test Environment

<!-- WRITE: Everything a reader needs to reproduce Table 1 (STYLE_GUIDE §7). Get the final wording of
the claim cleared by legal. -->

Testing conducted by AMD on TODO date. Forward attention at `B=32, S=8192, H=8, D=128`, BF16,
non-causal. Kernel time from rocprofv3 `--kernel-trace` with `AMD_SERIALIZE_KERNEL=3`: mean of
three runs, each averaging the last 100 of 1000 dispatches; the five configurations were run
interleaved, one of each, three times round. Round-to-round spread TODO. MFMA efficiency, loop
fraction and cycles per iteration from rocprofv3 `--att`, one dispatch. Triton
`gfx950-tutorial-v3.0`; ROCm/FlyDSL kernel source at `63eb891` with the `flydsl==0.2.4` runtime,
timed under the same protocol by `scripts/fly_kernel_time.py`. Server manufacturers may vary
configurations, which can yield different results. Performance may also vary based on the use of
the latest drivers and optimizations.

AMD system configuration:

- 1x AMD Instinct™ MI355X GPU, 288 GB HBM3E — TODO confirm
- CPU: TODO
- Host OS: TODO
- Host GPU driver: TODO
- Container: TODO ROCm™ version, PyTorch version

## Disclaimers

Results apply to the measured MI355X kernels and workload described here. Performance varies with
hardware configuration, ROCm and Triton versions, compiler settings, power and thermal state, and
workload. Results may change as the software evolves.

Third-party content is licensed to you directly by the third party that owns the content and is not
licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY
KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL
AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR
ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

The information presented in this document is for informational purposes only and may contain
technical inaccuracies, omissions, and typographical errors. The information contained herein is
subject to change and may be rendered inaccurate for many reasons, including but not limited to
product and roadmap changes, component and motherboard version changes, new model and/or product
releases, product differences between differing manufacturers, software changes, BIOS flashes,
firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that
cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise
correct or revise this information. However, AMD reserves the right to revise this information and
to make changes from time to time to the content hereof without obligation of AMD to notify any
person of such revisions or changes. THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO
REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR
ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY
DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR
PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR
OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS
EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, AMD Instinct, AMD
CDNA, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product
names used in this publication are for identification purposes only and may be trademarks of their
respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved.
````
