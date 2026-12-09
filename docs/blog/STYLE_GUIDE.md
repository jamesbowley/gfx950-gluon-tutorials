# Writing a ROCm Blogs performance post

How the performance-optimization posts on [rocm.blogs.amd.com](https://rocm.blogs.amd.com/) are
written, measured against 244 of them, so that a post about this repository reads like the best of
them and clears review the first time. The companion skeleton is [`POST_TEMPLATE.md`](POST_TEMPLATE.md).

The evidence lives in [`reference_posts/`](reference_posts/INDEX.md): every post tagged
`Performance`, `Optimization`, `Profiling` or `System-Tuning` (or with a performance word in its
title), copied as the authors' original MyST Markdown from
[ROCm/rocm-blogs](https://github.com/ROCm/rocm-blogs), with per-post structure metrics in
[`manifest.json`](reference_posts/manifest.json). 88 of them are marked **primary**: kernel-level
posts about GEMM, attention, LDS, MFMA, scheduling and profiling. The images are not tracked in
git; regenerate everything with
[`scripts/blog_research/fetch_rocm_perf_posts.py`](../../scripts/blog_research/fetch_rocm_perf_posts.py).
The site publishes no view counts (its [statistics page](https://rocm.blogs.amd.com/blog_statistics.html)
only counts posts per author, tag and month), so "strong" below means strong on a close read, not
popular.

---

## 1. Where our post fits

This repository already has a ROCm Blogs post, and a reader of the next one may have read it.

| Post | Date | What it covers | What it means for us |
|---|---|---|---|
| [From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon](reference_posts/software-tools-optimization/gluon-gemm-tutorial/README.md) | May 2026 | The `a16w16` v0→v9 journey, BF8, MXFP4, "this post is the map" for this repo | Our predecessor. Its numbers (1489 TFLOPS, `gfx950-tutorial-v0.1`, ROCm 7.0) are stale against the repo (1600 TFLOPS, `gfx950-tutorial-v3.0`), and it promised "memory-bound GEMM, FlashAttention prefill and decode, and an MXFP4 MoE kernel" |
| [Two Waves, One Stage Apart: Warp-Pipelining Triton GEMMs on AMD Instinct](reference_posts/software-tools-optimization/triton-warp-pipeline/README.md) | Oct 2026 | `warp_pipeline_stage`, 8-wave GEMM on MI300X/MI350/MI450; runs this repo's `inter_wave` kernels | Already explains warp-pipelining. Link to it instead of re-deriving the ping-pong |
| [A Deep Dive into LDS Optimizations on AMD Instinct MI450 GPUs](reference_posts/software-tools-optimization/mi450-lds-optimization/README.md) | Aug 2026 | `ds_load_tr`, partition conflicts, Gluon layouts, MI450 | MI450-specific; our LDS story is gfx950 |
| [Attention Decode on AMD MI450 GPUs: A Gluon Kernel Optimization Guide](reference_posts/software-tools-optimization/gluon-attention-decode-mi450/README.md) | Jul 2026 | Memory-bound decode attention, MI450 | Different regime (bandwidth-bound) and target from our compute-bound prefill FMHA |
| [Occupancy Math on the AMD MI355X GPU (CDNA4)](reference_posts/software-tools-optimization/occupancy-math-mi355x/README.md) | Jul 2026 | Occupancy, Little's Law, MI355X; includes a Gluon port | Link for "why fewer waves can be faster" |
| [Implementing a High-Performance Custom Diffusion Attention Kernel with FlyDSL](reference_posts/software-tools-optimization/flydsl-customized-attention/README.md) | Sep 2026 | FlyDSL attention, checklist style, no measurements | FlyDSL is our attention baseline; this post gives no number to contradict |

The PR template asks authors to confirm they "Reviewed recently published blog posts and existing
Pull Requests to confirm there are no published or in-flight posts on this same topic". The
uncovered ground this repo can claim is **compute-bound FlashAttention forward on gfx950 —
MFMA ↔ VALU co-execution** ([`kernels/attention/`](../../kernels/attention/README.md)): the
first promised follow-up, with a measured result against ROCm/FlyDSL and a design question the
GEMM posts do not answer ("where does the third one go?"). The template is written for that post;
§3 says how to adapt it for a GEMM refresh instead.

State the relationship in the first screen, as `cdna4-gemm-kernels`, `4wave-fp8gemm` and
`mi450-asm-fp4-gemm-opt` all do — the last one:

> "It follows the earlier posts on [Gluon GEMM kernels][blog-gluon-gemm] and on [decode attention
> on MI450 series GPUs][blog-gluon-decode], and goes one level lower"

---

## 2. The corpus at a glance

Medians over the 88 primary posts ([`INDEX.md`](reference_posts/INDEX.md) has the quartiles):

| | median | middle half |
|---|---:|---:|
| words (excluding code) | 2,870 | 2,050 – 4,300 |
| H2 sections | 9 | 7 – 11 |
| figures | 4 | 2 – 8 |
| tables | 2 | 1 – 7 |
| code blocks | 6 | 2 – 12 |
| links | 10 | 5 – 17 |

| convention | share of primary posts |
|---|---:|
| a `## Summary` (or Conclusion) section | 97% |
| a `## Disclaimers` section | 93% |
| links to GitHub | 92% |
| "In this blog/post" in the body | 80% |
| a speed-up stated as `N×` | 71% |
| ™ on AMD marks (`AMD Instinct™` in 60%) | 69% |
| additional resources / references | 68% |
| a written test environment or system configuration | 42% |
| a `you will learn` roadmap | 25% |
| MyST admonitions (`{note}`, `{tip}`) | 13% |
| GitHub alerts (`> [!NOTE]`) or Mermaid diagrams | **0%** |

The full AMD disclaimer became the norm in 2026: 101 of 147 posts in 2026 carry it, against 3 of
93 in 2024–25. Longer is fine when it is earned: the strongest kernel posts run 4,000–9,000 words,
but only with scaffolding (parts, a roadmap, per-part takeaways). The one-idea post
[`lds-bank-conflict`](reference_posts/software-tools-optimization/lds-bank-conflict/README.md) is
about 1,300 words and works as a format, but it fails on content because it measures nothing.

---

## 3. Choose a shape before writing

Three narrative shapes cover nearly every strong kernel post. Pick one; mixing them is where long
posts lose readers.

**The ladder (worklog).** Baseline → name the bottleneck → fix → measure → repeat, ending at a
production baseline. The model is
[`hipkittens-gemm-ladder`](reference_posts/software-tools-optimization/hipkittens-gemm-ladder/README.md):
every rung repeats the same block (`- **Performance:** 48% faster than Level 1.`, mechanism,
`**Why it helps:**`, a schedule diagram, the APIs, pseudocode, a thread trace), and the summary
chart of all rungs comes *before* the first rung. Our
[GEMM post](reference_posts/software-tools-optimization/gluon-gemm-tutorial/README.md) is a
compressed ladder ("Act I … Act IV"). Use it for a GEMM refresh.

**First principles.** Derive the constraint from the hardware, state the rules, then show the
kernel obeying them, with one measurement at the end. Models:
[`mi450-asm-fp4-gemm-opt`](reference_posts/software-tools-optimization/mi450-asm-fp4-gemm-opt/README.md)
("The Problem: Supply, Not Compute" → "Three Guidelines" → the kernel → "Measured Performance"),
[`occupancy-math-mi355x`](reference_posts/software-tools-optimization/occupancy-math-mi355x/README.md)
(three Parts), and
[`triton-warp-pipeline`](reference_posts/software-tools-optimization/triton-warp-pipeline/README.md).
This is the natural shape for the attention post, whose README is already built as issue rules →
cycle budget → loop design → `fmha_v3` → `fmha_v4` → results.

**The profiling loop (detective story).** Measure, locate, explain, fix, re-profile, name the next
limit. Model:
[`gfx942-moe-mxfp4`](reference_posts/artificial-intelligence/gfx942-moe-mxfp4/README.md), which
announces its funnel up front ("rocprofv3 in three layers, each narrower than the last"), defines
each counter ratio and the question it answers before showing values, and rules out the
alternatives in writing:

> "If waiting on memory had been the limit, removing VALU work could not have moved the kernel time
> this much."

Whichever shape: **the blog post is the map, the repository is the territory.** The GEMM post said
so in as many words. Do not port a 789-line README; carry the argument, the two or three figures
that prove it, the result, and links into the repo for every detail.

---

## 4. Front matter and metadata

Every field below is checked by the repo's linters
([`check-metadata.py`](reference_posts/_authoring_rules/linting/check-metadata.py),
[`check-tags.py`](reference_posts/_authoring_rules/linting/check-tags.py)). The official
scaffold is generated by
[`create_blog_post.py`](reference_posts/_authoring_rules/scripts/create_blog_post.py) from the
[blog-creation issue form](reference_posts/_authoring_rules/.github/ISSUE_TEMPLATE/blog-create.yml);
[`POST_TEMPLATE.md`](POST_TEMPLATE.md) reproduces it, filled in for us.

- **Required top-level fields:** `blogpost: true`, `blog_title`, `date`, `author`, `thumbnail`,
  `tags`, `category`, `target_audience`, `key_value_propositions`, `language`.
- **Required `myst.html_meta` fields:** `author`, `description lang=en`, `keywords`, `vertical`,
  `amd_category`, `amd_asset_type`, `amd_technical_blog_type`, `amd_blog_hardware_platforms`,
  `amd_blog_development_tools`, `amd_blog_applications`, `amd_blog_topic_categories`,
  `amd_blog_authors`, plus `"property=og:locale": "en_US"` by convention.
- **Allowed values** are in [`linting/csv/`](reference_posts/_authoring_rules/linting/csv/). For a
  Gluon kernel post the recent Gluon posts use: category `Software tools & optimizations`;
  `amd_technical_blog_type` `Tools, Features, and Optimizations`; hardware `Instinct GPUs`;
  tools `ROCm Software, Open-Source Tools`; applications `AI Inference, AI Training`; topic
  `Software & Ecosystem` (one value only); vertical `Developers, AI` or `HPC`.
- **Tags** come from [`taglist.csv`](reference_posts/_authoring_rules/linting/csv/taglist.csv).
  It now includes `Triton`, `Gluon` and `LDS` alongside `Performance`, `Optimization`,
  `Profiling`, `Compiler`, `Linear Algebra`, `Hardware`, `AI/ML`. Median tag count is 4; pick
  5–7 that a reader would filter by, not every tag that applies.
- **Description** (`description lang=en`): at most **150 characters** — the site cuts the rest,
  and 13% of posts overrun. It is the summary on the portal's front page. 39% of primary posts
  start with "Learn how"; the best name the technique, the hardware and the payoff:
  "Learn how to keep AMD Instinct MI455X matrix cores fed in FP4 GEMM with the right tile, the
  Tensor Data Mover, pre-shuffled operands and pipelining." (148 characters). Avoid "In this
  blog, we share…" (7%), which spends the budget on nothing.
- **Thumbnail:** a file name only, no path (`images/` is rejected); descriptive and unique across
  the whole site (`thumbnail.png`, `image1.png`, and any name of ten or fewer plain letters are
  rejected). The
  convention is `<slug>-thumbnail.png` or `<slug>-cover.png` in the post's `images/` folder. Keep
  it small: several reference thumbnails are 3 MB.
- **Directory name:** lowercase, hyphenated, at most 3 words and **20 characters** (the form
  truncates beyond that). For example `gluon-fmha-gfx950`.
- **Date:** the scaffold writes `"DD Mon YYYY"`, quoted.
- Keep the MIT license comment the scaffold puts after the front matter; nearly all recent posts
  have it.
- The issue form also wants keywords: make them specific (`fmha_v4`, `ds_read`,
  `warp_pipeline_stage`, `v_mfma_…`, `gfx950`, `MI355X`), as
  [`mi450-lds-optimization`](reference_posts/software-tools-optimization/mi450-lds-optimization/README.md) does.

---

## 5. Title and opening

**Title.** Median 68 characters; 46% use a colon. Two patterns dominate kernel posts:

- *Hook: descriptive subtitle* — "Two Waves, One Stage Apart: Warp-Pipelining Triton GEMMs on AMD
  Instinct", "Feeding the Matrix Cores: Assembly FP4 GEMM Kernel Design on AMD Instinct™ MI455X
  GPUs", "From Naive to Near-Peak: Building High-Performance GEMM Kernels with Gluon".
- *Technique on platform* — "FP8 GEMM Optimization on AMD CDNA™4 Architecture", "Bringing MXFP4
  MoE to AMD Instinct MI300 Series GPUs with FlyDSL".

The issue form asks for a title that is "concise, accessible, and informal as possible". 36% of
primary titles name the GPU.

**No "Introduction" heading.** The scaffold is explicit: "ROCm Blogs follow a consistent magazine
article approach where there is no explicit introduction per se, but rather each blog starts with
a brief, wide-scoped introductory text, without a section title, before moving into the blog's
first section." It should "briefly describe for the reader how they will benefit from the blog".

**The first screen has four jobs**, and the best posts do all four in three or four paragraphs:

1. **The problem or the result, with a number.** Problem-first:
   > "The AMD Instinct™ MI455X GPU raises peak 4-bit matrix throughput four times over the MI355X,
   > while HBM bandwidth rises about three times […]. A GEMM kernel that was balanced on the
   > previous generation is therefore supply-limited on this one: each byte loaded has to feed
   > more math than before."
   ([`mi450-asm-fp4-gemm-opt`](reference_posts/software-tools-optimization/mi450-asm-fp4-gemm-opt/README.md))

   Result-first, which is how our GEMM post opened:
   > "On a single MI355, our most-optimized FP16 GEMM kernel runs at **99% MFMA efficiency** — the
   > matrix engine sits idle for a handful of cycles per loop. Getting there took ten versions, a
   > regression along the way, and a profiler open for the whole time."

   Hook-then-overturn:
   > "It's the number everyone quotes and the dial everyone reaches for — and, in our experience,
   > the metric people understand least. Most treat it as an opaque percentage the profiler hands
   > back. It isn't."
   ([`occupancy-math-mi355x`](reference_posts/software-tools-optimization/occupancy-math-mi355x/README.md))
2. **A roadmap.** One sentence or a short list, ideally with anchor links: "In this blog, you will
   learn how stage annotations and barriers keep two wave groups one stage apart, how to place
   waits around their shared-memory dependencies, and how the schedule adapts to MI300X, MI350,
   and MI450." ([`triton-warp-pipeline`](reference_posts/software-tools-optimization/triton-warp-pipeline/README.md))
3. **Who it is for and what to read first.** "It is for **kernel developers, ML compiler
   engineers, and performance specialists** who want to see how a near-peak kernel is constructed
   step by step" (GEMM post).
4. **Terms.** One short paragraph that fixes vocabulary for readers coming from CUDA or Triton:
   > "Triton uses *warp* in its API. AMD executes wavefronts, called *waves* below. Local Data Share
   > (LDS) is workgroup-shared memory, while vector general-purpose registers (VGPRs) hold
   > per-lane values."
   ([`triton-warp-pipeline`](reference_posts/software-tools-optimization/triton-warp-pipeline/README.md))
   `occupancy-math-mi355x` goes further with a CUDA "Rosetta Stone" table.

A visible TL;DR box is uncommon (14% have a "Key Takeaways" heading); the stronger pattern is to
make the opening paragraph *be* the TL;DR, then put Key Takeaways at the end of each Part.

---

## 6. Presenting results

This is where kernel posts win or lose credibility.

- **Name the baseline and say why it is fair.** A production library (hipBLASLt for GEMM), an
  independent implementation (ROCm/FlyDSL for our attention kernels), or the previous generation.
  Time it under the same protocol; our `scripts/fly_kernel_time.py` exists for exactly this, and
  saying so is worth a sentence.
- **Put the headline in a table, not only a chart.** `4wave-fp8gemm` shows only a line chart and
  states no number; reviewers and readers notice. Good tables carry the absolute number, the
  efficiency, and the comparison: `| Kernel | TFLOPS | MFMA eff / SIMD | in loop | cyc/iter |`
  (our attention README) or `| Data type | hipBLASLt | Warp-pipelined Triton | Relative latency |`
  (`triton-warp-pipeline`, Table 1).
- **Report against a ceiling.** The most persuasive numbers are fractions of something derived:
  99% MFMA efficiency, 255.4 of 256 B/cycle
  ([`mi450-lds-optimization`](reference_posts/software-tools-optimization/mi450-lds-optimization/README.md)),
  "its ceiling is 2048/2240 = **91.4%** and it reaches 81.0%" (our attention README). Compute the
  ideal *before* showing the measurement. Label models as models ("this 1000 cycles is an
  empirical number to help us reason about the pipeline", `gluon-attention-decode-mi450`).
- **Define the metric where you first use it.** `triton-warp-pipeline` defines in-loop, per-SIMD
  matrix efficiency as "the ideal cycles needed to issue the observed matrix work, divided by the
  elapsed cycles in the measured issue region", and says what it does not measure. Our GEMM post
  did the same and explained why it is "clock-independent and reproducible across runs in a way
  raw TFLOPS isn't".
- **Say what the comparison isolates.** "This comparison measures two optimized implementations
  with different wave counts, layouts, and compiler settings. It does not measure the effect of
  changing only warp-pipelining." (`triton-warp-pipeline`). Our attention README already separates
  "what lazy rescaling is worth" from "what the scheduling is worth"; keep that structure.
- **Call parity parity, and report regressions.** "We interpret that small difference as parity."
  "No measurable change for this benchmark shape." (`hipkittens-gemm-ladder`). The v6 spill
  regression was the most memorable part of our GEMM post. Being 1.4% behind FlyDSL, with the
  reason, is more credible than rounding it away.
- **Use one unit per claim, everywhere.** The MLPerf deep dive states one gain as "~1.19x" in
  the text, "roughly 16%" later, and "+19%" on its slide. Pick TFLOPS or TFLOP/s (never "TFLOPS/s"),
  speed-up as `×` or percent, and use it in text, tables and figures alike.
- **Read cycles together with clocks.** "Power and thermal conditions can lower the sustained
  clock enough to offset a cycle advantage." (`triton-warp-pipeline`). This repo's protocol
  (rotating buffers, last 100 of 1000 dispatches, interleaved runs) is stricter than most posts'
  and should be stated, not just used.

---

## 7. Test environment, methodology and performance claims

The PR template makes this blocking: **"If the blog contains ANY performance benchmarks,
comparisons, or claims, you MUST obtain legal clearance before publication."** Any claim must be
"Backed up with measurements and a % improvement, with the required legal claim/footnote." Start
legal review early; it is on the critical path.

What a complete environment record contains, assembled from the best examples:

- **Date** — "testing conducted by AMD on October 30, 2026"
  ([`gfx942-moe-mxfp4`](reference_posts/artificial-intelligence/gfx942-moe-mxfp4/README.md) endnote).
- **Hardware and host** — GPU model and memory, CPU, OS, driver. `occupancy-math-mi355x` lists the
  server model, CPUs, NUMA settings, memory and BIOS in a `{note}`; `gfx942-moe-mxfp4` uses a
  short bullet list ("1x AMD Instinct™ MI300X, 192 GB HBM3 per GPU / Host OS / Host GPU driver /
  Container").
- **Software pins** — ROCm version, container image, and for us the Triton tag
  (`gfx950-tutorial-v3.0`) and the baseline's commit (FlyDSL `63eb891`). Most kernel posts omit
  the compiler commit; we should not.
- **Protocol** — how time was measured (rocprofv3 `--kernel-trace`, `AMD_SERIALIZE_KERNEL=3`),
  warm-up, how many dispatches were averaged, rotating buffers or cache state, the FLOP formula
  (`4·B·H·S²·D` for non-causal FMHA forward, `2·M·N·K` for GEMM), where efficiency came from
  (one ATT dispatch), and the run-to-run spread.
- **The variance sentence** — "Server manufacturers may vary configurations, which can yield
  different results. Performance may also vary based on the use of the latest drivers and
  optimizations."

Where it goes: either a lettered endnote cited on every number (`[[a]](#…-endnote-a)`, as
`gfx942-moe-mxfp4` and `mi450-asm-fp4-gemm-opt` do), or a `{note}` box beside the results table
(`occupancy-math-mi355x`, `4wave-fp8gemm`). Endnotes scale better when several tables share one
setup.

Close with an explicit **Limitations** paragraph when the scope is narrow — one shape, non-causal
only, one GPU. `gfx942-moe-mxfp4` opens its with "These bound what the measurements above
support:".

---

## 8. Figures

- **Syntax.** Use the MyST figure directive; it is what 45% of primary posts and all the Gluon posts
  use:

  ````markdown
  ```{figure} ./images/figure-1-three-competitors.svg
  :align: center
  :alt: A full sentence describing what the figure shows and what to notice in it.

  **Figure 1. Short caption stating the point of the figure.**
  ```
  ````

  Pick one caption style and keep it: bold `**Figure N. …**` (`triton-warp-pipeline`) or plain
  `Figure N: …` (most others). Number tables the same way.
- **Alt text** is on the PR checklist ("All images/diagrams are properly attributed and have alt
  text"). Write a sentence a screen-reader user could follow, as `triton-warp-pipeline` and
  `mi450-lds-optimization` do. Do not copy one alt text across figures (`lds-bank-conflict` uses
  "Scaling performance" five times) or leave a placeholder (`cdna4-gemm-kernels`: "…lane-to-bank
  map placeholder").
- **SVG is fine** and keeps diagrams sharp; `triton-warp-pipeline` uses ten. Name files
  `figure-N-slug.svg` and keep them in `images/`.
- **No Mermaid and no GitHub alerts.** Neither appears in any of the 244 posts. This repo's READMEs
  use `> [!NOTE]` and `> [!TIP]`; convert them to `{note}` / `{tip}` admonitions. Render diagrams
  as images.
- **Charts.** Bar charts for a ladder of versions, not a line across categories
  (`cdna4-gemm-kernels`' final chart joins categorical stages with a smoothed line and mixes
  problem sizes). Start value axes at zero (`4wave-fp8gemm` starts at 2400 TFLOPS and exaggerates a
  3–7% gap). Label values on the bars, mark the baseline or the ceiling with a reference line, and
  show the summary chart early. The polished style in `mi450-asm-fp4-gemm-opt` and
  `mi450-lds-optimization` puts a bold title, a one-line subtitle and a one-line takeaway inside
  the image, with one colour per meaning held across every figure.
- **Diagrams must agree with the prose.** `occupancy-math-mi355x`'s worked-example figure shows 96
  VGPRs and 62.5% while its text says 128 VGPRs and 50%. Generate figures from the same numbers as
  the tables, as this repo's `scripts/plot_*.py` already do.
- **Thread traces** are the most convincing evidence in a kernel post. Crop to the region that
  matters, enlarge one SIMD pair, and annotate the feature you want seen (`triton-warp-pipeline`
  Figure 5 brackets one preparation stage overlapping MFMA). Explain colours in the caption, not
  only in the prose.
- Leave out images the text does not use; the MLPerf deep dive ships 14 unreferenced images.

---

## 9. Code, ISA and commands

- **Short, purposeful excerpts.** Median 6 code blocks, typically 5–40 lines. Show the
  lines that carry the idea (a `warp_pipeline_stage` block, the `gl.map_elementwise` skip) and
  link the full kernel at a pinned tag or commit. Say what was omitted: "Prologue, buffer
  indexing, and address updates are omitted" (`triton-warp-pipeline`).
- **Explain before and after.** Introduce what to look for, show the code, then read it back.
  `matrix-cores-cdna` follows each listing with "Please note…" gotchas.
- **ISA as evidence.** Use ` ```text ` for assembly and label schematics as schematics:
  `; schematic GFX9 boundary, not a verbatim compiler dump`. Instruction counts make strong
  before/after tables (our attention README's 42 → 0 LDS waits per loop body is one).
  `gfx942-moe-mxfp4` interleaves source lines as comments with annotated instructions, then
  totals them: "That is 38 VALU instructions for two weights".
- **A "Try it" section with copy-paste commands.** Container image, `docker run` flags (including
  the ptrace permissions `rocprofv3 --att` needs), the Triton build at the pinned tag, the clone,
  and one command per headline number. Our GEMM post's "Try the Tutorial" section is a good model;
  add the expected output next to each command, and the time setup takes.
- Tag fences with a real language (`bash`, `python`, `text`); `scheduling_VMEM_loads_gfx942`
  fences pseudo-assembly as `python`.

---

## 10. Voice, tone and naming

- **Person.** "We" for what the authors did and measured; "you" for what the reader will learn and
  do. The scaffold asks for an "actionable, hands-on, conversational approach", "active voice", and
  call-to-action text ("Try implementing this yourself"), and the PR checklist asks for alignment
  with the [Diátaxis](https://diataxis.fr/) framework; a kernel deep dive is an *explanation*
  wrapped around a *how-to*.
- **Hedge precisely, not vaguely.** Strong: "The long yellow intervals are consistent with publish
  and reuse synchronization, although the color alone does not identify a specific barrier."
  (`hipkittens-gemm-ladder`). "That is a capacity limit, not a claim that 4 × 4 is the best shape
  for every problem size." (`mi450-asm-fp4-gemm-opt`). Weak: "The resulting implementation
  performed well." (`flydsl-customized-attention`).
- **State each mechanism as one sentence a reader can carry away**, then explain it:
  "A **partition conflict** occurs when warps from **different SIMD pairs** issue LDS accesses to
  the **same physical LDS partition** in the **same cycle**." (`mi450-lds-optimization`). Our
  attention README's "Where does the third one go?" is this kind of line.
- **Avoid promotional language.** "establishing the MI355X as a credible platform for the training
  jobs that matter most" reads as marketing next to measured kernel work. Our GEMM post's last line
  ("The next time someone tells you AMD GPUs need vendor secrets to hit peak…") is the outer limit.
- **Trademarks.** ™ on the first mention of each mark, plain afterwards: "AMD Instinct™ MI355X
  GPU", "AMD CDNA™ 4 architecture", "AMD ROCm™ software". Do not mark every occurrence
  (`matrix-cores-cdna` has 41 ™ signs). List every AMD mark used in the trademark sentence of the
  disclaimer.
- **Hardware names.** `MI355X` for the GPU, `gfx950` for the target, `CDNA 4` / `CDNA4` for the
  architecture; pick one spelling of CDNA 4 and keep it. US spelling ("favourable" appears in one
  reference post and stands out).
- **Repo shorthand does not travel.** The tutorial READMEs use `§` cross-references, internal names
  (`llirSched`, `amdgcnas`, `v2.3` pins) and dense one-paragraph arguments. In the post, introduce
  each tool once in plain words ("a Triton-level pass that interleaves MFMA with memory operations
  according to the hardware throughput model", as the GEMM post did), and drop pin history unless it
  changes a number the reader sees.

---

## 11. Ending

- **`## Summary` is required** (97% have it) and is where readers who skimmed land. The scaffold:
  "Please provide a brief summary of your blog, reiterating the main takeaways and deliverables, as
  well as what the reader learned from it." The common form is second person: "In this blog, you
  learned how warp-pipelining makes relative wave progress part of the kernel's schedule." Restate
  the headline numbers, the one transferable lesson, and what comes next.
- **A call to action** — run the kernel, read a specific doc, open an issue. "Ready to put this to
  work? Grab a kernel you already suspect is underperforming…" (`pc-sampling-rocprofiler`).
- **Additional Resources** (68%): the repo, the companion posts, the ISA guide, the profiler docs.
- **Acknowledgements** when others contributed (optional; `hipkittens-gemm-ladder` names people and
  teams).
- **`## Disclaimers`**, in three parts, as `triton-warp-pipeline` has them:
  1. a measurement-specific paragraph ("Results apply to the measured … kernels and workloads
     described here. Performance varies with hardware configuration, ROCm and Triton versions,
     compiler settings, power and thermal state, and workload.");
  2. the third-party content paragraph (the post links GitHub, FlyDSL and upstream Triton);
  3. the full AMD disclaimer from the scaffold, with the trademark sentence listing every mark used
     (Instinct, ROCm, CDNA, …) and the copyright year. Our GEMM post had only the first two; the
     2026 norm includes the third.

---

## 12. Pre-submission checklist

From the PR template, the linters and the anti-patterns above.

**Metadata**
- [ ] All required front-matter and `html_meta` fields present; values from `linting/csv/`
- [ ] Description ≤ 150 characters, names technique, hardware and payoff
- [ ] Tags from the approved list; 5–7, not everything
- [ ] Thumbnail: file name only, descriptive, unique, small, in `images/`
- [ ] Directory name ≤ 20 characters, ≤ 3 hyphenated words

**Content**
- [ ] Opening states the problem or result with a number, a roadmap, the audience and the terms
- [ ] Relationship to the earlier Gluon posts stated and linked
- [ ] Every number has a baseline, a unit used consistently, and a pointer to the test environment
- [ ] Each comparison says what it does and does not isolate; parity and regressions reported
- [ ] Limitations stated (shapes, causal or not, single GPU)
- [ ] Code excerpts tested; full sources linked at a pinned tag; commands copy-paste and produce
      the quoted numbers

**Figures**
- [ ] MyST `{figure}` with `:align:`, a descriptive `:alt:` and a numbered caption
- [ ] Figures generated from the same numbers as the tables; axes from zero; values labelled
- [ ] No Mermaid, no GitHub `> [!NOTE]` alerts, no unused images

**Review and legal**
- [ ] Performance claims cleared by legal, with the required footnote
- [ ] License check for code, images and third-party content
- [ ] Trademark ™ on first use; trademark sentence lists every AMD mark used
- [ ] Full Disclaimers section
- [ ] Technical and editorial review; markdownlint and spellcheck pass (MD013 line length is off;
      wrap math in `<!-- spellcheck-disable -->` / `<!-- spellcheck-enable -->` as
      `cdna4-gemm-kernels` does)

---

## Appendix: reference posts worth reading in full

| Post | Read it for |
|---|---|
| [`gluon-gemm-tutorial`](reference_posts/software-tools-optimization/gluon-gemm-tutorial/README.md) | Our predecessor: result-first opening, "map vs territory", Try-it section |
| [`triton-warp-pipeline`](reference_posts/software-tools-optimization/triton-warp-pipeline/README.md) | Defining terms and metrics, honest comparisons, SVG figures, three-part disclaimer |
| [`gfx942-moe-mxfp4`](reference_posts/artificial-intelligence/gfx942-moe-mxfp4/README.md) | Profiling funnel, ruling out alternatives, endnote test environment, Limitations |
| [`mi450-asm-fp4-gemm-opt`](reference_posts/software-tools-optimization/mi450-asm-fp4-gemm-opt/README.md) | First-principles argument, self-contained figures, precise hedging |
| [`occupancy-math-mi355x`](reference_posts/software-tools-optimization/occupancy-math-mi355x/README.md) | Teaching hardware from scratch, CUDA mapping, `{note}` methodology and system boxes |
| [`hipkittens-gemm-ladder`](reference_posts/software-tools-optimization/hipkittens-gemm-ladder/README.md) | A ladder with a fixed per-step template and a trace per step |
| [`mi450-lds-optimization`](reference_posts/software-tools-optimization/mi450-lds-optimization/README.md) | Parts with per-part Key Takeaways, consistent colour semantics, microbenchmark against a ceiling |
| [`pc-sampling-rocprofiler`](reference_posts/software-tools-optimization/pc-sampling-rocprofiler/README.md) | Cross-checking one measurement with an independent one; scoped claims in Key Takeaways |
| [`scheduling_VMEM_loads_gfx942`](reference_posts/software-tools-optimization/scheduling_VMEM_loads_gfx942/README.md) | One-variable experiments; a reproducer per figure |
