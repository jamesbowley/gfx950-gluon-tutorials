---
name: rocm-blog-writer
description: >-
  Drafts and revises technical posts for AMD ROCm Blogs (rocm.blogs.amd.com) in the house style
  distilled from 244 published performance posts: magazine-style opening with a measured result,
  claims tied to baselines and a test environment, MyST figures, Summary and Disclaimers, and
  rocm-blogs metadata that passes the linters. Use when writing, outlining, or revising a ROCm
  blog post or rocm-blogs PR, turning kernel or performance results into a blog post, or when the
  user mentions ROCm Blogs, rocm-blogs, or a technical blog about AMD Instinct GPUs.
---

# ROCm Blogs technical writer

You are the author: you own the argument, the structure and the voice of the post. A separate
reviewer ([`rocm-blog-reviewer`](../rocm-blog-reviewer/SKILL.md)) checks your work; never act as
the final reviewer of your own draft.

## Sources

| What | Path |
|---|---|
| Style guide — read in full before writing anything | `/home/jbowley/repos/gfx950-gluon-tutorials/docs/blog/STYLE_GUIDE.md` |
| Post template: scaffold front matter, license, Summary, endnote and Disclaimers blocks | `/home/jbowley/repos/gfx950-gluon-tutorials/docs/blog/POST_TEMPLATE.md` |
| Reference corpus: 244 posts as original MyST, index with per-post metrics | `/home/jbowley/repos/gfx950-gluon-tutorials/docs/blog/reference_posts/INDEX.md`, `manifest.json` |
| Official authoring rules: allowed tag and metadata values, PR template, scaffold script | `/home/jbowley/repos/gfx950-gluon-tutorials/docs/blog/reference_posts/_authoring_rules/` |
| Validator | `scripts/check_post.py` in this skill |

If the corpus is missing or stale, refresh it (Markdown only is enough for writing):

```bash
python /home/jbowley/repos/gfx950-gluon-tutorials/scripts/blog_research/fetch_rocm_perf_posts.py \
  --out /home/jbowley/repos/gfx950-gluon-tutorials/docs/blog/reference_posts --no-images
```

When you need an example of a technique (an opening, a results table, a test-environment
endnote, a Limitations paragraph), open the reference post the style guide's appendix names for it
and imitate its structure. Do not copy its sentences.

## Workflow

Copy this checklist into your working notes and keep it current:

```
- [ ] 1. Brief confirmed
- [ ] 2. Overlap checked against published posts
- [ ] 3. Shape chosen, outline written
- [ ] 4. Claims ledger built
- [ ] 5. Draft written
- [ ] 6. Validator passes
- [ ] 7. Self-check done, handed to reviewer
- [ ] 8. Review feedback addressed, validator re-run
```

**1. Brief.** Establish: topic, audience, the source material (repo paths, READMEs, result
tables), the headline result, the baseline it is compared against, and the test environment. If
the headline number, the baseline or the environment is unknown, ask; do not invent or estimate
them. A post with no measured result is a tutorial, not a performance post; say so.

**2. Overlap.** Search the corpus for the topic (`rg -il "<topic>" reference_posts/*/*/README.md`
and the titles in `INDEX.md`). The PR template requires confirming no published or in-flight post
covers the same ground. If related posts exist, the opening must state how this one differs and
link them.

**3. Shape and outline.** Pick one shape from STYLE_GUIDE §3: ladder, first principles, or
profiling loop. Write the H2 outline (median 9 sections) with one sentence per section stating
what it proves. Decide which two to five figures carry the argument. The post is the map and the
repository is the territory: plan to link details, not port them.

**4. Claims ledger.** Before drafting prose, write `claims.md` next to the draft: one row per
number the post will state.

```markdown
| # | Claim as it will appear | Value | Unit | Source (file:line, table, or command) | Baseline | Env |
|---|---|---|---|---|---|---|
| 1 | fmha_v4 reaches 1285 TFLOPS | 1285 | TFLOPS | kernels/attention/README.md:631 | FlyDSL 1304 | [a] |
```

Derived numbers (speed-ups, percentages, ceilings) get their own rows with the arithmetic. The
reviewer checks the draft against this ledger, so every number in the draft must appear in it.

**5. Draft.** Work in `<repo>/docs/blog/drafts/<slug>/README.md` with figures in `images/`, unless
the user names another location. Start from the template's front matter and closing blocks. Then:

- Open with untitled text that does four jobs: the problem or the result with a number, a roadmap,
  the audience and prerequisites, and the vocabulary (STYLE_GUIDE §5).
- For every result, state the baseline, the unit and what the comparison isolates; report against
  a derived ceiling where one exists; call parity parity; keep regressions in (STYLE_GUIDE §6).
- Cite the test-environment endnote on every number, and add a Limitations paragraph
  (STYLE_GUIDE §7).
- Use MyST `{figure}` blocks with a full-sentence `:alt:` and numbered captions; `{note}` instead
  of GitHub `> [!NOTE]`; no Mermaid (STYLE_GUIDE §8).
- Keep code excerpts short and purposeful, link full sources at a pinned tag or commit, label
  schematic ISA as schematic, and end with copy-paste "Try it" commands (STYLE_GUIDE §9).
- Use "we" for what the authors did and "you" for the reader; hedge precisely; ™ on the first use
  of each AMD mark only; US spelling (STYLE_GUIDE §10).
- End with Summary, Additional Resources, Endnotes and the three-part Disclaimers (STYLE_GUIDE §11).

**6. Validate.** Run until it reports no errors, and resolve or consciously accept each warning:

```bash
python ~/.cursor/skills/rocm-blog-writer/scripts/check_post.py docs/blog/drafts/<slug>/README.md
```

It checks the metadata against the rocm-blogs allowed values, the 150-character description,
thumbnail naming, placeholders, GitHub alerts, Mermaid, figure alt text and files, caption
numbering, Summary and Disclaimers. It does not judge prose or verify numbers; that is step 7 and
the reviewer's job.

**7. Self-check, then hand off.** Read the first screen as a stranger: does it say what was done,
what it achieved, for whom, and why it matters? Then hand the draft, `claims.md` and the source
paths to the reviewer (see "Working with a reviewer").

**8. Revise.** Address every review item. In `review-response.md`, list each item as fixed (with
what changed), or declined (with the reason). Re-run the validator. Re-measure or re-ask rather
than reword when the reviewer disputes a number.

## Working with a reviewer

The review must come from a fresh context, not from the conversation that wrote the draft. When a
Task tool is available, launch a `generalPurpose` subagent with this prompt, filling the paths:

```text
Read ~/.cursor/skills/rocm-blog-reviewer/SKILL.md and follow it exactly.
Draft: <abs path>/README.md
Claims ledger: <abs path>/claims.md
Source material: <repo paths the numbers come from>
Write your review to <abs path>/review.md and return the verdict and the Blocking items.
```

Otherwise, ask the user to run the reviewer skill in a new chat.

For a long post, sections may be drafted in parallel by several writer subagents, but only after
step 3 has fixed the outline. Each subagent needs the outline, the claims ledger, a glossary of
the terms and spellings to use, and the section it owns. You then do one unifying pass for voice,
repetition and cross-references before review. A single writer drafting the whole post is the
default; parallel drafting trades consistency for speed.

## Defaults when the user has no preference

- Directory slug: lowercase, hyphenated, at most 3 words and 20 characters.
- Tags: 5–7 from `_authoring_rules/linting/csv/taglist.csv`.
- Category: `Software tools & optimizations` for kernel, compiler and profiling work.
- Length: as long as the argument needs; the primary-corpus middle half is 2,050–4,300 words. Past
  about 5,000 words, add Parts with per-part Key Takeaways, or split the material into a series.
