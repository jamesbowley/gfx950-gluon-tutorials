# ROCm Blogs skills: install on a new machine

Two Cursor agent skills used to write and review the ROCm Blogs posts in `docs/blog/`:

- [`rocm-blog-writer`](rocm-blog-writer/SKILL.md): drafts and revises a post in the house style, with a
  validator, [`scripts/check_post.py`](rocm-blog-writer/scripts/check_post.py), for the metadata, figures,
  placeholders, Summary and Disclaimers.
- [`rocm-blog-reviewer`](rocm-blog-reviewer/SKILL.md): reviews a draft from a fresh context (fact-checks the
  numbers, tests the argument, checks figures and metadata).

These are copies of `~/.cursor/skills/rocm-blog-*` from the original machine (9 Dec 2026).

## Install

Symlink them into your personal skills, so they are available in every project and stay in step with
the repository:

```bash
REPO=/home/jbowley/repos/gfx950-gluon-tutorials      # where this repository is cloned
mkdir -p ~/.cursor/skills
for s in rocm-blog-writer rocm-blog-reviewer; do
  ln -sfn "$REPO/docs/blog/skills/$s" ~/.cursor/skills/$s
done
```

Or make them project skills, available only when this repository is open:

```bash
mkdir -p "$REPO/.cursor/skills"
for s in rocm-blog-writer rocm-blog-reviewer; do
  ln -sfn "../../docs/blog/skills/$s" "$REPO/.cursor/skills/$s"
done
```

Restart Cursor (or open a new chat) and check that the skills are listed.

**If the repository is not at `/home/jbowley/repos/gfx950-gluon-tutorials`:** the two `SKILL.md` files name
the style guide, template and reference posts by absolute path. Rewrite them once:

```bash
grep -rl /home/jbowley/repos/gfx950-gluon-tutorials "$REPO/docs/blog/skills" \
  | xargs sed -i "s#/home/jbowley/repos/gfx950-gluon-tutorials#$REPO#g"
```

The validator needs no change: it finds the allowed-value lists relative to its own location (through the
symlink too), or from `$ROCM_BLOG_RULES` if set. It needs PyYAML (`pip install pyyaml`). Check it with:

```bash
python3 ~/.cursor/skills/rocm-blog-writer/scripts/check_post.py \
  "$REPO/docs/blog/drafts/kernel-timing/draft-a/README.md"
```

## What the skills read from this repository

| Path | Tracked | Used for |
|---|---|---|
| `docs/blog/STYLE_GUIDE.md`, `docs/blog/POST_TEMPLATE.md` | yes | the house style and the post scaffold |
| `docs/blog/reference_posts/**/README.md`, `INDEX.md`, `manifest.json` | yes (Markdown only, about 7.5 MB) | examples to imitate, and the overlap check against published posts |
| `docs/blog/reference_posts/_authoring_rules/` | yes | the allowed metadata and tag values the validator checks against, and the PR template |
| The reference posts' images, videos and trace data | no (about 0.9 GB) | not needed by either skill |

If the images are ever wanted, regenerate the whole corpus with
[`scripts/blog_research/fetch_rocm_perf_posts.py`](../../../scripts/blog_research/fetch_rocm_perf_posts.py)
(add `--no-images` to refresh only the Markdown).
