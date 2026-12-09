#!/usr/bin/env python3
"""
Mechanical checks for a ROCm Blogs post (blogs/<category>/<slug>/README.md).

Covers what the rocm-blogs linters enforce (front matter, allowed values,
thumbnail naming) plus house-style rules that reviewers otherwise catch by hand
(no GitHub alerts or Mermaid, figure alt text, Summary and Disclaimers, leftover
placeholders). It does not judge prose or verify numbers.

    python check_post.py path/to/README.md
    python check_post.py path/to/README.md --rules /path/to/linting/csv

Exit status is 1 if any ERROR is reported. Requires pyyaml.
"""

import argparse
import os
import re
import sys

import yaml

def _default_rules():
    """The allowed-value CSVs: $ROCM_BLOG_RULES, else relative to this script when it lives in the repository
    (docs/blog/skills/rocm-blog-writer/scripts, also through a symlink), else the original machine's path."""
    rel = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                       "../../../reference_posts/_authoring_rules/linting/csv")
    for c in (os.environ.get("ROCM_BLOG_RULES"), rel,
              "/home/jbowley/repos/gfx950-gluon-tutorials/docs/blog/reference_posts/_authoring_rules/linting/csv"):
        if c and os.path.isdir(c):
            return os.path.normpath(c)
    return os.path.normpath(rel)


DEFAULT_RULES = _default_rules()

REQUIRED = [
    "blog_title",
    "thumbnail",
    "date",
    "author",
    "tags",
    "category",
    "language",
    "target_audience",
    "key_value_propositions",
]
REQUIRED_META = [
    "description lang=en",
    "amd_category",
    "amd_asset_type",
    "amd_blog_topic_categories",
    "amd_technical_blog_type",
    "amd_blog_hardware_platforms",
    "amd_blog_development_tools",
    "amd_blog_applications",
]
# Written by the official scaffold but not enforced by the linters.
SCAFFOLD_META = ["author", "keywords", "amd_blog_authors", "vertical"]
# (field, csv file, in html_meta). Like rocm-blogs' check-tags.py, every field is comma-split.
ALLOWED = [
    ("tags", "taglist.csv", False),
    ("category", "category.csv", False),
    ("amd_technical_blog_type", "amd_technical_blog_type.csv", True),
    ("amd_blog_hardware_platforms", "amd_blog_hardware_platforms.csv", True),
    ("amd_blog_development_tools", "amd_blog_development_tools.csv", True),
    ("amd_blog_applications", "amd_blog_applications.csv", True),
    ("amd_blog_topic_categories", "amd_blog_topic_categories.csv", True),
]
# Values that themselves contain commas, so a naive split would break them.
COMMA_VALUES = [
    "Design, Simulation & Modeling",
    "Virtex, Kintex & Artix FPGAs",
    "Tools, Features, and Optimizations",
]
GENERIC_THUMB = re.compile(r"^(thumbnail|thumb\d*|image\d*|img\d*|pic\d*|\d+|[a-z]{,10})$")
PLACEHOLDER = re.compile(r"\bTODO\b|<!--\s*WRITE\b|\bTBD\b|lorem ipsum", re.IGNORECASE)


class Report:
    def __init__(self, path):
        self.path = path
        self.items = []

    def add(self, level, line, msg):
        self.items.append((level, line, msg))

    def error(self, line, msg):
        self.add("ERROR", line, msg)

    def warn(self, line, msg):
        self.add("WARN", line, msg)

    def info(self, msg):
        self.add("INFO", 0, msg)

    def print(self):
        order = {"ERROR": 0, "WARN": 1, "INFO": 2}
        for level, line, msg in sorted(self.items, key=lambda i: (order[i[0]], i[1])):
            loc = f"{self.path}:{line}" if line else self.path
            print(f"{loc}: {level}: {msg}")
        n_err = sum(1 for i in self.items if i[0] == "ERROR")
        n_warn = sum(1 for i in self.items if i[0] == "WARN")
        print(f"\n{n_err} error(s), {n_warn} warning(s)")
        return n_err


def load_allowed(rules_dir, csv_name):
    path = os.path.join(rules_dir, csv_name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return set(re.findall(r"'([^']+)'", f.read()))


def split_values(value):
    if isinstance(value, list):
        return [str(v).strip() for v in value]
    text = str(value or "")
    found = [v for v in COMMA_VALUES if v in text]
    for v in found:
        text = text.replace(v, "")
    return found + [v.strip().strip("\"'") for v in text.split(",") if v.strip().strip("\"'")]


def line_of(lines, pattern, start=0):
    rx = re.compile(pattern)
    for i in range(start, len(lines)):
        if rx.search(lines[i]):
            return i + 1
    return 0


def check_front_matter(text, rep, rules_dir):
    m = re.match(r"\s*---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    if not m:
        rep.error(1, "no YAML front matter at the top of the file")
        return {}, {}, 0
    fm_end = text[: m.end()].count("\n")
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as e:
        rep.error(1, f"front matter is not valid YAML: {e}")
        return {}, {}, fm_end
    html = (
        ((meta.get("myst") or {}).get("html_meta") or {})
        if isinstance(meta.get("myst"), dict)
        else {}
    )

    if str(meta.get("blogpost")).lower() != "true":
        rep.error(1, "`blogpost: true` missing; the linters skip the file without it")
    for f in REQUIRED:
        if f not in meta or meta[f] in (None, ""):
            rep.error(1, f"missing front-matter field `{f}`")
    if not html:
        rep.error(1, "missing `myst: html_meta:` block")
    for f in REQUIRED_META:
        if f not in html or html[f] in (None, ""):
            rep.error(1, f"missing html_meta field `{f}`")
    for f in SCAFFOLD_META:
        if f not in html or html[f] in (None, ""):
            rep.warn(1, f"missing html_meta field `{f}` (in the official scaffold)")

    desc = str(html.get("description lang=en") or "")
    if len(desc) > 150:
        rep.error(1, f"description is {len(desc)} characters; the site cuts it at 150")
    elif desc and len(desc) < 80:
        rep.warn(
            1,
            f"description is only {len(desc)} characters; name the technique, hardware and payoff",
        )
    if re.match(r"(in )?this (blog|post)", desc, re.IGNORECASE):
        rep.warn(1, "description starts with 'In this blog…'; lead with the payoff ('Learn how…')")

    tags = split_values(meta.get("tags"))
    if len(tags) > 8:
        rep.warn(1, f"{len(tags)} tags; pick the 5-7 a reader would filter by")

    if rules_dir and os.path.isdir(rules_dir):
        for field, csv_name, in_html in ALLOWED:
            allowed = load_allowed(rules_dir, csv_name)
            if allowed is None:
                continue
            value = (html if in_html else meta).get(field)
            if value in (None, ""):
                continue
            for v in split_values(value):
                if v not in allowed:
                    rep.error(1, f"`{field}` value '{v}' is not in the approved list ({csv_name})")
    else:
        rep.warn(1, f"rules directory not found ({rules_dir}); allowed values not checked")

    thumb = str(meta.get("thumbnail") or "").strip()
    if thumb:
        if "/" in thumb or "\\" in thumb:
            rep.error(1, f"thumbnail '{thumb}' contains a path; give the file name only")
        stem = os.path.splitext(os.path.basename(thumb))[0].lower()
        if GENERIC_THUMB.match(stem):
            rep.error(
                1, f"thumbnail '{thumb}' is too generic; use something like '<slug>-thumbnail.png'"
            )
    return meta, html, fm_end


def check_body(text, path, meta, fm_end, rep):
    lines = text.splitlines()
    post_dir = os.path.dirname(os.path.abspath(path))
    body_start = fm_end

    fence = None
    fence_line = 0
    code_lines = set()
    for i, line in enumerate(lines[body_start:], start=body_start):
        m = re.match(r"\s*(`{3,}|~{3,})\s*(\S*)", line)
        if fence is None and m:
            fence, info, fence_line = m.group(1), m.group(2), i + 1
            if info.lower() in ("mermaid", "{mermaid}"):
                rep.error(
                    i + 1, "Mermaid diagram: no ROCm Blogs post uses Mermaid; render it as an image"
                )
            elif not info:
                rep.warn(i + 1, "code fence without a language; use bash, python, text, …")
            continue
        if fence is not None:
            code_lines.add(i)
            if line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                fence = None
    if fence is not None:
        rep.error(fence_line, "unclosed code fence")

    prose = [(i, line) for i, line in enumerate(lines) if i >= body_start and i not in code_lines]
    for i, line in enumerate(lines):
        if PLACEHOLDER.search(line):
            rep.error(i + 1, f"leftover placeholder: {line.strip()[:80]}")
    for i, line in prose:
        if re.match(r"\s*>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]", line, re.IGNORECASE):
            rep.error(
                i + 1, "GitHub alert syntax does not render on the site; use a ```{note} admonition"
            )
        if re.search(r"TFLOPS?/s/s|TFLOPS/s\b", line):
            rep.warn(i + 1, "'TFLOPS/s' is redundant; use TFLOPS or TFLOP/s")

    h1 = [(i, line[2:].strip()) for i, line in prose if line.startswith("# ")]
    title = str(meta.get("blog_title") or "").strip()
    if not h1:
        rep.error(body_start + 1, "no H1 title")
    elif title and h1[0][1] != title:
        rep.warn(h1[0][0] + 1, "H1 differs from blog_title")
    h2 = [(i, line[3:].strip()) for i, line in prose if line.startswith("## ")]
    names = [t.lower() for _, t in h2]
    for i, t in h2:
        if t.lower() in ("introduction", "intro", "overview"):
            rep.warn(i + 1, f"'## {t}': house style opens with untitled introductory text")
    if not any(re.match(r"summary|conclusions?", n) for n in names):
        rep.error(0, "no '## Summary' section")
    if "disclaimers" not in names and "disclaimer" not in names:
        rep.error(0, "no '## Disclaimers' section")

    if "for informational purposes only" not in text:
        rep.warn(
            0, "full AMD disclaimer paragraph missing (the 2026 norm; copy it from the scaffold)"
        )
    external = re.findall(r"\]\((https?://[^)]+)\)", text)
    if any("amd.com" not in u for u in external) and "Third-party content is licensed" not in text:
        rep.warn(0, "links to third-party content but no third-party disclaimer paragraph")
    if "AMD Instinct" in text and "AMD Instinct™" not in text:
        rep.warn(
            line_of(lines, r"AMD Instinct", body_start), "mark the first 'AMD Instinct' with ™"
        )
    tm = text.count("™")
    if tm > 12:
        rep.warn(0, f"{tm} ™ signs; mark the first use of each AMD mark only")

    figures = []
    for i, line in enumerate(lines):
        m = re.match(r"\s*(`{3,}|:{3,})\s*\{(figure|image)\}\s*(\S+)", line)
        if m:
            alt, caption = None, None
            for j in range(i + 1, min(i + 12, len(lines))):
                s = lines[j].strip()
                if s.startswith(m.group(1)[0] * 3):
                    break
                if s.startswith(":alt:"):
                    alt = s[5:].strip()
                elif s and not s.startswith(":") and caption is None:
                    caption = s
            figures.append((i + 1, m.group(3), alt, caption))
        for src in re.findall(r"!\[([^\]]*)\]\(\s*<?([^)\s>]+)", line):
            figures.append((i + 1, src[1], src[0], src[0]))
    alts = {}
    for ln, src, alt, caption in figures:
        if not alt:
            rep.error(ln, f"figure {src} has no alt text")
        elif (
            re.search(r"placeholder|todo|^image$|^figure$", alt, re.IGNORECASE)
            or len(alt.split()) < 4
        ):
            rep.warn(ln, f"alt text '{alt[:60]}' is not descriptive; write a full sentence")
        if alt:
            alts.setdefault(alt, []).append(ln)
        local = not src.startswith(("http://", "https://"))
        if local and not os.path.exists(os.path.normpath(os.path.join(post_dir, src))):
            rep.error(ln, f"image not found: {src}")
    for alt, where in alts.items():
        if len(where) > 1:
            rep.warn(where[0], f"same alt text on {len(where)} figures (lines {where})")

    captions = [c for _, _, _, c in figures if c]
    styles = {
        "bold 'Figure N.'": sum(bool(re.match(r"\*\*Figure \d+[.:]", c)) for c in captions),
        "plain 'Figure N:'": sum(bool(re.match(r"Figure \d+[.:]", c)) for c in captions),
    }
    if sum(1 for v in styles.values() if v) > 1:
        rep.warn(0, f"mixed caption styles: {styles}; pick one")
    numbers = [int(n) for c in captions for n in re.findall(r"^\**Figure (\d+)", c)]
    if numbers and numbers != list(range(1, len(numbers) + 1)):
        rep.warn(0, f"figure numbers are not sequential: {numbers}")

    img_dir = os.path.join(post_dir, "images")
    if os.path.isdir(img_dir):
        thumb = os.path.basename(str(meta.get("thumbnail") or ""))
        if thumb and not os.path.exists(os.path.join(img_dir, thumb)):
            rep.warn(1, f"thumbnail {thumb} not found in images/")
        for f in sorted(os.listdir(img_dir)):
            if f != thumb and f not in text:
                rep.warn(0, f"images/{f} is not referenced by the post")

    words = sum(len(re.findall(r"[A-Za-z0-9][\w'’.-]*", line)) for _, line in prose)
    rep.info(
        f"~{words} words of prose, {len(h2)} H2 sections, {len(figures)} figures "
        "(primary-corpus medians: 2,870 words, 9 H2, 4 figures)"
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("post", help="path to the post's README.md")
    ap.add_argument("--rules", default=DEFAULT_RULES, help="rocm-blogs linting/csv directory")
    args = ap.parse_args()
    with open(args.post, encoding="utf-8") as f:
        text = f.read()
    rep = Report(args.post)
    meta, _, fm_end = check_front_matter(text, rep, args.rules)
    check_body(text, args.post, meta, fm_end, rep)
    sys.exit(1 if rep.print() else 0)


if __name__ == "__main__":
    main()
