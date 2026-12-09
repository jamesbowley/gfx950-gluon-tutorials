#!/usr/bin/env python3
##############################################################################
# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
##############################################################################

"""
Download the performance-optimization posts of https://rocm.blogs.amd.com/
as their original Markdown source, from the ROCm/rocm-blogs GitHub repo the
site is built from.

Every post is blogs/<category>/<slug>/README.md with YAML front matter. All
READMEs are fetched and classified; the selected posts are copied with their
whole directory (images included) into --out, preserving relative paths, and
a manifest.json / INDEX.md / SOURCE.md with per-post structure metrics is
written alongside them.

    python scripts/blog_research/fetch_rocm_perf_posts.py
    python scripts/blog_research/fetch_rocm_perf_posts.py --no-images

Set GITHUB_TOKEN to lift the unauthenticated API rate limit (only two API
calls are made; file content comes from raw.githubusercontent.com).
"""

import argparse
import datetime as dt
import json
import os
import re
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import requests
import yaml

REPO = "ROCm/rocm-blogs"
API = f"https://api.github.com/repos/{REPO}"
RAW = f"https://raw.githubusercontent.com/{REPO}"
SITE = "https://rocm.blogs.amd.com"

BROAD_TAGS = {"Performance", "Optimization", "Profiling", "System-Tuning"}
BROAD_TITLE_RE = re.compile(
    r"optimi|performance|speed-?up|faster|(?<!fine-)(?<!fine )tuning|kernel|throughput|profil|GEMM",
    re.I,
)

PRIMARY_TAGS = {"Compiler", "Triton", "Linear Algebra", "Memory", "HPC", "Profiling"}
# (label, pattern, case_sensitive). Acronyms are matched case-sensitively so
# "isa" or "lds" inside ordinary words do not count.
KERNEL_TERMS = [
    ("GEMM", r"\bGEMMs?\b", True),
    ("MFMA", r"\bMFMA", True),
    ("LDS", r"\bLDS\b", True),
    ("wavefront", r"\bwavefronts?\b", False),
    ("occupancy", r"\boccupancy\b", False),
    ("roofline", r"\broofline\b", False),
    ("Composable Kernel", r"\bComposable Kernel\b|\bCK\b", True),
    ("hipBLASLt", r"\bhipBLASLt\b", False),
    ("Triton", r"\bTriton\b", True),
    ("Gluon", r"\bGluon\b", True),
    ("FlyDSL", r"\bFlyDSL\b", False),
    ("ISA", r"\bISA\b", True),
    ("assembly", r"\bassembly\b", False),
    ("attention kernel", r"\battention kernels?\b|\bflash[- ]?attention\b", False),
    ("gfx942", r"\bgfx942\b", False),
    ("gfx950", r"\bgfx950\b", False),
    ("MI355X", r"\bMI355X?\b", False),
    ("VGPR", r"\b[VSA]GPRs?\b", True),
    ("bank conflict", r"\bbank conflicts?\b", False),
]
KERNEL_TERMS = [(k, re.compile(p, 0 if cs else re.I)) for k, p, cs in KERNEL_TERMS]
PRIMARY_MIN_TERMS_WITH_TAG = 3
PRIMARY_MIN_TERMS = 5
# ROCm release round-ups carry nearly every tag and mention every term in passing.
RELEASE_SLUG_RE = re.compile(r"rocm-?(\d[\d.]*|x)(-blog)?", re.I)

SECTION_PATTERNS = {
    "key_takeaways": r"key takeaways?|highlights|tl;?dr|at a glance",
    "prerequisites": r"prerequisites?|requirements|before you begin|getting started|setup|setting up",
    "test_environment": r"test (environment|setup|configuration)|system configuration|hardware (and|&) software|"
    r"experimental setup|benchmark(ing)? (setup|environment|configuration)|environment",
    "results": r"results?|benchmark|performance (evaluation|comparison|results)|evaluation",
    "summary": r"summary|conclusions?|wrap[- ]up|final thoughts|closing",
    "disclaimers": r"disclaimers?|endnotes?",
    "references": r"references?|further reading|resources|acknowledg",
}
SECTION_PATTERNS = {k: re.compile(v, re.I) for k, v in SECTION_PATTERNS.items()}

AUTHORING_FILES = [
    "README.md",
    "guide-to-blogs-metadata.md",
    ".markdownlint.yaml",
    ".spellcheck.yaml",
    ".github/pull_request_template.md",
    ".github/ISSUE_TEMPLATE/blog-create.yml",
    "linting/check-metadata.py",
    "linting/check-tags.py",
    "linting/check-keywords.py",
    "linting/csv/",
    "scripts/create_blog_post.py",
    "blogs/featured-blogs.csv",
]

DATE_FORMATS = ["%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y", "%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y"]

_local = threading.local()


def session(token):
    if not hasattr(_local, "s"):
        s = requests.Session()
        s.headers["User-Agent"] = "gfx950-gluon-tutorials-blog-research"
        if token:
            s.headers["Authorization"] = f"Bearer {token}"
        adapter = requests.adapters.HTTPAdapter(
            max_retries=requests.adapters.Retry(total=5, backoff_factor=0.5)
        )
        s.mount("https://", adapter)
        _local.s = s
    return _local.s


def get(url, token, binary=False):
    r = session(token).get(url, timeout=60)
    r.raise_for_status()
    return r.content if binary else r.text


def split_front_matter(text):
    text = text.lstrip("\ufeff")
    m = re.match(r"\s*---\s*\n(.*?)\n---\s*\n", text, re.S)
    if not m:
        return "", text
    return m.group(1), text[m.end() :]


def parse_front_matter(raw):
    try:
        meta = yaml.safe_load(raw) or {}
        if isinstance(meta, dict):
            return meta
    except yaml.YAMLError:
        pass
    meta = {}
    for line in raw.splitlines():
        m = re.match(r"([A-Za-z_]+):\s*(.*)$", line)
        if m and m.group(1) not in meta:
            meta[m.group(1)] = m.group(2).strip().strip("\"'")
    return meta


def norm_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        items = value
    else:
        items = str(value).split(",")
    return [
        str(i).strip().strip("\"'").strip() for i in items if str(i).strip().strip("\"'").strip()
    ]


def parse_date(value):
    if isinstance(value, (dt.date, dt.datetime)):
        return value.strftime("%Y-%m-%d")
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", str(value or "").strip())
    s = re.sub(r"\s+", " ", s.replace(",", " ").replace("Sept", "Sep")).strip()
    for fmt in DATE_FORMATS:
        try:
            return dt.datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return s


def strip_code(body):
    """Return (prose, code_blocks, directive_blocks, mermaid_blocks) for a MyST body."""
    prose, n_code, n_directive, n_mermaid = [], 0, 0, 0
    fence = None
    for line in body.splitlines():
        m = re.match(r"\s*(`{3,}|~{3,}|:{3,})\s*(\{?[\w+-]*\}?)", line)
        if fence is None and m:
            fence = m.group(1)
            info = m.group(2)
            if info.startswith("{"):
                if "figure" in info or "image" in info or "table" in info or "list-table" in info:
                    prose.append(line)
                if "mermaid" in info:
                    n_mermaid += 1
                n_directive += 1
                if fence.startswith(":"):
                    fence = None
                continue
            if fence.startswith(":"):
                fence = None
                continue
            if info == "mermaid":
                n_mermaid += 1
            n_code += 1
            continue
        if fence is not None:
            if line.strip().startswith(fence) and line.strip().strip(fence[0]) == "":
                fence = None
            continue
        prose.append(line)
    return "\n".join(prose), n_code, n_directive, n_mermaid


def metrics(body):
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    prose, n_code, n_directive, n_mermaid = strip_code(body)
    headings = re.findall(r"^(#{1,6})\s+(.+?)\s*#*\s*$", prose, re.M)
    h2 = [t for h, t in headings if len(h) == 2]
    h3 = [t for h, t in headings if len(h) == 3]
    figures = (
        len(re.findall(r"!\[[^\]]*\]\(", prose))
        + len(re.findall(r"<img\b", prose, re.I))
        + len(re.findall(r"\{(figure|image)\}", prose))
    )
    tables = len(
        re.findall(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$", prose, re.M)
    ) + len(re.findall(r"\{list-table\}|\{csv-table\}", prose))
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)|<[^>]+>|\[([^\]]*)\]\([^)]*\)", r"\1", prose)
    words = len(re.findall(r"[A-Za-z0-9][\w'’.-]*", text))
    sections = {k: any(p.search(t) for t in h2 + h3) for k, p in SECTION_PATTERNS.items()}
    sections["disclaimers"] = sections["disclaimers"] or bool(
        re.search(r"^#+\s*disclaimer", body, re.I | re.M)
    )
    return {
        "words": words,
        "h2": len(h2),
        "h3": len(h3),
        "figures": figures,
        "tables": tables,
        "code_blocks": n_code,
        "directives": n_directive,
        "mermaid": n_mermaid,
        "footnotes": len(set(re.findall(r"\[\^([^\]]+)\]:", body))),
        "links": len(re.findall(r"\]\(https?://", body)),
        "sections": sections,
        "h2_titles": h2,
    }


def kernel_terms(body):
    return sorted(k for k, p in KERNEL_TERMS if p.search(body))


def classify(post):
    tags = set(post["tags"])
    title_hit = bool(BROAD_TITLE_RE.search(post["title"]))
    broad = bool(tags & BROAD_TAGS) or title_hit
    terms = post["kernel_terms"]
    primary = (
        broad
        and not RELEASE_SLUG_RE.fullmatch(post["slug"])
        and (
            (bool(tags & PRIMARY_TAGS) and len(terms) >= PRIMARY_MIN_TERMS_WITH_TAG)
            or len(terms) >= PRIMARY_MIN_TERMS
        )
    )
    reasons = sorted(tags & BROAD_TAGS)
    if title_hit:
        reasons.append("title keyword")
    return broad, primary, reasons


def build_post(path, text):
    _, category, slug, _ = path.split("/")
    raw, body = split_front_matter(text)
    meta = parse_front_matter(raw)
    html_meta = (
        (meta.get("myst") or {}).get("html_meta") or {}
        if isinstance(meta.get("myst"), dict)
        else {}
    )
    h1 = re.search(r"^#\s+(.+?)\s*$", body, re.M)
    title = str(meta.get("blog_title") or (h1.group(1) if h1 else slug)).strip()
    post = {
        "category": category,
        "slug": slug,
        "path": f"{category}/{slug}/README.md",
        "url": f"{SITE}/{category}/{slug}/README.html",
        "title": title,
        "date": parse_date(meta.get("date")),
        "author": ", ".join(norm_list(meta.get("author"))),
        "tags": norm_list(meta.get("tags")),
        "category_label": str(meta.get("category") or "").strip(),
        "thumbnail": str(meta.get("thumbnail") or "").strip(),
        "description": str(html_meta.get("description lang=en") or "").strip(),
        "blogpost": meta.get("blogpost"),
        "kernel_terms": kernel_terms(body),
    }
    post.update(metrics(body))
    post["broad"], post["primary"], post["selected_because"] = classify(post)
    return post


def pct(values, q):
    if not values:
        return 0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def summary_rows(posts):
    rows = []
    for key in ["words", "h2", "h3", "figures", "tables", "code_blocks", "links", "footnotes"]:
        v = [p[key] for p in posts]
        rows.append(
            f"| {key} | {pct(v, 0.25)} | {int(statistics.median(v))} | {pct(v, 0.75)} | {max(v)} |"
        )
    return rows


def section_rows(posts):
    n = len(posts)
    return [
        f"| {k} | {sum(p['sections'][k] for p in posts)} / {n} ({100 * sum(p['sections'][k] for p in posts) // n}%) |"
        for k in SECTION_PATTERNS
    ]


def index_table(posts):
    lines = [
        "| date | title | tags | words | figs | tables | code | H2 | kernel terms |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for p in posts:
        title = p["title"].replace("|", "\\|")
        lines.append(
            f"| {p['date']} | [{title}]({p['path']}) ([live]({p['url']})) | {', '.join(p['tags'])} | "
            f"{p['words']} | {p['figures']} | {p['tables']} | {p['code_blocks']} | {p['h2']} | "
            f"{len(p['kernel_terms'])} |"
        )
    return lines


def write_index(out, posts, sha, total):
    primary = [p for p in posts if p["primary"]]
    other = [p for p in posts if not p["primary"]]
    lines = [
        "# ROCm Blogs performance-optimization posts",
        "",
        f"{len(posts)} of the {total} posts in [{REPO}](https://github.com/{REPO}) at "
        f"[`{sha[:12]}`](https://github.com/{REPO}/tree/{sha}) were selected; {len(primary)} of them "
        "are marked primary (kernel-level). Generated by "
        "[`scripts/blog_research/fetch_rocm_perf_posts.py`](../../../scripts/blog_research/fetch_rocm_perf_posts.py); "
        "per-post detail, including H2 titles and section flags, is in [`manifest.json`](manifest.json).",
        "",
        "**Selection.** Broad set: tagged one of "
        + ", ".join(f"`{t}`" for t in sorted(BROAD_TAGS))
        + ", or title matches `"
        + BROAD_TITLE_RE.pattern
        + "`. Primary: in the broad set and either tagged one of "
        + ", ".join(f"`{t}`" for t in sorted(PRIMARY_TAGS))
        + f" with at least {PRIMARY_MIN_TERMS_WITH_TAG} kernel terms in the body, or with at least "
        f"{PRIMARY_MIN_TERMS} kernel terms (" + ", ".join(k for k, _ in KERNEL_TERMS) + "). "
        "ROCm release round-up posts are never primary.",
        "",
        "Word counts exclude code blocks. `figs` counts Markdown images, `<img>` tags and `figure` directives.",
        "",
    ]
    for name, group in [("Primary (kernel-level)", primary), ("All selected", posts)]:
        lines += [
            f"## Structure statistics: {name.lower()} ({len(group)} posts)",
            "",
            "| metric | p25 | median | p75 | max |",
            "|---|---:|---:|---:|---:|",
            *summary_rows(group),
            "",
            "| section heading present | posts |",
            "|---|---|",
            *section_rows(group),
            "",
        ]
    lines += [f"## Primary posts ({len(primary)})", "", *index_table(primary), ""]
    lines += [f"## Other performance posts ({len(other)})", "", *index_table(other), ""]
    with open(os.path.join(out, "INDEX.md"), "w") as f:
        f.write("\n".join(lines))


def write_source(out, sha, total, selected, n_primary, skipped):
    today = dt.date.today().isoformat()
    lines = [
        "# Source",
        "",
        f"- Repository: <https://github.com/{REPO}> (the Markdown source of <{SITE}/>)",
        f"- Commit: [`{sha}`](https://github.com/{REPO}/tree/{sha})",
        f"- Fetched: {today}",
        f"- Posts: {selected} selected of {total}, {n_primary} primary",
        "",
        "Each post directory is an unmodified copy of `blogs/<category>/<slug>/` at that commit. The posts "
        "are the work of their credited authors (see each post's `author` front matter) and remain under the "
        "license of the source repository; they are kept here only as style and format references. "
        "`_authoring_rules/` holds the repo's own contributor rules: metadata guide, lint configuration, "
        "tag and metadata checkers, PR template, blog-creation issue form, and post scaffolding script.",
        "",
        "Regenerate with:",
        "",
        "```bash",
        "python scripts/blog_research/fetch_rocm_perf_posts.py",
        "```",
    ]
    if skipped:
        lines += ["", "Files skipped for exceeding `--max-file-mb`:", ""]
        lines += [f"- `{p}` ({s / 2**20:.1f} MB)" for p, s in skipped]
    with open(os.path.join(out, "SOURCE.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="docs/blog/reference_posts")
    ap.add_argument("--ref", default="release", help="branch, tag or commit of ROCm/rocm-blogs")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--no-images", action="store_true", help="copy README.md only")
    ap.add_argument(
        "--max-file-mb", type=float, default=25.0, help="skip single files larger than this"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="print the selection and exit without writing"
    )
    args = ap.parse_args()
    token = os.environ.get("GITHUB_TOKEN")

    sha = json.loads(get(f"{API}/commits/{args.ref}", token))["sha"]
    tree = json.loads(get(f"{API}/git/trees/{sha}?recursive=1", token))
    if tree.get("truncated"):
        sys.exit("GitHub returned a truncated tree; cannot enumerate posts reliably")
    blobs = {e["path"]: e.get("size", 0) for e in tree["tree"] if e["type"] == "blob"}
    readmes = sorted(p for p in blobs if re.fullmatch(r"blogs/[^/]+/[^/]+/README\.md", p))
    print(f"{REPO}@{sha[:12]}: {len(readmes)} posts", file=sys.stderr)

    with ThreadPoolExecutor(args.workers) as ex:
        texts = dict(zip(readmes, ex.map(lambda p: get(f"{RAW}/{sha}/{p}", token), readmes)))
    posts = [build_post(p, texts[p]) for p in readmes]
    selected = sorted((p for p in posts if p["broad"]), key=lambda p: p["date"], reverse=True)
    n_primary = sum(p["primary"] for p in selected)
    print(f"selected {len(selected)} posts, {n_primary} primary", file=sys.stderr)
    if args.dry_run:
        for p in selected:
            mark = "P" if p["primary"] else "-"
            print(
                f"{mark} {p['date']} {len(p['kernel_terms']):2d} {p['path']} [{', '.join(p['tags'])}]"
            )
        return

    jobs, skipped = [], []
    for p in selected:
        prefix = f"blogs/{p['category']}/{p['slug']}/"
        for path, size in blobs.items():
            if not path.startswith(prefix):
                continue
            if args.no_images and not path.endswith("/README.md"):
                continue
            if size > args.max_file_mb * 2**20:
                skipped.append((path, size))
                continue
            jobs.append((path, size))
    for rule in AUTHORING_FILES:
        jobs += [
            (path, size)
            for path, size in blobs.items()
            if path == rule or rule.endswith("/") and path.startswith(rule)
        ]

    def local_path(path):
        if (
            path.startswith("blogs/")
            and path.count("/") >= 3
            and not path.startswith("blogs/featured")
        ):
            return os.path.join(args.out, path[len("blogs/") :])
        return os.path.join(args.out, "_authoring_rules", path)

    def fetch(job):
        path, size = job
        dst = local_path(path)
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            return 0
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        data = (
            texts[path].encode()
            if path in texts
            else get(f"{RAW}/{sha}/{path}", token, binary=True)
        )
        with open(dst, "wb") as f:
            f.write(data)
        return len(data)

    with ThreadPoolExecutor(args.workers) as ex:
        written = sum(ex.map(fetch, jobs))
    print(
        f"{len(jobs)} files ({written / 2**20:.1f} MB newly written), {len(skipped)} skipped",
        file=sys.stderr,
    )

    manifest = {
        "repo": REPO,
        "commit": sha,
        "fetched": dt.date.today().isoformat(),
        "total_posts": len(posts),
        "selected": len(selected),
        "primary": n_primary,
        "posts": selected,
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    write_index(args.out, selected, sha, len(posts))
    write_source(args.out, sha, len(posts), len(selected), n_primary, skipped)


if __name__ == "__main__":
    main()
