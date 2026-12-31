#!/usr/bin/env python3
"""Build /blog/ static HTML pages and /blog/feed.xml from blog/posts/*.md.

Usage:
    python3 scripts/build_blog.py

Requires Python-Markdown (`pip install markdown`). Reuses the shared header and
footer from scripts/sync_header.py so blog pages match kornia.org automatically.
"""

from __future__ import annotations

import html
import json
import math
import re
import struct
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

try:
    import markdown
except ImportError:
    print("error: Python-Markdown is required (`pip install markdown`)", file=sys.stderr)
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sync_header  # noqa: E402

SITE = "https://www.kornia.org"
BLOG_DIR = ROOT / "blog"
POSTS_DIR = BLOG_DIR / "posts"
IMAGES_DIR = BLOG_DIR / "images"

STYLES_VER = "20260992"
THEME_VER = "20260990"
SITE_JS_VER = "20260905"
SCRIPT_JS_VER = "20260903"
FIREBASE_VER = "20260950"
AUTH_JS_VER = "20260976"
BLOG_VER = "20261230"

FA_CSS = (
    '<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.2/css/all.min.css"\n'
    '          integrity="sha384-blOohCVdhjmtROpu8+CfTnUWham9nkX7P7OZQMst+RUnhtoY/9qemFAkIKOYxDI3"\n'
    '          crossorigin="anonymous">'
)

GOOGLE_FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    '    <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&amp;family=JetBrains+Mono:wght@400;500;600&amp;display=swap" rel="stylesheet">'
)


@dataclass
class Post:
    slug: str
    title: str
    date: datetime
    description: str
    categories: list[str]
    image: str | None
    author: str
    archived: bool
    quote: str
    body_md: str
    body_html: str
    toc_html: str
    reading_minutes: int
    source_path: Path

    @property
    def date_iso(self) -> str:
        return self.date.strftime("%Y-%m-%d")

    @property
    def date_human(self) -> str:
        return f"{self.date.day} {self.date.strftime('%b %Y')}"

    @property
    def url(self) -> str:
        return f"{SITE}/blog/{self.slug}/"

    @property
    def og_image(self) -> str:
        if self.image:
            return f"{SITE}/blog/images/{self.image}"
        return f"{SITE}/assets/og-default.png"

    @property
    def og_image_alt(self) -> str:
        if self.image:
            return f"{self.title} — Kornia Blog"
        return "Kornia — Open-source computer vision and robotics in PyTorch and Rust"

    @property
    def og_image_path(self) -> Path:
        if self.image:
            return IMAGES_DIR / self.image
        return ROOT / "assets/og-default.png"

    @property
    def md_url(self) -> str:
        return f"{SITE}/blog/{self.slug}/index.md"

    @property
    def word_count(self) -> int:
        return len(re.findall(r"\b\w+\b", self.body_md))


def image_dimensions(path: Path) -> tuple[int, int] | None:
    """Read PNG/JPEG/GIF pixel dimensions using only the standard library."""
    if not path.exists():
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
        return w, h
    if len(data) >= 10 and data[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", data[6:10])
        return w, h
    if len(data) >= 11 and data[:2] == b"\xff\xd8":
        i = 2
        while i < len(data) - 9:
            if data[i] != 0xFF:
                break
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                return w, h
            length = struct.unpack(">H", data[i + 2 : i + 4])[0]
            if length < 2:
                break
            i += 2 + length
    return None


def parse_frontmatter(text: str, path: Path) -> tuple[dict[str, str | list[str]], str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if not m:
        raise ValueError(f"{path}: missing YAML frontmatter delimited by ---")
    raw_meta, body = m.group(1), m.group(2)
    meta: dict[str, str | list[str]] = {}
    for line in raw_meta.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip().lower()
        val = val.strip()
        if val.startswith("[") and val.endswith("]"):
            items = [x.strip().strip("\"'") for x in val[1:-1].split(",") if x.strip()]
            meta[key] = items
        else:
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            meta[key] = val
    return meta, body


def slugify_heading(value: str, separator: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", separator, value.lower()).strip(separator)
    return f"sec-{slug or 'heading'}"


def render_markdown(md_text: str, include_toc: bool = False) -> tuple[str, str]:
    md = markdown.Markdown(
        output_format="html",
        extensions=["fenced_code", "tables", "sane_lists", "attr_list", "toc"],
        extension_configs={"toc": {"slugify": slugify_heading, "toc_depth": "2-3"}},
    )
    rendered = md.convert(md_text)
    # Wrap tables for horizontal scrolling on narrow viewports.
    rendered = re.sub(r"<table>(.*?)</table>", r'<div class="blog-table-wrap"><table>\1</table></div>', rendered, flags=re.S)
    # Add target="_blank" rel="noopener" to external links if not already set.
    def _external_link(match: re.Match[str]) -> str:
        tag = match.group(0)
        if "target=" in tag:
            return tag
        return tag[:-1] + ' target="_blank" rel="noopener">'

    rendered = re.sub(r'<a\s+href="https?://[^"]+"[^>]*>', _external_link, rendered)

    # Add intrinsic width/height and lazy loading to local blog images to reduce CLS.
    def _decorate_img(match: re.Match[str]) -> str:
        tag = match.group(0)
        if "width=" in tag and "height=" in tag:
            return tag
        m_src = re.search(r'src="([^"]+)"', tag)
        if not m_src:
            return tag
        src = m_src.group(1)
        if src.startswith(("http://", "https://", "data:")):
            return tag
        local = (BLOG_DIR / src.removeprefix("../").removeprefix("./")).resolve()
        dims = image_dimensions(local)
        extra = ""
        if dims:
            extra += f' width="{dims[0]}" height="{dims[1]}"'
        if "loading=" not in tag:
            extra += ' loading="lazy"'
        if not extra:
            return tag
        if tag.endswith("/>"):
            return tag[:-2].rstrip() + extra + " />"
        return tag[:-1] + extra + ">"

    rendered = re.sub(r"<img\b[^>]*>", _decorate_img, rendered)
    toc_html = ""
    if include_toc and getattr(md, "toc_tokens", None):
        toc_html = md.toc
    return rendered, toc_html


def estimate_reading_minutes(text: str) -> int:
    words = len(re.findall(r"\b\w+\b", text))
    return max(1, math.ceil(words / 220))


def load_posts() -> list[Post]:
    posts: list[Post] = []
    for path in sorted(POSTS_DIR.glob("*.md")):
        meta, body = parse_frontmatter(path.read_text(encoding="utf-8"), path)
        stem = path.stem
        m = re.match(r"^(\d{4}-\d{2}-\d{2})-(.+)$", stem)
        date_str = str(meta.get("date") or (m.group(1) if m else "")).strip()
        if not date_str:
            raise ValueError(f"{path}: missing date in frontmatter or filename")
        when = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        slug = str(meta.get("slug") or (m.group(2) if m else stem)).strip()
        title = str(meta.get("title") or slug).strip()
        description = str(meta.get("description") or "").strip()
        raw_cats = meta.get("categories", [])
        if isinstance(raw_cats, str):
            categories = [c.strip().lower() for c in raw_cats.split(",") if c.strip()]
        else:
            categories = [c.strip().lower() for c in raw_cats if c.strip()]
        image = str(meta.get("image") or "").strip() or None
        if image:
            image = image.removeprefix("images/").removeprefix("../images/")
            if not (IMAGES_DIR / image).exists():
                raise FileNotFoundError(f"{path}: image not found at blog/images/{image}")
        raw_author = meta.get("author")
        if isinstance(raw_author, list):
            author = ", ".join(a.strip() for a in raw_author if a.strip()) or "The Kornia team"
        else:
            author = str(raw_author or "The Kornia team").strip()
        include_toc = str(meta.get("toc") or "").strip().lower() in ("true", "yes", "1")
        archived = str(meta.get("archived") or "").strip().lower() in ("true", "yes", "1")
        body_html, toc_html = render_markdown(body, include_toc=include_toc)
        posts.append(
            Post(
                slug=slug,
                title=title,
                date=when,
                description=description,
                categories=categories,
                image=image,
                author=author,
                archived=archived,
                quote=str(meta.get("quote") or ""),
                body_md=body,
                body_html=body_html,
                toc_html=toc_html,
                reading_minutes=estimate_reading_minutes(body),
                source_path=path,
            )
        )
    posts.sort(key=lambda p: (p.date, p.slug), reverse=True)
    return posts


def render_page(
    *,
    prefix: str,
    blog_prefix: str,
    title: str,
    description: str,
    canonical: str,
    og_type: str,
    og_image: str,
    og_image_alt: str,
    og_image_dims: tuple[int, int] | None,
    extra_head: str,
    main_html: str,
    json_ld: dict,
) -> str:
    esc = html.escape
    if og_type == "website":
        styles = f'    <link rel="stylesheet" href="{prefix}vision.css?v=20261229">'
        scripts = f'    <script defer src="{blog_prefix}blog.js?v={BLOG_VER}"></script>'
        header = sync_header.compact_header(prefix, "blog")
        footer = sync_header.compact_footer(prefix)
        theme_version = "20261229"
    else:
        styles = f'''    <link rel="stylesheet" href="{prefix}styles.css?v={STYLES_VER}">
    <link rel="stylesheet" href="{blog_prefix}blog.css?v={BLOG_VER}">'''
        scripts = f'''    <script defer src="{prefix}site.js?v={SITE_JS_VER}"></script>
    <script defer src="{prefix}script.js?v={SCRIPT_JS_VER}"></script>
    <script defer src="{blog_prefix}blog.js?v={BLOG_VER}"></script>
    <script defer src="{prefix}dashboard/firebase-config.js?v={FIREBASE_VER}"></script>
    <script type="module" src="{prefix}auth.js?v={AUTH_JS_VER}"></script>'''
        header = sync_header.header(prefix)
        footer = sync_header.footer(prefix)
        theme_version = THEME_VER
    dim_meta = ""
    if og_image_dims:
        dim_meta = (
            f'\n    <meta property="og:image:width" content="{og_image_dims[0]}">'
            f'\n    <meta property="og:image:height" content="{og_image_dims[1]}">'
        )
    ld_json = json.dumps(json_ld, ensure_ascii=False, indent=2)
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <title>{esc(title)}</title>
    <meta name="description" content="{esc(description)}">
    <link rel="canonical" href="{esc(canonical)}">
    <link rel="alternate" type="application/rss+xml" title="Kornia blog" href="{SITE}/blog/feed.xml">
    <meta name="theme-color" content="#1a1a2e">
    <link rel="icon" href="{prefix}assets/kornia-logo-mini.svg" type="image/svg+xml">
    <link rel="apple-touch-icon" href="{prefix}assets/kornia-logo.png">

    <meta property="og:type" content="{esc(og_type)}">
    <meta property="og:site_name" content="Kornia">
    <meta property="og:url" content="{esc(canonical)}">
    <meta property="og:title" content="{esc(title)}">
    <meta property="og:description" content="{esc(description)}">
    <meta property="og:image" content="{esc(og_image)}">{dim_meta}
    <meta property="og:image:alt" content="{esc(og_image_alt)}">

    <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:site" content="@kornia_foss">
    <meta name="twitter:title" content="{esc(title)}">
    <meta name="twitter:description" content="{esc(description)}">
    <meta name="twitter:image" content="{esc(og_image)}">
{extra_head}
{styles}
    {GOOGLE_FONTS}
    {FA_CSS}
    <script type="application/ld+json">
{ld_json}
    </script>
    <script src="{prefix}theme.js?v={theme_version}"></script>
</head>
<body>
{header}

{main_html}

{footer}

{scripts}
</body>
</html>
'''


def render_index(posts: list[Post], archived_count: int = 0) -> str:
    esc = html.escape
    blog_subtitle = "Engineering notes from the Kornia community."
    cards = []
    for post in posts:
        quote = f"<blockquote>{esc(post.quote)}</blockquote>" if post.quote else ""
        cards.append(f'''    <article data-categories="{esc(",".join(post.categories))}" data-search="{esc(post.title + " " + post.author + " " + post.description)}">
      <small class="muted">{esc(post.author)} · <time datetime="{post.date_iso}">{esc(post.date_human)}</time> · {post.reading_minutes} min read</small>
      <h2><a href="{esc(post.slug)}/">{esc(post.title)}</a></h2>
{quote}
      <p>{esc(post.description)}</p>
      <a href="{esc(post.slug)}/">Read the full article →</a>
    </article>''')
    search = ""
    if len(posts) > 1:
        search = '<input class="search" type="search" id="blog-search" placeholder="Search posts" aria-label="Search posts">'
    archive = '<a href="../news/">News and archive →</a>' if archived_count else ""
    main_html = f'''<main id="blog" class="journal">
  <div class="row"><h1>Blog</h1><a href="feed.xml">RSS ↗</a></div>
{search}
  <div id="blog-list">
{chr(10).join(cards)}
  </div>
  <p id="blog-empty" hidden>No matching posts.</p>
{archive}
</main>'''

    json_ld = {
        "@context": "https://schema.org",
        "@type": "Blog",
        "name": "Kornia Blog",
        "description": blog_subtitle,
        "url": f"{SITE}/blog/",
        "publisher": {"@type": "Organization", "name": "Kornia", "url": f"{SITE}/"},
    }

    return render_page(
        prefix="../",
        blog_prefix="",
        title="Blog - Kornia",
        description="Engineering notes, benchmarks, GSoC reports, and computer vision stories from the Kornia open-source community.",
        canonical=f"{SITE}/blog/",
        og_type="website",
        og_image=f"{SITE}/assets/og-default.png",
        og_image_alt="Kornia — Open-source computer vision and robotics in PyTorch and Rust",
        og_image_dims=(1200, 630),
        extra_head="",
        main_html=main_html,
        json_ld=json_ld,
    )


def render_post(post: Post, newer: Post | None, older: Post | None) -> str:
    esc = html.escape
    chips = "".join(f'<span class="blog-chip">{esc(c)}</span>' for c in post.categories)
    lead_html = f'\n                <p class="blog-post-lead">{esc(post.description)}</p>' if post.description else ""

    pager_parts: list[str] = []
    if newer:
        pager_parts.append(
            f'''                    <a class="blog-pager__link" href="../{esc(newer.slug)}/">
                        <span class="blog-pager__label">&larr; Newer</span>
                        <span class="blog-pager__title">{esc(newer.title)}</span>
                    </a>'''
        )
    if older:
        pager_parts.append(
            f'''                    <a class="blog-pager__link blog-pager__link--next" href="../{esc(older.slug)}/">
                        <span class="blog-pager__label">Older &rarr;</span>
                        <span class="blog-pager__title">{esc(older.title)}</span>
                    </a>'''
        )
    pager_html = (
        f'\n                <nav class="blog-pager" aria-label="Post navigation">\n{chr(10).join(pager_parts)}\n                </nav>'
        if pager_parts
        else ""
    )

    toc_block = (
        f'''                        <nav class="blog-toc" aria-label="Table of contents">
                            <p class="blog-toc__title">Contents</p>
{post.toc_html}
                        </nav>\n'''
        if post.toc_html
        else ""
    )

    back_href = "../../news/" if post.archived else "../"
    back_label = "&larr; All news" if post.archived else "&larr; All blog posts"
    if post.archived:
        extra_hint = (
            ' For the current runnable walkthrough, see the '
            '<a href="https://www.kornia.org/tutorials/nbs/image_registration.html">Image Registration tutorial</a>.'
            if post.slug == "image-registration"
            else ""
        )
        archive_banner = (
            f'                        <aside class="blog-archive-notice" aria-label="Historical notice">\n'
            f'                            <p><strong>Historical archive ({post.date.year}):</strong> '
            f'This announcement is preserved at its original URL as part of the Kornia News archive. '
            f'See <a href="../../news/">News</a> for recent releases and updates.{extra_hint}</p>\n'
            f'                        </aside>\n'
        )
    else:
        archive_banner = ""

    main_html = f'''    <main class="subpage blog-post-page">
        <section class="page-head blog-post-head">
            <div class="page-head-inner">
                <a class="blog-back" href="{back_href}">{back_label}</a>
                <div class="blog-meta">
                    <time datetime="{post.date_iso}">{esc(post.date_human)}</time>
                    <span class="blog-meta__sep" aria-hidden="true">&middot;</span>
                    <span>{post.reading_minutes} min read</span>
                    <span class="blog-meta__sep" aria-hidden="true">&middot;</span>
                    <span>{esc(post.author)}</span>
                    {chips}
                </div>
                <h1>{esc(post.title)}</h1>{lead_html}
            </div>
        </section>
        <section class="blog-body">
            <div class="blog-inner">
{archive_banner}{toc_block}                <article class="blog-article">
{post.body_html}
                </article>{pager_html}
            </div>
        </section>
    </main>'''

    extra_lines = [
        f'    <link rel="alternate" type="text/markdown" title="{esc(post.title)} (Markdown)" href="{esc(post.md_url)}">',
        f'    <meta property="article:published_time" content="{post.date_iso}">',
    ]
    for cat in post.categories:
        extra_lines.append(f'    <meta property="article:tag" content="{esc(cat)}">')
    extra_head = "\n".join(extra_lines) + "\n"

    if "kornia" in post.author.lower():
        author_ld: dict | list[dict] = {"@type": "Organization", "name": post.author, "url": f"{SITE}/"}
    else:
        names = [n.strip() for n in post.author.split(",") if n.strip()]
        if len(names) > 1:
            author_ld = [{"@type": "Person", "name": n} for n in names]
        else:
            author_ld = {"@type": "Person", "name": names[0] if names else post.author}

    posting_ld: dict = {
        "@type": "BlogPosting",
        "headline": post.title,
        "description": post.description,
        "datePublished": post.date_iso,
        "wordCount": post.word_count,
        "author": author_ld,
        "publisher": {
            "@type": "Organization",
            "name": "Kornia",
            "url": f"{SITE}/",
            "logo": {"@type": "ImageObject", "url": f"{SITE}/assets/kornia-logo.png"},
        },
        "image": post.og_image,
        "mainEntityOfPage": {"@type": "WebPage", "@id": post.url},
    }
    if post.categories:
        posting_ld["keywords"] = post.categories

    json_ld = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "BreadcrumbList",
                "itemListElement": [
                    {"@type": "ListItem", "position": 1, "name": "Kornia", "item": f"{SITE}/"},
                    {"@type": "ListItem", "position": 2, "name": "Blog", "item": f"{SITE}/blog/"},
                    {"@type": "ListItem", "position": 3, "name": post.title, "item": post.url},
                ],
            },
            posting_ld,
        ],
    }

    return render_page(
        prefix="../../",
        blog_prefix="../",
        title=f"{post.title} - Kornia Blog",
        description=post.description or post.title,
        canonical=post.url,
        og_type="article",
        og_image=post.og_image,
        og_image_alt=post.og_image_alt,
        og_image_dims=image_dimensions(post.og_image_path),
        extra_head=extra_head,
        main_html=main_html,
        json_ld=json_ld,
    )


def render_markdown_mirror(post: Post) -> str:
    header_lines = [
        f"# {post.title}",
        "",
        f"> {post.description}" if post.description else "",
        f"- **Author:** {post.author}",
        f"- **Published:** {post.date_iso}",
        f"- **Canonical URL:** {post.url}",
    ]
    if post.categories:
        header_lines.append(f"- **Categories:** {', '.join(post.categories)}")
    if post.archived:
        header_lines.append(f"- **Status:** Historical archive ({post.date.year})")
    header = "\n".join(line for line in header_lines if line != "" or True)
    # Remove blank quote line when description is empty
    header = re.sub(r"\n{3,}", "\n\n", header).strip()
    return f"{header}\n\n---\n\n{post.body_md.lstrip()}"


def render_feed(posts: list[Post]) -> str:
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">',
        "<channel>",
        "<title>Kornia Blog</title>",
        f"<link>{SITE}/blog/</link>",
        "<description>Engineering reports, experiments, research explanations and community stories from the Kornia ecosystem</description>",
        "<language>en</language>",
        f'<atom:link href="{SITE}/blog/feed.xml" rel="self" type="application/rss+xml"/>',
    ]
    if posts:
        out.append(f"<lastBuildDate>{format_datetime(posts[0].date)}</lastBuildDate>")
    for post in posts[:30]:
        out += [
            "<item>",
            f"<title>{xml_escape(post.title)}</title>",
            f"<link>{xml_escape(post.url)}</link>",
            f'<guid isPermaLink="true">{xml_escape(post.url)}</guid>',
            f"<pubDate>{format_datetime(post.date)}</pubDate>",
        ]
        for cat in post.categories:
            out.append(f"<category>{xml_escape(cat)}</category>")
        out += [f"<description>{xml_escape(post.description or post.title)}</description>", "</item>"]
    out += ["</channel>", "</rss>", ""]
    return "\n".join(out)


def main() -> int:
    posts = load_posts()
    if not posts:
        print("error: no markdown posts found in blog/posts/", file=sys.stderr)
        return 1

    active_posts = [p for p in posts if not p.archived]
    archived_posts = [p for p in posts if p.archived]

    (BLOG_DIR / "index.html").write_text(
        render_index(active_posts, archived_count=len(archived_posts)), encoding="utf-8"
    )

    for idx, post in enumerate(active_posts):
        newer = active_posts[idx - 1] if idx > 0 else None
        older = active_posts[idx + 1] if idx + 1 < len(active_posts) else None
        out_dir = BLOG_DIR / post.slug
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "index.html").write_text(render_post(post, newer, older), encoding="utf-8")
        (out_dir / "index.md").write_text(render_markdown_mirror(post), encoding="utf-8")

    for post in archived_posts:
        out_dir = BLOG_DIR / post.slug
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "index.html").write_text(render_post(post, None, None), encoding="utf-8")
        (out_dir / "index.md").write_text(render_markdown_mirror(post), encoding="utf-8")

    (BLOG_DIR / "feed.xml").write_text(render_feed(active_posts), encoding="utf-8")
    print(
        f"blog built: {len(active_posts)} active, {len(archived_posts)} archived "
        "-> blog/index.html, blog/<slug>/index.html, blog/feed.xml"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
