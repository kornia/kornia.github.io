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
BLOG_VER = "20261228"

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
        return f"{SITE}/assets/kornia-logo.png"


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
                body_md=body,
                body_html=body_html,
                toc_html=toc_html,
                reading_minutes=estimate_reading_minutes(body),
                source_path=path,
            )
        )
    posts.sort(key=lambda p: (p.date, p.slug), reverse=True)
    return posts


def sponsor_rail(prefix: str) -> str:
    return f'''            <aside class="site-rail" aria-label="Sponsors">
                <div class="site-sponsors">
                    <p class="site-sponsors__title">Sponsors</p>
                    <p>Your logo can be here &mdash; we welcome sponsors who help keep Kornia free and maintained.</p>
                    <p>You may <a href="https://opencollective.com/kornia" target="_blank" rel="noopener">directly sponsor</a> or contact us through <a href="mailto:sponsor@kornia.org">sponsor@kornia.org</a>.</p>
                    <p><a class="site-sponsors__more" href="{prefix}sponsor/">What sponsorship funds &rarr;</a></p>
                </div>
            </aside>'''


def render_page(
    *,
    prefix: str,
    blog_prefix: str,
    title: str,
    description: str,
    canonical: str,
    og_type: str,
    og_image: str,
    extra_head: str,
    main_html: str,
    json_ld: dict,
) -> str:
    esc = html.escape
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
    <meta property="og:image" content="{esc(og_image)}">

    <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:site" content="@kornia_foss">
    <meta name="twitter:title" content="{esc(title)}">
    <meta name="twitter:description" content="{esc(description)}">
    <meta name="twitter:image" content="{esc(og_image)}">
{extra_head}
    <link rel="stylesheet" href="{prefix}styles.css?v={STYLES_VER}">
    <link rel="stylesheet" href="{blog_prefix}blog.css?v={BLOG_VER}">
    {GOOGLE_FONTS}
    {FA_CSS}
    <script type="application/ld+json">
{ld_json}
    </script>
    <script src="{prefix}theme.js?v={THEME_VER}"></script>
</head>
<body>
{sync_header.header(prefix)}

{main_html}

{sync_header.footer(prefix)}

    <script src="{prefix}site.js?v={SITE_JS_VER}"></script>
    <script src="{prefix}script.js?v={SCRIPT_JS_VER}"></script>
    <script src="{blog_prefix}blog.js?v={BLOG_VER}"></script>
    <script src="{prefix}dashboard/firebase-config.js?v={FIREBASE_VER}"></script>
    <script type="module" src="{prefix}auth.js?v={AUTH_JS_VER}"></script>
</body>
</html>
'''


def render_index(posts: list[Post], archived_count: int = 0) -> str:
    esc = html.escape
    all_cats = sorted({c for p in posts for c in p.categories})

    tag_buttons = [
        '<button type="button" class="news-tag is-active" data-tag="all" aria-pressed="true">All</button>'
    ]
    for cat in all_cats:
        tag_buttons.append(
            f'<button type="button" class="news-tag" data-tag="{esc(cat)}" aria-pressed="false">{esc(cat)}</button>'
        )
    tags_html = (
        f'                        <div class="news-tags" id="blog-tags" role="group" aria-label="Filter by category">\n'
        f'                            {"".join(tag_buttons)}\n'
        f'                        </div>\n'
        if len(posts) > 1
        else ""
    )
    archive_note = (
        '                        <p class="blog-archive-link">Looking for 2019&ndash;2021 release notes and early announcements? '
        'They are indexed in <a href="../news/">News &rarr;</a></p>\n'
        if archived_count
        else ""
    )

    cards: list[str] = []
    for p in posts:
        cats_attr = ",".join(p.categories)
        search_blob = f"{p.title} {p.description} {' '.join(p.categories)}"
        chips = "".join(f'<span class="blog-chip">{esc(c)}</span>' for c in p.categories)
        if p.image:
            logo_cls = " blog-card__thumb--logo" if "logo" in p.image.lower() else ""
            thumb_html = (
                f'                            <a class="blog-card__thumb{logo_cls}" href="{esc(p.slug)}/" tabindex="-1" aria-hidden="true">\n'
                f'                                <img src="images/{esc(p.image)}" alt="" loading="lazy">\n'
                f'                            </a>\n'
            )
            card_cls = "blog-card"
        else:
            thumb_html = ""
            card_cls = "blog-card blog-card--no-thumb"

        cards.append(
            f'''                    <li data-categories="{esc(cats_attr)}" data-search="{esc(search_blob)}">
                        <article class="{card_cls}">
{thumb_html}                            <div class="blog-card__body">
                                <div class="blog-meta">
                                    <time datetime="{p.date_iso}">{esc(p.date_human)}</time>
                                    <span class="blog-meta__sep" aria-hidden="true">&middot;</span>
                                    <span>{p.reading_minutes} min read</span>
                                    {chips}
                                </div>
                                <h2><a href="{esc(p.slug)}/">{esc(p.title)}</a></h2>
                                <p class="blog-card__desc">{esc(p.description)}</p>
                                <a class="blog-card__more" href="{esc(p.slug)}/">Read post &rarr;</a>
                            </div>
                        </article>
                    </li>'''
        )

    blog_subtitle = "Engineering reports, experiments, research explanations and community stories from the Kornia ecosystem."
    main_html = f'''    <main class="subpage blog-page">
        <section class="page-head">
            <div class="page-head-inner page-head-row">
                <div>
                    <h1>Blog</h1>
                    <p>{blog_subtitle}</p>
                </div>
                <div class="news-tools">
                    <label class="news-search"><i class="fas fa-search" aria-hidden="true"></i><input type="search" id="blog-search" placeholder="Search posts" autocomplete="off"></label>
                    <a class="btn btn-secondary" href="feed.xml"><i class="fas fa-rss" aria-hidden="true"></i> RSS</a>
                </div>
            </div>
        </section>
        <div class="rail-layout">
            <div class="rail-main">
                <section class="blog-body">
                    <div class="blog-inner">
{tags_html}                        <ol class="blog-list" id="blog-list">
{chr(10).join(cards)}
                        </ol>
                        <p class="blog-empty" id="blog-empty" hidden>No posts match. Clear the search or pick another category.</p>
{archive_note}                    </div>
                </section>
            </div>
{sponsor_rail("../")}
        </div>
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
        description=blog_subtitle,
        canonical=f"{SITE}/blog/",
        og_type="website",
        og_image=f"{SITE}/assets/kornia-logo.png",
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
        <div class="rail-layout">
            <div class="rail-main">
                <section class="blog-body">
                    <div class="blog-inner">
{archive_banner}{toc_block}                        <article class="blog-article">
{post.body_html}
                        </article>{pager_html}
                    </div>
                </section>
            </div>
{sponsor_rail("../../")}
        </div>
    </main>'''

    extra_head = f'    <meta property="article:published_time" content="{post.date_iso}">\n'
    author_type = "Organization" if "kornia" in post.author.lower() else "Person"
    json_ld = {
        "@context": "https://schema.org",
        "@type": "BlogPosting",
        "headline": post.title,
        "description": post.description,
        "datePublished": post.date_iso,
        "author": {"@type": author_type, "name": post.author},
        "publisher": {"@type": "Organization", "name": "Kornia", "url": f"{SITE}/"},
        "image": post.og_image,
        "mainEntityOfPage": {"@type": "WebPage", "@id": post.url},
    }

    return render_page(
        prefix="../../",
        blog_prefix="../",
        title=f"{post.title} - Kornia Blog",
        description=post.description or post.title,
        canonical=post.url,
        og_type="article",
        og_image=post.og_image,
        extra_head=extra_head,
        main_html=main_html,
        json_ld=json_ld,
    )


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

    for post in archived_posts:
        out_dir = BLOG_DIR / post.slug
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "index.html").write_text(render_post(post, None, None), encoding="utf-8")

    (BLOG_DIR / "feed.xml").write_text(render_feed(active_posts), encoding="utf-8")
    print(
        f"blog built: {len(active_posts)} active, {len(archived_posts)} archived "
        "-> blog/index.html, blog/<slug>/index.html, blog/feed.xml"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
