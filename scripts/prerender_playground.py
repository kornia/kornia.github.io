#!/usr/bin/env python3
"""Pre-render static SEO & agent-friendly HTML and metadata for Playground pages.

Reads playground/registry.json and playground/models/index.json and updates:
  - playground/index.html (canonical host, OG card, JSON-LD, static operator/model catalog)
  - playground/pipelines/index.html (canonical host, OG card, JSON-LD, static overview)
  - playground/ops/*/index.html (175 pages: static operator docs, parameters, Python & Rust code)
  - playground/models/*/index.html (9 pages: static model docs, code snippets, valid Schema.org)

Idempotent: safe to re-run after regenerating playground pages or registry.json.
"""

from __future__ import annotations

import ast
import builtins
import html
import json
import re
import subprocess
from pathlib import Path

from playground_summary import operator_summary

ROOT = Path(__file__).resolve().parents[1]
PG_DIR = ROOT / "playground"
SITE = "https://www.kornia.org"
OG_IMAGE = f"{SITE}/assets/og-default.png"
OG_ALT = "Kornia — Open-source computer vision and robotics in PyTorch and Rust"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def stable_docs_url(url: str) -> str:
    if not url:
        return ""
    return url.replace("https://kornia.readthedocs.io/en/latest/", "https://kornia.readthedocs.io/en/stable/")


def build_content(registry: dict, models: list[dict]) -> dict:
    """Use the browser's renderer with default controls, then check every generated example."""
    result = subprocess.run(
        ["node", str(PG_DIR / "content.js")],
        input=json.dumps({"registry": registry, "models": models}),
        text=True, capture_output=True, check=True,
    )
    pages = json.loads(result.stdout)
    for op in registry["ops"]:
        if op["status"] == "unsupported":
            continue
        page = pages[op["slug"]]
        for language in ("python", "rust"):
            code = page[language]
            if code and re.search(r"{\w+}", code):
                raise ValueError(f"{op['id']}: unexpanded {language} parameter")
        tree = ast.parse(page["python"], filename=op["slug"])
        defined = {n.asname or n.name for n in ast.walk(tree) if isinstance(n, ast.alias)}
        defined.update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        if missing := used - defined - set(vars(builtins)):
            raise ValueError(f"{op['id']}: missing Python names {sorted(missing)}")
    return pages


def update_head_common(text: str, *, canonical: str, description: str, og_title: str, og_desc: str, prefix: str) -> str:
    text = re.sub(r"<title>.*?</title>", f"<title>{esc(og_title)}</title>", text, count=1)
    text = re.sub(r'<meta property="og:title" content="[^"]*">', f'<meta property="og:title" content="{esc(og_title)}">', text, count=1)
    text = re.sub(r'<meta property="og:url" content="[^"]*">', f'<meta property="og:url" content="{esc(canonical)}">', text, count=1)
    # Normalize canonical host to https://www.kornia.org/...
    text = re.sub(
        r'<link\s+rel="canonical"\s+href="[^"]+">',
        f'<link rel="canonical" href="{esc(canonical)}">',
        text,
        count=1,
    )
    # Trim meta description
    text = re.sub(
        r'<meta\s+name="description"\s+content="[^"]*">',
        f'<meta name="description" content="{esc(description)}">',
        text,
        count=1,
    )
    # Ensure theme-color & apple-touch-icon exist
    if 'name="theme-color"' not in text:
        text = text.replace(
            '<link rel="icon" type="image/svg+xml" href="/assets/kornia-logo-mini.svg">',
            '<meta name="theme-color" content="#1a1a2e">\n'
            '    <link rel="icon" type="image/svg+xml" href="/assets/kornia-logo-mini.svg">\n'
            f'    <link rel="apple-touch-icon" href="{prefix}assets/kornia-logo.png">',
            1,
        )
    elif 'rel="apple-touch-icon"' not in text:
        text = text.replace(
            '<link rel="icon" type="image/svg+xml" href="/assets/kornia-logo-mini.svg">',
            '<link rel="icon" type="image/svg+xml" href="/assets/kornia-logo-mini.svg">\n'
            f'    <link rel="apple-touch-icon" href="{prefix}assets/kornia-logo.png">',
            1,
        )

    # Update OG image, dimensions, alt, description & Twitter card
    text = re.sub(
        r'<meta\s+property="og:description"\s+content="[^"]*">',
        f'<meta property="og:description" content="{esc(og_desc)}">',
        text,
        count=1,
    )
    text = re.sub(
        r'<meta\s+property="og:image"\s+content="[^"]*">(?:\s*<meta\s+property="og:image:(?:width|height|alt)"\s+content="[^"]*">)*',
        f'<meta property="og:image" content="{OG_IMAGE}">\n'
        '    <meta property="og:image:width" content="1200">\n'
        '    <meta property="og:image:height" content="630">\n'
        f'    <meta property="og:image:alt" content="{esc(OG_ALT)}">',
        text,
        count=1,
    )
    text = re.sub(
        r'<meta\s+name="twitter:card"\s+content="[^"]*">',
        '<meta name="twitter:card" content="summary_large_image">',
        text,
        count=1,
    )
    text = re.sub(
        r'<meta\s+name="twitter:title"\s+content="[^"]*">',
        f'<meta name="twitter:title" content="{esc(og_title)}">',
        text,
        count=1,
    )
    text = re.sub(
        r'<meta\s+name="twitter:description"\s+content="[^"]*">',
        f'<meta name="twitter:description" content="{esc(og_desc)}">',
        text,
        count=1,
    )
    text = re.sub(
        r'<meta\s+name="twitter:image"\s+content="[^"]*">',
        f'<meta name="twitter:image" content="{OG_IMAGE}">',
        text,
        count=1,
    )
    return text


def defer_body_scripts(text: str) -> str:
    """Add defer to classic bottom <script src=...> tags while preserving execution order."""
    parts = text.split("</footer>", 1)
    if len(parts) != 2:
        return text
    before, after = parts

    def _add_defer(match: re.Match[str]) -> str:
        tag = match.group(0)
        if "defer" in tag or "async" in tag or 'type="module"' in tag:
            return tag
        return tag.replace("<script ", "<script defer ", 1)

    # Load the shared renderer before the widget on every generated entry point.
    after = re.sub(r'    <script defer src="[^"]*content\.js[^"]*"></script>\n', "", after)
    after = re.sub(
        r'<script (?:defer )?src="([^"]*?)(?:playground\.js)(?:\?[^"]*)?"></script>',
        r'<script defer src="\1content.js?v=20270103"></script>\n    <script defer src="\1playground.js?v=20270103"></script>',
        after,
    )
    after = re.sub(r'<script\s+src="[^"]+"\s*></script>', _add_defer, after)
    return before + "</footer>" + after


def upsert_json_ld(text: str, payload: dict) -> str:
    block = '    <script type="application/ld+json">\n' + json.dumps(payload, ensure_ascii=False, indent=2) + "\n    </script>"
    # Preserve the original formatting when the schema is unchanged.
    existing = re.search(r'<script type="application/ld\+json">(.*?)</script>', text, re.S)
    if existing and json.loads(existing[1]) == payload:
        return text
    if '<script type="application/ld+json">' in text:
        return re.sub(
            r'    <script type="application/ld\+json">.*?</script>',
            lambda _: block,
            text,
            count=1,
            flags=re.S,
        )
    return text.replace(
        '    <link rel="preconnect" href="https://fonts.googleapis.com">',
        block + '\n    <link rel="preconnect" href="https://fonts.googleapis.com">',
        1,
    )


def replace_section_content(text: str, section_id: str, inner_html: str) -> str:
    pattern = re.compile(
        rf'(<section\s+class="pg-detail"\s+id="{re.escape(section_id)}">).*?(</section>)',
        re.S,
    )
    return pattern.sub(lambda m: f"{m.group(1)}\n{inner_html}\n        {m.group(2)}", text, count=1)


def replace_catalog_content(text: str, inner_html: str) -> str:
    pattern = re.compile(r'(<nav\s+class="pg-side-list"\s+id="pg-catalog">).*?(</nav>)', re.S)
    return pattern.sub(lambda m: f"{m.group(1)}\n{inner_html}\n            {m.group(2)}", text, count=1)


def strip_top_noscript(text: str) -> str:
    return re.sub(r'\s*<noscript><section class="pg-static">.*?</section></noscript>', "", text, flags=re.S)


def render_op_article(op: dict, pkg_title: str, example: dict) -> str:
    name = op["name"]
    op_id = op["id"]
    summary = (op.get("summary") or op.get("reason") or f"Kornia operator {op_id}.").strip()
    doc_url = stable_docs_url(op.get("doc_url") or "")
    params = op.get("params") or []
    rust_code = example["rust"]
    if op["mode"] == "onnx":
        execution = "Runs locally with ONNX Runtime Web. The ONNX graph is available to download."
    else:
        execution = "This demo shows pre-rendered samples. Sign in to run the operator on the server."

    parts = [
        '            <article class="pg-static">',
        f"                <h1>{esc(name)}</h1>",
        f"                <p><code>{esc(op_id)}</code> ({esc(pkg_title)}) &mdash; {esc(summary)}</p>",
    ]

    parts.append(f"                <p>{execution}</p>")
    if params:
        rows = []
        for p in params:
            pname = esc(p.get("name", ""))
            default = esc(p.get("default", ""))
            if p.get("choices"):
                detail = "options: " + ", ".join(esc(o) for o in p["choices"])
            elif "min" in p and "max" in p:
                detail = f"range: {esc(p['min'])} to {esc(p['max'])}"
            else:
                detail = esc(p.get("type", ""))
            rows.append(f"                        <tr><td><code>{pname}</code></td><td><code>{default}</code></td><td>{detail}</td></tr>")
        parts += [
            "                <h2>Parameters</h2>",
            "                <table>",
            "                    <thead><tr><th>Parameter</th><th>Default</th><th>Constraints</th></tr></thead>",
            "                    <tbody>",
            *rows,
            "                    </tbody>",
            "                </table>",
        ]

    samples = ", ".join(
        f'<a href="{esc(url)}" download>{esc(url.rsplit("/", 1)[-1])}</a>'
        for url in re.findall(r"https://www\.kornia\.org/playground/[^\s]+", example["python"])
    )
    parts += [
        "                <h2>Python (PyTorch)</h2>",
        f'                <p>Run <code>pip install "kornia[io]"</code> and save {samples} beside the script.</p>',
        f"                <pre><code>{esc(example['python'])}</code></pre>",
    ]

    if rust_code:
        parts += [
            "                <h2>Rust (kornia-rs)</h2>",
            "                <p>Use this snippet inside a function returning <code>Result</code> with kornia-image, kornia-io and kornia-imgproc.</p>",
            f"                <pre><code>{esc(rust_code)}</code></pre>",
        ]

    links = ['<a href="../../">All playground operators</a>']
    if doc_url:
        links.append(f'<a href="{esc(doc_url)}">Kornia API reference</a>')
    links.append('<a href="../../pipelines/">Pipeline builder</a>')
    parts += [
        "                <h2>Resources</h2>",
        f"                <p>{' &middot; '.join(links)}</p>",
    ]
    parts.append('                <noscript><p class="pg-status pg-error">Interactive controls require JavaScript.</p></noscript>')
    parts.append("            </article>")
    return "\n".join(parts)


def render_model_article(model: dict) -> str:
    name = model["name"]
    model_id = ", ".join(model.get("api", [model["id"]]))
    task = model.get("task") or "Vision model"
    summary = (model.get("summary") or "").strip()
    doc_url = stable_docs_url(model.get("doc_url") or "")
    params = model.get("params") or ""
    size_mb = model.get("size_mb")
    lic = model.get("license") or ""
    note = (model.get("note") or "").strip()
    paper = model.get("paper") or {}

    parts = [
        '            <article class="pg-static">',
        f"                <h1>{esc(name)}</h1>",
        f"                <p><code>{esc(model_id)}</code> ({esc(task)}) &mdash; {esc(summary)}</p>",
    ]

    meta_items = []
    if params:
        meta_items.append(f"<li><strong>Architecture:</strong> {esc(params)}</li>")
    if size_mb is not None:
        meta_items.append(f"<li><strong>ONNX size:</strong> {esc(size_mb)} MB</li>")
    if lic:
        meta_items.append(f"<li><strong>License:</strong> {esc(lic)}</li>")
    if paper.get("title") and paper.get("url"):
        meta_items.append(f'<li><strong>Paper:</strong> <a href="{esc(paper["url"])}">{esc(paper["title"])}</a></li>')
    if meta_items:
        parts += ["                <h2>Model details</h2>", "                <ul>", *[f"                    {x}" for x in meta_items], "                </ul>"]
    if note:
        parts.append(f"                <p>{esc(note)}</p>")

    snippets = model.get("snippets") or []
    if snippets:
        parts.append("                <h2>Usage</h2>")
        for sn in snippets:
            label = sn.get("label") or sn.get("lang") or "Code"
            code = sn.get("code") or ""
            if code:
                parts.append(f"                <h3>{esc(label)}</h3>")
                parts.append(f"                <pre><code>{esc(code)}</code></pre>")

    links = ['<a href="../../">All playground operators &amp; models</a>']
    if doc_url:
        links.append(f'<a href="{esc(doc_url)}">Kornia API reference</a>')
    if model.get("url"):
        links.append(f'<a href="{esc(model["url"])}">Download ONNX model</a>')
    if model.get("source"):
        links.append(f'<a href="{esc(model["source"])}">Upstream repository</a>')
    parts += [
        "                <h2>Resources</h2>",
        f"                <p>{' &middot; '.join(links)}</p>",
        '                <noscript><p class="pg-status pg-error">Interactive browser inference requires JavaScript.</p></noscript>',
        "            </article>",
    ]
    return "\n".join(parts)


def render_playground_index_catalog(registry: dict) -> str:
    rank = {"live": 0, "frames": 0, "unsupported": 1}
    blocks = []
    for pkg in registry.get("packages", []):
        ops = sorted(
            [o for o in registry["ops"] if o["package"] == pkg["id"]],
            key=lambda o: (rank.get(o["status"], 1), o["name"].lower()),
        )
        if not ops:
            continue
        live_cnt = sum(1 for o in ops if o["status"] != "unsupported")
        items = "\n".join(
            (
                f'                    <li class="pg-row pg-row-{esc(o["status"])}"><a class="pg-row-name" href="ops/{esc(o["slug"])}/">{esc(o["name"])}</a></li>'
                if (PG_DIR / "ops" / o["slug"] / "index.html").exists()
                else f'                    <li class="pg-row pg-row-{esc(o["status"])}"><span class="pg-row-name">{esc(o["name"])}</span></li>'
            )
            for o in ops
        )
        blocks.append(
            f'                <section class="pg-pkg">\n'
            f'                    <h2>{esc(pkg["title"])} <span class="pg-pkg-count">{live_cnt}/{len(ops)}</span></h2>\n'
            f'                    <ul class="pg-list">\n{items}\n                    </ul>\n'
            f"                </section>"
        )
    return "\n".join(blocks)


def render_playground_index_article(registry: dict, models: list[dict]) -> str:
    ops = registry["ops"]
    model_links = "\n".join(
        f'                    <li><a href="models/{esc(m["slug"])}/">{esc(m["name"])}</a> &mdash; {esc(m.get("summary", ""))}</li>'
        for m in models
    )
    return "\n".join(
        [
            '            <article class="pg-static">',
            "                <h1>Kornia Vision Playground</h1>",
            f"                <p>{operator_summary(ops)} Explore {len(models)} pretrained models below.</p>",
            "                <h2>Pretrained models</h2>",
            "                <ul>",
            model_links,
            "                </ul>",
            "                <h2>Tools &amp; catalogs</h2>",
            '                <p><a href="pipelines/">Pipeline builder</a> &middot; <a href="../robot/">MuJoCo robot simulator</a> &middot; <a href="registry.json">Operator registry (JSON)</a> &middot; <a href="https://kornia.readthedocs.io/en/stable/">Kornia API docs</a></p>',
            '                <noscript><p class="pg-status pg-error">Interactive browser demos require JavaScript, but every operator and model page includes static parameters and code examples.</p></noscript>',
            "            </article>",
        ]
    )


def render_pipelines_article(models: list[dict]) -> str:
    model_links = "\n".join(
        f'                    <li><a href="../models/{esc(m["slug"])}/">{esc(m["name"])}</a> ({esc(m.get("task", ""))})</li>'
        for m in models
    )
    return "\n".join(
        [
            '            <article class="pg-static">',
            "                <h1>Kornia Pipeline Builder</h1>",
            "                <p>Chain Kornia image operators and pretrained neural vision models into a single graph, test the pipeline live on sample images or video clips in your browser, and export the composed pipeline as one ONNX file or copy equivalent PyTorch code.</p>",
            "                <h2>Supported models</h2>",
            "                <ul>",
            model_links,
            "                </ul>",
            "                <h2>Related tools</h2>",
            '                <p><a href="../">Vision operators playground</a> &middot; <a href="../../robot/">MuJoCo robot simulator</a> &middot; <a href="https://kornia.readthedocs.io/en/stable/onnx.html">Kornia ONNX docs</a></p>',
            '                <noscript><p class="pg-status pg-error">The interactive pipeline editor requires JavaScript.</p></noscript>',
            "            </article>",
        ]
    )


def apply_metadata(text: str, page: dict, prefix: str) -> str:
    text = update_head_common(
        text, canonical=page["url"], description=page["description"],
        og_title=page["title"], og_desc=page["description"], prefix=prefix,
    )
    return upsert_json_ld(text, page["schema"])


def main() -> int:
    registry = json.loads((PG_DIR / "registry.json").read_text(encoding="utf-8"))
    models_idx = json.loads((PG_DIR / "models/index.json").read_text(encoding="utf-8"))
    content = build_content(registry, models_idx["models"])
    pkg_titles = {p["id"]: p["title"] for p in registry.get("packages", [])}
    ops_by_slug = {o["slug"]: o for o in registry["ops"]}
    models_by_slug = {m["slug"]: m for m in models_idx["models"]}

    # 1. playground/index.html
    pg_index = PG_DIR / "index.html"
    txt = pg_index.read_text(encoding="utf-8")
    txt = apply_metadata(txt, content["index"], "../")
    txt = replace_catalog_content(txt, render_playground_index_catalog(registry))
    txt = replace_section_content(txt, "pg-ops", render_playground_index_article(registry, models_idx["models"]))
    txt = defer_body_scripts(txt)
    pg_index.write_text(txt, encoding="utf-8")

    # 2. playground/pipelines/index.html
    pipe_index = PG_DIR / "pipelines/index.html"
    txt = pipe_index.read_text(encoding="utf-8")
    pdesc = "Chain Kornia vision operators and models in your browser, test on images or video clips, and export as one ONNX graph or PyTorch code."
    txt = update_head_common(
        txt,
        canonical=f"{SITE}/playground/pipelines/",
        description=pdesc,
        og_title="Pipelines - Kornia Playground",
        og_desc=pdesc,
        prefix="../../",
    )
    txt = upsert_json_ld(
        txt,
        {
            "@context": "https://schema.org",
            "@graph": [
                {
                    "@type": "BreadcrumbList",
                    "itemListElement": [
                        {"@type": "ListItem", "position": 1, "name": "Kornia", "item": f"{SITE}/"},
                        {"@type": "ListItem", "position": 2, "name": "Playground", "item": f"{SITE}/playground/"},
                        {"@type": "ListItem", "position": 3, "name": "Pipelines", "item": f"{SITE}/playground/pipelines/"},
                    ],
                },
                {
                    "@type": "WebApplication",
                    "name": "Kornia Pipeline Builder",
                    "description": pdesc,
                    "url": f"{SITE}/playground/pipelines/",
                    "applicationCategory": "DeveloperApplication",
                    "operatingSystem": "Web",
                    "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
                },
            ],
        },
    )
    pipeline_models = [m for m in models_idx["models"] if m.get("url") and m["output"]["kind"] != "matches"]
    txt = replace_section_content(txt, "pg-ops", render_pipelines_article(pipeline_models))
    txt = defer_body_scripts(txt)
    pipe_index.write_text(txt, encoding="utf-8")

    # 3. playground/ops/*/index.html
    op_count = 0
    for page in sorted((PG_DIR / "ops").glob("*/index.html")):
        slug = page.parent.name
        op = ops_by_slug.get(slug)
        if not op:
            continue
        txt = page.read_text(encoding="utf-8")
        txt = apply_metadata(txt, content[slug], "../../../")
        txt = strip_top_noscript(txt)
        article = render_op_article(op, pkg_titles.get(op["package"], op["package"]), content[slug])
        txt = replace_section_content(txt, "pg-ops", article)
        txt = defer_body_scripts(txt)
        page.write_text(txt, encoding="utf-8")
        op_count += 1

    # 4. playground/models/*/index.html
    model_count = 0
    for page in sorted((PG_DIR / "models").glob("*/index.html")):
        slug = page.parent.name
        model = models_by_slug.get(slug)
        if not model:
            continue
        txt = page.read_text(encoding="utf-8")
        txt = apply_metadata(txt, content[slug], "../../../")
        txt = strip_top_noscript(txt)
        txt = replace_section_content(txt, "pg-ops", render_model_article(model))
        txt = defer_body_scripts(txt)
        page.write_text(txt, encoding="utf-8")
        model_count += 1

    print(f"prerender_playground: updated index, pipelines, {op_count} ops, {model_count} models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
