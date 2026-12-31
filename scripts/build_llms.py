#!/usr/bin/env python3
"""Generate llms.txt at the root of www.kornia.org (https://llmstxt.org/).

Usage:
    python3 scripts/build_llms.py

Reads blog/posts/*.md, playground/registry.json, playground/models/index.json,
and news.json so the index stays in sync with published content.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_blog  # noqa: E402

SITE = "https://www.kornia.org"


def build_llms_txt() -> str:
    posts = build_blog.load_posts()
    active_posts = [p for p in posts if not p.archived]
    archived_posts = [p for p in posts if p.archived]

    registry = json.loads((ROOT / "playground/registry.json").read_text(encoding="utf-8"))
    models_idx = json.loads((ROOT / "playground/models/index.json").read_text(encoding="utf-8"))
    ops = registry.get("ops", [])
    models = models_idx.get("models", [])
    live_ops = sum(1 for op in ops if op.get("status") != "unsupported")

    lines: list[str] = [
        "# Kornia",
        "",
        "> Open-source computer vision and spatial AI libraries for PyTorch and Rust, plus interactive browser playgrounds, visual-inertial SLAM, robotics tooling, and runnable tutorials.",
        "",
        "Install:",
        "- PyTorch (Python >= 3.11, PyTorch >= 2.5.1): `pip install kornia` (add `pip install \"kornia[io]\"` for NumPy and image I/O)",
        "- Rust: `cargo add kornia` (or specific crates such as `kornia-imgproc`, `kornia-io`, `kornia-3d`)",
        "",
        "## Documentation & Agent References",
        "",
        "- [Kornia PyTorch Docs (llms.txt)](https://kornia.readthedocs.io/en/latest/llms.txt): Concise API index and conventions for coding agents",
        "- [Kornia PyTorch Docs (llms-full.txt)](https://kornia.readthedocs.io/en/latest/llms-full.txt): Full reference guide for language models",
        "- [Kornia PyTorch API Documentation](https://kornia.readthedocs.io/en/stable/): Official Sphinx reference, guides, and export/compile support matrix",
        "- [kornia-rs Rust Docs](https://docs.rs/kornia/): Crate documentation on docs.rs",
        f"- [Kornia Tutorials (llms.txt)]({SITE}/tutorials/llms.txt): Index of runnable PyTorch and Rust notebooks",
        f"- [Kornia Tutorials]({SITE}/tutorials/): Interactive Colab-ready workflows and computer vision guides",
        "- [Bubbaloop Docs](https://www.kornia.org/bubbaloop/): Vision agent runtime for Jetson, Raspberry Pi, and Linux",
        "",
        "## Projects",
        "",
        f"- [Projects Overview]({SITE}/projects/): Summary of all Kornia ecosystem repositories with docs and source links",
        "- [kornia](https://github.com/kornia/kornia): Differentiable computer vision library for PyTorch (geometry, augmentation, filters, color, features, models)",
        "- [kornia-rs](https://github.com/kornia/kornia-rs): Low-level computer vision, image I/O, calibration, and 3D geometry in Rust (with Python bindings)",
        f"- [kornia-slam]({SITE}/slam/): Visual and visual-inertial SLAM / VIO in Rust built on kornia-rs (source: https://github.com/kornia/kornia-slam)",
        "- [bubbaloop](https://github.com/kornia/bubbaloop): Vision agent runtime connecting sensors, models, and MCP tools on Jetson and Raspberry Pi",
        "- [vision-rt](https://github.com/kornia/vision-rt): Real-time neural vision with TensorRT on NVIDIA Jetson Orin from Rust",
        "- [sensor-rt](https://github.com/kornia/sensor-rt): Real-time camera, stereo, and IMU sensor drivers in Rust",
        "",
        "## Interactive Tools",
        "",
        f"- [Vision Playground]({SITE}/playground/): {len(ops)} Kornia operators ({live_ops} live in-browser via ONNX Runtime Web) with Python, Rust, and ONNX exports",
        f"- [Pipeline Builder]({SITE}/playground/pipelines/): Chain vision operators and models in the browser and export as one ONNX graph",
        f"- [Robot Simulator]({SITE}/robot/): MuJoCo WebAssembly robot simulator with live Kornia vision pipelines and ground-truth depth",
        "",
        "## Playground Models",
        "",
    ]

    for m in models:
        lines.append(
            f"- [{m['name']}]({SITE}/playground/models/{m['slug']}/): {m.get('summary', '').strip()} (API: `{m['id']}`)"
        )

    lines += [
        "",
        "## Blog",
        "",
        f"- [Blog Index]({SITE}/blog/): Engineering notes from the Kornia community",
    ]
    for p in active_posts:
        desc = p.description or p.title
        lines.append(
            f"- [{p.title}]({SITE}/blog/{p.slug}/index.md): {desc} ({p.date_iso}; HTML: {p.url})"
        )

    lines += [
        "",
        "## News, Community & Sponsorship",
        "",
        f"- [News & Releases]({SITE}/news/): Chronological releases, milestones, and historical announcements",
        f"- [Community]({SITE}/community/): Discord, GitHub Discussions, contributing, and GSoC programmes",
        f"- [Sponsor Kornia]({SITE}/sponsor/): Non-profit sponsorship tiers and Open Collective funding",
        "",
        "## Machine-Readable Feeds & Catalogs",
        "",
        f"- [Playground Operator Registry (JSON)]({SITE}/playground/registry.json): Full structured metadata, parameters, Python/Rust snippets, and ONNX URLs for all {len(ops)} operators",
        f"- [Playground Models Index (JSON)]({SITE}/playground/models/index.json): Metadata, sizes, licenses, and code snippets for all {len(models)} browser/server models",
        f"- [News Feed (JSON)]({SITE}/news.json): Structured release notes and announcements",
        f"- [Ecosystem Stats (JSON)]({SITE}/stats.json): GitHub star/contributor counts and PyPI download stats",
        f"- [News RSS Feed]({SITE}/feed.xml): RSS 2.0 feed of ecosystem releases and news",
        f"- [Blog RSS Feed]({SITE}/blog/feed.xml): RSS 2.0 feed of active engineering blog posts",
        f"- [Sitemap]({SITE}/sitemap.xml): XML sitemap of all public www.kornia.org pages",
        "",
        "## Optional",
        "",
        f"- [Historical Blog Archive ({len(archived_posts)} posts, 2019-2021)]({SITE}/news/): Preserved release announcements and early posts under `/blog/<slug>/`",
    ]
    for p in archived_posts:
        lines.append(f"- [{p.title}]({SITE}/blog/{p.slug}/index.md): Archived {p.date_iso} (HTML: {p.url})")

    return "\n".join(lines) + "\n"


def main() -> int:
    content = build_llms_txt()
    out = ROOT / "llms.txt"
    out.write_text(content, encoding="utf-8")
    print(f"llms.txt: {len(content.splitlines())} lines written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
