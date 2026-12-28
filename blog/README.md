# Kornia Blog

Source posts live as plain Markdown files in `blog/posts/` and images live in `blog/images/`.

## Adding a new post

1. Create `blog/posts/YYYY-MM-DD-your-slug.md` with frontmatter:

   ```markdown
   ---
   title: Your Post Title
   date: 2026-12-28
   description: One-sentence summary shown on the listing page and link previews.
   categories: [release]
   image: optional_image_in_blog_images.png
   author: The Kornia team
   ---

   Write your post in Markdown. Reference images as `![Alt text](../images/your_image.png)`.

   Set `archived: true` in frontmatter to keep an older announcement live at `/blog/<slug>/` while excluding it from `/blog/index.html`, `/blog/feed.xml`, and active post prev/next navigation.
   ```

2. Build the static HTML pages and RSS feed:

   ```bash
   python3 scripts/build_blog.py
   python3 scripts/build_sitemap.py
   ```

3. Preview locally (`python3 -m http.server 8000` from the repo root) and open `http://localhost:8000/blog/`.
