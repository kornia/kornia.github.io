# kornia.org/playground

The Playground runs exported operators locally with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/).
Frame-based demos show pre-rendered previews and offer server execution after sign-in.
The catalog also lists unsupported operators and explains why no demo is available.
Operator pages include PyTorch examples and, where available, Rust equivalents.

```
playground/
  index.html          the shell: operator list on the left, the selected demo in the middle, page tools right
  ops/<slug>/         GENERATED: the same shell with one operator preselected (deep links, SEO)
  pipelines/          the pipeline builder (same shell; see below)
  playground.css      styles on top of ../styles.css tokens
  content.js          shared browser and static page metadata and example generation
  playground.js       sidebar, routing and the widget, driven by registry.json
  models.js           the Models section: loading with progress, task-specific decoding and drawing
  pipeline.js         the pipeline builder: compose, run, export
  vendor/onnx.proto   the ONNX schema protobuf.js parses in the browser
  registry.json       GENERATED: operators, status, parameters, graph paths, frame sweeps, snippets
  graphs/<slug>/      GENERATED: one .onnx per discrete-parameter value
  frames/<slug>/      GENERATED: fallback frames for operators that cannot export
  images/             GENERATED: 256 px sample images + thumbnails
  videos/             GENERATED: three 4-second 256 px clips (mp4 + webm) + posters
  models/             GENERATED: models/index.json, the small vendored .onnx files, COCO labels, one page per model
  home/               GENERATED: kornia.geometry.transform.affwarp.warp_affine_256x256.onnx for the homepage demo
```

## How a widget works

- Slider parameters (`Live`) are graph inputs, so one graph serves every slider position.
- Discrete parameters (`Select`, e.g. `kernel_size`) cannot be graph inputs; each value is its own
  graph and the widget downloads only the one selected.
- Graphs are exported with dynamic batch, height and width when the operator allows it, so the
  downloaded file runs on real images. Operators that specialise their shapes fall back to a fixed
  `1x3x256x256` graph; the page says which.
- Operators that read tensor values in Python (canny's threshold check) cannot export. `build.py`
  renders `FRAME_STEPS` frames along their first parameter instead, and the widget scrubs them.
- Random augmentations keep their sampling inside the graph (`RandomUniformLike`), so "Re-roll"
  runs it again with new parameters. The ONNX RNG is not seedable from the page.
- Outputs outside `[0, 1]` (Lab, HSV, Laplacian, integral image) are min-max normalised for display
  and the caption says so.
- The sample image is drawn to a 256x256 canvas, converted to a `(1, 3, 256, 256)` float tensor,
  and the output tensor is written back to a canvas. Local ONNX execution keeps the input in the browser.

## Catalog rules

`build.py` lists every public callable of `kornia.filters`, `kornia.color`, `kornia.enhance`,
`kornia.morphology`, `kornia.geometry.transform` and `kornia.augmentation`, with these rules:

- A function and its `nn.Module` form are one entry, the function. The module form appears as the
  second Python block on the page (`MODULE_FORMS` in `specs.py`, plus a name match for classes
  whose snake_case function is also public).
- Kernel and matrix builders, enums, base classes and tuple-returning helpers are left out
  (`HIDDEN`): they do not process an image.
- Everything else without a spec is greyed out with a reason from `UNSUPPORTED_REASONS`, "does not
  export to ONNX yet" when kornia's export survey (`docs/source/_data/export_support.json` in the
  kornia repo, if checked out next to this one) says so, or "no demo yet". 3D operators and the
  augmentations are listed for later phases.

## Rust snippets

`Rust` in a spec holds the kornia-rs call; the page adds the prelude that loads the sample with
`kornia_io` and allocates the output image. Signatures follow `kornia-imgproc` 0.2.0 on docs.rs;
only operators with a Rust example show the Rust tab.

## Models

Models with a graph URL in `models/index.json` can run in the browser and offer an ONNX download.
Server execution requires sign-in. The server receives the selected frame or pair of frames and
returns task-specific predictions such as boxes, matches or a PNG.

## Pipelines

`pipelines/` is a graph editor. A pipeline is a directed acyclic graph of nodes with typed ports: inputs (an image,
a mask, boxes, keypoints), operators from `registry.json`, models that run in the browser, and outputs. Edges join
compatible ports; branches split and join; a graph can have several inputs and outputs. The editor composes the
operators' ONNX graphs into one ONNX graph following the edges (protobuf.js over `vendor/onnx.proto`), runs it with
onnxruntime-web, and exports it as one file or as a `torch.nn.Module` in Python. Geometric augmentations carry
mask, boxes and keypoints ports (their `graphs_multi` in the registry); the sample images' annotations come from
`annotations/`. Pipelines live in localStorage as version-2 documents (`nodes`, `edges`); version-1 lists of steps
are migrated on load. The dashboard syncs them to the account.


## Theme

`theme.js` (loaded in every page's `<head>`, before paint) applies the stored light/dark choice, or nothing,
in which case the CSS follows the system preference. The colours are tokens in `styles.css`; the dark theme
redefines them under `[data-theme="dark"]` and a `prefers-color-scheme` block. Code blocks and canvases
keep their own colours in both themes.

## Regenerating

Run from a checkout of kornia (the exported graphs are only as current as that checkout):

```bash
# from a checkout of the private kornia-backend repository, with KORNIA_SITE pointing here
python build/build.py              # everything (~10 min on CPU)
```

After updating the registry or model index, run these commands from the website root with Node.js and Python 3:

```bash
python3 -m pip install markdown  # build_llms.py reads the blog through build_blog.py
python3 scripts/prerender_playground.py
python3 scripts/build_llms.py
python3 .github/scripts/check_site.py
```

Use direct Sphinx page and symbol links in `doc_url`. For volume operations requiring a matrix or box,
`setup` holds the Python statements that construct it from the selected parameters.
The pre-renderer checks Python syntax, undefined names and unresolved template parameters.

Then serve the repository root (`python -m http.server`) and open `/playground/`; `file://` will
not work because the page fetches `registry.json` and the graphs.

`build.py` refuses to publish a graph that fails `onnx.checker` or whose onnxruntime output
disagrees with eager PyTorch (also at a second batch and image size for dynamic graphs); such an
operator falls back to frames and the reason is printed. The onnxruntime-web version is pinned in
`index.html`, `build/op_template.html` and `ORT_WEB_VERSION` in `build.py`; bump all three together.

### Checking Python and ONNX outputs

From the website root, use Node.js and a Python 3.12 environment to run the same check as CI.

```bash
python3 -m pip install torch==2.15.0 "kornia[io]==0.10.0" onnxruntime==1.29.0
python3 scripts/playground_parity.py
```

The check runs the rendered examples for the operators in `CHECK` against their shipped graphs.
It covers all discrete choices, live slider endpoints and the default samples, including the 48³
phantom. Color checks also exercise achromatic pixels. Each result must be finite and agree with
Python within absolute and relative tolerances of 0.0001.

To rebuild just the graphs in `REFRESH`, install `onnx==1.22.0` and run
`python3 scripts/playground_parity.py --export` before regenerating the pages. The script updates
each refreshed operator's export versions, sizes and cache key in the registry. Other operators
inherit the catalog versions. After a full catalog export, preserve the example setup and control
definitions and rerun these checks. Older distance-transform and edge-threshold downloads remain
available at their original URLs for existing links.

## Adding an operator

Append a `Spec` to `SPECS` in `build/specs.py`: the operator id, a one-line summary, the parameter
list, a lambda that calls kornia on the image (live parameters arrive as `(1,)` tensors, selects as
Python values), the call as a snippet template, optionally its module form and Rust call. Run the
build for that operator and open its page.

## Homepage examples

The homepage links directly to the live operators. Its static examples and copyable code
live in the root `index.html`. The tram comes from the Kornia 0.10.0 release. The church
views are reduced versions of the WxBS 1.1 kn-church pair (Mishkin, Matas, Perdoch and
Lenc, *WxBS: Wide Baseline Stereo Generalizations*, BMVC 2015). Geometry uses the same
side view as Matching. Run the Geometry example with that file to regenerate
`assets/rectified.png`. When adjusting the four corners, update the SVG overlay too.

## Sample clips

Three 4-second clips from Wikimedia Commons (public domain and CC0; authors and links in
`build/samples/videos/README.md`). `build/videos.py` cuts them to a 256 px centre crop with
ffmpeg; the source downloads are git-ignored. On a live operator or a pipeline the clip is drawn
frame by frame to the input canvas and the graph runs on every frame, as fast as it allows; the
status line shows the resulting frame rate. Frame-mode operators have no clip buttons.

## Sample images

From the [Kodak Lossless True Color Image Suite](https://r0k.us/graphics/kodak/), released for
unrestricted usage.


The generator (operator specs, model exports, sample sources) lives in the private `kornia-backend` repository under `build/`; it writes the generated files above into this checkout. `CREDITS.md` lists the sample image and clip sources.
