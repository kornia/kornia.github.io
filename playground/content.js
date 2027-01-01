// Shared by the browser widget and the static HTML build. No DOM or network access.
(function () {
  "use strict";

  const RUST_VERSION = "0.2.0";

  function fmt(value, param) {
    if (param.type === "int") return String(Math.round(value));
    if (param.type === "str") return String(value);
    const s = Number(value).toFixed(4);
    return s.replace(/\.?0+$/, "") || "0";
  }

  // Both Python and Rust distinguish float parameters from integer values.
  function formatLiteral(value, param) {
    const s = fmt(value, param);
    return param.type === "float" && s.indexOf(".") === -1 ? s + ".0" : s;
  }

  function fill(template, values) {
    return template.replace(/\{(\w+)\}/g, function (m, key) { return key in values ? values[key] : m; });
  }

  function snippetValues(op, state) {
    const values = { img: "img", guide: "guide" };
    op.params.forEach(function (p) {
      values[p.name] = formatLiteral(state.params[p.name], p);
      // predefined kernels: {kernel_literal} expands to the tensor literal of the chosen kernel
      if (p.literals) values[p.name + "_literal"] = p.literals[state.params[p.name]];
      // values derived from a choice for the snippet, e.g. {strength_one_minus} -> 1 - strength
      if (p.derived) {
        // JSON preserves keys like "0.0" even though JS stringifies the value as "0".
        const key = Object.keys(p.derived).find(k => k === String(state.params[p.name]) ||
          (p.type !== "str" && Number(k) === Number(state.params[p.name])));
        const d = p.derived[key] || {};
        for (const k in d) values[p.name + "_" + k] = d[k];
      }
    });
    return values;
  }

  function pythonSnippet(op, state, registry) {
    const values = snippetValues(op, state);
    if (op.input_kind === "volume") return volumeSnippet(op, state, registry, values);
    const image = registry.images.find(function (im) { return im.id === state.image; });
    const lines = ["import torch", "import kornia", "from kornia.io import load_image", ""];
    if (image) {
      lines.push("# the " + registry.size + " px sample shown in the playground (\"" + image.label + "\"):");
      lines.push("# https://www.kornia.org/playground/" + image.file);
      lines.push("img = load_image(\"" + image.id + ".png\")[None]  # (1, 3, " + registry.size + ", " + registry.size + ") float in [0, 1]");
    } else {
      lines.push("img = load_image(\"my_photo.png\")[None]  # your own image: (1, 3, H, W) float in [0, 1]");
    }
    lines.push("");
    if (op.guidance) {
      lines.push("# the fixed guidance image (\"" + op.guidance.label + "\"): https://www.kornia.org/playground/" + op.guidance.file);
      lines.push("guide = load_image(\"" + op.guidance.id + ".png\")[None]");
      lines.push("");
    }
    if (state.kind === "video") {
      const v = (registry.videos || []).find(function (x) { return x.id === state.image; });
      if (v) lines.push("# in the playground the same call runs on every frame of " + v.mp4.split("/").pop() + " (" + v.license + ")");
    }
    return pythonCalls(op, values, lines);
  }

  function pythonCalls(op, values, lines) {
    if (op.stochastic) lines.push("torch.manual_seed(0)  # the browser draws its own random parameters");
    lines.push("out = " + fill(op.snippet, values));
    if (op.module_snippet) {
      lines.push("");
      lines.push("# the same operator as an nn.Module, e.g. inside nn.Sequential:");
      lines.push("out = " + fill(op.module_snippet, values));
    }
    return lines.join("\n");
  }

  function rustSnippet(op, state, registry) {
    const r = op.rust;
    if (!r) return null;
    const values = {};
    op.params.forEach(function (p) { values[p.name] = formatLiteral(state.params[p.name], p); });
    const image = registry.images.find(function (im) { return im.id === state.image; });
    const fitToGuide = !image && !!op.guidance;
    const size = r.out_size ? fill(r.out_size, values) : "img.size()";
    const needsImageSize = fitToGuide || (size + "\n" + r.call.join("\n")).indexOf("ImageSize") !== -1;
    const imageUse = needsImageSize ? "kornia_image::{Image, ImageSize}" : "kornia_image::Image";
    const extraUses = fitToGuide
      ? [
          "kornia_imgproc::crop::crop_image",
          "kornia_imgproc::interpolation::InterpolationMode",
          "kornia_imgproc::resize::resize"
        ]
      : [];
    const uses = [imageUse, "kornia_io::functional::read_image_any_rgb8"].concat(r.use, extraUses).filter(function (u, i, arr) {
      return arr.indexOf(u) === i;
    });
    const lines = uses.map(function (u) { return "use " + u + ";"; });
    lines.push("");
    if (image) {
      lines.push("// kornia-rs " + RUST_VERSION + ". The same " + registry.size + " px sample (\"" + image.label + "\"):");
      lines.push("// https://www.kornia.org/playground/" + image.file);
    } else {
      lines.push("// kornia-rs " + RUST_VERSION + ", on your own image:");
    }
    lines.push("let img = read_image_any_rgb8(\"" + (image ? image.id : "my_photo") + ".png\")?.into_inner();  // Image<u8, 3>");
    if (r.input_range === "0..255") {
      lines.push("let img = img.cast::<f32>()?;                                // Image<f32, 3> in [0, 255]");
    } else {
      lines.push("let img = img.cast_and_scale::<f32>(1.0 / 255.0)?;           // Image<f32, 3> in [0, 1]");
    }
    if (op.guidance) {
      lines.push("// the fixed guidance image (\"" + op.guidance.label + "\"): https://www.kornia.org/playground/" + op.guidance.file);
      lines.push("let img2 = read_image_any_rgb8(\"" + op.guidance.id + ".png\")?.into_inner()");
      lines.push(r.input_range === "0..255" ? "    .cast::<f32>()?;" : "    .cast_and_scale::<f32>(1.0 / 255.0)?;");
      if (fitToGuide) {
        lines.push("// scale and center-crop to match the guidance image (as in the playground preview)");
        lines.push("let (src, dst) = (img.size(), img2.size());");
        lines.push("let scale = (dst.width as f32 / src.width as f32).max(dst.height as f32 / src.height as f32);");
        lines.push("let scaled_size = ImageSize {");
        lines.push("    width: ((src.width as f32 * scale).round() as usize).max(dst.width),");
        lines.push("    height: ((src.height as f32 * scale).round() as usize).max(dst.height),");
        lines.push("};");
        lines.push("let mut scaled = Image::<f32, 3>::from_size_val(scaled_size, 0.0)?;");
        lines.push("resize(&img, &mut scaled, InterpolationMode::Bilinear)?;");
        lines.push("let mut cropped = Image::<f32, 3>::from_size_val(dst, 0.0)?;");
        lines.push("crop_image(");
        lines.push("    &scaled,");
        lines.push("    &mut cropped,");
        lines.push("    (scaled_size.width - dst.width) / 2,");
        lines.push("    (scaled_size.height - dst.height) / 2,");
        lines.push(")?;");
        lines.push("let img = cropped;");
      }
    }
    lines.push("let mut out = Image::<f32, " + r.channels + ">::from_size_val(" + size + ", 0.0)?;");
    r.call.forEach(function (line) { lines.push(fill(line, values)); });
    if (r.note) lines.push("// " + r.note);
    return lines.join("\n");
  }


  function volumeSnippet(op, state, registry, values) {
    const vol = state.volume || registry.volumes[0];
    const n = vol.size;
    values.img = "vol";
    const lines = [
      "import numpy as np", "import torch", "import kornia", "",
      "# Download " + vol.label + " (float32, D × H × W) from https://www.kornia.org/playground/" + vol.file,
      'vol = torch.from_numpy(np.fromfile("' + vol.file.split("/").pop() + '", np.float32).reshape(1, 1, ' + [n, n, n].join(", ") + "))", ""
    ];
    if (op.setup) op.setup.forEach(line => lines.push(fill(line, values)));
    return pythonCalls(op, values, lines);
  }

  // Build exactly the same head on a direct request, a sidebar click and history traversal.
  function metadata(item, kind) {
    const home = "https://www.kornia.org/";
    const root = home + "playground/";
    const model = kind === "models";
    const detail = item && item.status !== "unsupported";
    const url = detail ? root + kind + "/" + item.slug + "/" : root;
    const name = detail ? item.name : "Kornia Vision Playground";
    const title = item ? item.name + " - Kornia Playground" : "Computer Vision Playground for PyTorch and Rust | Kornia";
    const crumbs = [["Kornia", home], ["Playground", root]];
    let description = "Explore Kornia computer vision operators and pretrained models. Try browser demos, inspect PyTorch and Rust examples, and build ONNX pipelines.";
    let entity = {
      "@type": "CollectionPage", name, description, url,
      isPartOf: { "@type": "WebSite", name: "Kornia", url: home }
    };
    if (detail) {
      crumbs.push([name, url]);
      const summary = item.summary.trim();
      let actions;
      if (model) {
        actions = item.url ? "Run in your browser or download ONNX." : "Run on the server after signing in.";
      } else {
        const mode = item.mode === "onnx" ? "Run locally with ONNX" : "Preview samples or sign in to run on the server";
        actions = mode + ". Includes " + (item.rust ? "Python and Rust" : "Python") + " code.";
      }
      const subject = model ? name : item.id;
      const firstSentence = summary.split(". ")[0].replace(/\.?$/, ".");
      const full = subject + " — " + firstSentence + " " + actions;
      description = full.length <= 160 ? full : subject + " — " + actions;
      entity = {
        "@type": model ? ["SoftwareApplication", "SoftwareSourceCode"] : "SoftwareSourceCode",
        name: item.api ? name : item.id, alternateName: name, description: summary, url,
        codeRepository: "https://github.com/kornia/kornia", programmingLanguage: "Python",
        runtimePlatform: "PyTorch", license: "https://www.apache.org/licenses/LICENSE-2.0",
        isPartOf: { "@type": "SoftwareApplication", name: "Kornia", url: home, applicationCategory: "DeveloperApplication" }
      };
      if (model) Object.assign(entity, {
        applicationCategory: "DeveloperApplication", operatingSystem: "Web",
        offers: { "@type": "Offer", price: "0", priceCurrency: "USD" }
      });
    }
    const breadcrumb = {
      "@type": "BreadcrumbList",
      itemListElement: crumbs.map(([name, item], i) => ({ "@type": "ListItem", position: i + 1, name, item }))
    };
    return { title, url, description, schema: { "@context": "https://schema.org", "@graph": [breadcrumb, entity] } };
  }

  if (typeof window === "undefined") {
    const { registry, models } = JSON.parse(require("fs").readFileSync(0, "utf8"));
    const pages = { index: metadata() };
    for (const model of models) pages[model.slug] = metadata(model, "models");
    for (const op of registry.ops) {
      if (op.status === "unsupported") continue;
      const params = Object.fromEntries(op.params.map(p => [p.name, p.default]));
      const state = { image: registry.images[0].id, kind: "image", params };
      pages[op.slug] = {
        ...metadata(op, "ops"),
        python: pythonSnippet(op, state, registry),
        rust: rustSnippet(op, state, registry)
      };
    }
    process.stdout.write(JSON.stringify(pages));
  } else {
    window.PGContent = { fmt, fill, values: snippetValues, pythonSnippet, rustSnippet, metadata };
  }
})();
