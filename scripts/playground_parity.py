#!/usr/bin/env python3
"""Compare the Playground's rendered Python examples with the shipped ONNX graphs.

Run from the website root. --export also rebuilds the selected graphs before
checking them. See playground/README.md for the CPU environment.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import itertools
import json
import tempfile
from contextlib import chdir
from pathlib import Path

import kornia
import numpy as np
import onnxruntime as ort
import torch
from prerender_playground import PG_DIR, build_content

REGISTRY = PG_DIR / "registry.json"
# These graphs were refreshed after the original catalog export. Other entries
# below have compatible graphs but need a regression test for the example.
REFRESH = {
    "affine3d",
    "crop_and_resize3d",
    "crop_by_boxes3d",
    "warp_affine3d",
    "warp_perspective3d",
    "rgb_to_hls",
    "hls_to_rgb",
    "hsv_to_rgb",
    "luv_to_rgb",
    "RandomSnow",
    "RandomMedianBlur",
    "sepia",
    "apply_colormap",
    "distance_transform",
    "shear",
    "ycbcr_to_rgb",
    "edge_aware_blur_pool2d",
}
CHECK = REFRESH | {
    "lab_to_rgb",
    "xyz_to_rgb",
    "yuv_to_rgb",
    "rescale",
    "median_blur",
    "motion_blur",
}


def cases(op):
    """Cover every discrete graph and vary each live slider independently."""
    controls = {p["name"]: p for p in op["params"]}
    selects = op["select_order"]
    for values in itertools.product(*(controls[name]["choices"] for name in selects)):
        params = {name: p["default"] for name, p in controls.items()}
        params.update(zip(selects, values))
        key = "|".join(f"{v:g}" if isinstance(v, float) else str(v) for v in values) or "default"
        yield key, params
        for name, p in controls.items():
            if p["kind"] == "live":
                for value in (p["min"], p["max"]):
                    if value != params[name]:
                        yield key, {**params, name: value}


def rendered_cases(registry, op):
    # Render each configuration with the same code used to build the public HTML.
    variants = []
    for key, params in cases(op):
        controls = [dict(p, default=params[p["name"]]) for p in op["params"]]
        variants.append(dict(op, slug=str(len(variants)), params=controls))
    pages = build_content(dict(registry, ops=variants), [])
    for i, (key, params) in enumerate(cases(op)):
        yield key, params, pages[str(i)]["python"]


def binary_distance(image, threshold):
    # On a binary mask the current Kornia transform is the exact Euclidean
    # distance. Use two separable minima so spatial dimensions stay symbolic
    # during export (tracing Kornia directly freezes its eager tile sizes).
    # Keep pixels exactly at the threshold out despite float32 rounding.
    mask = kornia.color.rgb_to_grayscale(image) > threshold + 1e-6
    cost = torch.where(mask, 0.0, float("inf"))
    for axis in (2, 3):
        lines = cost.transpose(axis, 3)
        pos = torch.arange(lines.shape[3], dtype=image.dtype)
        offsets = (pos[:, None] - pos[None, :]).square()
        cost = (lines.unsqueeze(-2) + offsets).amin(-1).transpose(axis, 3)
    return torch.where(torch.isinf(cost), 0.0, cost.sqrt())


def shear(image, sx, sy):
    # Express the affine map as a homography to keep 2D pipelines on opset 18.
    zero, one = torch.zeros_like(sx), torch.ones_like(sx)
    matrix = torch.stack([one, sx, zero, sy, one, zero, zero, zero, one]).reshape(1, 3, 3)
    return kornia.geometry.transform.warp_perspective(image, matrix, image.shape[-2:], align_corners=True)


def median(image, size):
    # RandomMedianBlur uses p=1. The ONNX exporter lacks aten::median.
    pad = size // 2
    padded = torch.nn.functional.pad(image, (pad,) * 4, mode="reflect")
    windows = torch.stack(
        [padded[:, :, i : i + image.size(2), j : j + image.size(3)] for i in range(size) for j in range(size)]
    )
    return windows.topk(size * size // 2 + 1, dim=0).values[-1]


def example_functions(code, op):
    """Run the example setup once, then test each assignment to out independently."""
    tree = ast.parse(code)
    arg = "vol" if op.get("input_kind") == "volume" else "img"
    names = []
    for i, stmt in enumerate(tree.body):
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == "out":
            name = f"example_{i}"
            names.append(name)
            fn = ast.parse(f"def {name}({arg}): pass").body[0]
            fn.body = [ast.Return(value=stmt.value)]
            tree.body[i] = fn
    assert len(names) == 1 + bool(op["module_snippet"])
    scope = {}
    # Only run the project's own generated examples, just as a user would.
    exec(compile(ast.fix_missing_locations(tree), op["slug"], "exec"), scope)  # noqa: S102
    return scope[arg], [scope[name] for name in names]


class Export(torch.nn.Module):
    def __init__(self, op, params, example):
        super().__init__()
        self.name = op["name"]
        self.params = params
        self.example = example

    def forward(self, image, *live):
        if self.name == "distance_transform":
            return binary_distance(image, *live)
        if self.name == "shear":
            return shear(image, *live)
        if self.name == "RandomMedianBlur":
            return median(image, self.params["kernel_size"])
        return self.example(image)


def export_graph(registry, op, params, example, inputs):
    import onnx

    data = io.BytesIO()
    names = op["inputs"]
    axes = {0: "batch", 2: "height", 3: "width"}
    dynamic = {names[0]: axes, "out": axes} if op["dynamic"] else None
    torch.onnx.export(
        Export(op, params, example).eval(),
        inputs,
        data,
        input_names=names,
        output_names=["out"],
        opset_version=op.get("opset", registry["onnx_opset"]),
        dynamo=False,
        dynamic_axes=dynamic,
    )
    onnx.checker.check_model(data.getvalue())
    return data.getvalue()


def compare(session, inputs, expected):
    feeds = {i.name: v.numpy() for i, v in zip(session.get_inputs(), inputs, strict=True)}
    actual = session.run(None, feeds)[0]
    if not np.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("Non-finite graph or Python output")
    np.testing.assert_allclose(actual, expected.numpy(), atol=1e-4, rtol=1e-4)


def check_op(registry, op, refresh, options):
    graphs = {}
    count = 0
    for key, params, code in rendered_cases(registry, op):
        try:
            path = PG_DIR / op["graphs"][key]
            sample, examples = example_functions(code, op)
            live = [torch.tensor([float(params[p["name"]])]) for p in op["params"] if p["kind"] == "live"]
            inputs = (sample, *live)
            if key not in graphs:
                graphs[key] = export_graph(registry, op, params, examples[0], inputs) if refresh else path.read_bytes()
                session = ort.InferenceSession(graphs[key], options, providers=["CPUExecutionProvider"])
                assert [v.name for v in session.get_inputs()] == op["inputs"]
            for example in examples:
                compare(session, inputs, example(sample))
            if op["name"] in ("rgb_to_hls", "RandomSnow") or op["name"].endswith("_to_rgb"):
                # Include black, gray and white, where conversions can divide by zero.
                ramp = torch.linspace(0, 1, sample.size(-1)).expand_as(sample).contiguous()
                for image in (ramp, kornia.io.load_image("lighthouse.png")[None]):
                    compare(session, (image,), examples[0](image))
            if op["dynamic"] and op["name"] in REFRESH:
                small = sample[:, :, :73, :91].repeat(2, 1, 1, 1)
                compare(session, (small, *live), examples[0](small))
            count += 1
        except Exception as exc:
            raise RuntimeError(f"{op['slug']} {params}: {exc}") from exc
    assert set(graphs) == set(op["graphs"]), op["slug"]
    digest = hashlib.sha256(b"".join(graphs.values())).hexdigest()[:12]
    if refresh:
        for key, graph in graphs.items():
            (PG_DIR / op["graphs"][key]).write_bytes(graph)
            op["graph_kb"][key] = round(len(graph) / 1024, 1)
        op["graph_version"] = digest
        op["kornia"] = kornia.__version__
        op["torch"] = torch.__version__.split("+")[0]
        op.pop("cpu_latency_ms", None)
    elif op["name"] in REFRESH and op.get("graph_version") != digest:
        raise ValueError(f"{op['slug']} has a stale graph cache key")
    return count


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Refresh graphs in the REFRESH set")
    args = parser.parse_args()
    torch.set_num_threads(2)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    registry = json.loads(REGISTRY.read_text())
    ops = {op["name"]: op for op in registry["ops"] if op["name"] in CHECK}
    total = 0
    # Run examples unchanged, with the linked sample files beside the script.
    with tempfile.TemporaryDirectory() as tmp:
        for sample in registry["images"] + registry["volumes"]:
            path = PG_DIR / sample["file"]
            (Path(tmp) / path.name).symlink_to(path)
        with chdir(tmp):
            for name in sorted(CHECK):
                total += check_op(registry, ops[name], args.export and name in REFRESH, options)
    if args.export:
        REGISTRY.write_text(json.dumps(registry, indent=1) + "\n")
    print(f"Verified Python and ONNX outputs for {total} configurations of {len(CHECK)} operators.")


if __name__ == "__main__":
    main()
