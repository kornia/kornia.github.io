"""Public capabilities shared by the Playground catalog and agent index."""


def operator_summary(ops: list[dict]) -> str:
    local = sum(op.get("mode") == "onnx" for op in ops)
    previews = [op for op in ops if op.get("mode") == "frames"]
    unsupported = sum(op["status"] == "unsupported" for op in ops)
    rust = sum(bool(op.get("rust")) for op in ops)
    return (
        f"Of {len(ops)} operators, {local} run locally with ONNX Runtime Web, "
        f"{len(previews)} offer pre-rendered previews with server execution after sign-in, and {unsupported} have no demo. "
        f"Rust examples are available for {rust} operators."
    )
