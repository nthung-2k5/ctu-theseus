"""The ONNX version every exported model is held to.

A generated client runs the model in whatever ONNX Runtime its platform package bundles, and some of those are old: the
Flutter `onnxruntime` package (1.4.x) ships ONNX Runtime 1.15.1, which refuses a model newer than IR version 9 and has
no kernel for some opset-19 operators (`Reshape`, `Equal`). So every backend writes opset 18 at most, and the IR version
that goes with it (8, what ONNX 1.13 wrote), whatever its exporter would pick by default.

This module imports `onnx` only inside `pin_ir_version`, so importing it costs nothing.
"""

# The highest default-domain opset an exported graph may import.
ONNX_OPSET = 18
# The IR version of a file written for `ONNX_OPSET`.
ONNX_IR_VERSION = 8


def pin_ir_version(path: str) -> None:
    """Rewrite the ONNX file at `path` with IR version `ONNX_IR_VERSION` if it says a later one.

    An exporter writes the IR version of the `onnx` package it runs with, not the one its opset needs, so a graph that
    only uses opset 18 still comes out marked IR 10, which ONNX Runtime 1.15 refuses to open. Refuses a graph that
    imports a later default-domain opset, which no IR rewrite can make loadable there.
    """
    import onnx

    model = onnx.load(path, load_external_data=False)
    opset = max((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=0)
    if opset > ONNX_OPSET:
        raise RuntimeError(f"{path} imports opset {opset}; exported models are held to opset {ONNX_OPSET} at most")
    if model.ir_version <= ONNX_IR_VERSION:
        return
    model.ir_version = ONNX_IR_VERSION
    onnx.checker.check_model(model)
    onnx.save(model, path)
