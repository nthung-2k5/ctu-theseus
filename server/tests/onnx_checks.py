"""A check shared by every test that converts a trained model to ONNX."""

import onnx

from omnitrain.core.onnx_version import ONNX_IR_VERSION, ONNX_OPSET


def assert_old_runtime_onnx(path) -> None:
    """The file loads in ONNX Runtime 1.15, the oldest runtime a generated client bundles (core/onnx_version.py)."""
    model = onnx.load(str(path), load_external_data=False)
    assert model.ir_version <= ONNX_IR_VERSION, f"IR version {model.ir_version}"
    default = [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")]
    assert default and max(default) <= ONNX_OPSET, f"opsets {[(o.domain, o.version) for o in model.opset_import]}"
