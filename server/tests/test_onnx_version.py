"""`core/onnx_version.pin_ir_version`: what keeps an exported graph loadable in ONNX Runtime 1.15."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from omnitrain.core.onnx_version import ONNX_IR_VERSION, ONNX_OPSET, pin_ir_version
from tests.onnx_checks import assert_old_runtime_onnx


def _write(path, opset: int, ir_version: int) -> None:
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = ir_version
    onnx.save(model, str(path))


def test_a_later_ir_version_is_lowered_and_the_graph_still_runs(tmp_path):
    path = tmp_path / "model.onnx"
    _write(path, ONNX_OPSET, 10)
    pin_ir_version(str(path))
    assert onnx.load(str(path)).ir_version == ONNX_IR_VERSION
    assert_old_runtime_onnx(path)
    out = ort.InferenceSession(str(path)).run(None, {"x": np.array([-1.0, 2.0], dtype=np.float32)})[0]
    assert out.tolist() == [0.0, 2.0]


def test_an_earlier_ir_version_is_left_alone(tmp_path):
    path = tmp_path / "model.onnx"
    _write(path, 17, 8)
    before = path.read_bytes()
    pin_ir_version(str(path))
    assert path.read_bytes() == before


def test_a_later_opset_is_refused(tmp_path):
    path = tmp_path / "model.onnx"
    _write(path, ONNX_OPSET + 2, 10)
    with pytest.raises(RuntimeError, match="opset"):
        pin_ir_version(str(path))
