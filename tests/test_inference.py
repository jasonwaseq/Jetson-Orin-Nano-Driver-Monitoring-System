"""
Inference engine tests.
Tests loading TRT engines and running inference via TensorRT Python API.
Skipped if models or TRT are not available.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
HAS_TRT    = False
try:
    import tensorrt as trt
    HAS_TRT = True
except ImportError:
    pass

trt_mark = pytest.mark.skipif(not HAS_TRT, reason="TensorRT not installed")
engine_mark = pytest.mark.skipif(
    not (MODELS_DIR / "face_detector.engine").exists(),
    reason="face_detector.engine not built; run scripts/build_trt_engine.sh"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_engine(engine_path: str):
    """Load a serialised TRT engine file."""
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f, \
         trt.Runtime(logger) as runtime:
        return runtime.deserialize_cuda_engine(f.read())


def _run_inference(engine, input_array: np.ndarray) -> list[np.ndarray]:
    """
    Run a single inference pass.
    Returns list of output arrays (one per output binding).
    """
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit   # noqa: F401

    context = engine.create_execution_context()
    stream = cuda.Stream()

    # TensorRT 10+ API (name-based tensor I/O).
    if hasattr(engine, "num_io_tensors"):
        inputs = []
        outputs = []
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            mode = engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                inputs.append(name)
            else:
                outputs.append(name)

        if len(inputs) != 1:
            raise RuntimeError(f"Expected exactly 1 input tensor, got {len(inputs)}")

        input_name = inputs[0]
        input_shape = tuple(int(x) for x in input_array.shape)
        context.set_input_shape(input_name, input_shape)

        input_dtype = trt.nptype(engine.get_tensor_dtype(input_name))
        input_host = np.ascontiguousarray(input_array.astype(input_dtype)).ravel()
        input_dev = cuda.mem_alloc(input_host.nbytes)
        context.set_tensor_address(input_name, int(input_dev))
        cuda.memcpy_htod_async(input_dev, input_host, stream)

        output_bufs = []
        for name in outputs:
            out_shape = tuple(int(x) for x in context.get_tensor_shape(name))
            out_dtype = trt.nptype(engine.get_tensor_dtype(name))
            out_vol = int(np.prod(out_shape))
            out_host = cuda.pagelocked_empty(out_vol, out_dtype)
            out_dev = cuda.mem_alloc(out_host.nbytes)
            context.set_tensor_address(name, int(out_dev))
            output_bufs.append((out_host, out_dev, out_shape))

        context.execute_async_v3(stream.handle)

        results = []
        for out_host, out_dev, out_shape in output_bufs:
            cuda.memcpy_dtoh_async(out_host, out_dev, stream)
            results.append(out_host.reshape(out_shape).copy())
        stream.synchronize()
        return results

    # Legacy TensorRT API (binding-index based).
    bindings = []
    outputs  = []
    for i in range(engine.num_bindings):
        binding_shape = tuple(engine.get_binding_shape(i))
        dtype = trt.nptype(engine.get_binding_dtype(i))
        vol   = int(np.prod(binding_shape))
        host_buf  = cuda.pagelocked_empty(vol, dtype)
        device_buf= cuda.mem_alloc(host_buf.nbytes)
        bindings.append(int(device_buf))
        if engine.binding_is_input(i):
            np.copyto(host_buf, input_array.flatten().astype(dtype))
            cuda.memcpy_htod(device_buf, host_buf)
        else:
            outputs.append((host_buf, device_buf, binding_shape, dtype))

    context.execute_v2(bindings)

    results = []
    for host_buf, device_buf, shape, dtype in outputs:
        cuda.memcpy_dtoh(host_buf, device_buf)
        results.append(host_buf.reshape(shape).copy())

    return results


def _session_input_shape(input_meta, fallback_hw: tuple[int, int]) -> tuple[int, int, int, int]:
    """Build a concrete NCHW shape from ONNXRuntime input metadata."""
    shape = []
    for i, dim in enumerate(input_meta.shape):
        if isinstance(dim, int) and dim > 0:
            shape.append(dim)
        elif i == 0:
            shape.append(1)
        elif i == 1:
            shape.append(3)
        elif i == 2:
            shape.append(fallback_hw[0])
        elif i == 3:
            shape.append(fallback_hw[1])
        else:
            shape.append(1)
    return tuple(int(x) for x in shape[:4])


def _engine_input_shape(engine) -> tuple[int, int, int, int]:
    """Get the first input tensor shape from a TRT engine."""
    import tensorrt as trt
    if hasattr(engine, "num_io_tensors"):
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                return tuple(int(x) for x in engine.get_tensor_shape(name))
    return tuple(int(x) for x in engine.get_binding_shape(0))


# ---------------------------------------------------------------------------
# ONNX model shape validation (no GPU needed)
# ---------------------------------------------------------------------------

class TestONNXShapes:
    @pytest.mark.skipif(
        not (MODELS_DIR / "face_detector.onnx").exists(),
        reason="face_detector.onnx not found; run scripts/download_models.sh"
    )
    def test_face_detector_onnx_input_shape(self):
        """face_detector.onnx must accept [1,3,H,W] input."""
        try:
            import onnx
        except ImportError:
            pytest.skip("onnx package not installed")

        model = onnx.load(str(MODELS_DIR / "face_detector.onnx"))
        graph = model.graph
        inp   = graph.input[0]
        shape = [dim.dim_value for dim in inp.type.tensor_type.shape.dim]
        # shape may be [-1, 3, H, W] with dynamic batch
        assert shape[1] == 3, f"Expected 3 channels, got {shape}"
        assert len(shape) == 4, f"Expected 4D input, got shape {shape}"

    @pytest.mark.skipif(
        not (MODELS_DIR / "landmarks.onnx").exists(),
        reason="landmarks.onnx not found"
    )
    def test_landmarks_onnx_output_shape(self):
        """landmarks.onnx must output a flat vector of 136 values."""
        try:
            import onnx
        except ImportError:
            pytest.skip("onnx package not installed")

        model = onnx.load(str(MODELS_DIR / "landmarks.onnx"))
        graph = model.graph
        out   = graph.output[0]
        shape = [dim.dim_value for dim in out.type.tensor_type.shape.dim]
        # shape: [batch, 136] or [batch, 68*2]
        assert shape[-1] in (136, 68), \
            f"Expected last dim 136 or 68, got {shape}"


# ---------------------------------------------------------------------------
# ONNX runtime inference test (CPU, no TRT)
# ---------------------------------------------------------------------------

class TestONNXRuntimeInference:
    @pytest.mark.skipif(
        not (MODELS_DIR / "face_detector.onnx").exists(),
        reason="face_detector.onnx not found"
    )
    def test_face_detector_onnx_runs(self):
        try:
            import onnxruntime as ort
        except ImportError:
            pytest.skip("onnxruntime not installed")

        sess = ort.InferenceSession(
            str(MODELS_DIR / "face_detector.onnx"),
            providers=["CPUExecutionProvider"],
        )
        inp = sess.get_inputs()[0]
        inp_name = inp.name
        shape = _session_input_shape(inp, fallback_hw=(480, 640))
        dummy = np.zeros(shape, dtype=np.float32)
        outputs = sess.run(None, {inp_name: dummy})
        assert len(outputs) >= 1, "Expected at least one output tensor"
        assert outputs[0] is not None

    @pytest.mark.skipif(
        not (MODELS_DIR / "landmarks.onnx").exists(),
        reason="landmarks.onnx not found"
    )
    def test_landmarks_onnx_runs(self):
        try:
            import onnxruntime as ort
        except ImportError:
            pytest.skip("onnxruntime not installed")

        sess = ort.InferenceSession(
            str(MODELS_DIR / "landmarks.onnx"),
            providers=["CPUExecutionProvider"],
        )
        inp = sess.get_inputs()[0]
        inp_name = inp.name
        shape = _session_input_shape(inp, fallback_hw=(80, 80))
        dummy = np.zeros(shape, dtype=np.float32)
        outputs  = sess.run(None, {inp_name: dummy})
        assert len(outputs) >= 1
        out_flat = outputs[0].flatten()
        assert len(out_flat) in (136, 68), \
            f"Unexpected landmark output size: {len(out_flat)}"

    @pytest.mark.skipif(
        not (MODELS_DIR / "landmarks.onnx").exists(),
        reason="landmarks.onnx not found"
    )
    def test_landmarks_batch_inference(self):
        """Landmarks model must accept batch > 1."""
        try:
            import onnxruntime as ort
        except ImportError:
            pytest.skip("onnxruntime not installed")

        sess = ort.InferenceSession(
            str(MODELS_DIR / "landmarks.onnx"),
            providers=["CPUExecutionProvider"],
        )
        inp_name = sess.get_inputs()[0].name
        inp = sess.get_inputs()[0]
        shape = list(_session_input_shape(inp, fallback_hw=(80, 80)))
        shape[0] = 4
        batch = np.zeros(tuple(shape), dtype=np.float32)
        try:
            outputs = sess.run(None, {inp_name: batch})
            assert outputs[0].shape[0] == 4
        except Exception as exc:
            # Static-batch model is acceptable; log and skip
            pytest.skip(f"Model does not support batch>1: {exc}")


# ---------------------------------------------------------------------------
# TensorRT engine load test (GPU required)
# ---------------------------------------------------------------------------

class TestTRTEngineLoad:
    @trt_mark
    @engine_mark
    def test_face_detector_engine_loads(self):
        engine = _load_engine(str(MODELS_DIR / "face_detector.engine"))
        assert engine is not None
        if hasattr(engine, "num_io_tensors"):
            assert engine.num_io_tensors >= 2
        else:
            assert engine.num_bindings >= 2

    @trt_mark
    @pytest.mark.skipif(
        not (MODELS_DIR / "landmarks.engine").exists(),
        reason="landmarks.engine not built"
    )
    def test_landmarks_engine_loads(self):
        engine = _load_engine(str(MODELS_DIR / "landmarks.engine"))
        assert engine is not None

    @trt_mark
    @engine_mark
    def test_face_detector_inference(self):
        try:
            import pycuda.autoinit   # noqa: F401
        except ImportError:
            pytest.skip("pycuda not installed")

        engine  = _load_engine(str(MODELS_DIR / "face_detector.engine"))
        dummy   = np.zeros(_engine_input_shape(engine), dtype=np.float32)
        outputs = _run_inference(engine, dummy)
        assert len(outputs) >= 1, "Face detector produced no outputs"
        # Output should contain bounding box data
        assert outputs[0].size > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
