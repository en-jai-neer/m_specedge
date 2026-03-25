"""TensorRT-based quantization for linear layers and fused MLP blocks.

Supports:
- w8a8: INT8 weights + INT8 activations (TensorRT INT8 tensor cores)
- w8a16: INT8 weights + FP16 activations (TODO)

Quantization modes:
- "fused_mlp": Replace Qwen3MLP blocks with fused TRT engines (recommended)
- "per_layer": Replace individual nn.Linear layers with TRT engines
"""

import hashlib
import logging
from pathlib import Path

import numpy as np
import torch
import tensorrt as trt

logger = logging.getLogger(__name__)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
ENGINE_CACHE_DIR = Path(__file__).parent.parent / ".trt_cache"

# Calibration scale for INT8: controls the range of random activations
# used during TRT calibration. Tuned for real model weights.
CALIBRATION_SCALE = 0.2


class _Calibrator(trt.IInt8EntropyCalibrator2):
    """INT8 calibrator using scaled random activation data."""

    def __init__(self, K, device, scale=CALIBRATION_SCALE, n_batches=20):
        super().__init__()
        self._n_batches = n_batches
        self._current = 0
        self._scale = scale
        self._d_input = torch.randn(1, K, dtype=torch.float16, device=device) * scale
        self._cache = None

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self._current >= self._n_batches:
            return None
        self._current += 1
        self._d_input.normal_()
        self._d_input.mul_(self._scale)
        return [self._d_input.data_ptr()]

    def read_calibration_cache(self):
        return self._cache

    def write_calibration_cache(self, cache):
        self._cache = cache


def _weight_hash(weight: torch.Tensor) -> str:
    data = weight.cpu().to(torch.float16).numpy().tobytes()
    return hashlib.md5(data).hexdigest()[:12]


def _mlp_weight_hash(gate_w, up_w, down_w) -> str:
    """Hash for fused MLP engine caching."""
    data = gate_w.tobytes() + up_w.tobytes() + down_w.tobytes()
    return hashlib.md5(data).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Per-layer TRT Linear (kept for backward compat)
# ---------------------------------------------------------------------------

def _build_linear_engine(weight_np, bias_np, K, N, method, max_batch, device):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)

    config.set_flag(trt.BuilderFlag.FP16)

    if method == "w8a8":
        config.set_flag(trt.BuilderFlag.INT8)
        calibrator = _Calibrator(K, device)
        config.int8_calibrator = calibrator
    elif method == "w8a16":
        raise NotImplementedError("W8A16 TRT quantization not yet implemented")

    x_input = network.add_input("input", trt.float16, (-1, K))

    profile = builder.create_optimization_profile()
    profile.set_shape("input", min=(1, K), opt=(1, K), max=(max_batch, K))
    config.add_optimization_profile(profile)

    w_const = network.add_constant((N, K), trt.Weights(weight_np))
    w_t = network.add_shuffle(w_const.get_output(0))
    w_t.first_transpose = (1, 0)

    matmul = network.add_matrix_multiply(
        x_input, trt.MatrixOperation.NONE,
        w_t.get_output(0), trt.MatrixOperation.NONE,
    )

    out = matmul.get_output(0)

    if bias_np is not None:
        b_const = network.add_constant(
            (1, N), trt.Weights(bias_np.reshape(1, N))
        )
        add = network.add_elementwise(
            out, b_const.get_output(0), trt.ElementWiseOperation.SUM
        )
        out = add.get_output(0)

    out.name = "output"
    out.dtype = trt.float16
    network.mark_output(out)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"Failed to build TRT engine for ({K}, {N}) method={method}")

    runtime = trt.Runtime(TRT_LOGGER)
    return runtime.deserialize_cuda_engine(serialized)


class TRTLinear(torch.nn.Module):
    """TensorRT-accelerated linear layer."""

    def __init__(
        self,
        linear: torch.nn.Linear,
        method: str = "w8a8",
        max_batch: int = 64,
    ):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        device = linear.weight.device

        w_np = linear.weight.data.cpu().to(torch.float16).numpy()
        b_np = None
        if linear.bias is not None:
            b_np = linear.bias.data.cpu().to(torch.float16).numpy()

        w_hash = _weight_hash(linear.weight.data)
        cache_dir = ENGINE_CACHE_DIR / method
        cache_path = cache_dir / f"{self.in_features}x{self.out_features}_{w_hash}.trt"

        if cache_path.exists():
            logger.info(
                "Loading cached TRT engine: %dx%d", self.in_features, self.out_features
            )
            runtime = trt.Runtime(TRT_LOGGER)
            with open(cache_path, "rb") as f:
                self._engine = runtime.deserialize_cuda_engine(f.read())
        else:
            logger.info(
                "Building TRT engine: %dx%d (%s)", self.in_features, self.out_features, method
            )
            self._engine = _build_linear_engine(
                w_np, b_np,
                self.in_features, self.out_features,
                method, max_batch, device,
            )
            cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "wb") as f:
                f.write(self._engine.serialize())

        self._context = self._engine.create_execution_context()
        self._stream = torch.cuda.current_stream(device).cuda_stream

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features).contiguous()
        if x_2d.dtype != torch.float16:
            x_2d = x_2d.half()
        M = x_2d.shape[0]

        output = torch.empty(
            M, self.out_features, dtype=torch.float16, device=x.device
        )

        self._context.set_input_shape("input", (M, self.in_features))
        self._context.set_tensor_address("input", x_2d.data_ptr())
        self._context.set_tensor_address("output", output.data_ptr())
        self._context.execute_async_v3(self._stream)

        return output.reshape(*orig_shape[:-1], self.out_features)


# ---------------------------------------------------------------------------
# Fused MLP TRT engine: down(silu(gate(x)) * up(x))
# ---------------------------------------------------------------------------

def _build_fused_mlp_engine(gate_w, up_w, down_w, hidden, intermediate,
                            method, max_batch, device):
    """Build a single TRT engine for the full MLP: down(silu(gate(x)) * up(x))."""
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)

    config.set_flag(trt.BuilderFlag.FP16)

    if method == "w8a8":
        config.set_flag(trt.BuilderFlag.INT8)
        calibrator = _Calibrator(hidden, device)
        config.int8_calibrator = calibrator

    x_input = network.add_input("input", trt.float16, (-1, hidden))

    profile = builder.create_optimization_profile()
    profile.set_shape("input", min=(1, hidden), opt=(1, hidden), max=(max_batch, hidden))
    config.add_optimization_profile(profile)

    # gate_proj: [intermediate, hidden] → transpose → [hidden, intermediate]
    gate_const = network.add_constant((intermediate, hidden), trt.Weights(gate_w))
    gate_t = network.add_shuffle(gate_const.get_output(0))
    gate_t.first_transpose = (1, 0)
    gate_mm = network.add_matrix_multiply(
        x_input, trt.MatrixOperation.NONE,
        gate_t.get_output(0), trt.MatrixOperation.NONE,
    )

    # SiLU(x) = x * sigmoid(x)
    sigmoid = network.add_activation(
        gate_mm.get_output(0), trt.ActivationType.SIGMOID
    )
    silu = network.add_elementwise(
        gate_mm.get_output(0), sigmoid.get_output(0),
        trt.ElementWiseOperation.PROD,
    )

    # up_proj: [intermediate, hidden]
    up_const = network.add_constant((intermediate, hidden), trt.Weights(up_w))
    up_t = network.add_shuffle(up_const.get_output(0))
    up_t.first_transpose = (1, 0)
    up_mm = network.add_matrix_multiply(
        x_input, trt.MatrixOperation.NONE,
        up_t.get_output(0), trt.MatrixOperation.NONE,
    )

    # silu(gate(x)) * up(x)
    mul = network.add_elementwise(
        silu.get_output(0), up_mm.get_output(0),
        trt.ElementWiseOperation.PROD,
    )

    # down_proj: [hidden, intermediate]
    down_const = network.add_constant((hidden, intermediate), trt.Weights(down_w))
    down_t = network.add_shuffle(down_const.get_output(0))
    down_t.first_transpose = (1, 0)
    down_mm = network.add_matrix_multiply(
        mul.get_output(0), trt.MatrixOperation.NONE,
        down_t.get_output(0), trt.MatrixOperation.NONE,
    )

    out = down_mm.get_output(0)
    out.name = "output"
    out.dtype = trt.float16
    network.mark_output(out)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(
            f"Failed to build fused MLP engine ({hidden}, {intermediate}) method={method}"
        )

    runtime = trt.Runtime(TRT_LOGGER)
    return runtime.deserialize_cuda_engine(serialized)


class TRTFusedMLP(torch.nn.Module):
    """TensorRT-accelerated fused MLP block: down(silu(gate(x)) * up(x)).

    Replaces a Qwen3MLP (or similar gated MLP) with a single TRT engine call
    instead of 3 separate linear layers.
    """

    def __init__(
        self,
        mlp_module: torch.nn.Module,
        method: str = "w8a8",
        max_batch: int = 64,
    ):
        super().__init__()
        self.hidden_size = mlp_module.gate_proj.in_features
        self.intermediate_size = mlp_module.gate_proj.out_features

        device = mlp_module.gate_proj.weight.device

        gate_w = mlp_module.gate_proj.weight.data.cpu().to(torch.float16).numpy()
        up_w = mlp_module.up_proj.weight.data.cpu().to(torch.float16).numpy()
        down_w = mlp_module.down_proj.weight.data.cpu().to(torch.float16).numpy()

        # Engine caching
        w_hash = _mlp_weight_hash(gate_w, up_w, down_w)
        cache_dir = ENGINE_CACHE_DIR / f"fused_mlp_{method}"
        cache_path = cache_dir / f"{self.hidden_size}x{self.intermediate_size}_{w_hash}.trt"

        if cache_path.exists():
            logger.info(
                "Loading cached fused MLP engine: %dx%d",
                self.hidden_size, self.intermediate_size,
            )
            runtime = trt.Runtime(TRT_LOGGER)
            with open(cache_path, "rb") as f:
                self._engine = runtime.deserialize_cuda_engine(f.read())
        else:
            logger.info(
                "Building fused MLP engine: %dx%d (%s)",
                self.hidden_size, self.intermediate_size, method,
            )
            self._engine = _build_fused_mlp_engine(
                gate_w, up_w, down_w,
                self.hidden_size, self.intermediate_size,
                method, max_batch, device,
            )
            cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "wb") as f:
                f.write(self._engine.serialize())

        self._context = self._engine.create_execution_context()
        self._stream = torch.cuda.current_stream(device).cuda_stream

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.hidden_size).contiguous()
        if x_2d.dtype != torch.float16:
            x_2d = x_2d.half()
        M = x_2d.shape[0]

        output = torch.empty(
            M, self.hidden_size, dtype=torch.float16, device=x.device
        )

        self._context.set_input_shape("input", (M, self.hidden_size))
        self._context.set_tensor_address("input", x_2d.data_ptr())
        self._context.set_tensor_address("output", output.data_ptr())
        self._context.execute_async_v3(self._stream)

        return output.reshape(*orig_shape[:-1], self.hidden_size)


# ---------------------------------------------------------------------------
# Model quantization entry point
# ---------------------------------------------------------------------------

def _is_gated_mlp(module: torch.nn.Module) -> bool:
    """Check if a module is a gated MLP (has gate_proj, up_proj, down_proj)."""
    return (
        hasattr(module, "gate_proj")
        and hasattr(module, "up_proj")
        and hasattr(module, "down_proj")
        and isinstance(module.gate_proj, torch.nn.Linear)
    )


def quantize_model(
    model: torch.nn.Module,
    method: str = "w8a8",
    max_batch: int = 64,
    mode: str = "fused_mlp",
) -> int:
    """Quantize model layers with TensorRT (in-place).

    Args:
        model: The model to quantize.
        method: Quantization method ("w8a8" or "w8a16").
        max_batch: Maximum batch size for TRT dynamic shapes.
        mode: "fused_mlp" replaces MLP blocks with fused engines,
              "per_layer" replaces individual Linear layers.

    Returns:
        Number of modules replaced.
    """
    count = 0
    for name, child in model.named_children():
        if mode == "fused_mlp" and _is_gated_mlp(child):
            setattr(
                model, name,
                TRTFusedMLP(child, method=method, max_batch=max_batch),
            )
            count += 1
        elif mode == "per_layer" and isinstance(child, torch.nn.Linear):
            setattr(
                model, name,
                TRTLinear(child, method=method, max_batch=max_batch),
            )
            count += 1
        else:
            count += quantize_model(
                child, method=method, max_batch=max_batch, mode=mode,
            )
    return count
