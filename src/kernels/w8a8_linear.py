"""
W8A8 Linear layer using fused INT8 quantization + torch._int_mm.

Usage:
    from kernels.w8a8_linear import W8A8Linear, quantize_model_w8a8
    quantize_model_w8a8(model)  # replaces all nn.Linear with W8A8Linear
"""

import torch
import torch.nn as nn

# Try to import the fused kernel; fall back to unfused if not built
try:
    import fused_int8_quant
    _HAS_FUSED_KERNEL = True
except ImportError:
    _HAS_FUSED_KERNEL = False
    print("WARNING: fused_int8_quant not found, using unfused quantization")


def _fused_quantize(x: torch.Tensor):
    """Fused absmax + int8 quantization in a single kernel."""
    return fused_int8_quant.fused_int8_quantize(x)


def _unfused_quantize(x: torch.Tensor):
    """Fallback: separate kernels for absmax + quantize."""
    scale = x.abs().amax(dim=1, keepdim=True).float() / 127.0
    inv_scale = torch.where(scale > 0, 127.0 / scale, torch.zeros_like(scale))
    x_int8 = (x.float() * inv_scale).round().clamp(-128, 127).to(torch.int8)
    return x_int8, scale


class W8A8Linear(nn.Module):
    """INT8 weight + INT8 activation linear layer using _int_mm."""

    def __init__(self, in_features: int, out_features: int, weight_int8: torch.Tensor,
                 weight_scale: torch.Tensor, bias: torch.Tensor = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # INT8 weight [out_features, in_features]
        self.register_buffer("weight_int8", weight_int8)
        # Per-channel weight scale [1, out_features] or [out_features]
        self.register_buffer("weight_scale", weight_scale.view(1, -1).float())
        # Optional bias
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

        # _int_mm requires M >= 17, we'll pad if needed
        self._min_m = 17

    @classmethod
    def from_linear(cls, linear: nn.Linear):
        """Convert a FP16 nn.Linear to W8A8Linear."""
        weight = linear.weight.data  # [out, in]
        # Per-channel quantization
        scale = weight.abs().amax(dim=1) / 127.0  # [out]
        scale = torch.clamp(scale, min=1e-8)
        w_int8 = (weight.float() / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)

        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            weight_int8=w_int8,
            weight_scale=scale,
            bias=linear.bias.data if linear.bias is not None else None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        if x.dim() > 2:
            x = x.reshape(-1, x.shape[-1])

        M, K = x.shape

        # Activation quantization (fused or unfused)
        if _HAS_FUSED_KERNEL:
            x_int8, x_scale = _fused_quantize(x)
        else:
            x_int8, x_scale = _unfused_quantize(x)

        # Pad M if needed (_int_mm requires M >= 17)
        padded = False
        if M < self._min_m:
            pad_size = self._min_m - M
            x_int8 = torch.nn.functional.pad(x_int8, (0, 0, 0, pad_size))
            padded = True

        # INT8 GEMM: [M, K] x [K, out] -> [M, out] in INT32
        # weight_int8 is [out, in], need [in, out] for matmul
        out_int32 = torch._int_mm(x_int8, self.weight_int8.t())

        # Remove padding
        if padded:
            out_int32 = out_int32[:M]

        # Dequantize: int32 -> fp16
        # out = out_int32 * x_scale * w_scale
        out = out_int32.float() * (x_scale.float() * self.weight_scale)
        out = out.to(orig_shape[-1:] and torch.float16 or torch.float16)

        if self.bias is not None:
            out = out + self.bias

        if len(orig_shape) > 2:
            out = out.reshape(*orig_shape[:-1], -1)

        return out


def quantize_model_w8a8(model: nn.Module) -> int:
    """Replace all nn.Linear layers with W8A8Linear. Returns count."""
    replaced = 0
    # Collect replacements first to avoid modifying during iteration
    replacements = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            replacements.append((name, module))

    for name, module in replacements:
        w8a8 = W8A8Linear.from_linear(module)
        parts = name.rsplit(".", 1)
        if len(parts) == 2:
            parent = model.get_submodule(parts[0])
            setattr(parent, parts[1], w8a8)
        else:
            setattr(model, parts[0], w8a8)
        # Free original FP16 weight
        del module
        replaced += 1

    torch.cuda.empty_cache()
    return replaced
