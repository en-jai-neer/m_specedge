"""Minimal Marlin test with explicit SM count."""
import torch
import marlin

device = "cuda:0"

# Check GPU info
props = torch.cuda.get_device_properties(device)
print(f"GPU: {props.name}")
print(f"Compute capability: {props.major}.{props.minor}")
print(f"SMs: {props.multi_processor_count}")
print(f"Total memory: {props.total_memory // 1024**3} GB")

K, N = 2048, 2048
M = 1

# Pack weights
layer = marlin.Layer(K, N, groupsize=-1)
linear = torch.nn.Linear(K, N, bias=False).half().to(device)
scale = linear.weight.data.abs().amax(dim=1, keepdim=True) / 7.0
linear.weight.data = (linear.weight.data / scale).round().clamp(-8, 7) * scale
scales = torch.ones(1, N, dtype=torch.float16, device=device)
layer.pack(linear, scales)

x = torch.randn(M, K, dtype=torch.float16, device=device)

# Try with explicit sms
sms = props.multi_processor_count
print(f"\nTrying marlin.mul with sms={sms}")

C = torch.zeros(M, N, dtype=torch.float16, device=device)
workspace = torch.zeros(N // 128 * 16, dtype=torch.int, device=device)

try:
    marlin.mul(x, layer.B, C, layer.s, workspace, thread_k=-1, thread_n=-1, sms=sms, max_par=1)
    torch.cuda.synchronize()
    print(f"Success! C sum: {C.sum().item()}")
except Exception as e:
    print(f"Failed: {e}")
