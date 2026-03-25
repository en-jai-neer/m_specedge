"""Simple FP16 matmul to check tensor core usage with ncu."""
import torch

device = "cuda:0"

# Simulate decode step with n_beams=33 (like speculative decoding)
M, K, N = 33, 2048, 4096
x = torch.randn(M, K, dtype=torch.float16, device=device)
w = torch.randn(N, K, dtype=torch.float16, device=device)

torch.cuda.synchronize()
for _ in range(3):
    out = x @ w.T
torch.cuda.synchronize()
print("Done")
