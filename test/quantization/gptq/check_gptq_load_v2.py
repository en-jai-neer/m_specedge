import os
os.environ["GPTQMODEL_SKIP_WARMUP"] = "1"

# Patch out the linalg warmup before importing gptqmodel
import gptqmodel.utils.linalg_warmup as lw
lw.run_torch_linalg_warmup = lambda *a, **k: None

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B-GPTQ-Int8"

print(f"Loading tokenizer: {MODEL}")
tokenizer = AutoTokenizer.from_pretrained(MODEL)

print(f"Loading model: {MODEL}")
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto")
print(f"Loaded in {time.time() - t0:.1f}s")
print(f"Model dtype: {model.dtype}")

# Generation test
inputs = tokenizer("The capital of France is", return_tensors="pt").to("cuda")
t1 = time.time()
out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
print(f"Generate time: {time.time() - t1:.1f}s")
print(f"Output: {tokenizer.decode(out[0], skip_special_tokens=True)}")

# Single token forward benchmark
single = torch.randint(0, 1000, (1, 1), device="cuda")
for _ in range(3):
    model(single)
torch.cuda.synchronize()

t2 = time.time()
n = 20
for _ in range(n):
    model(single)
torch.cuda.synchronize()
avg = (time.time() - t2) / n * 1000
print(f"Single token forward: {avg:.1f}ms")

# Batch forward benchmark (speculative decoding)
batch = torch.randint(0, 1000, (1, 33), device="cuda")
for _ in range(3):
    model(batch)
torch.cuda.synchronize()

t3 = time.time()
for _ in range(n):
    model(batch)
torch.cuda.synchronize()
avg33 = (time.time() - t3) / n * 1000
print(f"Batch (M=33) forward: {avg33:.1f}ms")

print(f"\nMemory: {torch.cuda.memory_allocated()/1024**2:.0f}MB")
print("SUCCESS")
