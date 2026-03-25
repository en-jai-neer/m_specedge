"""
Test torchao Int8 quantization on full Qwen3-1.7B model on Jetson.
Uses the correct 0.16.0 API names.
"""

import torch
import time
import copy

print(f"PyTorch: {torch.__version__}")
print(f"Device: {torch.cuda.get_device_name(0)}")

# Load model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
print(f"\nLoading {MODEL}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model_fp16 = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16, device_map="cuda"
)
model_fp16.eval()


def bench_generate(model, inputs, max_new_tokens=20, n=5, warmup=2):
    for _ in range(warmup):
        model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def bench_forward(model, input_ids, n=50, warmup=10):
    for _ in range(warmup):
        model(input_ids)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        model(input_ids)
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


# Prepare inputs
prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
single_token = torch.randint(0, 1000, (1, 1), device="cuda")
batch_tokens = torch.randint(0, 1000, (1, 33), device="cuda")

# ---- FP16 Baseline ----
print("\n=== FP16 Baseline ===")
out_fp16 = model_fp16.generate(**inputs, max_new_tokens=20, do_sample=False)
print(f"Output: {tokenizer.decode(out_fp16[0], skip_special_tokens=True)}")

fp16_gen = bench_generate(model_fp16, inputs)
fp16_fwd_1 = bench_forward(model_fp16, single_token)
fp16_fwd_33 = bench_forward(model_fp16, batch_tokens)
print(f"Generate (20 tok): {fp16_gen:.1f}ms")
print(f"Forward (M=1):     {fp16_fwd_1:.1f}ms")
print(f"Forward (M=33):    {fp16_fwd_33:.1f}ms")

# Get FP16 logits for quality comparison
with torch.no_grad():
    fp16_logits = model_fp16(**inputs).logits[0, -1]

# ---- torchao Int8WeightOnlyConfig ----
print("\n=== torchao Int8WeightOnlyConfig (W8A16) ===")
try:
    from torchao.quantization import quantize_, Int8WeightOnlyConfig

    model_w8 = copy.deepcopy(model_fp16)
    quantize_(model_w8, Int8WeightOnlyConfig())

    out_w8 = model_w8.generate(**inputs, max_new_tokens=20, do_sample=False)
    print(f"Output: {tokenizer.decode(out_w8[0], skip_special_tokens=True)}")

    with torch.no_grad():
        w8_logits = model_w8(**inputs).logits[0, -1]
    cosine = torch.nn.functional.cosine_similarity(
        fp16_logits.float().unsqueeze(0), w8_logits.float().unsqueeze(0)
    ).item()
    print(f"Cosine sim vs FP16: {cosine:.6f}")

    w8_gen = bench_generate(model_w8, inputs)
    w8_fwd_1 = bench_forward(model_w8, single_token)
    w8_fwd_33 = bench_forward(model_w8, batch_tokens)
    print(f"Generate (20 tok): {w8_gen:.1f}ms ({fp16_gen/w8_gen:.2f}x)")
    print(f"Forward (M=1):     {w8_fwd_1:.1f}ms ({fp16_fwd_1/w8_fwd_1:.2f}x)")
    print(f"Forward (M=33):    {w8_fwd_33:.1f}ms ({fp16_fwd_33/w8_fwd_33:.2f}x)")

    del model_w8
    torch.cuda.empty_cache()
except Exception as e:
    print(f"FAILED: {e}")
    import traceback; traceback.print_exc()

# ---- torchao Int8DynamicActivationInt8WeightConfig (W8A8) ----
print("\n=== torchao Int8DynamicActivationInt8WeightConfig (W8A8) ===")
try:
    from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig

    model_w8a8 = copy.deepcopy(model_fp16)
    quantize_(model_w8a8, Int8DynamicActivationInt8WeightConfig())

    out_w8a8 = model_w8a8.generate(**inputs, max_new_tokens=20, do_sample=False)
    print(f"Output: {tokenizer.decode(out_w8a8[0], skip_special_tokens=True)}")

    with torch.no_grad():
        w8a8_logits = model_w8a8(**inputs).logits[0, -1]
    cosine = torch.nn.functional.cosine_similarity(
        fp16_logits.float().unsqueeze(0), w8a8_logits.float().unsqueeze(0)
    ).item()
    print(f"Cosine sim vs FP16: {cosine:.6f}")

    w8a8_gen = bench_generate(model_w8a8, inputs)
    w8a8_fwd_1 = bench_forward(model_w8a8, single_token)
    w8a8_fwd_33 = bench_forward(model_w8a8, batch_tokens)
    print(f"Generate (20 tok): {w8a8_gen:.1f}ms ({fp16_gen/w8a8_gen:.2f}x)")
    print(f"Forward (M=1):     {w8a8_fwd_1:.1f}ms ({fp16_fwd_1/w8a8_fwd_1:.2f}x)")
    print(f"Forward (M=33):    {w8a8_fwd_33:.1f}ms ({fp16_fwd_33/w8a8_fwd_33:.2f}x)")

    del model_w8a8
    torch.cuda.empty_cache()
except Exception as e:
    print(f"FAILED: {e}")
    import traceback; traceback.print_exc()

# ---- torchao Int8StaticActivationInt8WeightConfig ----
print("\n=== torchao Int8StaticActivationInt8WeightConfig (Static W8A8) ===")
try:
    from torchao.quantization import quantize_, Int8StaticActivationInt8WeightConfig

    model_static = copy.deepcopy(model_fp16)
    # Static requires calibration - use a simple approach
    quantize_(model_static, Int8StaticActivationInt8WeightConfig())

    out_static = model_static.generate(**inputs, max_new_tokens=20, do_sample=False)
    print(f"Output: {tokenizer.decode(out_static[0], skip_special_tokens=True)}")

    static_gen = bench_generate(model_static, inputs)
    static_fwd_1 = bench_forward(model_static, single_token)
    print(f"Generate (20 tok): {static_gen:.1f}ms ({fp16_gen/static_gen:.2f}x)")
    print(f"Forward (M=1):     {static_fwd_1:.1f}ms ({fp16_fwd_1/static_fwd_1:.2f}x)")

    del model_static
    torch.cuda.empty_cache()
except Exception as e:
    print(f"FAILED: {e}")
    import traceback; traceback.print_exc()

print("\n=== Memory Usage ===")
print(f"GPU memory allocated: {torch.cuda.memory_allocated()/1024**2:.0f}MB")
print(f"GPU memory reserved:  {torch.cuda.memory_reserved()/1024**2:.0f}MB")
