from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import time

MODEL_NAME = "Qwen/Qwen3-1.7B-GPTQ-Int8"

print(f"Loading tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print(f"Loading model: {MODEL_NAME}")
t0 = time.time()
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
    )
    print(f"Loaded in {time.time() - t0:.1f}s")
    print(f"Model dtype: {model.dtype}")
    print(f"Model device: {model.device}")

    # Quick generation test
    inputs = tokenizer("The capital of France is", return_tensors="pt").to("cuda")
    t1 = time.time()
    out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    print(f"Generate time: {time.time() - t1:.1f}s")
    print(f"Output: {tokenizer.decode(out[0], skip_special_tokens=True)}")

    # Benchmark single forward pass
    input_ids = torch.randint(0, 1000, (1, 1), device="cuda")
    # Warmup
    for _ in range(3):
        model(input_ids)
    torch.cuda.synchronize()

    # Measure
    t2 = time.time()
    n = 20
    for _ in range(n):
        model(input_ids)
    torch.cuda.synchronize()
    avg = (time.time() - t2) / n * 1000
    print(f"Single token forward: {avg:.1f}ms")

except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()
