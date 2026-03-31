"""Debug: show raw model output for one MMLU-Pro question."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

model_name = "Qwen/Qwen3-1.7B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="cuda")

ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
item = ds[0]

choices = "ABCDEFGHIJ"
question = item["question"]
options = item["options"]
answer = item["answer"]

option_text = "\n".join(f"{choices[j]}. {opt}" for j, opt in enumerate(options))
prompt = (
    f"Answer the following multiple choice question. "
    f"Reply with ONLY the letter of the correct answer.\n\n"
    f"Question: {question}\n{option_text}\n\nAnswer:"
)

print(f"Correct answer: {answer}")
print(f"Prompt:\n{prompt[:200]}...\n")

messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(f"Template output (last 100 chars): ...{text[-100:]}\n")

inputs = tokenizer(text, return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=50, do_sample=False)
response = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

print(f"Raw response: [{response}]")
if "</think>" in response:
    stripped = response.split("</think>")[-1].strip()
    print(f"After strip:  [{stripped}]")
    print(f"First char:   [{stripped[:1]}]")
else:
    print(f"No think tag")
    print(f"First char:   [{response.strip()[:1]}]")
