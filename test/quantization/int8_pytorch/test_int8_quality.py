"""Compare FP16 vs INT8 model output quality on the same input."""
import sys
sys.path.insert(0, "src")

import torch
import util
from model.cache import KVCache


MODEL_NAME = "Qwen/Qwen3-1.7B"
DEVICE = "cuda:0"
MAX_LEN = 512
PROMPT = "The capital of France is"


def run_model(model, tokenizer, prompt):
    """Run prefill + one decode step, return logits for all positions."""
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
    seq_len = input_ids.size(-1)

    kv = KVCache(
        config=model.config,
        batch_size=1,
        max_n_beams=1,
        max_len=MAX_LEN,
        device=DEVICE,
        dtype=torch.float16,
    )

    position_ids = torch.arange(seq_len, device=DEVICE).unsqueeze(0)
    cache_batch_indices = torch.zeros(seq_len, dtype=torch.long, device=DEVICE)
    cache_seq_indices = torch.arange(seq_len, dtype=torch.long, device=DEVICE)
    attention_mask = torch.ones(
        (1, 1, seq_len, MAX_LEN), dtype=torch.float16, device=DEVICE
    )
    # Causal mask
    causal = torch.ones((seq_len, seq_len), device=DEVICE).tril()
    attention_mask[0, 0, :seq_len, :seq_len] = causal
    attention_mask = util.invert_mask(attention_mask)

    with torch.inference_mode():
        logits, _ = model.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_batch_indices=cache_batch_indices,
            cache_seq_indices=cache_seq_indices,
            attention_mask=attention_mask,
            past_key_values=kv,
        )

    return logits[0]  # (seq_len, vocab)


def main():
    tokenizer = util.load_tokenizer(MODEL_NAME)
    print(f"Prompt: {PROMPT}")

    # FP16
    print("\n--- Loading FP16 model ---")
    model_fp16 = util.load_graph_model(MODEL_NAME, DEVICE, torch.float16)
    logits_fp16 = run_model(model_fp16, tokenizer, PROMPT)
    del model_fp16
    torch.cuda.empty_cache()

    # INT8 (manual quantization, skip torchao)
    print("\n--- Loading INT8 model (manual) ---")
    model_int8 = util.load_graph_model(MODEL_NAME, DEVICE, torch.float16)
    util._quantize_int8(model_int8)
    logits_int8 = run_model(model_int8, tokenizer, PROMPT)

    # Compare
    top1_fp16 = logits_fp16.argmax(dim=-1)
    top1_int8 = logits_int8.argmax(dim=-1)
    match = (top1_fp16 == top1_int8).float().mean().item()

    print(f"\n--- Results ---")
    print(f"Top-1 match rate: {match:.2%}")

    last_fp16 = top1_fp16[-1].item()
    last_int8 = top1_int8[-1].item()
    print(f"FP16 next token: '{tokenizer.decode(last_fp16)}' (id={last_fp16})")
    print(f"INT8 next token: '{tokenizer.decode(last_int8)}' (id={last_int8})")

    print(f"\nFP16 top-5: {[tokenizer.decode(t) for t in logits_fp16[-1].topk(5).indices.tolist()]}")
    print(f"INT8 top-5: {[tokenizer.decode(t) for t in logits_int8[-1].topk(5).indices.tolist()]}")

    # Logit cosine similarity
    cos_sim = torch.nn.functional.cosine_similarity(
        logits_fp16[-1].unsqueeze(0).float(),
        logits_int8[-1].unsqueeze(0).float(),
    ).item()
    print(f"\nLast position logit cosine similarity: {cos_sim:.4f}")

    # Max absolute difference
    max_diff = (logits_fp16[-1].float() - logits_int8[-1].float()).abs().max().item()
    print(f"Max absolute logit difference: {max_diff:.2f}")


if __name__ == "__main__":
    main()
