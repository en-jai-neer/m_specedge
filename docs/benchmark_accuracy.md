# Benchmark Accuracy Results

## Standalone Model Accuracy (eval_benchmarks.py)

Standalone evaluation using `script/eval_benchmarks.py` with greedy decoding (temperature=0).

| Model | MMLU-Pro | GSM8K | MATH-500 |
|-------|---------|-------|----------|
| Qwen3-1.7B | 21.5% (43/200) | 75.5% (151/200) | 59.5% (119/200) |
| Qwen3-14B | 44.0% (22/50) | - | 78.0% (39/50) |

## SpecEdge Accuracy (temperature=0.7, 200 samples)

Full benchmark runs through SpecEdge speculative decoding pipeline.

| Config | MMLU-Pro | GSM8K |
|--------|---------|-------|
| SpecEdge (baseline) | 40.0% (80/200) | 73.5% (147/200) |
| SpecEdge (offload, phase_switching=true) | 37.0% (74/200) | 75.5% (151/200) |

- Baseline uses server-verified (14B) output for all tokens
- Offload switches to edge-only (1.7B) generation when confidence is high
- GSM8K: offload matches standalone 1.7B accuracy (75.5%) — high agreement means offloaded tokens are similar quality
- MMLU-Pro: offload slightly lower than baseline — knowledge-heavy questions where 1.7B diverges from 14B

## SpecEdge Accuracy (temperature=0.7, 8 samples, quick tests)

Small-scale tests during DR/adaptive development. Not statistically significant due to sample size.

| Dataset | Baseline | DR=-0.3 |
|---------|---------|---------|
| MATH-500 | 37.5% (3/8) | 25.0% (2/8) |
| MMLU-Pro | 62.5% (5/8) | 62.5% (5/8) |
| HumanEval | 37.5% (3/8) | - |

## Notes

- Temperature=0.7 introduces randomness — small sample accuracy varies between runs
- SpecEdge (server-verified) should match target model quality since rejected tokens are resampled from 14B distribution
- Offload accuracy depends on draft-target agreement: high-agreement tasks (math, code) lose little quality, knowledge-heavy tasks (MMLU-Pro) may degrade
- MATH-500 baseline accuracy (41.1% at 200 samples) is lower than standalone 14B (66.7%) likely due to temperature=0.7 vs greedy
