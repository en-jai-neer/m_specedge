# Greedy Benchmark Experiments (temperature=0)

## Motivation

Previous experiments used temperature=0.7, resulting in very high draft-target token agreement (accept 4.2-5.0) across all benchmarks. This makes it hard to observe differences between configs (DR, adaptive, offload).

With temperature=0 (greedy), both models deterministically pick the highest-probability token. When models disagree, it's a genuine knowledge/capability gap — not sampling noise. This should reveal:
- Lower accept rates (models disagree more deterministically)
- Clearer offload accuracy tradeoffs
- Better signal for adaptive/DR evaluation

## Benchmarks (ordered by expected 1.7B vs 14B gap)

| Benchmark | Expected 1.7B | Expected 14B | Gap | Output length | Already supported |
|-----------|--------------|-------------|-----|---------------|-------------------|
| MATH-500 | ~35% | ~70% | ~35pp | 100-500 tok | Yes |
| IFEval | ~40% | ~70% | ~30pp | 100-500 tok | Yes |
| HumanEval | ~30% | ~70% | ~40pp | 50-200 tok | Yes |
| GSM8K | ~70% | ~90% | ~20pp | 50-150 tok | Yes |

## Experiment plan

### Phase 1: Baseline measurements (A100 same-node)
For each benchmark, run with 200 samples:
1. **SpecEdge baseline** (temp=0, proactive, adaptive, DR=0)
2. **SpecEdge + offload** (phase_switching=true)
3. Compare: accept rate, throughput, accuracy, offload ratio

### Phase 2: Best configs on Jetson
Run top benchmarks on Jetson with GPTQ Int8

## Config template
- temperature: 0
- sample_req_cnt: 200
- max_new_tokens: 512 (enough for CoT reasoning)
- adaptive: true
- phase_switching: false (baseline) / true (offload)
