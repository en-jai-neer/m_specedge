# Server-First Probe (Offload) Analysis

## Overview

Server-First Probe (phase switching) starts with SpecEdge (server-verified), then switches to edge-only generation when confidence is high. This reduces server cost while maintaining accuracy for "easy" tokens.

Config: `phase_switching: true`, `phase_confidence_threshold: 0.99`, `phase_min_tokens: 3`

## Setup

- **Server**: Qwen3-14B on A100-80GB (kingpin1)
- **Client**: Qwen3-1.7B on A100-80GB (kingpin1, same node)
- **Temperature**: 0.7
- **Samples**: 200 per benchmark
- **Note**: Server log 2x duplication was present during these experiments (fixed in later commits). Throughput numbers are from client-side wall time, unaffected by server log issue.

## Results

### GSM8K (Grade-School Math)

| Config | Edge-Only % | Accept | Steps | Tokens | Time | Throughput | Accuracy |
|--------|------------|--------|-------|--------|------|------------|----------|
| **Baseline** | 0% | 4.70 | 11,543 | 54,264 | 1118s | **48.5 t/s** | 73.5% (147/200) |
| **Offload** | 100% | 1.03 | 48,639 | 50,213 | 682s | **73.7 t/s** | 75.5% (151/200) |

- **100% of requests switched to edge-only** — draft-target agreement is so high that confidence threshold (0.99) is always met within 3 steps
- **+52% throughput** (48.5 → 73.7 t/s) — edge-only skips server round-trip entirely
- **Accuracy maintained** (73.5% → 75.5%) — 1.7B generates similar tokens to 14B on math
- Accept=1.03 in offload = pure autoregressive (1 token/step, no speculative decoding)
- More tokens generated (50k vs 54k) with fewer wall-clock seconds due to no server wait

### MMLU-Pro (Knowledge/Reasoning)

| Config | Edge-Only % | Accept | Steps | Tokens | Time | Throughput | Accuracy |
|--------|------------|--------|-------|--------|------|------------|----------|
| **Baseline** | 0% | 4.70 | 1,301 | 6,120 | 155s | **39.5 t/s** | 40.0% (80/200) |
| **Offload** | 30% | 1.28 | 4,497 | 5,760 | 119s | **48.5 t/s** | 37.0% (74/200) |

- **30% of requests switched to edge-only** — knowledge questions have lower agreement, confidence threshold not always met
- **+23% throughput** (39.5 → 48.5 t/s) — partial offloading still beneficial
- **Accuracy dropped** (40.0% → 37.0%) — 1.7B lacks knowledge that 14B has, offloaded tokens degrade quality
- Lower accept (1.28) in offload steps = edge-only autoregressive mixed with SpecEdge steps

## Key Insights

1. **Task-dependent offloading**: GSM8K (formulaic math) → 100% offload, no quality loss. MMLU-Pro (knowledge) → 30% offload, some quality loss.

2. **Accept rate predicts offload behavior**: High accept rate (4.70) → high confidence → more offloading. This is consistent with the DR analysis — Qwen3 1.7B/14B have very high token agreement.

3. **Throughput vs accuracy tradeoff**: Offloading trades server cost for potential accuracy loss. For high-agreement tasks, it's free throughput. For knowledge-heavy tasks, it costs 3% accuracy for 23% throughput gain.

4. **Server cost reduction**: GSM8K offload uses the server only for first 3 steps per request (phase_min_tokens=3), then runs entirely on edge. Server utilization drops dramatically.

## MATH-500 Offload Sweep (greedy, temp=0, 50 samples)

### Setup
- Server: Qwen3-14B on A100-80GB, Edge: Qwen3-1.7B on A40
- temperature=0 (greedy), max_new_tokens=512, adaptive=true
- Varying `phase_min_tokens` to control offload timing

### Results

| min_tokens | 14B portion | Accuracy | Throughput | vs baseline |
|-----------|------------|----------|------------|-------------|
| 3 | 3% | 62% (31/50) | 70.6 t/s | +29% |
| 10 | 15% | 66% (33/50) | 68.3 t/s | +24% |
| 20 | 31% | 66% (33/50) | 65.7 t/s | +20% |
| **30** | **46%** | **74% (37/50)** | **63.2 t/s** | **+15%** |
| 50 | 68% | 74% (37/50) | 59.5 t/s | +8% |
| ∞ (no offload) | 100% | 80% (40/50) | 54.9 t/s | baseline |
| 1.7B standalone | 0% (ref) | 59.5% (119/200) | - | - |

![Offload Accuracy vs Throughput Tradeoff](offload_tradeoff.png)

### Key findings

1. **Accuracy saturates at ~46% 14B usage (min=30)**: 74% accuracy = 93% of full 14B quality. Increasing beyond 46% yields diminishing returns (+6pp for remaining 54% of 14B compute).

2. **Throughput scales linearly with offload ratio**: Each percentage of 14B usage costs ~0.16 t/s. The tradeoff is predictable.

3. **Sweet spot at min=30**: ~150 tokens of 14B-verified reasoning is enough to set the correct solution direction. After that, 1.7B continues the established pattern with minimal quality loss.

4. **First tokens matter most**: Going from 3% → 46% 14B gains +12pp accuracy. Going from 46% → 100% gains only +6pp. This validates the server-first probe design — initial tokens carry disproportionate importance.

5. **Greedy decoding**: temp=0 eliminates sampling noise. Accept rate is 4.96 for server-verified steps, confirming very high draft-target agreement on math.

### Accuracy by output length

| Bucket | N | noOff | min50 | min30 | min20 | min10 | min3 |
|--------|---|-------|-------|-------|-------|-------|------|
| <200 tok | 9 | **100%** | 100% | 100% | 100% | 100% | 89% |
| 200-400 tok | 22 | **100%** | 95% | 95% | 82% | 77% | 82% |
| 400+ tok | 11 | **73%** | 55% | 55% | 36% | 55% | 45% |
| **Total** | **50** | **80%** | **74%** | **74%** | **66%** | **66%** | **62%** |

- Short queries (<200 tok): finish before offload kicks in → accuracy unaffected
- Medium queries (200-400 tok): min=30+ covers most tokens → near-full accuracy
- Long queries (400+ tok): even noOff only 73% — 14B struggles too. Offload degrades further
- The "staircase" accuracy curve is driven by medium queries becoming fully 14B-verified as min_tokens increases

Additional findings:
- 8 queries are wrong in ALL configs including noOff — these are fundamentally hard problems
- 2 queries (req 17, 30) are wrong with noOff but correct with some offload configs — 1.7B finds a different (correct) path

### Implications for offload policy

- Fixed `phase_min_tokens=30` works well for MATH-500 style reasoning tasks
- For shorter outputs (~100 tokens), min=30 may leave little room for offload
- A proportion-based policy (e.g., "verify first 40% of tokens") could adapt to varying output lengths
- Task-dependent: knowledge tasks (MMLU-Pro) may need higher 14B ratio

## GSM8K Offload Sweep (greedy, temp=0, 50 samples)

### Setup
- Server: Qwen3-14B on A100-80GB, Edge: Qwen3-1.7B on A40
- temperature=0 (greedy), max_new_tokens=512, adaptive=true
- Average output length: 258 tokens (shorter than MATH-500's 375)

### Results

| min_tokens | 14B portion | Accuracy | Throughput |
|-----------|------------|----------|------------|
| 1.7B standalone | 0% | 72% (36/50) | - |
| 3 | 4% | 74% (37/50) | 68.7 t/s |
| 10 | 18% | 78% (39/50) | 65.3 t/s |
| 20 | 38% | 74% (37/50) | 61.0 t/s |
| **30** | **60%** | **90% (45/50)** | **57.2 t/s** |
| ∞ (no offload) | 100% | 94% (47/50) | 49.7 t/s |

### Accuracy by output length

| Bucket | N | noOff | min=30 | min=20 | min=10 | min=3 |
|--------|---|-------|--------|--------|--------|-------|
| <200 | 11 | 100% | 100% | 82% | 91% | 73% |
| 200-400 | 33 | 94% | 94% | 79% | 79% | 76% |
| 400+ | 6 | 83% | 50% | 33% | 50% | 67% |
| **Total** | **50** | **94%** | **90%** | **74%** | **78%** | **74%** |

- min=30 covers ~60% of tokens with 14B → short/medium queries fully verified
- 400+ queries still degrade (50-67%) regardless of min_tokens — long reasoning hard for 1.7B
- Pattern matches MATH-500: accuracy jumps at min=30 when medium queries become fully 14B-verified

### Comparison with Query-Level Routing

![GSM8K Intra-Query vs Query-Level Offload](gsm8k_offload_comparison.png)

At comparable 14B usage (~60%), intra-query offload (90%) matches or exceeds query-level routing (88%) — without requiring a separate routing classifier. The server-first probe approach naturally identifies "easy continuation" points within each query.

## Relationship to Adaptive Proactive

Adaptive proactive and offloading address different latency regimes:

| Server RTT | Strategy |
|-----------|----------|
| Low (RTT ≈ proactive) | Adaptive proactive: fit tree in RTT window |
| Medium (RTT > proactive) | Adaptive proactive: grow deeper tree |
| High (RTT >> draft) | Offload: switch to edge-only when confident |

The long-term goal is a unified system that dynamically transitions between these strategies based on measured RTT and confidence.
