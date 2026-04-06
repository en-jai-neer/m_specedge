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

## Relationship to Adaptive Proactive

Adaptive proactive and offloading address different latency regimes:

| Server RTT | Strategy |
|-----------|----------|
| Low (RTT ≈ proactive) | Adaptive proactive: fit tree in RTT window |
| Medium (RTT > proactive) | Adaptive proactive: grow deeper tree |
| High (RTT >> draft) | Offload: switch to edge-only when confident |

The long-term goal is a unified system that dynamically transitions between these strategies based on measured RTT and confidence.
