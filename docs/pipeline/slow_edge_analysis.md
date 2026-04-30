# Slow Edge Pipeline Analysis (2026-04-30)

## Context

Pipeline verification was designed for high-latency networks (RTT >> edge forward time). On A100 edge (+50ms latency), it achieves +7-11% throughput. The question: **does it help when edge is the bottleneck (e.g., Jetson Orin NX)?**

## Key Mechanism: Adaptive Pipeline Depth

```python
_adaptive_depth = max(1, math.ceil(_ema_actual_rtt / _ema_build_time))
```

When `build_time >> RTT`, depth → 1 (sequential, equivalent to baseline). When `RTT >> build_time`, depth grows and pipeline overlaps multiple trees.

## Edge Build Time Comparison (Measured)

| Device | LEAF_FWD (per grow step) | Draft tree build (beam=4) | Server process |
|---|---|---|---|
| A100 | ~15ms | ~76ms (beam=5) | ~94ms (50ms lat + 44ms fwd) |
| Jetson Orin NX | **42.6ms** | ~170ms (est. beam=4) | ~94ms |

Jetson's per-iteration forward is **2.8× slower** than A100 (42.6ms vs ~15ms).

## Proactive Tree Depth (Measured)

Proactive tree growth is bounded by `time_budget = EMA(client_wait)`:

| Device | 0ms one-way | Time Budget | LEAF_FWD | Proactive Depth | Max Depth |
|---|---|---|---|---|---|
| A100 | 0ms | ~70ms | ~15ms | avg 3-4 | 5 |
| **Jetson** | **0ms** | **131ms** | **42.6ms** | **avg 1.5** | **2** |

Jetson proactive reaches only depth 1-2 despite budget=131ms because each iteration costs 42.6ms. The budget is larger than expected (~131ms vs ~70ms RTT) because `client_wait` includes edge draft build time.

Depth distribution (Jetson, 0ms, SpecBench): `{1: 1521, 2: 1519}` — roughly 50/50 between depth 1 and 2.

## Expected Pipeline Depth by Latency

All latency values are **one-way** (`additional_latency_ms`). RTT ≈ 2 × one-way + ~70ms real network.

| One-way | RTT | A100 depth | Jetson depth | Regime |
|---|---|---|---|---|
| 0ms | ~70ms | 1 | 1 | Both sequential |
| 25ms | ~120ms | 2 | 1 | A100 benefits, Jetson doesn't |
| 50ms | ~170ms | 2-3 | 1-2 | A100 strong, Jetson transition |
| 100ms | ~270ms | 3-4 | 2-3 | Both benefit |
| 200ms | ~470ms | 5-6 | 3-4 | Both strong pipeline |

## Break Beam: Disproportionately Valuable on Slow Edge

After a pipeline break, recovery requires building a fresh tree. Break beam (break_beam=3 instead of 5) saves:
- **A100**: (beam5 - beam3) × 15ms = ~30ms per break
- **Jetson**: (beam5 - beam3) × 42.6ms = **~85ms per break** (2.8× more savings)

With break rate ~25%, this translates to significant throughput recovery on Jetson.

## A100 RTT Sweep Results (v30, 56q)

Baseline uses adaptive proactive with `max_beam_len` scaled to fill RTT: beam=5 at 0ms, beam=8 at 25ms, beam=12 at 50ms, beam=20 at 100ms.

| add_latency | BL GSM8K | Pipe GSM8K | Δ | BL SpecBench | Pipe SpecBench | Δ |
|---|---|---|---|---|---|---|
| 0ms | 54.0 | — | — | 42.7 | — | — |
| +25ms | 45.1 | 44.5 | -1.4% | 31.4 | 31.3 | -0.2% |
| +50ms | 37.6 | 40.2 | **+6.7%** | 23.9 | 26.5 | **+10.8%** |
| +100ms | 29.8 | 31.5 | **+5.5%** | 17.7 | 19.1 | **+8.1%** |

Pipeline provides consistent +5-11% improvement at +50ms and above. At +25ms, pipeline overhead ≈ benefit.

## Jetson Baseline Results (Measured)

| Config | Dataset | Queries | Tokens | tok/s | A100 BL | Ratio |
|---|---|---|---|---|---|---|
| Jetson BL 0ms | SpecBench | 32 | 6706 | **15.2** | 42.7 | 36% |

- Jetson draft tree (beam=4): ~300ms per step (visible in timeline as large green blocks)
- Server mostly idle between verifications — edge is the bottleneck
- Proactive depth 1-2 only (avg 1.5) — too slow for deeper speculation

## Predictions for Jetson Pipeline

| One-way | Jetson BL (est.) | Jetson Pipe (est.) | Δ | Reasoning |
|---|---|---|---|---|
| 0ms | 15.2 (measured) | ~14-15 | ~0% | depth=1, overhead only |
| 50ms | ~12 | ~12-13 | ±3% | Transition, break beam starts helping |
| 100ms | ~10 | ~11-12 | +5-15% | depth=2-3, break beam saves 85ms/break |
| 200ms | ~7 | ~9-10 | +15-30% | depth=3-4, strong pipeline |

**Crossover point** (where pipeline beats baseline) expected around 50-100ms one-way, where RTT exceeds Jetson build time (~170ms).

## Potential Optimizations for Slow Edge

1. **break_beam=2**: saves another 42ms/break on Jetson
2. **Adaptive break_beam**: `if _ema_build_time > 100ms: break_beam = 2`
3. **Reduced main beam_len**: beam=3 → faster builds → more pipeline overlap

## TODO: Jetson Pipeline Experiments

- Run pipeline at 0ms, 50ms, 100ms, 200ms one-way latency
- Use `jt_server.py` (renamed to avoid pkill conflict)
- Configs: `config/jt_{bl,pipe}_{0,50,100,200}ms_{gsm8k,specbench}.yaml`
- Server: kingpin1 (job 128114, port 8000), Client: rudi3 (job 128112) via Docker
