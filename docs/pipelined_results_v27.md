# Pipelined Verification Results (v27, 2026-04-28)

## Setup

- **Draft**: Qwen3-1.7B on edge (quorra1, A100)
- **Target**: Qwen3-14B on cloud (kingpin1, A100)
- **Additional latency**: +50ms each direction (server-side), total RTT ~170ms
- **Config**: budget=32, branch_width=16, preempt=ON, bonus_K=2, temp=0

## BL12 Config Fix

IFEval, HumanEval, MMLU-Pro baseline configs had `max_beam_len: 12` for draft tree (should be 3).
Only `proactive.max_beam_len` should be 12. Fix: `max_beam_len: 3`.

| Dataset | BL12 (old beam=12) | BL12 (fixed beam=3) | Change |
|---|---|---|---|
| GSM8K | 35.7 | 35.7 | — (was correct) |
| MATH500 | 42.3 | 42.3 | — (was correct) |
| SpecBench | 22.8 | 22.8 | — (was correct) |
| MMLU-Pro | 22.8 | 21.5 | -5.7% |
| IFEval | 13.9 | **18.6** | **+33.6%** |
| HumanEval | 23.4 | **28.6** | **+22.2%** |

## Main Results (56q, +100ms RTT, corrected BL12)

| Dataset | tok/q | BL12 tok/s | Pipe tok/s | Δ | BL12 e2e | Pipe e2e | Δ e2e |
|---|---|---|---|---|---|---|---|
| MMLU-Pro | 23 | 31.8 | 32.7 | +3.1% | 59.2s | 64.2s | +8.5% |
| HumanEval | 39 | 38.3 | 40.5 | **+5.8%** | 76.9s | 77.0s | +0.1% |
| SpecBench | 205 | 23.9 | 23.8 | -0.6% | 287.7s | 299.6s | +4.1% |
| GSM8K | 255 | 37.6 | 38.4 | +2.1% | 399.7s | 405.3s | +1.4% |
| IFEval | 259 | 19.2 | 18.5 | -4.0% | 778.6s | 794.5s | +2.0% |
| MATH500 | 352 | 44.1 | 43.0 | -2.5% | 466.4s | 487.7s | +4.6% |

- **tok/s** = total_tokens / sum(per-query wall time). Per-query wall = first step timestamp → last step timestamp (includes prefill, excludes inter-query gap).
- **e2e** = total wall-clock time (first → last timestamp).
- e2e differences are primarily from **non-deterministic token count divergence**, not pipeline overhead. Example: MMLU-Pro q3 generates 7 tok (BL) vs 149 tok (Pipe) due to fp16 non-determinism causing different generation paths. 4 divergent queries account for the entire 5s e2e gap.

**Key finding**: Pipeline is +2-6% faster in generation for short outputs, roughly equal for long outputs. E2e is dominated by token count non-determinism for short-output benchmarks.

## Break Beam (bb3)

After a break, the fresh tree build dominates recovery time (~109ms for beam=7). `break_beam_len=3` reduces this to ~37ms by building a smaller tree for the break recovery.

### b5+bb3 (56q, +100ms RTT)

| Dataset | BL12 | Pipe b5 | Δ vs BL | b5+bb3 | Δ vs BL | break% |
|---|---|---|---|---|---|---|
| GSM8K | 37.6 | 38.4 | +2.1% | **39.9** | **+6.1%** | 26% |
| MATH500 | 44.1 | 43.0 | -2.5% | **44.8** | **+1.6%** | 18% |
| SpecBench | 23.9 | 23.8 | -0.6% | **26.1** | **+9.2%** | 53% |
| IFEval | 19.2 | 18.5 | -4.0% | **20.6** | **+7.3%** | 67% |
| HumanEval | 38.3 | 40.5 | +5.8% | 39.7 | +3.7% | 28% |
| MMLU-Pro | 31.8 | 32.7 | +3.1% | 32.8 | +3.1% | 44% |

bb3 improvement correlates with break rate: SpecBench (53%) +9.6%, IFEval (67%) +11.4%.
High break rate → more break recovery events → bb3 saves more time per event.
b5+bb3 beats BL12 on 4/6 benchmarks.

## Break Recovery Analysis

After a break, pipeline's recovery sequence:
1. Process result + rollback: ~2ms
2. **CUDA sync** (if fresh tokens diverge): **~13ms** — from mini-prefill forward in rollback
3. Output tokens: ~14ms misc
4. **Grow fresh tree**: beam×15ms (dominant cost)
5. Build+send+spec+grow fill: ~110ms

Total: ~160ms (bb3) to ~236ms (b7).

**Why CUDA sync (13ms)?** Pipeline spec_accepts and reorders KV cache BEFORE server response arrives. If server chose a different path, the KV at divergent positions is wrong → must re-forward (mini-prefill). Baseline doesn't have this because it keeps all tree paths' KV intact until server responds, then just gathers the correct path.

## bb3 Beam Sweep (56q, +100ms RTT)

| Dataset | BL12 | b5+bb3 | Δ | b7+bb3 | Δ | b9+bb3 | Δ | best |
|---|---|---|---|---|---|---|---|---|
| GSM8K | 37.6 | **39.9** | **+6.0%** | 38.9 | +3.4% | 37.4 | -0.6% | b5 |
| MATH500 | 44.1 | 44.8 | +1.4% | **44.8** | **+1.5%** | 44.1 | +0.0% | b5/b7 |
| SpecBench | 23.9 | **26.1** | **+9.0%** | 25.8 | +7.8% | 23.4 | -2.4% | b5 |
| IFEval | 19.2 | **20.6** | **+7.0%** | 19.8 | +2.9% | 18.6 | -3.2% | b5 |
| HumanEval | 38.3 | **39.7** | **+3.7%** | 35.8 | -6.7% | 35.2 | -8.3% | b5 |
| MMLU-Pro | 31.8 | **35.0** | **+10.2%** | 32.3 | +1.7% | 31.7 | -0.3% | b5 |

**b5+bb3 is optimal across all benchmarks.** Larger beams (b7, b9) have higher break rates that offset the deeper tree advantage. b9+bb3 is roughly equal to or worse than BL12.

## Chain Beam (dynamic beam growth during valid chain)

Break 후 beam=3 (break_beam)에서 시작, valid step마다 beam 증가, max 9까지. Two growth patterns tested:

- **v28 (5789)**: below threshold(7) +2, above +1 → 3→5→7→8→9
- **v28b (456789)**: always +1 → 3→4→5→6→7→8→9

### 5q GSM8K results

| Config | tok/s | break% | avg chain_beam |
|---|---|---|---|
| b5+bb3 | **39.9** | 26% | 5.0 (fixed) |
| v28 (5789) | 33.7 | 30% | 5.9 |
| v28b (456789) | 34.3 | 30% | 5.0 |

Chain beam **reduces throughput by ~15%** in single-client. When beam grows to 7-9, each tree takes longer to build (~105-135ms vs 75ms for beam=5), reducing the number of trees in the pipeline per unit time. The token gain from deeper trees does not compensate.

**Chain beam may benefit multi-client** scenarios (fewer, larger trees → less server load per client), but hurts single-client throughput.

### 56q results

| Dataset | BL12 | b5+bb3 | Δ | v28 (5789) | Δ | v28b (456789) | Δ | best |
|---|---|---|---|---|---|---|---|---|
| GSM8K | 37.6 | **39.9** | **+6.0%** | 34.9 | -7.2% | 35.8 | -5.0% | b5+bb3 |
| MATH500 | 44.1 | **44.8** | **+1.4%** | 38.3 | -13.3% | 38.5 | -12.7% | b5+bb3 |
| SpecBench | 23.9 | 26.1 | +9.0% | **26.5** | **+10.5%** | 26.3 | +9.7% | v28 |
| IFEval | 19.2 | 20.6 | +7.0% | 20.7 | +7.7% | **20.9** | **+8.5%** | v28b |
| HumanEval | 38.3 | **39.7** | **+3.7%** | 35.8 | -6.6% | 36.7 | -4.3% | b5+bb3 |
| MMLU-Pro | 31.8 | **35.0** | **+10.2%** | 32.1 | +1.0% | 32.5 | +2.5% | b5+bb3 |
| **Average** | **32.5** | **34.3** | **+5.6%** | 31.4 | -3.5% | 31.8 | -2.2% | **b5+bb3** |

**Chain beam hurts low-break-rate benchmarks** (GSM8K 28%, MATH500 24%, HumanEval 29%): beam grows to 7-9 → build time 105-135ms → fewer trees per RTT → throughput drops 5-13%.

**Chain beam helps high-break-rate benchmarks** (SpecBench 46%, IFEval 62%): beam mostly stays at 3-5 (frequent breaks prevent growth) → behaves like bb3 with occasional larger trees. Marginal gain over b5+bb3.

Chain beam distribution (v28):
- Low break (MATH500 24%): avg_cb=6.3, beam=9 is most common (1287/5079 steps)
- High break (IFEval 62%): avg_cb=4.2, beam=3 dominates (2817/4518 steps)

**Conclusion**: For single-client throughput, **b5+bb3 is optimal** (+5.6% avg vs BL12). Chain beam is counterproductive — the throughput cost of larger trees outweighs the benefit of more tokens per tree. Chain beam may only benefit multi-client scenarios where reducing server request rate matters.
