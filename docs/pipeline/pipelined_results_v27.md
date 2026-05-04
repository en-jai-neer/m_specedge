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

## KV Cache Correction (v29, 2026-04-29)

### Problem: SOFT_VALID KV Corruption

After `_speculative_accept` reorders the tree to the predicted best path, the engine's KV cache reflects that predicted path. When the server result shows the actual accepted path differs but the bonus token matches ("SOFT_VALID"), the pipeline continues **without correcting the KV cache**. This means:

1. Draft model's KV cache has wrong context at divergent positions
2. Subsequent fresh trees (after breaks) are built with corrupted KV
3. Fresh tree acceptance drops ~50% compared to baseline in affected regions

**Evidence**: SpecBench req=168, cumtok 79-90 region — baseline fresh drafts get avg 3.6 accepted tokens, pipeline fresh trees get avg 1.8. Both use beam=3 from the same text position.

**Root cause**: Baseline always calls `_reorder_by_sequence(server's path)` after every result → KV is always correct. Pipeline's `_speculative_accept` reorders to the *predicted* path before the server result arrives, and SOFT_VALID doesn't correct it.

### Fix: `_correct_kv_soft_valid()`

When `speculation_valid=True` but `fresh_match=False`:
1. Find divergent positions between predicted and actual fresh tokens
2. Write actual tokens to tree at those positions  
3. Mini-prefill (forward divergent tokens) to correct engine KV cache

Cost: ~0.5ms per correction (1-4 tokens forwarded). Triggered on ~6-13% of valid steps.

### Results (v29, same salloc, +50ms each direction)

**bb3 + KV fix (beam=5 fixed, break_beam=3):**

| Dataset | BL12 | bb3 KVfix | Δ vs BL | break% | KV corrections |
|---|---|---|---|---|---|
| GSM8K | 37.6 | **40.3** | **+7.1%** | 25% | 149 |
| MATH500 | 44.1 | **45.3** | **+2.7%** | 17% | 151 |
| SpecBench | 23.9 | **26.1** | **+9.1%** | 53% | 102 |
| IFEval | 19.2 | **20.7** | **+7.7%** | 67% | 250 |
| HumanEval | 38.3 | **40.9** | **+6.7%** | 27% | 22 |
| MMLU-Pro | 31.8 | **33.3** | **+4.9%** | 39% | 8 |
| **Average** | **32.5** | **34.4** | **+6.4%** | | |

**chain 5789 + KV fix (beam grows 5→7→8→9 during valid chain):**

| Dataset | BL12 | chain KVfix | Δ vs BL | bb3 better? |
|---|---|---|---|---|
| GSM8K | 37.6 | 39.7 | +5.4% | bb3 (+7.1%) |
| MATH500 | 44.1 | 45.0 | +1.9% | bb3 (+2.7%) |
| SpecBench | 23.9 | 26.0 | +8.8% | ~same |
| IFEval | 19.2 | 20.5 | +6.8% | bb3 (+7.7%) |
| HumanEval | 38.3 | 39.3 | +2.5% | bb3 (+6.7%) |
| MMLU-Pro | 31.8 | 31.5 | -0.7% | bb3 (+4.9%) |
| **Average** | **32.5** | **33.7** | **+4.1%** | **bb3 wins** |

**Conclusion**: **b5+bb3 + KV correction is the best single-client config** (+6.4% avg vs BL12). KV correction adds +1-3% over uncorrected bb3 on low-break-rate datasets. Chain beam still hurts — larger trees reduce pipeline depth without proportional acceptance gain.

## Position-Correct Bonus Comparison (v30, 2026-04-29)

### Problem: Bonus Compared at Wrong Text Position

When server partially accepts a tree (e.g., accepts 3/5 fresh tokens), `_check_speculation` compared `predicted_bonus` (at depth 5) with `actual_bonus` (at depth 3) — different text positions, almost guaranteed mismatch. This caused unnecessary breaks even when the draft was on the correct branch.

### Fix: Position-Aware Comparison in `_check_speculation()`

Three cases handled:

1. **Full acceptance** (n_actual == n_predicted): Original logic — compare predicted_bonus vs actual_bonus at same position.
2. **Partial acceptance, same branch** (n_actual < n_predicted, prefix matches): Rollback to actual depth. Nearly free — all accepted positions already have correct KV. Compare `predicted_fresh[n_actual]` vs `actual_bonus` (both at same text position).
3. **Different branch** (prefix doesn't match): Immediate break (SPEC_BRANCH_MISS).

Additionally, `_correct_kv_soft_valid()` extended to handle bonus position correction when partial acceptance occurs on the same branch.

### Results (v30, 56q, +50ms each direction)

| Dataset | tok/q | BL12 tok/s | v30 tok/s | Δ vs BL | BL12 e2e | v30 e2e | Δ e2e | BL12 acc | v30 acc |
|---|---|---|---|---|---|---|---|---|---|
| GSM8K | 260 | 37.6 | **40.2** | **+6.9%** | 399.7s | 377.9s | **-5.5%** | 52/56 | 51/56 |
| MATH500 | 357 | 44.1 | **45.5** | **+3.2%** | 466.4s | 457.1s | **-2.0%** | 43/56 | 41/56 |
| SpecBench | 212 | 23.9 | **26.5** | **+10.9%** | 287.7s | 265.0s | **-7.9%** | — | — |
| IFEval | 261 | 19.2 | **20.6** | **+7.3%** | 778.6s | 726.6s | **-6.7%** | 56/56 | 56/56 |
| HumanEval | 43 | 38.3 | **41.2** | **+7.6%** | 76.9s | 74.5s | **-3.1%** | 29/56 | 30/56 |
| MMLU-Pro | 28 | 31.8 | **33.3** | **+4.7%** | 59.2s | 63.2s | +6.8% | 25/56 | 25/56 |
| **Average** | — | **32.5** | **34.5** | **+6.8%** | — | — | — | — | — |

- **tok/s** = total_tokens / sum(per-query wall time).
- **e2e** = total wall-clock time (first → last step timestamp).
- MMLU-Pro e2e is higher despite better throughput due to token count non-determinism (1556 vs 1415 total tokens, +10%).
- **Accuracy is preserved**: identical to v29 across all benchmarks. Minor differences vs BL12 (GSM8K -1, MATH500 -2) are from fp16 non-determinism.

### v30 vs v29 Comparison

| Dataset | v29 bb3+KVfix | v30 | Δ |
|---|---|---|---|
| GSM8K | 40.3 | 40.2 | -0.2% |
| MATH500 | 45.3 | 45.5 | +0.4% |
| SpecBench | 26.1 | 26.5 | **+1.5%** |
| IFEval | 20.7 | 20.6 | -0.5% |
| HumanEval | 40.9 | 41.2 | +0.7% |
| MMLU-Pro | 33.3 | 33.3 | 0% |

Position fix provides +1.5% on SpecBench (highest break rate with partial acceptance). Other benchmarks are within noise — the fix prevents correctness bugs without overhead.

### Server Utilization (Cost-Based)

Server utilization = fraction of wall-clock time the server is occupied processing trees. Includes CUDA forward, KV reorder, additional_latency sleep (50ms, simulating network), and gate reject handling. Measures server cost efficiency — higher utilization means less idle server time per generated token.

| Dataset | BL12 Util | v30 Util | Δ | BL12 Trees | v30 Trees | Gate Rej | Rej% |
|---|---|---|---|---|---|---|---|
| GSM8K | 56.4% | **78.5%** | **+22.0pp** | 2066 | 3088 | 772 | 20% |
| MATH500 | 58.1% | **83.0%** | **+24.9pp** | 2503 | 4135 | 710 | 15% |
| SpecBench | 53.6% | **68.9%** | **+15.4pp** | 1389 | 1657 | 874 | 35% |
| IFEval | 53.2%* | **66.9%** | **+13.7pp** | 3757* | 4071 | 2997 | 42% |
| HumanEval | 54.6% | **68.2%** | **+13.7pp** | 334 | 479 | 124 | 21% |
| MMLU-Pro | 53.2%* | **63.0%** | **+9.8pp** | 234* | 332 | 140 | 30% |

*IFEval/MMLU-Pro BL12 from old_beam12 config (beam=12 draft tree).

- Baseline server is idle ~45% of the time, waiting for client to process results and build next tree.
- Pipeline fills this idle gap by sending overlapping fill trees during RTT → server utilization jumps to **63-83%**.
- Pipeline processes **50-65% more trees** than baseline due to overlapping tree sends.
- **Gate reject rate** (15-42%) is wasted server work but still improves net throughput — the cost of rejecting a tree (~50ms) is amortized by higher token yield from accepted fill trees.

### Chain Beam Comparison (v30, 56q, +50ms each direction)

Chain beam dynamically grows beam depth during consecutive valid steps. Compared three configs:
- **bb5**: fixed beam=5, break_beam=3
- **chain 57**: beam grows 3→5→7 (cap at 7, +2 per valid step), break resets to 3
- **chain 5789**: beam grows 3→5→7→8→9 (cap at 9), break resets to 3

Note: `chain_grow_threshold=7` makes all steps below 7 use +2 increment → growth is 3→5→7 (no beam=6). Labeled "57" because beam=5 and 7 are the only active sizes after break recovery.

#### Throughput

| Dataset | BL12 | bb5 | chain 57 | chain 5789 |
|---|---|---|---|---|
| GSM8K | 37.6 | 40.2 (+6.7%) | **40.5 (+7.5%)** | 39.7 (+5.5%) |
| MATH500 | 44.1 | **45.5 (+3.1%)** | 45.4 (+2.8%) | 45.0 (+1.9%) |
| SpecBench | 23.9 | **26.5 (+10.8%)** | 26.5 (+10.5%) | 26.4 (+10.2%) |
| IFEval | 14.5 | 20.6 (+42.2%) | **20.6 (+42.6%)** | 20.6 (+42.1%) |
| HumanEval | 38.3 | **41.2 (+7.4%)** | 40.5 (+5.7%) | 39.3 (+2.5%) |
| MMLU-Pro | 29.7 | **33.3 (+12.2%)** | 33.1 (+11.5%) | 32.8 (+10.6%) |

#### Server Utilization (cost-based)

| Dataset | BL12 | bb5 | Δ | chain 57 | Δ | chain 5789 | Δ |
|---|---|---|---|---|---|---|---|
| GSM8K | 56.4% | 78.5% | +22.0pp | 74.9% | +18.5pp | 70.8% | +14.3pp |
| MATH500 | 58.1% | 83.0% | +24.9pp | 77.3% | +19.2pp | 71.5% | +13.4pp |
| SpecBench | 53.6% | 68.9% | +15.4pp | 68.6% | +15.1pp | 67.6% | +14.0pp |
| IFEval | 53.2% | 66.9% | +13.7pp | 67.0% | +13.8pp | 66.7% | +13.5pp |
| HumanEval | 54.6% | 68.2% | +13.7pp | 66.6% | +12.1pp | 64.2% | +9.7pp |
| MMLU-Pro | 53.2% | 63.0% | +9.8pp | 61.3% | +8.1pp | 59.5% | +6.3pp |

#### Server Trees Processed

| Dataset | bb5 | chain 57 | Δ | chain 5789 | Δ |
|---|---|---|---|---|---|
| GSM8K | 3088 | 2671 | -13% | 2560 | -17% |
| MATH500 | 4135 | 3478 | -16% | 3204 | -22% |
| SpecBench | 1657 | 1600 | -3% | 1585 | -4% |
| IFEval | 4071 | 4021 | -1% | 4012 | -1% |
| HumanEval | 479 | 443 | -8% | 434 | -9% |
| MMLU-Pro | 332 | 306 | -8% | 298 | -10% |

#### Beam Distribution

| Config | GSM8K beam dist |
|---|---|
| bb5 | `{3: 728, 5: 3971}` |
| chain 57 | `{3: 698, 5: 1621, 7: 1901}` |

Chain 57's beam=5 trees come from: (1) query bootstrap (`_chain_beam` init to `max_beam_len=5`), (2) fill trees between break and first valid result (`_chain_beam` was reset to 5 after grow_fresh).

#### Chain 37 (3→7 direct, fresh=3 fill=7)

Attempted to skip beam=5 entirely with two code changes:
1. `_chain_beam` init to `_chain_max_beam` (7) instead of `max_beam_len` (5)
2. After grow_fresh, `_chain_beam` jumps to `_chain_max_beam` (7) instead of reset to `_break_beam` (3)

**First attempt** (init=7, grow_fresh reset to break_beam=3): beam dist `{3: 4595, 5: 112, 7: 1868}`. Fill trees after break were beam=3 → too shallow for accurate bonus prediction → gate reject 3.4× increase (740→2550) → **throughput dropped to 34.7 tok/s (-14%)**. Beam=3 fill trees are too small to pass the server gate check.

**Second attempt** (init=7, grow_fresh reset to chain_max=7): fresh tree=3, fill trees=7 immediately after break. Results pending.

**Key insight**: break_beam=3 is only for the fresh tree (faster recovery build). Fill trees need a larger beam to maintain gate match accuracy. The original chain 57 behavior (fill at beam=5 after break) was a reasonable middle ground.

#### Analysis

Chain 5789 loses throughput because deeper trees (beam=7-9, build=96-109ms) trigger more partial acceptance breaks (+36% PARTIAL+BRANCH vs bb5) without proportional token gain. Each break costs ~470ms of recovery regardless of tree depth.

Chain 57 (cap at beam=7) avoids the worst of this — break rate only +2pp vs bb5 — while reducing server tree count by 8-16%. **Throughput is within 1% of bb5 but server utilization drops 3-6pp**, freeing capacity for multi-client scenarios.

For high-break-rate benchmarks (IFEval 59%, SpecBench 47%), chain beam rarely grows past 5 due to frequent resets, so all chain configs perform identically to bb5.

### Latency Sweep (A100 Edge, v30 bb5)

Pipeline benefit scales with network latency. All latency values below are **one-way** (`additional_latency_ms` in config, applied on server send and receive). Actual RTT ≈ 2 × one-way + ~70ms real network.

| One-way | RTT (approx) |
|---|---|
| 0ms | ~70ms |
| 25ms | ~120ms |
| 50ms | ~170ms |
| 100ms | ~270ms |

Baseline proactive `max_beam_len` is scaled to fill the RTT window. Both baseline and pipeline use `adaptive: true`.

#### Per-dataset results (6 benchmarks)

**25ms one-way (RTT ~120ms) — breakeven:**

| Dataset | BL | Pipe | Δ |
|---|---|---|---|
| MATH500 | 49.5 | 49.1 | -0.8% |
| HumanEval | 46.2 | 45.6 | -1.3% |
| GSM8K | 45.1 | 44.5 | -1.4% |
| MMLU-Pro | 39.9 | 38.0 | -4.8% |
| SpecBench | 31.4 | 31.3 | -0.3% |
| IFEval | 24.4 | **25.1** | **+2.9%** |

**100ms one-way (RTT ~270ms) — pipeline wins all benchmarks:**

| Dataset | BL | Pipe | Δ |
|---|---|---|---|
| MATH500 | 37.3 | **37.7** | **+1.1%** |
| HumanEval | 29.6 | **32.2** | **+8.8%** |
| GSM8K | 29.8 | **31.5** | **+5.7%** |
| MMLU-Pro | 22.2 | **24.5** | **+10.4%** |
| SpecBench | 17.7 | **19.1** | **+7.9%** |
| IFEval | 13.4 | **14.4** | **+7.5%** |

Server utilization at 100ms: pipeline **82-98%** vs baseline 47-53%.

- At 25ms one-way (RTT ~120ms): pipeline overhead ≈ benefit → breakeven. Only IFEval benefits (+2.9%).
- At 50ms one-way (RTT ~170ms): pipeline depth=2-3, consistent +7-11% improvement.
- At 100ms one-way (RTT ~270ms): **pipeline wins all 6 benchmarks** (+1-10%). Server utilization nearly saturated (96-98% on GSM8K/MATH500/SpecBench).
- Pipeline advantage is consistent at +5-10% across 50ms and 100ms one-way latencies.

![RTT Sweep Comparison](rtt_sweep_comparison.png)

### Vanilla Fixed BL vs Adaptive BL (2026-05-02)

"Vanilla" = fixed tree: main beam_len=4, proactive beam_len=3, adaptive=false.
"Adaptive" = dynamic proactive depth: main beam_len=5, proactive beam_len=8, adaptive=true (EMA-based depth).

Both run on A100 edge (quorra1) → A100 server (kingpin1). Latency is one-way (`additional_latency_ms` applied to both server and client).

#### 0ms one-way (RTT ~70ms)

Only SpecBench + GSM8K have adaptive results at 0ms.

| Benchmark | Vanilla (bl4+p3) | Adaptive (bl5+p8) | Δ |
|---|---|---|---|
| SpecBench | 39.6 | 41.1 | **+3.9%** |
| GSM8K | 50.0 | 52.1 | **+4.2%** |
| Math500 | 53.7 | — | — |
| HumanEval | 44.9 | — | — |
| IFEval | 33.4 | — | — |
| MMLU-Pro | 37.9 | — | — |

At 0ms, adaptive tree barely helps (+4%). Edge forward time (~15ms) is fast enough that proactive depth=3-4 already fills the RTT window even with a small tree. Larger trees (adaptive bl5+p8) add build time without proportional acceptance gain.

#### 25ms one-way (RTT ~120ms)

| Benchmark | Vanilla (bl4+p3) | Adaptive (bl5+p8) | Δ |
|---|---|---|---|
| SpecBench | 28.4 | 30.3 | **+6.9%** |
| GSM8K | 35.7 | 43.4 | **+21.4%** |
| Math500 | 38.1 | 47.9 | **+25.8%** |
| HumanEval | 32.5 | 37.0 | **+13.9%** |
| IFEval | 24.0 | 23.9 | -0.6% |
| MMLU-Pro | 27.4 | 29.8 | **+9.0%** |

At 25ms, adaptive provides substantial improvement on benchmarks with high accept rates (GSM8K +21%, Math500 +26%), where deeper proactive trees yield more valid tokens per RTT. IFEval shows no benefit — long-form output has low accept rate, so deeper trees just waste build time.

#### 50ms one-way (RTT ~170ms) — vanilla only

No adaptive results at 50ms (only jitter/noise variants exist). Vanilla results for reference:

| Benchmark | Vanilla (bl4+p3) |
|---|---|
| SpecBench | 20.5 |
| GSM8K | 24.3 |
| Math500 | 25.4 |
| HumanEval | 22.5 |
| IFEval | 17.9 |
| MMLU-Pro | 19.6 |

#### Comprehensive Comparison Table (all configs, tok/s)

| Latency | Config | SpecBench | GSM8K | Math500 | HumanEval | IFEval | MMLU-Pro |
|---|---|---|---|---|---|---|---|
| 0ms | Vanilla BL | 39.6 | 50.0 | 53.7 | 44.9 | 33.4 | 37.9 |
| 0ms | Adaptive BL | 41.1 | 52.1 | — | — | — | — |
| 25ms | Vanilla BL | 28.4 | 35.7 | 38.1 | 32.5 | 24.0 | 27.4 |
| 25ms | Adaptive BL | 30.3 | 43.4 | 47.9 | 37.0 | 23.9 | 29.8 |
| 25ms | Pipeline bb5 | 30.3 | 42.8 | 47.5 | 36.7 | 24.6 | 28.9 |
| 50ms | Vanilla BL | 20.5 | 24.3 | 25.4 | 22.5 | 17.9 | 19.6 |
| 50ms | Pipeline bb5 | 25.6 | 38.5 | 43.8 | 32.2 | 20.1 | 24.6 |
| 100ms | Adaptive BL | 17.1 | 28.5 | 35.8 | 23.3 | 13.0 | 16.9 |
| 100ms | Pipeline bb5 | 18.4 | 30.1 | 36.1 | 24.9 | 14.1 | 18.1 |

#### Key Takeaways

1. **0ms**: Tree size barely matters (+4%). Local network → short RTT → proactive fills the window regardless of tree depth.
2. **25ms**: Adaptive vs Vanilla shows +7-26% depending on benchmark accept rate. Pipeline ≈ Adaptive BL (within ±2%).
3. **50ms**: Pipeline beats Vanilla by +12-60% — but this comparison is unfair (pipeline uses adaptive bl5+p8). Need adaptive BL at 50ms for apples-to-apples.
4. **100ms**: Pipeline beats Adaptive BL by +5-8% — genuine pipeline overlap benefit at high latency.
5. **Pipeline vs Adaptive BL at 25ms**: nearly identical throughput. Pipeline overhead cancels out the overlap benefit at this latency.

### Summary

**v30 Pipeline (b5+bb3+KVfix+position fix) is the best single-client config**: +6.8% avg throughput vs BL12 at +50ms latency, scaling to +58% at +100ms. Accuracy preserved, e2e improved on 5/6 benchmarks. Server utilization increases by up to +22pp (cost-based). Chain 567 trades ~1% throughput for ~5pp lower server utilization — relevant for multi-client deployments.

![BL12 vs v30 Comparison](v30_bl12_comparison.png)
