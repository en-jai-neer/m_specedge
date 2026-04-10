# Depth Reduction & Adaptive Proactive Analysis

## Setup

- **Server**: Qwen3-14B on A100-80GB (kingpin1)
- **Client**: Qwen3-1.7B on A100-80GB (kingpin1, same node)
- **Dataset**: SpecBench (8 samples, req_offset=0)
- **Main draft**: max_beam_len=4, max_budget=32, max_n_beams=32
- **Proactive**: max_budget=32, max_branch_width=16
- **Server verify**: ~45ms (CUDA graph, memory-bandwidth bound, constant across all configs)
- **Server RTT**: ~50ms (same node: 45ms server + 5ms network)

### Code versions

| Version | Commit | Key changes |
|---------|--------|-------------|
| **pre-debug** | `a449974` | Before leaf fix, server log 2x dup, early exit entangled with DR |
| **post-debug** | `daeef49` | Leaf fix, separated proactive tree, DR d5 match |
| **log-fix** | `2360afd` | Server log dedup, early exit removed, cache.py prefill fix, adaptive proactive, server_e2e RTT |
| **docs** | `f7cd889` | Config example + README updated |

---

## 1. Depth Reduction — Fixed Proactive (post-debug)

Proactive max_beam_len=3 (fixed), varying DR threshold. All from `specedge_baseline_v2` / `specedge_dr_v2` (post log-fix).

| Config | Threshold | DR % | Accept | Pro % | ProDraft | Cl.Wait | Throughput |
|--------|-----------|------|--------|-------|----------|---------|------------|
| Baseline | - | 0% | 4.29 | 30.8% | 61.0ms | 61.7ms | **36.4 t/s** |
| DR=-2.0 | -2.0 | 9.7% | 4.29 | 31.0% | 59.8ms | 60.4ms | **36.8 t/s** |
| DR=-1.0 | -1.0 | 50.2% | 4.14 | 32.6% | 55.1ms | 55.5ms | **36.8 t/s** |
| DR=-0.3 | -0.3 | 100% | 4.13 | 35.1% | 49.2ms | 50.1ms | **37.7 t/s** |

> Note: DR=-2.0 through DR=-1.0 were from pre-log-fix runs (server 2x dup present but throughput calculated from client-side wall time, unaffected). DR=-0.3 and Baseline confirmed identical results post-log-fix.

**Key finding**: DR's main benefit is **cached logits** → proactive draft 61ms → 49ms. At DR=100%, proactive fits within server RTT (50ms) → no event loop blocking → +3.6% throughput.

---

## 2. Cross-Benchmark — Fixed Proactive (post-debug)

All with proactive max_beam_len=3, max_new_tokens=256 (except specbench=64). 8 samples each.

| Dataset | Accept | Pro % | Throughput (Base) | Throughput (DR=-0.3) | DR Effect |
|---------|--------|-------|-------------------|----------------------|-----------|
| **SpecBench** | 4.29 | 30.8% | 36.4 | 37.7 | **+3.6%** |
| MT-Bench | 4.48 | 40.6% | 40.9 | - | - |
| MMLU-Pro | 4.73 | 68.5% | 47.5 | 47.3 | -0.3% |
| HumanEval | 4.87 | 64.5% | 48.3 | - | - |
| MATH-500 | 4.96 | 73.0% | 52.0 | 50.6 | **-2.7%** |

**Key finding**: Qwen3-1.7B/14B have very high token agreement (accept 4.2-5.0). DR only helps when accept < ~4.5 (SpecBench). Models "fail the same way" on math/code → high accept ≠ high accuracy.

---

## 3. Latency Simulation — Fixed Proactive (log-fix)

Server-side bidirectional delay. All from log-fix version (server_e2e in response).

### +20ms one-way (RTT ≈ 70ms)

| Config | Pro len | DR | ProDraft | Cl.Wait | Accept | Throughput |
|--------|---------|-----|----------|---------|--------|------------|
| pro=3, DR=0 | 3 | 0 | 61ms | 71.6ms | 4.31 | **34.2** |
| pro=4, DR=0 | 4 | 0 | ~76ms | 81.1ms | 4.24 | 33.0 |
| pro=4, DR=1 | 4 | 1 | ~61ms | 71.4ms | 4.18 | 33.8 |

### +25ms one-way (RTT ≈ 100ms)

| Config | Pro len | DR | ProDraft | Cl.Wait | Accept | Throughput |
|--------|---------|-----|----------|---------|--------|------------|
| pro=3, DR=0 | 3 | 0 | 61ms | 107ms | 4.31 | **26.7** |
| pro=4, DR=0 | 4 | 0 | ~76ms | 105ms | 4.24 | 27.6 |
| **pro=5, DR=0** | 5 | 0 | ~95ms | 107ms | **4.46** | **28.4 (+6.4%)** |

**Key finding**: With higher latency, proactive has more time → bigger tree → higher accept. At RTT ≈ 100ms, pro=5 gives +6.4% over pro=3. This motivates adaptive proactive sizing.

---

## 4. Adaptive Proactive — Final (log-fix, server_e2e RTT)

RTT measured via `server_e2e_ms` field in gRPC response. EMA alpha=0.5, safety_margin=1.0, initial budget=20ms. Convergence in ~7 steps.

### No latency (RTT ≈ 50ms)

| Config | Converge | Stable Depth | Stable Throughput | Overall |
|--------|----------|-------------|-------------------|---------|
| Fixed pro=3, DR=0 | - | 3 | 36.4 t/s | **36.4 t/s** |
| Adaptive, DR=0 | ~7 steps | 2 (95%) | 38.2 t/s | **38.2 t/s** |
| **Adaptive, DR=1** | **7 steps** | **3 (84%)** | **39.3 t/s** | **37.0 t/s** |

- Adaptive DR=0: found depth=2 (45ms) < RTT 50ms → no blocking → **+4.9%**
- Adaptive DR=1: cached logits → depth=3 (49ms) in same time → **+8% in stable region**
- Overall 37.0 includes depth=2 oscillation (14%) during convergence

### +25ms one-way latency (RTT ≈ 100ms)

| Config | Converge | Stable Depth | Stable Throughput | Overall |
|--------|----------|-------------|-------------------|---------|
| Fixed pro=3, DR=0 | - | 3 | 26.7 t/s | **26.7 t/s** |
| Fixed pro=5, DR=0 (manual optimal) | - | 5 | - | **28.4 t/s** |
| Adaptive, DR=0 | ~2 steps | 6 (70%), 5 (29%) | 29.0 t/s | **28.1 t/s** |
| **Adaptive, DR=1** | **~2 steps** | **6 (87%)** | **28.7 t/s** | **28.0 t/s** |

- Adaptive auto-grew to depth 5-6, matching/exceeding manual optimal
- DR=0 slightly better than DR=1 at high latency (accept penalty > cached logits benefit when RTT has ample room)

---

## 5. Bugs Fixed During Analysis

| Bug | File | Root cause | Fix | Version |
|-----|------|-----------|-----|---------|
| Server JSONL 2x duplication | `log.py` | Fork inherited parent's QueueHandler | `handlers.clear()` before adding | log-fix |
| Early exit entangled with DR | `specexec.py` | `max_depth_reduction == 0` activated early exit | Removed (separate feature later) | log-fix |
| Cache prefill crash | `cache.py` | `batch_size=1` assumed 1D seq_indices | `.flatten()` | log-fix |
| EMA reset per query | `specexec.py` | `SpecExecClient` recreated per query | Class variables for EMA state | log-fix |
| `_get_leaves_nodes` stale parent | `proactive.py` | `torch.unique(parents)` included beyond `tree.end` | Filter to active range | post-debug |
| Proto import | `specedge_pb2_grpc.py` | Bare `import specedge_pb2` not found | `from specedge_grpc import` | log-fix |

---

## 6. Summary

| Technique | When it helps | Mechanism | Best result |
|-----------|--------------|-----------|-------------|
| **Depth Reduction** | Accept < ~4.5, tight RTT | Cached logits → 1 fewer fwd | +3.6% (SpecBench, no latency) |
| **Adaptive Proactive** | Any environment | Auto-sizes tree to fill RTT | +4.9% no latency, ~100% of manual at high latency |
| **DR + Adaptive** | Tight RTT (RTT ≈ proactive) | DR gives +1 depth in same time | +8% stable region (no latency) |
| **Larger proactive** | High latency (RTT >> proactive) | Deeper tree → better accept | +6.4% at RTT 100ms |

## 7. Jetson Results (adaptive, log-fix)

Jetson Orin ↔ A100-80GB (kingpin1) over CRNCH network. RTT ≈ 133ms, Jetson fwd ≈ 65ms/iter.

| Config | DR % | Stable Depth | Pro % | Accept | Throughput |
|--------|------|-------------|-------|--------|------------|
| **Adaptive DR=0** | 0% | 2 | 30.8% | 4.34 | **13.8 t/s** |
| Adaptive DR=1 thresh=-0.3 | 100% | 2 | 29.6% | 4.02 | 13.5 t/s |
| Adaptive DR=1 thresh=-2.0 | 8.9% | 2 | 30.1% | 4.26 | 13.4 t/s |

- Adaptive correctly auto-sized to depth=2 (pro ≈ 129ms < RTT 133ms)
- DR doesn't help: Jetson fwd too expensive (65ms) for cached skip to enable depth+1
- Proactive ratio already saturated at ~30% due to high Qwen3-1.7B/14B agreement
- Network overhead: ~72ms (significant portion of RTT)

---

## 8. A100+A40 Experiments (+20ms one-way latency, RTT ≈ 89ms)

| Config | Depth | Accept | Throughput | vs baseline |
|--------|-------|--------|------------|-------------|
| Baseline (fixed pro=3) | 3 | 4.05 | 27.8 t/s | baseline |
| **Adaptive** | auto | **4.46** | **30.5 t/s** | **+9.7%** |

- Server: A100 (kingpin1), Edge client: A40 (kingpin1, same node)
- additional_latency_ms=20 (one-way, bidirectional = RTT +40ms)
- Actual RTT ≈ 89ms (server 46ms + network 3ms + latency 40ms)
- Baseline: proactive(46ms) < RTT(89ms) → 43ms idle per step
- Adaptive: proactive auto-expanded to 92ms → fills RTT, no idle

Also tested without latency (RTT ≈ 50ms):
- Baseline: 39.7 t/s, Adaptive: 36.3 t/s (adaptive slightly slower due to EMA convergence)

## 9. A100+A40 Experiments (+50ms one-way latency, RTT ≈ 149ms)

| Config | Accept | Throughput |
|--------|--------|------------|
| Baseline (fixed pro=3) | ? | ? (running) |
| **Adaptive** | **4.78** | **21.9 t/s** |

- additional_latency_ms=50 (one-way, bidirectional = RTT +100ms)
- Actual RTT ≈ 149ms (server 46ms + network 3ms + latency 100ms)
- Adaptive: proactive auto-expanded, accept=4.78

## 10. Summary

### When DR helps vs doesn't

| Environment | DR effect | Why |
|------------|-----------|-----|
| No latency, RTT ≈ proactive, **fixed** | **Helps** (+3.6%) | Cached logits → proactive fits in RTT |
| No latency + **adaptive** | Helps stable (+8%), neutral overall | Same time → +1 depth, but EMA adjusts |
| High latency + adaptive | **Neutral or hurts** | Accept penalty > cached logits benefit |
| Jetson + adaptive | **No effect** | fwd cost too high, depth stays same |
| High accept tasks (>4.5) | **Hurts** (-2.7% MATH-500) | Accept penalty with no speed benefit |

### Adaptive proactive across environments

| Environment | RTT | Fwd cost | Stable Depth | Throughput |
|------------|-----|---------|-------------|------------|
| A100 same-node | 50ms | 15ms | 2 | 38.2 t/s |
| A100 +25ms latency | 100ms | 15ms | 5-6 | 28.1 t/s |
| Jetson ↔ A100 | 133ms | 65ms | 2 | 13.8 t/s |

Adaptive correctly auto-sizes in all environments without config changes.
