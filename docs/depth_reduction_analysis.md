# Depth Reduction & Adaptive Proactive Analysis

## Setup

- **Server**: Qwen3-14B on A100-80GB (kingpin1)
- **Client**: Qwen3-1.7B on A100-80GB (kingpin1, same node)
- **Dataset**: SpecBench (8 samples, req_offset=0)
- **Main draft**: max_beam_len=4, max_budget=32, max_n_beams=32
- **Proactive**: max_budget=32, max_branch_width=16
- **Server verify**: ~45ms (CUDA graph, memory-bandwidth bound, constant across all configs)
- **Server RTT**: ~50ms (same node: 45ms server + 5ms network)

---

## 1. Depth Reduction (Fixed Proactive)

Proactive max_beam_len=3 (fixed), varying DR threshold.

| Config | Threshold | DR % | Accept | Pro % | ProDraft | Cl.Wait | Throughput |
|--------|-----------|------|--------|-------|----------|---------|------------|
| Baseline | - | 0% | 4.29 | 30.8% | 61.0ms | 61.7ms | **36.4 t/s** |
| DR=-2.0 | -2.0 | 9.7% | 4.29 | 31.0% | 59.8ms | 60.4ms | **36.8 t/s** |
| DR=-1.0 | -1.0 | 50.2% | 4.14 | 32.6% | 55.1ms | 55.5ms | **36.8 t/s** |
| DR=-0.3 | -0.3 | 100% | 4.13 | 35.1% | 49.2ms | 50.1ms | **37.7 t/s** |

**Key finding**: DR's main benefit is **cached logits** → proactive draft 61ms → 49ms. At DR=100%, proactive fits within server RTT (50ms) → no event loop blocking → +3.6% throughput. Accept drops slightly (4.29 → 4.13) but speed gain compensates.

---

## 2. Cross-Benchmark (Fixed Proactive, SpecBench vs Others)

| Dataset | Accept | Pro % | Throughput (Base) | Throughput (DR=-0.3) | DR Effect |
|---------|--------|-------|-------------------|----------------------|-----------|
| **SpecBench** | 4.29 | 30.8% | 36.4 | 37.7 | **+3.6%** |
| MMLU-Pro | 4.73 | 68.5% | 47.5 | 47.3 | -0.3% |
| HumanEval | 4.87 | 64.5% | 48.3 | - | - |
| MT-Bench | 4.48 | 40.6% | 40.9 | - | - |
| MATH-500 | 4.96 | 73.0% | 52.0 | 50.6 | **-2.7%** |

**Key finding**: Qwen3-1.7B/14B have very high token agreement (accept 4.2-5.0) across all benchmarks. DR only helps when accept < ~4.5 (SpecBench). Models "fail the same way" on math/code → high accept ≠ high accuracy.

---

## 3. Latency Simulation (Fixed Proactive, Server-Side Delay)

Additional latency added server-side (bidirectional: send + recv delay).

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

**Key finding**: With higher latency, proactive has more time → bigger tree → higher accept. At RTT ≈ 100ms, pro=5 fits and gives +6.4% over pro=3. This motivates adaptive proactive sizing.

---

## 4. Adaptive Proactive (Time-Budget Based)

Implemented: proactive growth loop checks `elapsed + est_next_fwd > time_budget` before each forward. Time budget = EMA(server_RTT) × 0.9. EMA updates only when server is clearly the bottleneck (wait - proactive > 5ms).

### No latency (RTT ≈ 50ms)

| Config | Avg Depth | Accept | Throughput |
|--------|-----------|--------|------------|
| Fixed pro=3 | 3.0 | 4.29 | 36.4 |
| **Adaptive** | **2.1** | 4.22 | **38.2 (+4.9%)** |

Adaptive discovered that pro=3 (61ms) exceeds RTT (50ms), causing 11ms blocking per step. Auto-reduced to depth=2 (45ms < 50ms) → no blocking → better throughput despite shallower tree.

### +25ms one-way latency (RTT ≈ 100ms)

| Config | Avg Depth | Accept | Throughput |
|--------|-----------|--------|------------|
| Fixed pro=3 | 3.0 | 4.31 | 26.7 |
| Fixed pro=5 (manual optimal) | 5.0 | 4.46 | 28.4 |
| **Adaptive** | **5.4** | 4.59 | **28.0 (98.6% of manual)** |

Adaptive auto-sized to depth ~5, achieving 98.6% of manually-tuned optimal.

---

## 5. Implementation Notes

### Latency simulation
- Must be **server-side** (gRPC handler). Client-side asyncio.sleep conflicts with proactive draft (both compete for event loop).
- Bidirectional: `additional_latency_ms` applied as sleep before verify and after verify.

### Adaptive EMA convergence
- First step uses max_beam_len (calibration) → bootstrap EMA from proactive_time
- When proactive is bottleneck (gap ≤ 5ms): shrink EMA toward proactive_time
- When server is bottleneck (gap > 5ms): update EMA with actual RTT
- EMA stored as class variable (persists across queries)
- Prefill steps excluded from EMA updates (unstable timing)

### Bugs fixed
1. **Server JSONL 2x duplication** (`log.py`): Fork inherited parent's QueueHandler → `handlers.clear()` before adding new ones.
2. **Early exit entangled with DR** (`specexec.py`): `max_depth_reduction == 0` condition activated early exit when DR disabled → removed, will be separate feature.
3. **Cache.py prefill crash**: `batch_size=1` optimization assumed 1D `cache_seq_indices`, prefill sends 2D → added `.flatten()`.
4. **EMA reset per query**: `SpecExecClient` recreated per query → moved EMA to class variables.

---

## 5. Adaptive Proactive — Final Results (server_e2e RTT, alpha=0.5, init_budget=20ms)

### No latency (RTT ≈ 50ms)

| Config | Converge | Stable Depth | Stable Throughput | Overall |
|--------|----------|-------------|-------------------|---------|
| Fixed pro=3, DR=0 | - | 3 | 36.4 t/s | **36.4 t/s** |
| Adaptive, DR=0 | ~7 steps | 2 | 38.2 t/s | **38.2 t/s** |
| **Adaptive, DR=1** | **7 steps** | **3** | **39.3 t/s** | **37.0 t/s** |

- DR=1 + adaptive: depth=3 at 49ms (cached+2fwd) fits in RTT 50ms
- DR=0 + adaptive: depth=2 at 45ms, 5ms idle
- DR gives +1 depth for same time budget → +8% in stable region
- Overall 37.0 includes depth=2 oscillation (14%) — tuning alpha/damping can improve

### Key implementation details
- RTT measured via `server_e2e_ms` field in gRPC response (GPU forward time from inference process)
- Network overhead estimated separately (default 5ms, updated when server is bottleneck)
- EMA state stored as class variables (persists across queries)
- Initial budget = 20ms (conservative) → forces short proactive on first step → immediate RTT measurement
- Convergence: 7 steps (down from 368 with naive bootstrap)

## Summary

| Technique | When it helps | Mechanism |
|-----------|--------------|-----------|
| **Depth Reduction** | Accept < ~4.5, tight RTT | Cached logits → 1 fewer fwd → proactive fits in RTT |
| **Adaptive Proactive** | Any environment | Auto-sizes proactive tree to fill server RTT window |
| **DR + Adaptive** | Slow hardware / tight RTT | DR gives extra level within same time budget |
| **Larger proactive** | High latency | More time → deeper tree → better accept |
