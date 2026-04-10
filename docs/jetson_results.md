# Jetson Edge Results

## Setup

- **Server**: Qwen3-14B on A100-80GB (kingpin1)
- **Client (Jetson)**: Qwen3-1.7B on Jetson AGX Orin Developer Kit (rudi1/rudi3, CRNCH)
- **Network**: CRNCH internal network (~70ms round-trip overhead)
- **Dataset**: SpecBench (8 samples)
- **Adaptive**: proactive.adaptive=true, max_beam_len=8 (upper bound)
- **Code version**: log-fix (server_e2e RTT, EMA alpha=0.5, init_budget=20ms)

## Results

### No additional latency (real network only, post-debug)

| Config | Model | Quantize | Accept | Throughput | vs Baseline |
|--------|-------|----------|--------|------------|-------------|
| **Baseline (fixed pro=3)** | 1.7B | FP16 | 3.22 | **13.9 t/s** | baseline |
| Adaptive | 1.7B | FP16 | 4.34 | 13.8 t/s | ~0% |
| Adaptive | 1.7B | GPTQ INT8 | 4.32 | 16.2 t/s | **+17%** |
| **Adaptive** | **0.6B** | **GPTQ INT8** | **4.04** | **18.8 t/s** | **+35%** |

- Baseline (fixed pro=3): proactive 3 fwd = 195ms >> RTT 65ms → heavy blocking, low accept
- Adaptive auto-shrinks to depth=2 (128ms) → less blocking, higher accept
- GPTQ INT8: faster fwd → faster cycles (lossless)
- 0.6B GPTQ: even faster fwd + still reasonable accept (4.04) → best throughput

**Adaptive DR experiments:**

| Config | Quantize | Stable Depth | ProDraft | Accept | Throughput |
|--------|----------|-------------|----------|--------|------------|
| Adaptive DR=0 | FP16 | 2 | 129ms | 4.34 | 13.8 t/s |
| Adaptive DR=1 thresh=-0.3 | FP16 | 2 | 99ms | 4.02 | 13.5 t/s |
| Adaptive DR=1 thresh=-2.0 | FP16 | 2 | 97ms | 4.26 | 13.4 t/s |
| Adaptive DR=0 | GPTQ INT8 | 2 | 106ms | 4.32 | 16.2 t/s |

### +25ms one-way artificial latency

| Config | Quantize | Stable Depth | ProDraft | RTT (EMA) | Accept | Throughput |
|--------|----------|-------------|----------|-----------|--------|------------|
| Adaptive DR=0 | FP16 | 2 | 129ms | 132ms | 4.33 | 13.8 t/s |
| Adaptive DR=0 | GPTQ Int8 | 2 | 106ms | 117ms | 4.30 | 15.7 t/s |

## Key Findings

### 1. Adaptive works correctly on Jetson

Adaptive auto-sized to depth=2 in all configs. Jetson forward cost (~65ms/fwd) is much higher than A100 (~15ms/fwd), so fewer levels fit within RTT. No manual tuning needed.

### 2. GPTQ Int8 gives +17% throughput

| | FP16 | GPTQ Int8 | Improvement |
|---|---|---|---|
| ProDraft | 129ms | 106ms | -18% |
| Draft e2e | 174ms | 123ms | -29% |
| Throughput | 13.8 | 16.2 | **+17%** |

Faster forward → faster draft and proactive → less time per step. Depth stays at 2 in both cases.

### 3. DR is ineffective on Jetson

- DR=1 thresh=-0.3 (100% DR): throughput **-2%** (accept penalty, no depth gain)
- DR=1 thresh=-2.0 (9% DR): throughput **-3%** (minimal proactive ratio improvement)
- Cached logits save ~30ms per proactive, but next fwd costs ~65ms → can't fit depth+1
- Proactive ratio already saturated at ~30% (Qwen3-1.7B/14B high agreement)

### 4. Artificial latency has limited effect

+25ms one-way latency added only ~7ms to observed RTT because:
- Send delay (25ms) overlaps with proactive execution on client
- Recv delay (25ms) partially overlaps as well
- Real network latency (~70ms) already dominates

### 5. Jetson timing breakdown

| Component | FP16 | GPTQ Int8 |
|-----------|------|-----------|
| Forward per iteration | ~65ms | ~53ms |
| Proactive (depth=2) | 129ms | 106ms |
| Draft e2e (4 levels) | 174ms | 123ms |
| Server verify | 61ms | 61ms |
| Network overhead | ~70ms | ~70ms |
| Server RTT (total) | ~131ms | ~131ms |

## Comparison: A100 vs Jetson

| Environment | FP16 fwd | RTT | Stable Depth | Throughput |
|------------|---------|-----|-------------|------------|
| A100 same-node | 15ms | 50ms | 2 | 38.2 t/s |
| A100 +25ms latency | 15ms | 100ms | 5-6 | 28.1 t/s |
| **Jetson (real network)** | **65ms** | **131ms** | **2** | **13.8 t/s** |
| **Jetson GPTQ** | **53ms** | **131ms** | **2** | **16.2 t/s** |

Jetson has high RTT (131ms) but also high fwd cost (65ms) → depth=2 is optimal. Adaptive correctly finds this without config changes.
