# SpecEdge 확장: Adaptive Router

## 한줄 요약

Edge-cloud speculative decoding에서 **network latency와 hardware 속도를 runtime에 측정**하여, proactive tree 크기와 offload 시점을 **자동 조절**하는 adaptive router.

---

## Paper Storyline

### 1. Motivation

Edge-cloud speculative decoding (SpecEdge)은 환경에 따라 최적 설정이 달라짐:
- Network latency 다르면 proactive tree depth 바꿔야 함
- Hardware 느리면 tree 줄이거나 quantization 해야 함
- Task 특성에 따라 offload 시점 달라야 함

**기존 SpecEdge**: 모두 수동 calibration. Deployment마다 재설정 필요.

**Goal**: 하나의 config로 모든 환경에 자동 적응하는 unified router.

### 2. Key Observation

`proactive_time ≈ server_RTT` 일 때 최적:
- Proactive > RTT → event loop blocking → throughput 손해
- Proactive < RTT → idle time → 시간 낭비

실험 확인: RTT 50ms → depth=2 최적, RTT 100ms → depth=5 최적. 환경마다 다름.

### 3. Method: Two-Axis Adaptive Router

![Router Decision Flow](router_decision_flow.png)

**Axis 1 — RTT 증가 (네트워크 느려질 때)**:
1. Proactive tree 키움 (lossless)
2. 그래도 부족하면 → Offload to edge-only (lossy)

**Axis 2 — Hardware 느려질 때**:
1. Proactive tree 줄임 (lossless)
2. Quantization INT8 (near-lossless)
3. Smaller draft model (lossy, 미구현)

**핵심**: 하나의 EMA 인프라 (RTT, fwd cost, accept rate)로 모든 결정.

### 4. Contribution 1: Adaptive Proactive Tree (lossless)

매 step server RTT를 EMA로 측정 → `time_budget = RTT` → proactive growth loop이 budget 내에서 자동 stop.

![Adaptive Throughput vs RTT](adaptive_throughput_vs_rtt.png)

| 환경 | 자동 depth | Baseline (fixed pro=3) | Adaptive | 비교 |
|------|----------|----------------------|----------|------|
| A100 same-node (RTT 50ms) | 2 | 36.4 t/s | 38.2 t/s | **+4.9%** |
| A100 +25ms latency (RTT 100ms) | 5-6 | 26.7 t/s | 28.1 t/s | **+5.2%** (manual 28.4의 98.6%) |
| Jetson ↔ A100 (RTT ~65ms) | 2 | - (첫 측정) | 13.8 t/s | 자동 적응 |

Note: Jetson 실제 RTT = server verify 61ms + gRPC overhead 3.5ms ≈ 65ms. Adaptive EMA가 133ms로 보이는 건 proactive(129ms)가 blocking해서. Adaptive가 depth=2로 줄인 건 올바른 동작 — proactive를 RTT에 맞추려 shrink.

**Config 변경 없이** 모든 환경에서 자동 적응. 7 step 내 수렴.

### 5. Contribution 2: Server-First Probe Offload (lossy)

처음 N step은 14B로 reasoning 방향 설정 → confidence 높으면 edge-only 전환.

**Insight**: 처음 ~40-60% 토큰이 reasoning 방향 결정. 이후 1.7B로 이어가도 quality 유지.

![Offload Tradeoff](offload_tradeoff.png)

| GSM8K (greedy) | 14B 사용량 | Accuracy | vs 14B full |
|----------------|----------|----------|-------------|
| 14B full (no offload) | 100% | 94% | baseline |
| **Offload (min=30)** | **60%** | **90%** | **96%** |
| 1.7B standalone | 0% | 72% | - |

![GSM8K Comparison](gsm8k_offload_comparison.png)

**Query-level routing과 동등한 성능** (60% 14B에서 90% vs 88%) — 별도 classifier 없이 intra-query에서 달성.

### 6. Contribution 3: Quantization 자동 연동

GPTQ INT8 → edge fwd 빨라짐 → adaptive가 자동 반영 (EMA가 fwd cost 추적):

| Jetson | Throughput | 비고 |
|--------|-----------|------|
| FP16 | 13.8 t/s | |
| GPTQ INT8 | 16.2 t/s | **+17%**, 같은 config |

![Hardware Adaptation](adaptive_hardware_overview.png)

### 7. Key Claims

1. **Lossless throughput gain**: adaptive tree sizing으로 +4.9~8% (config 변경 없이)
2. **Near-lossless offload**: 60% server 사용으로 96% quality 유지
3. **Zero-config deployment**: 환경 자동 감지, 수동 tuning 불필요
4. **Query-level routing과 competitive**: classifier 없이 intra-query에서 동등 성능
5. **Quantization 자동 반영**: hardware 변경 시 자동 적응

---

## 추가 필요한 실험

- [ ] Sample 수 확대 (50 → 200+)
- [ ] Reasoning mode (enable_thinking=True) 실험
- [ ] Dynamic offload + latency 환경 검증
- [ ] 다른 model pair (0.6B draft, 다른 family)
- [ ] Ablation study (alpha, safety_margin, threshold)
- [ ] MATH-500 + GSM8K 외 추가 benchmark

## 구현 파일

| 기능 | 파일 |
|------|------|
| Adaptive proactive | `specexec.py`, `proactive.py` |
| Dynamic offload | `specexec.py` |
| Server RTT 측정 | `specexec.py`, `grpc.py` (server_e2e_ms) |
| Latency simulation | `grpc.py` (server-side) |
| Config | `config.py`, `client_host.py` |

## 실험 결과 문서

- [Adaptive + DR 분석](depth_reduction_analysis.md)
- [Offload sweep (MATH-500 + GSM8K)](offload_analysis.md)
- [Jetson 결과](jetson_results.md)
- [Benchmark accuracy](benchmark_accuracy.md)
- [Greedy benchmark plan](greedy_benchmark_plan.md)
