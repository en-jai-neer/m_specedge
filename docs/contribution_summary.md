# SpecEdge 확장: Adaptive Router

## 한줄 요약

Edge-cloud speculative decoding에서 **network latency와 hardware 속도를 runtime에 측정**하여, proactive tree 크기와 offload 시점을 **자동 조절**하는 adaptive router.

## 기존 SpecEdge (논문)

- Proactive tree depth: **고정** (deployment 전 수동 calibration)
- Offload: **없음** (항상 server verify)
- Hardware 적응: **없음** (device별 수동 설정)

## 우리가 추가한 것

### 1. Adaptive Proactive Tree (lossless)

**문제**: proactive tree가 server RTT보다 오래 걸리면 blocking, 짧으면 idle 낭비.

**해결**: 매 step server RTT를 EMA로 측정 → `time_budget = RTT` → proactive growth loop이 budget 내에서 자동 stop.

| 환경 | 자동 depth | Throughput |
|------|----------|------------|
| A100 same-node (RTT 50ms) | 2 | 38.2 t/s (+4.9%) |
| A100 +25ms latency (RTT 100ms) | 5-6 | 28.1 t/s (manual 98.6%) |
| Jetson ↔ A100 (RTT 131ms) | 2 | 13.8 t/s |

**Config 변경 없이** 모든 환경에서 자동 적응.

### 2. Server-First Probe Offload (lossy)

**문제**: RTT 높으면 server verify 비용이 큼. Edge-only가 더 빠를 수 있음.

**해결**: 처음 N step은 14B로 reasoning 방향 설정 → confidence 높으면 edge-only 전환.

| GSM8K (greedy) | 14B 사용량 | Accuracy | vs 14B full |
|----------------|----------|----------|-------------|
| 14B full (no offload) | 100% | 94% | baseline |
| Offload (min=30) | 60% | 90% | 96% |
| 1.7B standalone | 0% | 72% | - |

**60%의 14B 사용으로 96%의 quality 유지.** Query-level routing (별도 classifier 필요)과 동등한 성능.

### 3. Quantization 연동

Jetson에서 GPTQ INT8 적용 시 fwd 속도 향상 → adaptive가 자동 반영:

| Jetson | Throughput | 비고 |
|--------|-----------|------|
| FP16 | 13.8 t/s | |
| GPTQ INT8 | 16.2 t/s | +17%, 같은 config |

## Router 시나리오

![Router Decision Flow](router_decision_flow.png)

**RTT axis** (네트워크 느려질 때):
1. Tree 키움 (lossless) → 2. Offload (lossy)

**Hardware axis** (edge 느려질 때):
1. Tree 줄임 (lossless) → 2. Quantization (near-lossless) → 3. Smaller model (lossy, 미구현)

## 구현 파일

| 기능 | 파일 |
|------|------|
| Adaptive proactive | `specexec.py`, `proactive.py` |
| Dynamic offload | `specexec.py` |
| Server RTT 측정 | `specexec.py`, `grpc.py` (server_e2e_ms) |
| Latency simulation | `grpc.py` (server-side) |
| Config | `config.py`, `client_host.py` |

## Bug fixes

- Server log 2x 중복 (fork handler 상속)
- Early exit / DR 분리
- Cache prefill shape mismatch
- EMA query간 리셋 문제
- Proto import path

## 실험 결과 문서

- [Adaptive + DR 분석](depth_reduction_analysis.md)
- [Offload sweep (MATH-500 + GSM8K)](offload_analysis.md)
- [Jetson 결과](jetson_results.md)
- [Benchmark accuracy](benchmark_accuracy.md)
