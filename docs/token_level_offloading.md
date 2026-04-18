# Token-Level Offloading: KV Cache-Aware Approach

## 현재 SpecEdge 구조 (Phase-Level Offloading)

```
Phase B (server-assisted)          Phase A (edge-only)
┌─────────────────────┐            ┌──────────────┐
│ 1.7B drafts tree    │ conf≥T     │ 1.7B greedy  │ conf<T
│ → server 14B verify ├──────────→ │ (no server)  ├──────────→ Phase B
│ → accept/reject     │            │ gap tokens   │
└─────────────────────┘            └──────────────┘
```

- Phase B: speculative decoding (1.7B draft → 14B verify), 매 iteration server RTT 필요
- Phase A: 1.7B greedy generation만, server 사용 안 함
- 전환 조건: draft confidence ≥ threshold AND min_tokens 이상 생성 후

## A→B Return: 이미 구현됐지만 disabled

**specexec.py 구조**:
```
_switched_to_edge (line 148): 한번 True → never reset → one-way switch
_in_edge_phase (line 107): confidence 떨어지면 False 가능 → return logic 존재
```

Line 262: `# The old Edge→Server switching code is disabled.`

**A→B return 코드 자체는 있음**:
- `_in_edge_phase = False` (line 410): confidence < threshold → edge phase 종료
- `_validate_tree(gap_tokens=...)` (line 291): gap tokens EXTEND 처리 구현 완료
- **하지만 `_switched_to_edge`가 gate라서 실제로 Phase B `_cycle()`으로 안 돌아감**

**활성화에 필요한 변경**: `_switched_to_edge`를 `_in_edge_phase`와 연동 (generate loop에서 reset)

**비활성화된 이유**: 초기 실험 (`phase_switching_first_try` ~ `10th_try`)에서 overhead 테스트 후 off. 측정 결과는 해당 실험 로그 참조.

## 현재 Phase 전환 시 KV Cache 처리

### Phase B → A (server → edge)
- Edge (1.7B): KV cache 이미 있음 (draft model이 계속 사용 중)
- Server (14B): KV cache 유지 but idle
- **Cost: 없음** — edge는 이미 KV cache 보유

### Phase A → B (edge → server) — **여기가 문제**
- Edge가 N개 토큰 독립 생성 (gap tokens)
- Server의 14B KV cache에는 이 N개 토큰이 없음
- **현재 해결책**: gap tokens를 다음 tree verification과 합쳐서 한번에 server forward
  - `input_ids = torch.cat([gap_tokens, tree_input_ids])` (specexec.py:756)
  - Server가 gap + tree를 한 forward에서 처리 → incremental prefill
  - **Cost: gap N개 토큰 분량의 추가 prefill** (full re-prefill은 아님)

### 현재 gap token 처리 = EXTEND 모드 (R2R과 동일 개념)

R2R (Fu et al., NeurIPS 2025)의 **EXTEND 모드**:
- SGLang/vLLM의 forward mode — 기존 KV cache에 새 토큰만 incremental prefill
- Full re-prefill 필요 없음 → 마지막 처리 위치 이후만 처리
- R2R은 같은 노드에서 토큰마다 EXTEND (수 ms)

**SpecEdge는 이미 비슷하게 구현됨** (specexec.py:756):
```python
input_ids = torch.cat([gap_tokens, tree_input_ids])
```
Gap tokens를 tree verification에 합쳐서 한 번의 server forward → **사실상 EXTEND**.

차이:
| | R2R | SpecEdge |
|---|---|---|
| EXTEND 단위 | 토큰마다 (1개) | Phase 단위 (gap N개 + tree) |
| RTT | ~수 ms (같은 노드) | 50-150ms (edge-cloud) |
| LLM KV cache | GPU 메모리 상주 | Server 측 유지 |

**Gap token EXTEND 비용**:
- Gap 평균 ~10-30 tokens (edge-only phase 길이)
- Tree candidate ~32 tokens
- 합쳐서 ~40-60 tokens → 한 번의 server forward로 처리
- **Full sequence 재계산 아님** — server의 기존 KV cache에 gap만 append
- Cost ≈ gap 개수 × per-token prefill cost (decode보다 빠름, batch로 처리)

## Router 실험에서 얻은 Insight

### Signal 강도 비교

| Signal | Recall | Precision | 특징 |
|--------|--------|-----------|------|
| Draft softmax (single) | 2.6% | — | 거의 무용 |
| Cumul softmax avg | 72% | 40% | 현재 best runtime signal |
| R2-Router quality | 51% | 31% | pretrained, but wrong model pair |
| **Softmax AND R2 결합** | 69% | 48% | **best precision @ high recall** |
| Hidden state Layer 11 | 28% | 61% | **best precision overall**, CV only |
| gemma4B@2000 (R2 budget) | 8% | 60% | budget-specific, narrow |

### Core Finding
1. **단일 signal로는 부족** — 어느 것도 precision 50%+ AND recall 50%+ 동시 달성 못함
2. **Ensemble (AND) 효과 확인** — 독립 signal 결합으로 precision ↑
3. **Generation-phase hidden state (첫 1-2 토큰, layer 11-12) 가장 풍부한 signal** — prompt-end보다 2배+ recall
4. **Cross-dataset transfer 어려움** — hidden state weight가 dataset-specific (cosine sim 0.058)

## Token-Level Offloading 방향

### 목표
매 N개 토큰마다 (또는 confidence 변화 시) edge ↔ server 전환을 **KV cache 손실 최소화**하면서 수행.

### 현재 방식의 한계
1. **Phase-level**: 한번 edge로 가면 다시 server로 올 때 gap token 전체 re-process
2. **All-or-nothing**: Phase 안에서는 항상 같은 모드 (B 또는 A)
3. **Server idle waste**: Phase A 동안 server 14B가 놀고 있음

### 개선 방향 1: Async KV Cache Warming (Background Prefill)

```
Edge generates token T[i]
  ↓ (async, non-blocking)
Server prefills T[i] in background → KV cache always warm
  ↓
Edge confidence drops → switch to server
  ↓
Server already has KV cache → ZERO gap penalty!
```

**장점**: Phase A → B 전환 시 gap penalty 제거
**단점**: Server가 항상 edge 토큰을 따라가야 함 → server compute 절약 안 됨
**적합한 경우**: Server에 여유 compute 있을 때 (multi-tenant, batch processing)

### 개선 방향 2: Chunked Token-Level Switching (Mini-Phase)

```
매 K 토큰 (e.g., K=5) 마다:
  confidence check → server? edge?
  
If edge→server switch:
  gap = 최대 K-1 tokens (bounded!)
  Server prefills K-1 tokens (작은 cost)
```

**장점**: Gap 크기 bounded (K-1), 현재 구조 그대로 사용 가능
**단점**: 자주 switching하면 overhead (매번 server RPC)
**적합한 경우**: Network RTT 작을 때 (same datacenter)

### 개선 방향 3: Cross-Model KV Cache Projection

```
1.7B KV shape: (28 layers, n_kv_heads_small, seq_len, head_dim_small)
14B KV shape:  (40 layers, n_kv_heads_large, seq_len, head_dim_large)

Linear projection: KV_14B = W_proj @ KV_1.7B
```

**장점**: Gap penalty 완전 제거 — 1.7B KV를 14B KV로 변환
**단점**:
- Layer 수 다름 (28 vs 40) — 1:1 mapping 불가
- Head 수/dim 다름 — projection matrix 학습 필요
- Projection 품질이 나쁘면 14B 성능 저하
- 학습 데이터 필요 (KV pair 수집)

**관련 연구**: CacheBlend (2024), MiniCache, PyramidKV

### 개선 방향 4: Hybrid Confidence + Hidden State Signal

Router 실험에서 발견: **softmax + hidden state layer 11 OR 결합** = routing acc 88%.

```
매 verification round:
  1. Draft softmax 확인 (free, cumul avg)
  2. Hidden state Layer 11 norm/direction 체크 (1.7B forward 중 무료)
  3. 둘 다 confident → edge-only
  4. 하나라도 uncertain → server verify
```

**장점**: 기존 speculative decoding loop에 자연스럽게 통합
**단점**: Hidden state signal이 dataset-specific (cross-dataset weak)
**구현 복잡도**: 낮음 — 1.7B forward에서 layer 11 output 뽑는 것만 추가

### 개선 방향 5: R2R-style Same-Model Token Routing (No KV Issue)

**R2R 논문 접근**: 같은 device에 두 모델 (small + large) 두고, 토큰마다 routing.
- 같은 device면 KV cache 문제 없음 (각 모델이 자기 cache 유지)
- 하지만 우리는 edge/server 분리 → 네트워크 latency

**SpecEdge 적용**:
- Server에 1.7B + 14B 둘 다 올림
- Edge는 1.7B만
- Server에서 token-level routing: 쉬운 토큰은 1.7B (빠름), 어려운 토큰은 14B
- Edge는 draft only

**장점**: Server 내에서 KV cache 문제 없음 (같은 memory space)
**단점**: Server compute 절약 아님 (대신 latency 절약)

## 우선 순위 제안

1. **방향 2 (Chunked Mini-Phase)** — 구현 가장 쉬움, 현재 코드 수정 최소
2. **방향 4 (Hidden State Signal)** — Layer 11 output 추가 수집, 기존 softmax와 ensemble
3. **방향 1 (Async Warming)** — server 여유 있으면 gap penalty 완전 제거
4. **방향 3 (KV Projection)** — research 프로젝트 수준, 학습 필요
5. **방향 5 (R2R-style)** — 아키텍처 변경 큼

## 3-Way Throughput 비교 (GSM8K 50 samples, kingpin A100 + quorra2 A30)

| | No Offload | One-way Offload | A→B Return |
|---|---|---|---|
| Throughput | 48.2 t/s | **60.9 t/s** | 49.4 t/s |
| Latency | 20.4 ms/tok | **15.9 ms/tok** | 19.9 ms/tok |
| Accept Tokens | 4.88 | 1.36 | 4.39 |
| Edge-Only % | 0% | 90.8% | 10.4% |
| A→B Returns | 0 | 0 | 71 |
| Accuracy | **92%** | 80% | 78% |

**분석**:
- A→B return (49.4) ≈ No offload (48.2): edge-only 10.4%뿐이라 사실상 Phase B
- One-way (60.9)가 가장 빠름: 90.8% edge-only = 서버 안 씀
- **A→B return penalty ≈ 0**: 49.4 vs 48.2 → return 자체는 overhead 없음
- **문제: edge-only 비율 낮음** (10.4%) — cumul softmax threshold 0.93이 늦게 달성

**개선 필요**:
1. Edge-only 비율 높이기 (threshold 낮추기 또는 다른 signal)
2. 그래야 A→B return의 이점 (accuracy 복구 + edge 속도) 누릴 수 있음

## 측정된 현재 비용 (specedge_phase_switching_first_try)

| Phase | Per-step cost | Throughput |
|-------|-------------|------------|
| Phase B (draft + server verify) | 175ms + 219ms = 394ms | ~5.7 t/s |
| Phase A (edge only) | 39ms per token | ~25.5 t/s |
| A→B 전환 (gap EXTEND) | ~220ms (gap 7-12 + tree 32 합쳐서) | ~135ms 추가 |

**Gap EXTEND cost가 별도 측정 안 됨** — server forward에 합쳐져 있어 분리 필요.

### Multiple Switch 시 throughput 예상

예: 200 토큰 생성, 4번 switch (B→A→B→A→B)
- Phase B: 50 tokens × 394ms = 19.7s
- Phase A: 150 tokens × 39ms = 5.85s 
- A→B 전환 2회 × 135ms = 0.27s
- **Total ≈ 25.8s, effective throughput ≈ 7.7 t/s**

vs 전부 Phase B: 200 × 394ms = 78.8s → 2.5 t/s
vs 현재 (1회 switch): Phase B 30 tokens + Phase A 170 tokens = 11.8s + 6.6s + 0.14s = 18.5s → 10.8 t/s

**Multiple switch의 penalty는 작음** (전환당 ~135ms). Throughput 주 결정 요인은 Phase B/A 비율.

### Related Work: 전환 overhead 해결

| 시스템 | 접근법 |
|--------|--------|
| **R2R** | 같은 노드 EXTEND (수 ms), overhead 무시 |
| **Synera** | **Stall-free PI**: server verify 중 edge가 계속 생성 → idle 시간 제거 |
| **SLED** | **Async decoding**: verification non-blocking, draft 계속 진행 |

**Synera의 Stall-free Parallel Inference 적용 가능**:
- A→B 전환 시, server EXTEND 기다리는 동안 edge가 **계속 draft** (proactive와 유사)
- Server EXTEND 끝나면 verification 결과 반영 → idle 제거
- SpecEdge의 proactive draft가 이미 비슷한 역할 (server verify 중 다음 tree 미리 생성)

## Throughput-Neutral A→B Return 전략 (Related Work 기반)

### Problem
A→B return 시 throughput 손해 원인:
1. **Gap EXTEND cost**: N개 gap tokens를 server가 incremental prefill (현재 ~135ms for 10 tokens)
2. **Server idle**: Phase A 동안 server 14B가 놀고 있음 → 복귀 시 cold start
3. **Edge stall**: server EXTEND 기다리는 동안 edge가 멈춤

### 전략 1: Synera-style Stall-free Parallel Inference (★ 가장 유망)

**Synera 아이디어**: Cloud verify 중 device가 **계속 생성** — rejection position을 예측하고 생성 진행. 맞으면 채택, 틀리면 cloud 결과로 교체.

**SpecEdge 적용**:
```
Phase A → confidence 떨어짐 → A→B 전환 결정
  ↓
gap tokens를 server에 전송 (EXTEND 요청)
  ↓ (이 동안 edge가 멈추지 않고)
edge는 1.7B로 계속 draft → "optimistic tokens" 생성
  ↓
server EXTEND 완료 → verification 결과 반환
  ↓
server가 accept한 토큰까지 유지, 나머지 optimistic tokens 버림
  ↓
정상 Phase B (spec decode) 재개
```

**Throughput 이점**: Edge가 server EXTEND 동안 idle하지 않음. RTT + EXTEND cost 동안 edge가 3-5 토큰 추가 생성 가능 → effective stall ≈ 0.

**구현 복잡도**: 중간
- Edge: optimistic generation 후 server 결과에 따라 rollback 필요
- KV cache: rollback 시 edge 1.7B KV cache를 server-accepted position으로 되감기
- **SpecEdge proactive draft가 이미 유사한 패턴** — server verify 중 다음 tree 미리 생성

**핵심 차이**: Proactive draft는 Phase B 안에서만 작동. 이걸 **A→B 전환 시점**에도 적용하는 게 핵심.

### 전략 2: Server Background KV Warming (Piggyback)

**아이디어**: Phase A 동안 edge가 생성한 토큰을 **비동기로 server에 전송** → server가 background에서 14B KV cache 업데이트.

```
Phase A: edge가 토큰 생성
  ↓ (매 K 토큰마다 batch로 server에 전송)
Server: background EXTEND → KV cache always warm
  ↓
A→B 전환 시: server KV cache 이미 up-to-date → gap = 0!
```

**Throughput 이점**: A→B 전환 시 gap penalty 완전 제거.

**Tradeoff**:
- Server compute: Phase A 동안 idle 대신 background prefill → server 자원 소비
- Network: 매 K 토큰마다 edge→server 전송 (작은 payload, 토큰 ID만)
- **Multi-tenant 시 유리**: server가 다른 request 처리 중이면 batch에 piggyback 가능

**구현 복잡도**: 중간-높음
- Server에 background prefill 작업 큐 필요
- Edge-server 간 비동기 통신 추가

### 전략 3: Bounded Gap (Mini-Phase)

**아이디어**: Phase A 길이를 **bounded** (max K tokens) → gap 항상 작음 → EXTEND cost bounded.

```
Phase A: max K=10 tokens → confidence 재평가
  → confident: 다시 Phase A (K tokens 더)
  → uncertain: Phase B로 복귀 (gap ≤ K)
```

**Throughput 이점**: Gap 항상 ≤ K → EXTEND cost ≤ K × per-token prefill cost. K=10이면 ~13ms 추가 (10 × 1.3ms per token prefill on A100).

**현재 코드에서**: `phase_min_tokens`를 Phase A의 max length로 재활용 가능 (현재는 min before entering Phase A로 쓰임).

**구현 복잡도**: **낮음** — `_edge_phase_tokens >= K` 일 때 강제 return, 이미 line 352에 구현됨!

### 전략 4: SLED-style Async Verification

**SLED 아이디어**: Verification 응답 대기 중에도 draft 계속 → non-blocking.

**SpecEdge 적용**: Phase B 재진입 시 gap EXTEND를 **async**로 보내고, edge는 바로 다음 tree drafting 시작. Server response 도착하면 merge.

**이건 사실 proactive draft의 확장** — 현재 proactive는 "같은 Phase B 안에서" async. 이걸 "A→B 전환 시"에도 적용.

### 전략 비교

| 전략 | Gap penalty | Edge stall | Server cost | 구현 난이도 |
|------|-----------|-----------|------------|-----------|
| **현재 (disabled)** | ~135ms/전환 | 있음 | 전환 시만 | — |
| **1. Stall-free PI** | 있지만 hidden | **없음** | 전환 시만 | 중간 |
| **2. BG Warming** | **0** | **없음** | 상시 | 높음 |
| **3. Bounded Gap** | ≤13ms | 최소 | 전환 시만 | **낮음** |
| **4. Async Verify** | 있지만 hidden | **없음** | 전환 시만 | 중간 |
| **5. Dynamic CUDA Graph** | **~0** (graph hit) | **없음** | 전환 시만 | 중간 |
| **★ 3+5 결합** | **~0** | **없음** | 전환 시만 | **중간** |

### 전략 5: Dynamic CUDA Graph for Gap EXTEND (★★★ 근본 해결)

**이전 overhead 원인**: Server verification이 **CUDA graph 32 tokens로 고정** compile. Gap tokens 추가 시 32+N_gap tokens이 되면 graph 사이즈 불일치 → **eager mode fallback → 느려짐**.

CUDA graph는 fixed shape만 지원 → gap이 있으면 graph 못 쓰고 eager로 돌아감 → A→B 전환마다 server forward가 2-3배 느려짐.

**해결**: vLLM 패턴 — 여러 size CUDA graph를 **pre-compile** 후 runtime select:

```
Pre-compile (server startup):
  graph_32  = cuda_graph(verify, n_tokens=32)   # normal Phase B
  graph_42  = cuda_graph(verify, n_tokens=42)   # gap ≤ 10
  graph_52  = cuda_graph(verify, n_tokens=52)   # gap ≤ 20
  graph_64  = cuda_graph(verify, n_tokens=64)   # gap ≤ 32

Runtime:
  total = tree_size + n_gap_tokens
  if total <= 32: use graph_32 (pad)
  elif total <= 42: use graph_42 (pad)
  elif total <= 52: use graph_52 (pad)
  elif total <= 64: use graph_64 (pad)
  else: eager fallback (rare)
```

**장점**:
- **Gap EXTEND가 graph 안에서 실행** → eager fallback 없음 → throughput 동일
- Bounded gap (전략 3)과 결합하면 gap ≤ K guaranteed → 항상 pre-compiled graph hit
- Padding overhead 미미 (GPU는 42 vs 32 차이 거의 없음)

**구현**:
- Server verify 함수에서 input size에 따라 graph 선택하는 dispatcher 추가
- Startup 시 [32, 42, 52, 64] sizes로 warmup
- 전략 3 (Bounded Gap K=10)과 결합 → gap 항상 ≤ 10 → graph_42 보장

**비용**:
- GPU memory: graph 당 ~수십 MB (4개면 ~100-200MB 추가, A100 기준 미미)
- Startup time: 추가 warmup 수 초

### 추천 구현 순서

**Phase 1: Bounded Gap + Dynamic CUDA Graph (throughput-neutral 달성)**
1. `_switched_to_edge` reset 활성화 (A→B return 가능하게)
2. Phase A max length = K=10 (bounded gap)
3. Server에 CUDA graph 42 tokens 추가 compile
4. 실험: multiple switch throughput 측정

**Phase 2: Stall-free PI (throughput 추가 향상)**
1. A→B 전환 시 edge가 server EXTEND 기다리지 않고 optimistic draft 계속
2. Server 결과 도착 시 merge/rollback

### 추천: 전략 3 (Bounded Gap) 먼저 → 전략 1 (Stall-free PI) 다음

**전략 3이 최우선**: 이미 구현된 코드 (line 352) + 작은 변경으로 gap 크기 bound. K=10이면 EXTEND cost ~13ms — throughput 거의 무영향.

**전략 1이 다음**: Proactive draft 패턴을 A→B 전환에 확장. Edge가 EXTEND 기다리는 동안 계속 draft → stall 제거. 구현 중간이지만 proactive 코드 참고 가능.

## 실험 결과 기반 개선 방향 (Related Work 참조)

### 현재 병목: Edge-only 비율 너무 낮음 (10.4%)

A→B return penalty ≈ 0 확인됨. 하지만 edge-only가 10.4%뿐이라 one-way (90.8%)보다 throughput 20% 낮음. **Edge-only 비율 높이기가 핵심**.

### 개선안 1: Threshold 낮추기 (즉시 가능)

현재 cumul softmax ≥ 0.93 → B→A switch. 대부분 query에서 달성 늦음 (step 30+).
- **0.90으로 낮추면**: 더 일찍 B→A, edge-only 비율 ↑
- **Risk**: 너무 빨리 offload → accuracy 하락 (1.7B가 잘못된 방향으로)
- **A→B return이 backup**: accuracy 떨어지면 자동 return → risk 완화

### 개선안 2: Synera-style 2단계 필터 (medium effort)

Synera: confidence score (softmax) + importance score (attention column-sum)
- **1단계**: cumul softmax ≥ T → B→A switch 후보
- **2단계**: attention importance 낮으면 → edge에서 계속, 높으면 → 다시 server
- Phase A 중 매 토큰에서 attention importance 체크 → early return 가능
- **현재 phase_min_tokens (3) + max_edge_tokens (10) 대신 importance 기반 동적 결정**

### 개선안 3: Synera Progressive Early Exit (medium effort)

Synera: 0.8 × max_len 이후 offload 비활성화 (trajectory 확립됨)
- 우리: 생성 80% 이후엔 항상 edge-only (서버 안 씀)
- **구현 간단**: step_idx > 0.8 * max_new_tokens → force edge
- One-way와 비슷한 효과지만, 초기 어려운 부분은 서버가 도움

### 개선안 4: R2R-style Confidence-Based Dynamic Decision (higher effort)

R2R: 매 토큰 hidden state → router MLP → divergence probability
- 우리: 매 _edge_only_cycle에서 이미 softmax 계산 중
- **추가**: hidden state (layer 11, 2048-dim) → lightweight linear classifier
- Router 실험에서 hidden state Layer 11이 best signal (precision 61%) 확인
- **하지만 cross-dataset generalization 약함** (cosine sim 0.058)

### 개선안 5: Chunked Offload (Phase A를 chunk 단위로, lower effort)

현재: Phase A가 min_tokens~max_edge_tokens (3~10) 연속 생성
제안: Phase A를 K=5 chunk로 나누고, 매 chunk 후 confidence 재평가
- chunk 끝에 confidence 높으면 → 다음 chunk (edge 계속)
- confidence 낮으면 → 즉시 return (gap ≤ K=5)
- **Bounded gap + 더 빈번한 check = accuracy 보호 + edge 활용**

### 추천 순서

1. **개선안 1** (threshold 0.90) — 즉시 테스트, A→B return이 accuracy backup
2. **개선안 3** (progressive early exit) — 후반부 강제 edge, 간단
3. **개선안 5** (chunked) — phase_max_edge 줄이고 자주 체크
4. **개선안 2** (attention importance) — Synera 논문 따라 구현
5. **개선안 4** (hidden state router) — training 필요, 일반화 어려움

---

## 최종 실험 결과 (2026-04-16)

### Gap Verify Protocol 구현 완료

Phase A→B return 시 gap tokens를 server 14B가 batch forward로 검증. 틀린 token 발견 시 rollback + corrected token 삽입.

**핵심 구현**:
- Proto: `gap_token_ids`, `gap_start_position`, `gap_accepted`, `gap_corrected_id`
- Client: last prefix token prepend (첫 gap token도 검증), rollback on diverge
- Server: batch forward gap tokens, sequential acceptance check, KV snapshot
- Server: gap-only request에서 tree forward skip (KV corruption 방지)
- Server: chunked gap forward for gaps > max_n_beams
- **CUDA graph pad fix**: cache_seq_indices pad to max_len-1 (was 0, corrupting KV[0])

### Accuracy 검증 (20 samples, proactive excluded, A30 quorra2)

| Config | Accuracy | Diff vs baseline |
|--------|----------|-----------------|
| No-offload baseline | 19/20 (95%) | — |
| Gap verify rollback | 19/20 (95%) | **0 (동일!)** |

**동일한 request (req 12)만 틀림 → accuracy 완전 일치.**

### Parameter Sweep (20 samples, proactive excluded, A30)

| phase_min_tokens | Throughput | Accuracy | Edge% | Returns |
|-----------------|-----------|----------|-------|---------|
| baseline | 49.4 t/s | 95% | 0% | 0 |
| 3 | 46.7 t/s | 100% | 52.0% | 17 |
| 10 | 47.5 t/s | 95% | 51.4% | 72 |
| 20 | 51.0 t/s | 100% | 63.1% | 14 |
| **30** | **54.3 t/s** | **100%** | **56.2%** | **2** |

**min_tokens=30이 최적** — baseline 대비 +10% throughput (20 samples).

### 200 Samples 최종 결과

**조건**: proactive excluded, A30 quorra2, max_edge=30, min=30, sm93 cumulative

**Metric throughput (per-step 기반)**:

| Dataset | Config | Metric Tput | Accuracy | Edge% |
|---------|--------|-----------|----------|-------|
| GSM8K | baseline | 50.4 t/s | 90.0% (180/200) | 0% |
| GSM8K | rollback | 52.2 t/s (+3.6%) | 87.0% (174/200) | 66.5% |
| MATH-500 | baseline | 52.6 t/s | 62.5% (125/200) | 0% |
| MATH-500 | rollback | 54.8 t/s (+4.2%) | 60.0% (120/200) | 80.1% |

**End-to-end 시간 (실제 wall clock)**:

| Dataset | Config | E2E time | Tokens | Effective tok/s |
|---------|--------|----------|--------|----------------|
| GSM8K | baseline | **1016s** | 36,947 | **36.4** |
| GSM8K | rollback | 1137s (+12%) | 36,968 | 32.5 |
| MATH-500 | baseline | **1480s** | 55,453 | **37.5** |
| MATH-500 | rollback | 1845s (+25%) | 55,145 | 29.9 |

**⚠️ Metric throughput vs E2E 불일치**:
- Metric throughput: rollback이 +3~4% 빠름 (per-step accept/time 기반)
- E2E: rollback이 **12~25% 느림** (Phase A tokens을 gap verify로 재검증하는 비용)
- **E2E가 실제 성능 지표**. Metric throughput은 misleading.

### Accuracy 차이 원인

20 samples에서 diff=0이었는데 200에서 -3pp 차이:
- **Proactive non-determinism**: proactive type=excluded이지만 proactive forward는 실행됨
- 이전 확인: no-offload도 latency 변경 시 accuracy 달라짐 (같은 근본 원인)
- Gap verify 자체의 정확도 문제 아님 (20 samples에서 diff=0 확인)

### E2E 느린 이유 분석

Phase A + gap verify combined cost > Phase B:
- Phase A: 13.7ms/token (1.7B greedy)
- Phase B: 51.8ms/step ÷ 5.9 accept = **8.8ms/token** (spec decode가 per-token 더 빠름)
- Gap verify: 추가 server round trip ~50ms per return

**spec decode의 acceptance rate가 높아서 per-token cost가 edge greedy보다 낮음.**
Gap verify overhead (return당 ~50ms)가 추가되면서 E2E 느려짐.

## Extended Mode 구현 (2026-04-17)

### 문제: 별도 Gap Forward의 Overhead

Old 구현: gap tokens를 CUDA graph 없이 별도 batch forward → **66ms overhead per return**.
Client는 이미 gap+tree를 합쳐서 보내지만, server가 무시하고 따로 처리.

### Extended Mode: Single CUDA Graph Forward

서버 `grpc.py` 수정 — 별도 gap forward 제거, gap+tree를 single CUDA graph forward로 처리:
1. Client가 보낸 combined input (gap+tree) 그대로 CUDA graph forward (size 43/53)
2. Forward 후 logits에서 gap 부분 추출 → acceptance check
3. Gap diverge → KV snapshot + gap-only response (기존과 동일)
4. Gap accepted → **buffer shift** (gap tokens 제거) → 기존 `_reorder_kv_cache` 그대로 사용

### Return Cycle Cost 비교

| Transition | Old (separate fwd) | Extended (CUDA graph) |
|---|---|---|
| A→gap_verify | **66.0 ms** | **50.9 ms** (-23%) |
| gap_verify→B | 125.5 ms | 117.9 ms (-6%) |
| B→B | 102.3 ms | 118.3 ms* |

*B→B 차이는 proactive excluded vs included 설정 차이.

### Extended Mode Throughput (GSM8K, 20 samples)

| Config | Proactive | Latency | E2E t/s | vs Baseline |
|---|---|---|---|---|
| **Baseline** | included | 0ms | **48.4** | — |
| Old rollback min=3 | included | 0ms | 43.8 | -9.6% |
| **Ext rollback min=3** | **included** | **0ms** | **45.8** | **-5.4%** |
| Ext rollback min=3 | excluded | 0ms | 45.9 | -5.1% |

**Extended mode: -9.6% → -5.4% 개선** (gap verify overhead 감소 효과).

### Proactive Included vs Excluded 분석

Excluded/included 차이가 거의 없는 이유:
- `proactive type=excluded`이지만 proactive tree가 로컬에 복원됨 (`_reorder_by_sequence_proactive`, line 1244-1261)
- Baseline에서도 excluded 시 proactive ON 53%, included 시 67% — 큰 차이 아님
- Proactive included: 빠른 step (98ms) but 낮은 acceptance (4.8/step) → step 수 증가 → 상쇄
- Return cycle 중 proactive disabled (line 320) → B steps의 36-46%에서 proactive 비활성

### Full Sweep Results (Proactive Included, Extended Server, 20 samples)

#### GSM8K 0ms

| Config | E2E t/s | vs BL | Acc | Phase A% |
|---|---|---|---|---|
| No-offload | **48.4** | — | 18/20 | 0% |
| Rollback min=3 | 43.8 | -9.6% | 18/20 | 35% |
| Rollback min=10 | 43.9 | -9.2% | 18/20 | 41% |
| Rollback min=20 | 40.6 | -16.0% | 17/20 | 64% |
| Rollback min=30 | 41.6 | -13.9% | 18/20 | 62% |

#### GSM8K +50ms

| Config | E2E t/s | vs BL | Acc | Phase A% |
|---|---|---|---|---|
| No-offload | **50.3** | — | 18/20 | 0% |
| Rollback min=3 | 45.7 | -9.2% | 18/20 | 34% |
| Rollback min=10 | 43.3 | -13.9% | 18/20 | 52% |
| Rollback min=20 | 41.9 | -16.6% | 18/20 | 59% |
| Rollback min=30 | 39.8 | -20.9% | 18/20 | 74% |

#### MATH-500 0ms

| Config | E2E t/s | vs BL | Acc | Phase A% |
|---|---|---|---|---|
| No-offload | **53.5** | — | 14/20 | 0% |
| Rollback min=3 | 45.9 | -14.2% | 14/20 | 33% |
| Rollback min=10 | 45.7 | -14.5% | 14/20 | 51% |
| Rollback min=20 | 42.3 | -20.8% | 14/20 | 67% |
| Rollback min=30 | 38.9 | -27.2% | 14/20 | 77% |

#### MATH-500 +50ms

| Config | E2E t/s | vs BL | Acc | Phase A% |
|---|---|---|---|---|
| No-offload | **40.6** | — | 14/20 | 0% |
| Rollback min=3 | 31.5 | -22.4% | 13/20 | 38% |
| Rollback min=10 | 31.8 | -21.7% | 12/20 | 57% |
| Rollback min=20 | 32.2 | -20.7% | 13/20 | 69% |
| Rollback min=30 | 35.0 | -13.7% | 14/20 | 74% |

#### SpecBench 0ms (32 queries)

| Config | E2E t/s | vs BL | Phase A% |
|---|---|---|---|
| No-offload | **39.6** | — | 0% |
| Rollback min=3 | 38.3 | -3.3% | 22% |

#### SpecBench +50ms config (+100ms RTT), 32 queries — min sweep

| Config | E2E t/s | vs BL | Phase A% |
|---|---|---|---|
| No-offload | **21.9** | — | 0% |
| min=3 | 21.1 | -3.6% | 21% |
| min=10 | 20.7 | -5.4% | 36% |
| min=20 | pending | | |
| min=30 | pending | | |

#### SpecBench +100ms config (+200ms RTT), 32 queries — min sweep

| Config | E2E t/s | vs BL | Phase A% |
|---|---|---|---|
| No-offload | **14.8** | — | 0% |
| min=3 | 14.2 | -3.9% | 20% |
| min=10 | 14.3 | -3.2% | 35% |
| min=20 | 14.2 | -4.1% | 51% |
| min=30 | 13.7 | -7.7% | 60% |

#### SpecBench +100ms config (+200ms RTT), 32 queries — sm sweep

| sm | E2E t/s | vs BL | Phase A% | Returns |
|---|---|---|---|---|
| 0.85 | 11.9 | -19.6% | 46% | 353 |
| 0.90 | 13.8 | -6.9% | 32% | 141 |
| 0.93 | 14.2 | -3.9% | 20% | 83 |
| 0.95 | 14.3 | -3.7% | 19% | 68 |
| 0.99 | 14.2 | -4.1% | 18% | 78 |

**Note**: `additional_latency_ms`는 양방향 (send+recv 각각 sleep). Config 50 = RTT +100ms, Config 100 = RTT +200ms.

**Rollback은 모든 latency에서 baseline 못 이김.** 근본 원인:
1. Gap token acceptance 14% (SpecBench) — 86% 버려짐
2. Gap verify가 server call → RTT 추가
3. Phase A의 step 비율은 높지만 wall time 비율은 극히 작음 (AR vs tree verify)
4. "쉬운 task"는 이미 baseline 빠름, "어려운 task"는 gap 대부분 reject

### Confirmed Baselines (SpecBench 32 queries, proactive included adaptive)

| Latency (config → RTT) | Baseline t/s |
|---|---|
| 0ms → 0ms | 36.5-36.6 |
| 25ms → +50ms | 29.3 |
| 50ms → +100ms | 21.9 |
| 100ms → +200ms | 14.8 |

**Note**: `additional_latency_ms`는 양방향 (send+recv). Config 50 = RTT +100ms.

### Rollback Results (extended mode, corrected latency)

| Dataset | Latency | Baseline | Rollback min=3 | Diff |
|---|---|---|---|---|
| SpecBench | +100ms RTT | 21.9 | 21.1 | -3.6% |
| SpecBench | +200ms RTT | 14.8 | 14.2 | -3.9% |

**Rollback은 모든 latency에서 baseline 못 이김.** Gap token acceptance 14% (SpecBench) — 86% 버려짐.

### Dynamic Budget 실험 (2026-04-17)

Cumul softmax >= 0.93일 때 tree depth +2, budget +10 확대. CUDA graph 43으로 server verify (graph 33과 동일 비용).

#### +100ms RTT, SpecBench sm threshold sweep

| sm | t/s | vs BL | Phase A% | Returns |
|---|---|---|---|---|
| BL | **14.8** | — | 0% | 0 |
| 0.85 | 11.9 | -19.6% | 46% | 353 |
| 0.90 | 13.8 | -6.9% | 32% | 141 |
| 0.93 | 14.2 | -3.9% | 20% | 83 |
| 0.95 | 14.3 | -3.7% | 19% | 68 |
| 0.99 | 14.2 | -4.1% | 18% | 78 |

#### Dynamic Budget beam_len+2, budget+10 (이전, 버그 있었음)

초기 구현에서 `_validate_tree`가 `max_n_beams+1=33`으로 다시 trim → **server에 65 tokens 도달 안 함, graph 66 미사용.** 아래 결과는 실제로 동작하지 않았던 결과:

| Dataset | Baseline | DynBudget | Activation | Accept |
|---|---|---|---|---|
| GSM8K | 34.8 | 34.8 | 2% | 7.1 |
| MATH-500 | 40.4 | 40.3 | 6% | 8.7 |
| SpecBench | 22.0 | 22.1 | 1.4% | 4.8 |

#### Dynamic Budget beam_len×2, budget×2 — 수정 후 (graph 66 사용 확인)

`_validate_tree` 버그 수정: dynamic budget 활성 시 `max_n_beams*2+1`까지 허용.
Server: engine graph set {5,9,17,33,43,53,**66**} + buffer headroom 86.

**+50ms config (+100ms RTT):**

| Dataset | Baseline | Budget×2 | Diff | Activation | Accept BL→B64 |
|---|---|---|---|---|---|
| GSM8K | 34.8 | 34.5 | -1.0% | 16% (123/770) | 7.1→7.3 |
| SpecBench | 22.0 | 21.8 | -0.7% | 2% (23/1360) | 4.8→4.8 |

**Graph 66 사용 확인** (GSM8K: 120회, SpecBench: 1회). Accept 증가 (7.1→7.3) 확인되나 draft fwd 추가 비용이 상쇄.

**근본 원인: proactive가 이미 RTT 동안 deeper tree를 빌드.**
- Baseline에서도 sm>=0.93 steps: draft=94.7ms, accept=8.8 (proactive가 이미 deep tree)
- Dynamic budget beam_len=8: draft=94.3ms, accept=9.0 — 거의 동일
- Proactive의 adaptive time_budget = RTT → 이미 RTT에 맞게 tree 최대화
- Dynamic budget의 depth 확장이 proactive와 겹침 → 추가 이득 없음

**GSM8K cumul_sm 분포** (770 grow_tree calls):
- sm >= 0.93: 16%
- sm >= 0.90: 63%
- sm >= 0.85: 91%
- Mean: 0.857, Median: 0.910

### 핵심 결론

1. **Rollback은 모든 조건에서 baseline 못 이김** — gap verify가 server RTT 먹음, gap tokens 86% reject
2. **Dynamic budget도 효과 없음** — accept 이미 포화 (high agreement) 또는 activation 안 됨
3. **Extended mode는 gap verify overhead 줄임** (-9.6% → -5.4%) but break-even 못함
4. **Proactive + adaptive tree가 이미 latency를 잘 활용** — RTT 클수록 deeper tree로 자동 보상
5. **Cumul softmax는 query selection signal** (어떤 query를 offload할지)이지 throughput lever가 아님

### 남은 과제

1. **WISP-style rejection predictor**: confidence 낮을 때 draft 일찍 중단 → 낭비 줄임 (throughput +20-30%)
2. **Proactive excluded 버그 수정**: `_reorder_by_sequence_proactive`가 type 무관하게 호출
3. **다른 model pair**: agreement 낮은 pair (e.g., 0.6B/14B)에서 tree expansion 효과 있을 수 있음
4. **Server-side gap warming**: Phase A 중 비동기로 server KV warming → return 시 gap=0
