# Advanced Speculative Decoding — Tree 구조 최적화 및 최신 기법

최종 업데이트: 2026-04-18

## 배경: 현재 SpecEdge의 Tree 메커니즘

SpecEdge는 **고정 tree 구조**를 사용:
- Depth = `max_beam_len` (기본 4)
- 매 depth에서 top-k branching (`max_branch_width=16`)
- Budget (`max_budget=32`)에 도달하면 logprob 기준 trim
- 구조가 매 step 동일 — context/confidence에 따라 적응 안 함

이 방식은 SpecInfer (OSDI'23) 기반으로, 2023년 수준의 tree-based speculative decoding.

---

## 1. EAGLE Series (SOTA, 2024-2025)

### 1.1 EAGLE-1 (ICML 2024)

**핵심**: LLM의 **second-top-layer feature vector**를 extrapolation하여 draft. 별도 draft model 없이 target model 자체에서 feature 추출.

- 1-layer lightweight head로 다음 토큰의 feature 예측
- Feature → LM head → draft token
- **Speedup**: 2.1-3.5x (vanilla AR 대비)
- **Lossless**: standard rejection sampling 유지

### 1.2 EAGLE-2 (EMNLP 2024) — 가장 적용 가능

**핵심**: Draft model의 **confidence score ≈ acceptance rate** (well-calibrated). 이를 이용해 **dynamic draft tree** 구성.

**Dynamic Tree 알고리즘**:
1. **Expansion**: 각 leaf node에서 top-k tokens + confidence scores 생성
2. **Global ranking**: root→node 경로의 confidence 곱 = **global acceptance probability**
   ```
   P_global(node) = ∏(confidence[i]) for i in path(root → node)
   ```
3. **Selection**: 전체 node 중 P_global top-k 선택 → budget 내 최적 tree
4. **결과**: 확신 높은 path에 budget 집중, 불확실한 branch 제거

**vs 고정 tree**:
- 고정: 매 depth에서 균일 branching → budget 낭비 (확신 낮은 branch도 확장)
- EAGLE-2: **context-aware** → 같은 budget에서 expected acceptance length 최대화

**성능**: EAGLE-1 대비 +20-40%, 3.05-4.26x speedup

**코드**: github.com/SafeAILab/EAGLE (EAGLE-1/2/3 통합)

### 1.3 EAGLE-3 (NeurIPS 2025)

**핵심**: Training-time rollout으로 feature prediction 개선. 
- Low/mid/high-level semantic feature fusion
- Training 시 실제 decoding을 시뮬레이션
- **Speedup**: 3.0-6.5x, EAGLE-2 대비 추가 +20-40%

### EAGLE 적용성 분석 (우리 SpecEdge에)

| 측면 | EAGLE 원본 | 우리에 적용 시 |
|------|-----------|-------------|
| Draft model | Same model feature head | **별도 1.7B model** (이미 있음) |
| Feature extraction | 2nd-top-layer feature | 1.7B softmax/logits (이미 있음) |
| Well-calibrated? | ✅ EAGLE head가 calibrated | **확인 필요** (1.7B softmax → acceptance rate 근사?) |
| Dynamic tree | Global confidence ranking | **_grow_tree 수정** → global ranking으로 전환 |
| Server 변경 | 없음 | **없음** (tree 구조만 바뀜, verify 로직 동일) |
| 학습 필요 | EAGLE head 학습 (EAGLE-1/3) | **없음** (EAGLE-2 방식은 학습 불필요) |

**코드 분석 (2026-04-17)**: EAGLE repo clone 후 `eagle/model/cnets.py:670-827` (`topK_genrate()`) 분석.

EAGLE-2 핵심 알고리즘:
```python
for depth in range(max_depth):
    cu_scores = topk_p + scores[:, None]     # parent + child cumulative logprob
    topk_cs = torch.topk(cu_scores.view(-1), top_k)  # global top-k per depth
    scores = topk_cs.values                   # 다음 depth용
    input_hidden = out_hidden[:, selected]    # 선택된 parent만 forward!
```

**SpecEdge 비교**: `_get_next_beams`가 이미 cumulative logprob global ranking 사용. 차이점:
1. EAGLE-2: depth별 iterative prune → 선택된 parent만 forward → draft fwd 절약
2. 우리: 모든 CANDIDATE forward → 나중에 trim (post-hoc)

**실험 결과**:
- Naive confidence 구현 (v1): GSM8K 47.7 vs baseline 49.7 (-4.0%) — 추가 compute overhead
- Depth별 prune 구현 (v2): GSM8K 46.2 vs baseline ~47 — prune trigger 안 됨 (candidates 이미 5개)

**SpecBench 256 추가 테스트**: EAGLE-2 prune → 29.6 t/s (BL 35.2, **-16%**).
- Accept 4.2→4.4 약간 개선, draft 53→50ms 약간 빨라짐
- **BUT target_e2e 66.8→97.1ms (+45%)** — proactive draft가 92ms로 폭증
- Prune이 tree shape 바꿈 → proactive leaf 탐색 비용 증가 + match rate 하락
- **EAGLE-2 prune과 proactive가 상충**: tree 최적화가 proactive를 느리게 만듦

**결론: SpecEdge의 proactive가 EAGLE의 feature head 역할을 대체하고 있어, tree 구조 변경이 proactive와 충돌. 현 아키텍처에서 tree shape 최적화는 역효과.**

**근본 차이 발견 (코드 분석)**:
EAGLE의 `topK_genrate`는 **1-layer lightweight head** (`LlamaDecoderLayeremb`, ~2ms/fwd)로 tree 전체를 생성. depth 7 × top_k 10 = 70+ candidates 탐색해도 ~10ms.
우리는 **full 1.7B draft model** (~15ms/fwd)로 tree 생성. depth 4 × top_k 5가 한계 (~60ms).

EAGLE-2의 dynamic tree가 효과있는 이유: head가 저렴해서 aggressive pruning/exploration의 cost가 무시 가능. 우리 아키텍처에서 tree shape 최적화는 **full model fwd cost에 의해 제한됨**.

**적용 방향**: tree shape 변경이 아니라, **lightweight head 학습** (EAGLE-3 style)이 필요. 이건 training effort가 큰 장기 과제.

**적용 우선순위: 장기 (lightweight head 학습 필요)**

---

## 2. Medusa (NeurIPS 2024)

**핵심**: LLM에 **extra decoding head** (MLP) 추가하여 k개 future position 동시 예측.

- Head 1: 다음 1번째 token 예측
- Head 2: 다음 2번째 token 예측 (1번째 건너뛰고)
- ...
- Head k: 다음 k번째 token 예측

**Tree 구조**: 각 head의 top-p predictions → **Cartesian product** → fully connected tree
- 장점: single forward로 여러 position 동시 예측
- 단점: Cartesian product → tree 크기 폭발 (비효율), context 없는 independent prediction

**성능**: 2-3x speedup

**한계**: 
- Extra head 학습 필요 (self-distillation 가능)
- Tree가 fully connected → nonsensical sequence 포함 → budget 낭비
- EAGLE-2보다 느림 (context 무시)

---

## 3. OPT-Tree (TACL 2025)

**핵심**: **최적 tree 구조**를 수학적으로 도출. Acceptance probability 기반으로 expected acceptance length를 최대화하는 tree 구조 탐색.

**알고리즘**:
1. Draft model로 각 node의 acceptance probability 추정
2. Dynamic programming으로 budget 제약 하에 expected acceptance length 최대화
3. 매 step tree 구조가 바뀜

**vs EAGLE-2**:
- EAGLE-2: greedy global ranking (approximate)
- OPT-Tree: DP 기반 optimal (exact)
- OPT-Tree가 이론적으로 우수하나, DP overhead 존재

**성능**: Vanilla AR 대비 최대 3.2x speedup

---

## 4. Speculative Speculative Decoding — SSD (ICLR 2026)

**핵심**: Drafting과 verification을 **완전 병렬화**. Verification 기다리는 동안 다음 round의 speculation을 미리 준비.

**기존 SD의 serial dependency**:
```
Round T:  [draft] → send → [verify] → recv → [draft] → send → ...
                                              ↑ verify 결과 알아야 다음 draft 가능
```
Draft는 verify 결과 (몇 개 accept? bonus token?) 를 알아야 다음 tree의 시작점을 결정.

**SSD의 해결**:
```
Round T:     [draft T] → send → [verify T] → recv
Round T+1:                [pre-speculate for multiple outcomes] → cache
                          결과 도착 → cache hit → 즉시 반환!
```

**Speculation Cache 메커니즘**:
1. Verify 기다리는 동안 "결과가 이럴 것이다" **여러 가능성 예측**
2. 각 가능성에 대해 **다음 round tree를 미리 빌드** → cache 저장
3. 실제 verify 결과 도착 → cache에서 matching speculation 선택 → **drafting overhead = 0**

**예시** (5 tokens drafted):
- Case A: 5개 accept + bonus "the" → cache에 "the"부터 tree 준비
- Case B: 3개 accept + bonus "a" → cache에 "a"부터 tree 준비  
- Case C: 0개 accept + bonus "However" → cache에 "However"부터 tree 준비
- 실제 결과가 Case A이면 → 즉시 해당 tree 전송

**핵심 트레이드오프**: cache에 몇 개 outcome 준비할지
- 많이 준비 → hit rate↑ but 각 tree 작아짐 (compute 분산)
- 적게 준비 → 각 tree 크지만 miss rate↑

**Geometric fan-out**: acceptance 높은 outcome (전부 accept)부터 우선 준비.
대부분 acceptance가 높으니 (Qwen3 1.7B/14B accept 5-9) hit rate 높을 것.

**Saguaro 구현의 3가지 최적화**:
1. **Geometric fan-out**: outcome 우선순위화
2. **Saguaro sampling**: bonus token 예측 쉽게 만드는 residual distribution 조작
3. **Fallback**: cache miss 시 low-latency backup speculator로 전환

**성능**: Llama-3.1 70B/1B에서 평균 4.68x (AR 대비), 1.58x (SD 대비)

**우리 SpecEdge에 적용 시**:
- 현재 proactive = **1개 outcome만** (best leaf continuation). SSD = **여러 outcome 동시 준비**
- **RTT 클수록 유리** — 기다리는 시간 길면 더 많은 outcome 준비 가능. Edge-cloud가 SSD에 오히려 유리
- Top-3 likely outcomes × tree 각각 = 3개 tree 동시 빌드. Hit → 즉시 전송, miss → 일반 draft
- KV cache를 outcome별로 snapshot 필요
- **구현 복잡도 높음** — cache 관리, 여러 branch 동시 draft, KV snapshot

**코드**: github.com/tanishqkumar/ssd

---

## 5. 기타 최신 기법

### 5.1 Variational Speculative Decoding — VSD (2026)

- EAGLE-3보다 acceptance length +9.6% 향상
- Token likelihood가 아닌 **sequence acceptance probability** 최적화
- Training 필요

### 5.2 PEARL: Parallel Speculative Decoding (ICLR 2025)

- Cache-pipelining으로 draft와 verify를 GPU간 병렬화
- Adaptive draft length 조절
- Edge-cloud에도 적용 가능 (별도 hardware)

### 5.3 HiSpec: Hierarchical Speculative Decoding (2025)

- 여러 크기의 draft model 계층적 사용
- Smaller draft → rough prediction → larger draft → refined → target verify

### 5.4 TurboSpec (UC Berkeley, 2025)

- Closed-loop control system: goodput metric 기반
- Offline profiling + online feedback → runtime 파라미터 자동 조절
- Batching과 speculation 간 tradeoff 최적화

---

## 6. SpecEdge 적용 계획

### 즉시 적용 가능 (학습 불필요)

#### EAGLE-2 Style Dynamic Tree

**현재**: `_grow_tree`에서 매 depth top-k branching → trim by logprob
**변경**: Global confidence ranking → budget 내 최적 allocation

```
현재 flow:
  for depth in range(max_beam_len):
    candidates = get_candidates()  # all CANDIDATE nodes
    logits = draft_forward(candidates)
    next_beams = top_k(logits, k=branch_width)  # per-depth top-k
    tree.add(next_beams)
  trim_by_budget(max_budget)  # cut to 32

EAGLE-2 flow:
  # 1단계: 전체 expansion (budget 무시하고 모든 가능한 node 생성)
  for depth in range(max_beam_len):
    candidates = get_candidates()
    logits = draft_forward(candidates)
    all_beams = top_k(logits, k=branch_width)
    # 각 beam에 global_confidence = parent_conf × beam_conf 기록
    tree.add(all_beams, global_confidence=...)
  
  # 2단계: Global ranking으로 budget 할당
  all_nodes = tree.get_all_non_prefix()
  top_budget = all_nodes.sort_by(global_confidence)[:max_budget]
  tree.keep_only(top_budget)  # 확신 높은 path에 집중
```

**기대 효과**:
- 같은 budget (32)에서 expected acceptance length 증가
- Uncertain branch 제거 → confident path에 budget 집중
- Server/proactive 변경 없음
- Draft fwd 횟수 동일 (depth는 같으니까)

**확인 필요**:
- 1.7B softmax confidence가 acceptance rate와 calibrated한지 (EAGLE-2의 핵심 가정)
- 현재 data로 확인 가능: per-node softmax vs actual acceptance 상관관계

### 중기 적용 (약간의 구현)

#### SSD-Style Multi-Speculation Cache

- Proactive에서 **top-2~3 verification 결과** 각각에 대해 tree 미리 빌드
- Verification 결과에 따라 matching cache 선택
- Hit rate: acceptance rate^k (5 tokens accepted = 확률 높음)
- Miss: 현재와 동일 (새로 draft)

### 장기 적용 (학습 필요)

#### EAGLE-3 Style Feature Head

- 1.7B에 lightweight head 추가 → multi-level feature fusion
- Training-time rollout으로 학습
- 별도 학습 데이터 + GPU 시간 필요

---

## 7. 결론: "Tree가 오래됐다" 에 대한 답변

현재 SpecEdge의 tree는 SpecInfer (2023) 기반 고정 구조. 최신 방법과의 gap:

| 측면 | SpecEdge (현재) | SOTA (EAGLE-2/3) | Gap |
|------|----------------|-------------------|-----|
| Tree 구조 | 고정 (depth×width) | **Dynamic (confidence-aware)** | 큼 |
| Budget 효율 | Uniform allocation | **Optimal allocation** | 큼 |
| Draft quality | 별도 1.7B model | Feature extrapolation | 다른 접근 |
| Adaptive depth | ✅ (proactive, RTT 기반) | ✅ (EAGLE-2 confidence) | 유사 |
| Edge-cloud | ✅ (unique) | ❌ (same-node만) | **우리 강점** |

**대응 전략**:
1. **EAGLE-2 dynamic tree 적용** — 학습 불필요, 구현 간단, tree 구조만 교체
2. **논문에서**: "우리의 기여는 edge-cloud SD에서의 adaptive routing이며, tree 구조는 EAGLE-2와 같은 최신 기법으로 교체 가능한 orthogonal component" 로 포지셔닝
3. **실험**: EAGLE-2 tree + adaptive proactive + offload → 전체 시스템 성능

---

## 8. 추가 유망 기법 (2025-2026)

### 8.1 PEARL: Pre-Verify + Post-Verify (ICLR 2025) ⭐⭐⭐

**핵심**: Draft와 verify의 idle time 제거.

**Pre-verify**: Draft 중에 첫 draft token을 **미리 verify** 시작.
- Draft model이 token 2-N 만드는 동안 target model이 token 1 verify
- Rejection 빨리 감지 → draft 조기 중단 → wasted draft 감소

**Post-verify**: Verify 중에 draft model이 **추가 tokens 계속 생성**.
- → **SpecEdge proactive와 동일 개념** (이미 구현됨)

**우리에 적용**: Pre-verify가 새로움 — draft 시작 시 첫 token 서버에 미리 전송 → draft 중 RTT 겹침 → rejection이면 draft 조기 중단.

**코드**: github.com/smart-lty/ParallelSpeculativeDecoding (Apache 2.0)

### 8.2 Block Verification (ICLR 2025) ⭐⭐

**핵심**: Token-by-token verify → **block 단위 jointly verify** → +5-8% wall-clock.
- Lossless, 구현 간단, "never worse than token-level" 보장

**우리에 적용**: acceptance criterion만 수정. Tree의 여러 path를 jointly 평가.

**논문**: arxiv.org/abs/2403.10444

### 8.3 Early Exit Edge-Cloud Decoding (SEC 2025) ⭐⭐⭐

**핵심**: Server target model에 **early exit layer** 추가 → 중간 결과 먼저 반환 → RTT 효과적 절반.
- 35% latency 감소 + 11% preemptive drafting 향상

**우리에 적용**: Early exit → proactive에 더 정확한 hint → match rate↑.

**논문**: arxiv.org/abs/2505.21594

### 8.4 Sparse Verification (2025) ⭐⭐

**핵심**: Verify 단계에서 attention/FFN sparsify → verify cost 30-50% 감소.

**논문**: arxiv.org/abs/2512.21911

## 9. 적용 우선순위 (SpecEdge 기준)

| 순위 | 방법 | 기대효과 | 난이도 | Open Source | Proactive 호환 |
|------|------|----------|--------|------------|---------------|
| 1 | **PEARL pre-verify** | +5-15% | Medium | ✅ GitHub | ✅ Complementary |
| 2 | **Block verification** | +5-8% | Low | 논문 | ✅ 독립적 |
| 3 | **Early exit edge-cloud** | +15-30% @RTT | High | 논문 | ✅ Complementary |
| 4 | **Sparse verification** | +10-20% server | High | 논문 | ⚠️ CUDA graph 호환 |
| 5 | **SSD fan-out (proactive 확장)** | +10-20% | Medium | ✅ GitHub | ✅ Proactive 확장 |

**코드 분석 결과 (SSD repo: github.com/tanishqkumar/ssd)**:
- SSD는 별도 GPU에서 NCCL 통신, SpecEdge는 gRPC — 다르지만 개념 동일
- `async_fan_out`: 여러 verification outcome에 대해 미리 speculation 준비 → cache hit
- `cache_key = (accepted_len, recovery_token)` → match하면 즉시 반환
- **Proactive 1개 → fan-out N개로 확장하면 match rate↑, network RTT에 compute 숨겨짐**
- 우리 환경 (edge-cloud, RTT 50-100ms)이 fan-out에 **오히려 유리** — RTT 동안 여러 outcome 준비 가능

**Sparse verification**: 코드 미공개 (2025.12 논문). 개념은 verify 단계 attention/FFN sparsify.

**Block verification**: 우리 tree-based SD는 이미 tree 전체를 한 forward로 처리 → block verify 이미 적용됨. 추가 이득 없음.

## 10. 실험 결과 (SpecEdge 적용 시도)

### EAGLE-2 Tree Shape 최적화 — 실패

EAGLE-2 dynamic tree (confidence-based global ranking) 구현 시도.

| 시도 | GSM8K t/s | vs BL | 원인 |
|------|----------|-------|------|
| Naive confidence v1 | 47.7 | -4.0% | softmax overhead |
| Depth-prune v2 | 46.2 | ~-2% | prune 불필요 (candidates 이미 5개) |
| SpecBench depth-prune | 29.6 | -16% | proactive cost 45%↑ (tree shape 변경이 proactive 충돌) |

**근본 원인**: EAGLE head = 1-layer (~3.5ms/fwd), SpecEdge = full 1.7B (~15ms/fwd). Tree 탐색 비용이 다름.

### Proactive Fan-out — throughput-neutral

Top-3 alternative bonus tokens 추적, match 시 proactive enable.

| 방식 | GSM8K +25ms t/s | vs BL | Fan matches |
|------|----------------|-------|-------------|
| Observation only (no reserve) | 40.4 | +0.7% | 43/218 (20%) |
| Sequential tree build (20ms reserve) | 37.1 | -7.5% | 2 tree matches |
| Sequential tree build (40ms reserve) | 30.9 | -23% | 41 tree matches |
| True baseline (main) | 42.2 | — | — |

**근본 한계**: Single edge GPU에서 primary + alternative time-share → primary depth 손실 > fan-out 이득.

### Draft Cost 분석 (0ms latency)

| Component | Time | % of Cycle |
|-----------|------|-----------|
| Draft (1.7B, depth 4) | 35ms | 34% |
| Server verify (14B) | 39ms | 38% |
| Client wait/overhead | 28ms | 28% |
| **Total cycle** | **101ms** | |

EAGLE head (3.5ms)면 draft 34%→3% → cycle 70ms → **+44% throughput** (0ms latency).

### beam_len sweep (draft cost 시뮬레이션)

GSM8K 20 samples, 0ms latency:

| beam_len | t/s | accept | draft | target |
|---|---|---|---|---|
| 4 (baseline) | **50.4** | 4.9 | 45.3ms | 50.7ms |
| 2 | 49.9 | 3.0 | 8.9ms | 50.5ms |
| 1 | 49.5 | 2.8 | 4.7ms | 51.1ms |

**핵심 발견: Cycle은 줄어들지만 accept도 줄어서 상쇄.**

| beam_len | Cycle | Accept | Steps | Total tokens | E2E |
|---|---|---|---|---|---|
| 4 | **96ms** | **4.9** | 1175 | 5702 | **113s** |
| 2 | 60ms (-38%) | 3.0 (-39%) | 1912 (+63%) | 5701 | 114s |
| 1 | 56ms (-42%) | 2.8 (-43%) | 2051 (+75%) | 5696 | 115s |

Cycle 42%↓ 했지만 accept 43%↓ → step 수 75%↑ → **E2E 동일.**

**이건 "server bottleneck"이 아님.** Draft cost 줄이면 cycle 줄어듦 (56ms). 문제는 **beam_len 줄이면 tree가 작아져서 accept도 같이 떨어지는 것.**

**EAGLE head가 해결하는 것**: draft cost를 줄이면서 **acceptance를 유지**.
- EAGLE head: target model의 feature로 draft → accept ≈ 4.9 유지
- beam_len=1: 1.7B로 shallow tree → accept 2.8로 추락

**EAGLE head 시뮬레이션** (draft=5ms + accept=4.9 가정):
```
Cycle = 5ms + 51ms = 56ms
Steps = 1175 (accept 유지)
E2E = 56ms × 1175 = 65.8s
Throughput = 5702 / 65.8 = 86.7 t/s (+72% vs baseline 50.4)
```

**결론: EAGLE-style lightweight head가 SpecEdge의 가장 유망한 개선 방향.**
Draft cost만 줄이면 accept 떨어져서 무의미 (beam_len sweep 증명).
Draft cost 줄이면서 accept 유지하면 +72% 가능 (EAGLE head의 핵심 가치).

---

## 11. Server-Side Profiling (2026-04-18)

서버 inference loop의 component별 실행 시간을 측정. 14B Qwen3 on A100, 0ms latency.

### 측정 결과

| Component | Mean (ms) | % of Total | 설명 |
|---|---|---|---|
| **tree_forward** | **39.0** | **86.5%** | CUDA graph 14B verify forward |
| reorder_kv_save | 3.9 | 8.6% | KV reorder (gather + save) |
| decode_buf | 1.0 | 2.2% | protobuf 역직렬화 + buffer copy |
| kv_load | 0.6 | 1.3% | per-client → engine KV 복사 |
| encode_resp | 0.2 | 0.4% | response 직렬화 |
| sampler | 0.1 | 0.2% | logits → token selection |
| **Total** | **45.0** | **100%** | |

### REORDER 세부

| Sub-component | Mean (ms) |
|---|---|
| compute (accepted mask 계산) | 1.3 |
| gather (KV cache reorder) | 1.3 |
| kv_save (engine → per-client 복사) | 0.6 |

### gRPC Overhead

| Metric | Value |
|---|---|
| Request size | 133 KB |
| Serialize time | 0.03 ms |

### 분석

**86.5%가 tree forward (CUDA graph)** — 서버 시간의 대부분은 14B model inference.

나머지 13.5% (6ms)의 breakdown:
- **reorder_kv_save** (3.9ms): verification 후 accepted path의 KV를 정리하는 과정. gather 자체가 1.3ms, KV save 0.6ms, 나머지는 accepted mask 계산.
- **KV copy** (load 0.6ms + save 0.6ms = 1.2ms): 매 step engine↔per-client 전체 KV 복사. A100 HBM bandwidth 2TB/s에서 336MB 복사 = ~0.17ms 이론치이나 실측 0.6ms. partial copy로 최적화해도 0.3ms 수준 → 효과 미미.
- **gRPC**: serialize 0.03ms, request 133KB. attention mask가 대부분 (131KB). 제거 시 request size 90%↓, 하지만 시간 절감은 0.03ms → 무의미.

### Client → Server Round-Trip Breakdown

| Component | quorra2→kingpin1 (x86, 같은 rack) | Jetson→kingpin1 (ARM, 원격) |
|---|---|---|
| encode (client) | 0.4ms | 1.2ms |
| build (protobuf) | 0.02ms | 0.1ms |
| **rpc** | **46.7ms** | **104.0ms** |
| decode (client) | 0.1ms | 0.4ms |
| **server_fwd** | **39.0ms** | **52.9ms** |
| **overhead** | **8.1ms** | **52.7ms** |
| request size | 133KB | 133KB |

**Jetson overhead 52.7ms — quorra2의 6.5배.** ping은 빠르지만 gRPC는 133KB payload:
- Protobuf serialize/deserialize: ARM CPU에서 x86의 ~3x 느림
- HTTP/2 framing: 133KB → ~8개 16KB DATA frames 분할/조립
- TCP: payload 크기에 비례하는 전송 시간 (vs ping 64 bytes)
- gRPC Python C-extension: ARM에서 x86 대비 느림

**Request payload 98%가 attention_mask** (131KB / 133KB).

### 최적화 1: Attention Mask 제거 (SKIP_MASK)

Request payload의 98%가 attention_mask (131KB / 133KB). 이를 보내지 않고 서버에서 `parent_indices` + `cache_seq_indices`로 재구성.

**구현**: `SPECEDGE_SKIP_MASK=1` 환경변수 (서버+클라이언트 모두)

서버 mask 재구성 알고리즘:
1. root beam: prefix causal mask (position 0~root_pos)
2. 각 candidate beam: `pos_to_beam` dict로 parent beam index 조회 → parent mask 복사 + self position 추가
3. GPU tensor ops (`.tolist()` 1회 → dict lookup CPU → GPU assign)

| 환경 | gRPC 기존 | gRPC + SKIP_MASK | 변화 |
|---|---|---|---|
| **quorra2 req size** | 133KB | 2.8KB | -98% |
| quorra2 overhead | 8.1ms | 13.6ms | +68% (서버 reconstruction 비용 > 전송 절감) |
| **Jetson req size** | 133KB | 2.8KB | -98% |
| Jetson overhead | 52.7ms | 48.3ms | **-8% (-4.4ms)** |

**결론**: Payload 98% 줄여도 Jetson에서 4.4ms만 절감. **gRPC framework 자체(HTTP/2 + protobuf + async dispatch)가 payload 무관하게 ~45ms**. Payload 최적화만으로는 한계.

### 최적화 2: Lightweight TCP Protocol

gRPC (HTTP/2 + protobuf)를 raw TCP socket + binary header로 교체. protobuf serialize, HTTP/2 framing 전부 제거.

**구현**: `SPECEDGE_USE_TCP=1` 환경변수 (클라이언트). 서버는 gRPC와 TCP를 동시에 listen (gRPC port + TCP port = gRPC_port + 1).

프로토콜:
- Request: `[header 37B] [input_ids] [position_ids] [cache_seq] [parent_indices] [gap_ids] [prefix]`
- Response: `[header 24B] [selection] [gap_corrected]`
- Header: fixed-size struct, tensor는 raw bytes (기존 `util.encode()` 그대로)
- Attention mask 전송하지 않음 (서버에서 재구성)

| 환경 | gRPC | TCP | 변화 |
|---|---|---|---|
| **quorra2 req** | 133KB | 1.1KB | -99% |
| quorra2 overhead | 8.1ms | 7.4ms | -9% (-0.7ms) |
| quorra2 total | 47.1ms | 46.4ms | **-1.5%** |
| **Jetson** | **(결과 대기)** | | |

quorra2 (x86, 같은 rack)에서는 gRPC overhead 자체가 작아서 TCP로 바꿔도 차이 미미.

**Jetson TCP 결과**:

| | Jetson gRPC | Jetson TCP | 변화 |
|---|---|---|---|
| req size | 133KB | 1.1KB | -99% |
| overhead | 52.7ms | 47.1ms | **-5.6ms (-11%)** |
| total | 105.6ms | 99.7ms | **-5.9ms (-6%)** |

**기대보다 작은 개선.** gRPC → TCP로 바꿔도 Jetson에서 5.6ms만 절감.

### Overhead 분석

| | quorra2→kingpin1 | Jetson→kingpin1 |
|---|---|---|
| ping RTT | 0.04ms | 1.8ms |
| gRPC overhead | 8.1ms | 52.7ms |
| TCP overhead | 7.4ms | 47.1ms |
| gRPC→TCP 절감 | 0.7ms | 5.6ms |

같은 서버(kingpin1 ARM)에서 서버 IPC는 동일. **quorra2 vs Jetson 차이 ~40ms는 네트워크 경로 차이.**
- quorra2: 같은 subnet, ICMP ping 0.02ms
- Jetson: 다른 subnet (rudi3), ICMP ping 0.9ms
- ICMP ping은 64 bytes, 실제 TCP 패킷은 ~1KB response + header → TCP stack + routing overhead가 ICMP보다 훨씬 큼

gRPC → TCP 전환으로 프로토콜 overhead는 5.6ms 줄었지만, 나머지 ~42ms는 네트워크 인프라 수준의 latency.

### TCP_NODELAY 실험 (2026-04-19)

Nagle algorithm이 40ms 버퍼링할 것으로 추정 → 양쪽(클라이언트+서버)에 `TCP_NODELAY=1` 설정 + resp_queue polling 0.5s→0.01s.

**결과: 변화 없음.** overhead 46.6ms → 46.6ms. Nagle이 아니었음.

서버 TCP_DETAIL 분석:
- `await_inf` = 58.5ms (inference + IPC)
- `send` = 0.04ms (서버가 응답 보내는 시간)
- 클라이언트 `recv` = 97.9ms
- **gap = recv - await_inf - send = 39ms** = 서버 send 후 클라이언트 recv까지

ping 1.8ms인데 TCP 응답 전달 39ms — 이건 프로토콜이나 설정이 아닌 **네트워크 인프라 latency**. rudi3(Jetson)↔kingpin1 경로에 추가 hop이나 네트워크 장비 latency가 있을 가능성.

### 추가 디버깅 (2026-04-19)

**TCP_NODELAY**: 양쪽 적용 → 변화 없음. Nagle이 원인 아님.

**TCP echo test (1KB)**: Jetson→kingpin1 = 0.7~1.3ms. 순수 네트워크는 빠름.

**mp.Queue IPC delay**: 0.45ms. IPC도 원인 아님.

**server_e2e_ms가 forward만 보고**: 서버 전체(decode+kv+forward+reorder) ~59ms인데 forward만 53ms 보고. 클라이언트 입장에서 overhead = total - server_fwd에 서버 비-forward 처리 ~6ms가 포함.

**Proactive draft 시간**: quorra2 A30 = 16ms, Jetson = 47ms (3x 차이, GPU 성능).

실제 overhead breakdown:
- 서버 비-forward 처리: ~6ms (클라이언트에 보고 안 됨)
- 네트워크 RTT: ~1ms
- **미확인 gap: Jetson ~33ms, quorra2 ~1ms**

### 근본 원인 발견: "overhead"는 proactive bottleneck (2026-04-19)

`VALIDATE_DETAIL` 프로파일링으로 클라이언트 내부 각 단계 측정:

| | quorra2 (A30) | Jetson (Orin) |
|---|---|---|
| create_task | 0.01ms | 0.08ms |
| sleep (yield) | 0.5ms | 1.7ms |
| **proactive draft** | **34ms** | **98ms** |
| **await_result** | **14ms** | **0.8ms** |
| total | 48ms | 101ms |
| server_fwd | 40ms | 53ms |

- **quorra2**: proactive(34ms) < server(40ms) → proactive 끝나고 서버 응답 14ms 대기
- **Jetson**: proactive(98ms) > server(53ms) → 서버 응답이 proactive 끝나기 전에 이미 도착 → await_result = 0.8ms

**"통신 overhead 47ms"는 overhead가 아니었다.** Jetson에서 proactive가 서버보다 오래 걸려서 발생하는 정상적인 bottleneck.

TCP echo test(1KB) = 1ms, mp.Queue IPC = 0.5ms. **통신은 전혀 문제없음.**

### Adaptive RTT 추정 버그 발견 + 수정

기존 코드에서 `server_rtt_ms = server_e2e_ms + network_overhead`를 계산할 때, proactive가 bottleneck인 경우(await_result < 5ms) `total_wait - server_e2e`를 network로 오인 → proactive 시간이 network overhead에 포함 → budget이 145ms로 뻥튀기 → proactive가 3 depth까지 돌아서 141ms 소모.

**수정**: proactive가 bottleneck(await_result < 5ms)이면 network_overhead 업데이트 안 함. 기본값 5ms 유지.

**수정 후**: budget 145ms → **58ms** (정상). 하지만 Jetson에서 leaf_fwd(47ms) + 첫 depth(47ms) = 94ms > budget(58ms). Budget 체크가 첫 iteration 완료 후에만 작동하여 최소 2 depth는 무조건 실행 → proactive 98ms.

### Jetson Draft Forward 분석

| | quorra2 (A30) | Jetson (Orin) |
|---|---|---|
| draft fwd per depth | 16ms | 47ms |
| leaf fwd | 16ms | 47ms |
| proactive 최소 (2 depth) | 32ms | 94ms |
| server verify | 40ms | 53ms |
| proactive < server? | ✓ (32 < 40) | ✗ (94 > 53) |

**결론**: Jetson에서 1.7B forward가 47ms/depth로 느려서 proactive 최소 실행(2 depth)이 서버(53ms)보다 오래 걸림. 이건 GPU 성능 한계이며 통신이나 코드 최적화로 해결 불가.

### Proactive Budget 수정 결과 (2026-04-19)

1. **Adaptive RTT 버그 수정**: proactive bottleneck 시 network overhead 업데이트 안 함 → budget 145ms → 58ms
2. **iteration_costs에 leaf_fwd 비용 seed**: 첫 iteration부터 budget 체크 작동 → proactive 98ms → 56ms

| | 수정 전 | 수정 후 | 변화 |
|---|---|---|---|
| proactive | 98ms | 56ms | **-43%** |
| await_result | 0.8ms | 4.1ms | 서버 대기 (정상) |
| total | 101ms | 62ms | **-39%** |
| overhead | 48ms | 9.5ms | **-80%** |

**진짜 통신 overhead = await_result 4.1ms** (sleep 1.8 + network RTT 1 + 서버 non-forward 1).

Jetson에서 proactive가 서버보다 느려서 "통신 overhead"로 보이던 것이 실제로는 proactive budget 관리 버그였음. 수정 후 정상 수준.

### Mask Reconstruction 한계 (2026-04-20)

`parent_indices`만으로 원본 `attention_mask`를 완벽히 재구성할 수 없음. 원인:
- 원본 mask는 `tree.add()` 시점의 tree 상태를 반영 (노드가 추가된 순서 의존)
- 서버에서 받는 beam 순서는 tree 구성 순서와 다름 (budget trimming으로 재정렬)
- reconstruction은 beam parent 관계만으로 mask 복원하지만, 원본은 tree의 시간순 스냅샷

diff: beam당 1-2 position 차이. 결과: acceptance rate 하락 (4.0 → 3.3), throughput -20% (13.1 → 10.5 t/s).

**결론**: mask reconstruction은 tree 구성 순서 정보 부재로 correctness 보장 불가. attention mask 전송 필요.

### Bitmask 압축 (2026-04-20)

mask 값이 0/1이므로 float16(2B/elem) → bit(0.125B/elem)으로 lossless 압축.

| | gRPC baseline | gRPC + bitmask |
|---|---|---|
| req size | 133KB | **9.3KB** (-93%) |
| accept/step | 4.0 | 4.0 (**lossless**) |
| Jetson throughput | 13.1 t/s | 13.3 t/s (+1.2%) |

서버 unpack: GPU bit shift로 구현 (decode_buf +2.3ms). 결과적으로 Jetson에서 +1.2% — proactive가 bottleneck이라 payload 감소의 throughput 효과는 미미하지만, correctness 보장 + 14배 payload 감소.

구현: `SPECEDGE_BITMASK=1` 환경변수 (클라이언트 + 서버 모두).
- 클라이언트: `np.packbits()` (CPU)
- 서버: GPU bit shift unpack

### 환경변수 정리

| 변수 | 값 | 적용 | 설명 |
|---|---|---|---|
| `SPECEDGE_PROFILE` | `1` | 서버+클라이언트 | 프로파일링 로그 출력 |
| `SPECEDGE_SKIP_MASK` | `1` | 서버+클라이언트 | gRPC에서 mask 전송 생략, 서버 재구성 |
| `SPECEDGE_USE_TCP` | `1` | 클라이언트만 | TCP transport 사용 (자동으로 mask 생략) |

TCP 모드에서는 SKIP_MASK 별도 설정 불필요 (mask를 보내지 않으므로 서버가 자동 재구성).

---

## 12. 전체 결론

**현 아키텍처 (full 1.7B draft + proactive)에서 throughput 개선 여지 거의 없음.**

시도한 모든 접근:
1. Phase A offload + rollback → 실패 (gap reject 86%)
2. Dynamic budget → 실패 (proactive overlap)
3. EAGLE-2 tree shape → 실패 (proactive 충돌, 1.7B 비쌈)
4. Fan-out → 실패 (budget 분할 손실)
5. KV copy 최적화 → neutral (실측 0.6ms, 전체의 1.3%)
6. gRPC serialize 최적화 → neutral (0.03ms)
7. Attention mask 제거 → Jetson -4.4ms (-8%), quorra2 역효과 (reconstruction cost > 전송 절감)
8. TCP protocol → Jetson -5.6ms (-6%), quorra2 -0.7ms (-1.5%)

**근본 원인**:
- Server: 86.5%가 14B forward → 시스템 최적화 ceiling ~15%
- Client (같은 rack): gRPC overhead 8ms (17%) — 이미 작음
- Client (Jetson): overhead ~47ms — 대부분 네트워크 경로 latency (ping 0.9ms이지만 TCP 왕복 ~42ms). 프로토콜 변경(gRPC→TCP)으로 5.6ms 절감 가능하나 나머지는 인프라 수준

**Draft forward timing 주의**: `opt≥2`에서 forward 시간은 `no-sync` 모드로 측정 → kernel launch만 측정 (1.7ms). 실제 GPU 실행은 이후 `.item()/.tolist()` sync에서 완료 대기. draft_e2e(67ms)가 실제 총 비용 (forward + sync + softmax stats + tree ops).

**실질적 개선 방향**:
1. **Pipelined verification** → 2 tree를 1 RTT에 verify → RTT 높을 때 효과 (시스템 contribution)
2. **Communication protocol 최적화** → gRPC→TCP +6% (Jetson). 추가 개선 여지: 네트워크 인프라 의존적
3. **다른 model pair** (acceptance 낮은) → tree 최적화 여지 있음

---

## References

- EAGLE-1: Li et al., ICML 2024, github.com/SafeAILab/EAGLE
- EAGLE-2: Li et al., EMNLP 2024, arXiv:2406.16858
- EAGLE-3: Li et al., NeurIPS 2025, arXiv:2503.01840
- Medusa: Cai et al., NeurIPS 2024
- OPT-Tree: TACL 2025, arXiv:2406.17276
- SSD (Saguaro): Kumar et al., ICLR 2026, arXiv:2603.03251
- VSD: arXiv:2602.05774
- PEARL: ICLR 2025, github.com/smart-lty/ParallelSpeculativeDecoding
- TurboSpec: UC Berkeley EECS 2025
- SpecInfer: Miao et al., OSDI 2023
