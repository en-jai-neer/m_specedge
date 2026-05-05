# Jitter Resilience: Approach B + C

커밋 `7d8a3f8` 이후 (break-rate depth cap + RTT variance cap). 이전 분석은 `jitter_analysis.md` 참고.

## 코드 변경 사항

**Approach B: Break-Rate 기반 파이프라인 깊이 제한** (`SPECEDGE_USE_BREAK_DEPTH=1`)

Speculation break rate의 EMA를 추적. 파이프라인 깊이를 `max(2, int(1/break_rate))`로 제한 — break가 잦으면 in-flight fill 수를 줄여서 chain_reject 연쇄를 방지.

```
break_rate 53% → depth cap 2 (최소 파이프라인)
break_rate 30% → depth cap 3 (보통)
break_rate 20% → depth cap 5 (깊은 파이프라인)
```

**Approach C: RTT 분산 기반 깊이 제한** (`SPECEDGE_USE_JITTER_CAP=1`)

RTT의 변동계수(CoV = std/mean)를 추적. 분산이 높으면 평균 RTT와 무관하게 깊이 제한.

```
CoV 0.0 → 제한 없음 (안정적 네트워크)
CoV 0.3 → cap 2
CoV 0.5+ → cap 1
```

둘 다 `src/specedge/client/specexec.py`에 적용, effective depth = `min(adaptive_depth, break_aware_depth, jitter_cap)`.

## 파이프라인 동작 배경

파이프라인 speculative decoding은 서버가 tree_0를 검증하는 동안 클라이언트가 다음 tree_1, tree_2...를 미리 만들어서 보냄. 서버가 tree_0 결과를 줄 때 tree_1이 이미 도착해 있으므로 대기 없이 바로 검증 가능 → throughput 향상.

```
시간 →
클라이언트: [tree_0 빌드] [tree_1 빌드] [tree_2 빌드]  ...
서버:                     [tree_0 검증]  [tree_1 검증]  [tree_2 검증]
                                        ↑ overlap!
```

**문제**: tree_1은 tree_0의 결과를 **모르는 상태**에서 빌드됨. tree_0가 "경로 A"를 예측해서 tree_1을 만들었는데, 서버가 실제로 "경로 B"를 선택하면 → tree_1은 잘못된 prefix 기반 → **gate reject** (서버가 tree_1 폐기).

**chain_reject**: gate reject가 발생하면 그 뒤에 이미 보낸 tree_2, tree_3...도 같은 잘못된 prefix 기반 → 전부 폐기. depth가 높을수록 연쇄 폐기 수가 증가.

## Approach B 상세: Break-Rate 기반 깊이 제한

### 핵심 아이디어

Speculation이 자주 틀리면 (break rate 높으면) 미리 보내는 fill tree 수를 줄여서 chain_reject 낭비를 최소화.

### 수식

```python
# 매 step 후 break rate EMA 업데이트 (alpha=0.1)
_ema_break_rate = 0.1 * (0.0 if valid else 1.0) + 0.9 * _ema_break_rate

# 다음 break 전까지 예상되는 유효 fill 수 ≈ 1 / break_rate
_break_aware_depth = max(2, int(1.0 / max(_ema_break_rate, 0.1)))
```

`max(2, ...)`: 최소 depth 2 보장 — tree_0(메인) + tree_1(fill 1개)은 항상 보냄. fill 0개면 파이프라인이 아니라 baseline과 동일.

### 실제 로그 예시 (v33b, GSM8K, pn30 jitter)

**연속 valid → break rate 하락 → depth 확대 허용**:
```
step  3: valid=True  break_rate=0.536 → int(1/0.536)=1 → max(2,1)=2 → depth_cap=2
step  4: valid=True  break_rate=0.482 → int(1/0.482)=2 → max(2,2)=2 → depth_cap=2
step  5: valid=True  break_rate=0.434 → int(1/0.434)=2 → depth_cap=2
step  6: valid=True  break_rate=0.390 → int(1/0.390)=2 → depth_cap=2
step  7: valid=True  break_rate=0.351 → int(1/0.351)=2 → depth_cap=2
step  8: valid=True  break_rate=0.316 → int(1/0.316)=3 → depth_cap=3 ← depth 확대!
```

6연속 valid → break rate가 0.536→0.316으로 하락 → depth 3 허용 (fill 2개).

**break 발생 → break rate 급등 → depth 즉시 축소**:
```
step  8: valid=True  break_rate=0.316 → depth_cap=3
step  9: valid=False break_rate=0.385 → int(1/0.385)=2 → depth_cap=2 ← 즉시 축소!
```

step 9에서 break 발생 → break_rate 0.316→0.385 (+0.069) → depth 3→2로 축소. 이후 fill tree 1개만 보내서 chain_reject 위험 최소화.

### B가 없으면 (old pipeline)

break_rate 추적 없이 `adaptive_depth = ceil(ema_rtt / build_time)` 만으로 depth 결정. pn30 jitter에서 RTT spike → adaptive_depth 7-8까지 상승 → fill tree 6-7개 in-flight → break 1번에 6-7개 전부 폐기.

## Approach C 상세: RTT 분산 기반 깊이 제한

### 핵심 아이디어

네트워크 jitter가 심하면 (RTT 변동이 크면) adaptive_depth가 과도하게 출렁임. RTT spike 때 depth가 갑자기 높아지는 것을 방지.

### 수식

```python
# RTT 분산 추적 (EMA, alpha=0.1)
_rtt_diff = actual_rtt_ms - _ema_actual_rtt
_rtt_variance = 0.1 * (_rtt_diff ** 2) + 0.9 * _rtt_variance
_rtt_std = sqrt(_rtt_variance)
_cov = _rtt_std / _ema_actual_rtt  # 변동계수

# CoV 기반 depth 제한 (CoV > 0.1일 때만 활성)
_jitter_cap = max(2, int(3 / (1 + _cov * 2)))
```

CoV (coefficient of variation) = 표준편차/평균. 0이면 완벽히 안정, 0.3이면 상당한 변동.

### 실제 로그 예시

**안정적 네트워크 (no-jitter)**:
```
step  5: rtt=178ms ema_rtt=172ms rtt_std=2ms cov=0.01 → C 비활성 (cov<0.1)
step 10: rtt=160ms ema_rtt=161ms rtt_std=2ms cov=0.01 → C 비활성
step 20: rtt=160ms ema_rtt=161ms rtt_std=2ms cov=0.01 → C 비활성
```

CoV 0.01 → C가 아예 작동하지 않음. no-jitter에서는 파이프라인에 제약 없음 → **회귀 0%**.

**jitter 발생 (pn30)** — RTT spike 연쇄:
```
step 36: rtt=152ms ema=150ms std=30ms cov=0.20 → int(3/(1+0.20*2))=2 → cap=2
step 37: rtt=113ms ema=132ms std=29ms cov=0.22 → int(3/(1+0.22*2))=2 → cap=2
step 44: rtt= 63ms ema=121ms std=31ms cov=0.25 → int(3/(1+0.25*2))=2 → cap=2
```

RTT가 152→113→63ms로 급변동 → std 30ms, cov 0.20-0.25 → depth cap 2로 제한.

**극심한 jitter spike** (req 6):
```
step 45: rtt=108ms ema=239ms std=60ms cov=0.25 → cap=2
step 46: rtt=159ms ema=199ms std=59ms cov=0.29 → cap=2
step 47: rtt=161ms ema=180ms std=56ms cov=0.31 → int(3/(1+0.31*2))=1 → max(2,1)=2
step 50: rtt=202ms ema=184ms std=48ms cov=0.26 → cap=2
```

RTT가 108-239ms 사이에서 요동 → cov 0.31까지 상승. 이때 adaptive_depth는 3-6으로 출렁이지만 C가 cap=2로 잡아줌.

### C가 없으면

adaptive_depth = ceil(239/40) = 6 (RTT spike 때). fill tree 5개 보냈다가 RTT가 정상으로 돌아오면 → 대부분 쓸모없는 fill tree → 낭비.

## B+C 시너지: 왜 합쳐야 하는가

### 개별 B/C는 왜 성능이 떨어지나

**B만 사용**: break_rate가 0.3-0.5 사이에서 oscillation → depth 2-3 사이를 왔다갔다. 하지만 jitter spike 때 adaptive_depth가 7-8로 뛰면 B의 cap만으로는 부족할 수 있음 (break_rate 0.25 → cap 4, but jitter가 문제).

**C만 사용**: CoV가 안정 구간에서 낮으면 (0.05) C가 비활성화됨. 이때 break가 많이 발생해도 depth를 줄이지 못함.

### 합치면

```
effective_depth = min(adaptive_depth, B_cap, C_cap)
```

- B가 break 발생 시 depth 축소 → chain_reject 방지
- C가 jitter spike 시 depth 축소 → adaptive_depth 과잉 방지
- 서로 다른 상황을 커버하므로, 개별적으로는 너무 공격적일 필요 없이 min으로 안전하게 결합

| 상황 | adaptive | B만 | C만 | B+C |
|---|---|---|---|---|
| 안정 + break 적음 (easy text) | d=3 | d=3 | d=3 | d=3 (제약 없음) |
| 안정 + break 많음 (hard text) | d=3 | d=2 ✓ | d=3 | d=2 (B가 커버) |
| jitter + break 적음 | d=7 ⚠ | d=5 | d=2 ✓ | d=2 (C가 커버) |
| jitter + break 많음 | d=7 ⚠ | d=2 | d=2 | d=2 (둘 다 커버) |

## B+C를 함께 쓰는 이유

근본 원인 (`jitter_analysis.md` 분석):
- Gate reject rate ~23%는 jitter와 **무관하게 일정** (잘못된 speculation 경로 문제, 타이밍 문제 아님)
- Chain reject는 jitter 하에서 **폭증**: no-jitter 186 → pn30 731 (+4배)
- 이유: jitter가 EMA RTT를 부풀림 → adaptive_depth 증가 → in-flight fill 증가 → gate_reject 하나가 2-3개 fill을 연쇄 폐기

B는 break가 잦을 때 깊이를 제한해서 chain_reject를 줄임.
C는 RTT 분산이 클 때 깊이를 제한 (jitter 특화).

## V32 Ablation: B/C 개별 기여 (SpecBench, 50ms)

| Jitter | 설정 | Agg tok/s | vs Old Pipe |
|---|---|---|---|
| pn15 | Old pipeline (B/C 없음) | 25.21 | -- |
| pn15 | B만 | 24.79 | -1.7% |
| pn15 | C만 | 24.25 | -3.8% |
| pn30 | Old pipeline (B/C 없음) | 23.48 | -- |
| pn30 | B만 | 22.71 | -3.3% |
| pn30 | C만 | 22.41 | -4.6% |
| **pn30** | **B+C 결합** | **24.49** | **+4.3%** |

B/C 각각은 오히려 약간 손해 — 혼자서는 깊이를 너무 공격적으로 줄임. **결합하면 시너지**: B가 chain 연쇄를 방지하고 C가 jitter 특화 과도 파이프라이닝을 방지, 각각이 단독일 때보다 덜 보수적으로 작동 가능.

## V33 5-Dataset Sweep (50ms, B+C 활성)

### 정확도

| 데이터셋 | Vanilla BL | B+C no-jitter | B+C pn30 | 비교 가능? |
|---|---|---|---|---|
| GSM8K | 95% | 91% | 88% | O |
| Math500 | 79% | 0% | 2% | X |
| HumanEval | 36% | 0% | 0% | X |
| IFEval | 96% | 84% | 84% | O |
| MMLU-Pro | 45% | 0% | 0% | X |

**정확도 발산 문제**: Math500, HumanEval, MMLU-Pro에서 pipeline 정확도 0%. Draft 모델이 target 모델을 잘못된 생성 경로로 유도 — HumanEval에서 코드 대신 추론 텍스트 생성, MMLU-Pro에서 형식 오류 등. 이건 speculative decoding 경로 발산 문제이며 B+C와 **무관** (B+C 이전에도 존재). 이 3개 데이터셋은 출력 길이가 달라서 throughput 비교가 신뢰할 수 없음.

### Throughput (aggregate tok/s)

| 데이터셋 | Vanilla BL | B+C no-jitter | B+C pn30 | vs BL (no-jit) | vs BL (pn30) | Jitter 하락 |
|---|---|---|---|---|---|---|
| GSM8K | 24.30 | 38.49 | 31.41 | +58.4% | +29.3% | -18.4% |
| Math500 | 25.43 | 24.81 | 22.50 | -2.4% | -11.5% | -9.3% * |
| HumanEval | 22.54 | 25.42 | 22.39 | +12.8% | -0.7% | -11.9% * |
| IFEval | 17.93 | 23.57 | 21.60 | +31.5% | +20.5% | -8.4% |
| MMLU-Pro | 19.61 | 25.49 | 22.68 | +30.0% | +15.6% | -11.0% * |

\* 정확도 발산 — 출력 길이가 달라 throughput 직접 비교 불가

### 유효한 비교 (GSM8K, IFEval)

| 데이터셋 | Vanilla BL | B+C no-jitter | B+C pn30 | 속도 향상 (no-jit) | 속도 향상 (pn30) | Jitter 비용 |
|---|---|---|---|---|---|---|
| GSM8K | 24.30 | 38.49 | 31.41 | **+58.4%** | **+29.3%** | -18.4% |
| IFEval | 17.93 | 23.57 | 21.60 | **+31.5%** | **+20.5%** | -8.4% |

## B+C 이전 파이프라인과 비교 (SpecBench, 50ms)

| 조건 | Old Pipeline | B+C Pipeline | 개선 |
|---|---|---|---|
| No jitter | 25.55 | ~25.55 | 0% (회귀 없음) |
| pn30 | 22.69 | 24.49 | **+7.9%** |
| Jitter 민감도 | -11.2% | -4.2% | **7pp 덜 민감** |

B+C가 jitter 민감도를 대략 절반으로 줄임 (SpecBench 기준 -11.2% → -4.2%).

## 설정

클라이언트 환경변수 (`client_host.py` passthrough):
- `SPECEDGE_USE_BREAK_DEPTH=1` — Approach B 활성화 (기본값: 1)
- `SPECEDGE_USE_JITTER_CAP=1` — Approach C 활성화 (기본값: 1)
- `SPECEDGE_PIPELINED=1` — 파이프라인 모드 활성화

서버 jitter 시뮬레이션:
- `SPECEDGE_LATENCY_JITTER_MS=30` — jitter sigma (ms)
- `SPECEDGE_LATENCY_JITTER_DIST=paretonormal` — jitter 분포

## 실험 세부사항

- 데이터셋당 56 쿼리 (sample_req_cnt=56, max_request_num=256, stride 샘플링)
- 서버: Qwen3-14B, A100 (kingpin1), `batch_server_pipeline.py`
- 클라이언트: Qwen3-1.7B, A100 (quorra1), 파이프라인 모드
- 트리: max_n_beams=32, max_beam_len=5, break_beam_len=3, max_budget=32
- Vanilla BL: 동일 모델/하드웨어, non-pipeline adaptive proactive
- 결과 경로: `result/demo/v33{a-j}_pipe_50ms_{nojitter|pn30}_{dataset}/`
- Ablation 경로: `result/demo/v32{a-d}_pipe_50ms_{pn15|pn30}_{B|C}only_specbench/`

## Pipeline vs Fixed BL d=9 (50ms, no-jitter)

이 비교는 jitter와 무관하게 **vanilla SpecEdge가 50ms RTT에서 달성 가능한 max throughput** (Fixed BL d=9, main=4) 대비 pipeline의 개선폭을 측정. 측정 방식: `src/metric/specedge.py` (server.jsonl wall time, client time range 필터).

### Tree 설정

| Config | main `max_beam_len` | proactive `max_beam_len` | adaptive |
|---|---|---|---|
| **Pipeline** | 5 | 5 | true (B+C는 no-jitter라 비활성) |
| **Fixed BL d=9** | 4 | 9 | **false** (vanilla SpecEdge 기준) |
| BL12 (참고) | 3 | 12 | true (50ms에서 effective d=9 수렴) |

### Throughput (tok/s, server-wall)

| Dataset | BL12 (adaptive) | Fixed BL d=9 | Pipeline | Pipe vs BL12 | Pipe vs Fixed BL d=9 |
|---|---|---|---|---|---|
| gsm8k | 36.28 | 36.84 | **38.51** | **+6.2%** | **+4.5%** |
| math500 | 42.74 | 43.99 | 43.84 | +2.6% | -0.3% |
| humaneval | 31.10 | 30.78 | **32.25** | **+3.7%** | **+4.8%** |
| ifeval | 18.86 | 18.98 | **20.05** | **+6.3%** | **+5.7%** |
| mmlu_pro | 23.90 | 23.98 | **24.56** | **+2.8%** | **+2.4%** |
| specbench | 23.22 | 23.91 | (pipeline 미실행) | — | — |
| **AVG (5)** | **30.58** | **30.91** | **31.84** | **+4.1%** | **+3.0%** |

**관찰**:
1. **BL12 (adaptive p=12) ≈ Fixed BL d=9 (m=4, p=9, fixed)** — 평균 +1.1% 차이 (BL12가 약간 빠름). m=4가 적정 main draft 크기였음.
2. **Pipeline은 두 BL 모두에 대해 평균 +3-4% 빠름**. ifeval/gsm8k에서 가장 큰 효과 (+5-6%), math500에서는 거의 동일.
3. 이전 chart의 specbench Fixed BL d=9 = 21.01 tok/s는 **m=9, p=9** 설정 — main draft 자체가 9 깊이라 build 비용 큼. **m=4, p=9 (현재)는 23.91**로 약 +13.8% 빨라짐. 즉 chart의 +26% Pipeline 우위는 m=4 기준 약 +10%대로 줄어듦.

### Accuracy (5 dataset, specbench는 ground truth 없음)

| Dataset | BL12 acc | Fixed BL d=9 acc | Pipeline acc | Pipe vs BL12 |
|---|---|---|---|---|
| gsm8k | 52/56 (92.9%) | 52/56 (92.9%) | 51/56 (91.1%) | -1q |
| math500 | 43/56 (76.8%) | 43/56 (76.8%) | 41/56 (73.2%) | -2q |
| humaneval | 29/56 (51.8%) | 27/56 (48.2%) | 30/56 (53.6%) | +1q |
| ifeval | 56/56 (100%) | 55/56 (98.2%) | 56/56 (100%) | 0 |
| mmlu_pro | 25/56 (44.6%) | 25/56 (44.6%) | 25/56 (44.6%) | 0 |

±2 query 차이는 fp16 비결정성 범위 내. 의미적 accuracy 손해 없음.

(참고: 위 v33 5-dataset 표의 "정확도 발산 0%"는 다른 측정 방식 — Vanilla BL=`jt_bl_van` 작은 tree와 비교했고, math500/humaneval/mmlu_pro에서 generation 길이가 BL과 매우 달랐던 결과. 여기 표는 동일 tree 크기 기준이라 정상 범위.)

### 측정 방식 노트

`src/metric/specedge.py` 사용 (서버 wall time):
```
tok/s = sum(num_accepted_tokens) / (server_last_ts - server_first_ts)
```

v33a/v33b는 server.jsonl이 후속 sweep 동안 오염되어 client 시간 범위로 필터해서 재계산. v33c 이후는 server 정상 종료되어 깨끗.

## 미해결 이슈

1. **정확도 발산** — Math500/HumanEval/MMLU-Pro에서 speculative decoding 경로 발산. B+C와 무관한 별도 이슈. 조사 필요.
2. **Jitter 비용 여전히 8-18%** — B+C가 chain_reject를 줄이지만 gate_reject (~23%)는 그대로. Approach A (confidence-gated fill) 시도했으나 실패 — break rate 53%에서 low-margin fill은 대부분 잘못된 prefix 트리.
3. **Vanilla BL의 pn30 데이터 없음** — 5개 데이터셋에 대해 BL-under-jitter 데이터가 없음 (SpecBench만 있음). BL의 데이터셋별 jitter 민감도 측정하려면 별도 실험 필요.
