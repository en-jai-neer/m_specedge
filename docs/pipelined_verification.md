# Pipelined Verification: Async Speculative Verify

## Latest Results (v26, 2026-04-24)

### Proactive Budget Fix

Proactive time budget가 `server_e2e + return_network`만 사용하여 send-side latency (~50ms) 누락 → idle gap.
Fix: `client_wait EMA` (실제 send→recv 시간) 사용. 1줄 수정으로 baseline +18~24%.

**+100ms RTT, GSM8K 56q:**

| Config | Depth | tok/s | vs Old BL8 |
|---|---|---|---|
| BL8 old budget | 5.5 | 29.5 | — |
| BL8 budget fix | 8.0 | **35.0** | **+18.6%** |
| BL12 budget fix | 9.0 | **36.5** | **+23.9%** |
| Pipeline beam=3 | — | 34.3 | +16.3% |

Budget fix 후 BL12가 pipeline보다 +6.5% 빠름. Pipeline은 beam_len=3으로 고정 — 더 큰 beam에서 역전 가능성 테스트 중.

![Budget fix comparison](v26_budget_fix_comparison.png)

### 56q GSM8K + MATH500 (old budget baseline)

| RTT | Dataset | BL3 Adaptive | BL8 Adaptive | Pipeline | vs BL8 |
|---|---|---|---|---|---|
| 0ms | GSM8K | 50.3 | 50.5 | 46.5 | -7.7% |
| 0ms | MATH500 | 53.1 | 53.2 | 49.1 | -7.7% |
| +50ms | GSM8K | 33.4 | 33.3 | **39.4** | **+18.3%** |
| +50ms | MATH500 | 35.0 | 35.0 | **43.1** | **+23.1%** |
| +100ms | GSM8K | — | 29.5 | **34.3** | **+16.3%** |
| +100ms | MATH500 | — | 32.2 | **38.6** | **+19.9%** |

### Accuracy (temperature 0, greedy)

**GSM8K**: Pipeline = Baseline accuracy — 54/56 (96.4%) 전 RTT 동일.

**MATH500**: Pipeline이 +50ms/+100ms에서 3-4개 더 틀림 (38/56 vs 42/56). KV cache 상태 차이로 token divergence. 13-14개(~25%)는 max_tokens=512 truncation.

### Depth-based gate

서버가 tree verify 후 `n_accepted < tree_depth`이면 14B가 draft를 교정한 것 → client가 break할 것 → fill tree를 즉시 reject (`chain_broken = True`). 단일 client throughput은 동일하지만 서버 GPU idle time 증가 → multi-client에서 이점.

### Key Optimizations (cumulative)

| Fix | tok/s | Delta |
|---|---|---|
| Initial pipeline | ~24 | — |
| + `initiate_request` (send path fix) | 28.1 | +17% |
| + `mp.Pipe` (response dispatch fix) | 28-30 | +3% |
| + response-before-reorder | ~30 | +2% |
| **+ `run_in_executor(grow_tree)` (return path fix)** | **33.0** | **+10%** |

### Timeline Comparison (56q GSM8K, 4-second window)

#### +100ms RTT — Early (t=2s, startup + gate rejects)

**Baseline adaptive (BL8)**:
![BL8 +100ms early](timeline_v26_gsm8k_bl8_early_4s.png)

**Pipeline**:
![Pipe +100ms early](timeline_v26_gsm8k_pipe_early_4s.png)

#### +100ms RTT — Mid (t=72s, steady state)

**Baseline adaptive (BL8)**:
![BL8 +100ms mid](timeline_v26_gsm8k_bl8_4s.png)

**Pipeline**:
![Pipe +100ms mid](timeline_v26_gsm8k_pipe_4s.png)

#### +50ms RTT — Early (t=2s)

**Baseline adaptive (BL8)**:
![BL8 +50ms early](timeline_v26_gsm8k_bl8_50ms_early_4s.png)

**Pipeline**:
![Pipe +50ms early](timeline_v26_gsm8k_pipe_50ms_early_4s.png)

#### +50ms RTT — Mid (t=72s, steady state)

**Baseline adaptive (BL8)**:
![BL8 +50ms mid](timeline_v26_gsm8k_bl8_50ms_4s.png)

**Pipeline**:
![Pipe +50ms mid](timeline_v26_gsm8k_pipe_50ms_4s.png)

### Return Path Fix: `run_in_executor(grow_tree)`

**Problem**: `grow_tree` (~50ms GPU blocking) 동안 asyncio event loop이 멈춰서 gRPC 응답 콜백이 처리 안 됨. `task.done()`이 실제 응답 도착보다 1 tree 늦게 True가 됨.

**Fix**: `await loop.run_in_executor(None, self._grow_tree, False)` — grow_tree를 thread pool에서 실행. CUDA 커널 실행 중 GIL이 release되므로 event loop thread가 gRPC 응답을 처리 가능.

**Safety**: `_await_and_decode`는 `self._tree`를 접근하지 않음 (protobuf response만 decode). grow_tree와 data race 없음.

**Result**: 응답 감지가 1 tree 빨라짐 → fill loop에서 불필요한 tree build 1회 절약 → +10% throughput.

### Preemptible Tree Build (2026-04-28)

**Problem**: `_grow_tree`가 blocking — beam_len iterations 동안 서버 결과가 와도 처리 불가. Break 발생 시 불필요한 tree build 지속.

**Fix**: `_grow_tree`에 `should_stop` callback 추가. 매 draft forward마다 pending result를 peek해서 **break일 때만** build 중단. Gate_bytes의 bonus token과 predicted_bonus를 비교하여 break 여부 판별.

```python
# _grow_tree: 매 depth마다 break 체크
for cnt in range(max_beam_len):
    if should_stop is not None and should_stop():  # break detected
        break
    self._process_candidates(prefill)
    ...
```

**Break-only peek**: `pending[0]`의 result gate_bytes[8:16] (server bonus) vs spec_info predicted_bonus 비교. Valid result에는 preempt 안 함 → avg_acc 변화 없음.

**Results (5q GSM8K, +100ms RTT, preempt ON):**

| Beam | tok/s | avg_acc | break% | median interval |
|------|-------|---------|--------|----------------|
| 3 | 34.9 | 3.18 | 22.8% | 55ms |
| 4 | 35.3 | 4.15 | 29.2% | 72ms |
| **5** | **35.4** | 4.99 | 34.3% | 88ms |
| 8 | 32.4 | 6.85 | 48.0% | 139ms |

Beam=5 optimal. Beam 커질수록 break rate 증가 (22.8→48%).

**Preempt ON vs OFF (beam=8, 5q):**

| | tok/s | avg_acc | preempts |
|---|---|---|---|
| Preempt OFF | 26.4 | 6.85 | 0 |
| **Preempt ON** | **32.4** | 6.85 | 71 |

**+22.7%** throughput, avg_acc 동일.

**56q Beam=5 Preempt vs Baseline:**

| Config | tok/s | avg_acc | steps | accuracy |
|---|---|---|---|---|
| Baseline BL12 | 37.5 | 6.83 | 2122 | 52/56 |
| **Pipe b5 preempt** | **37.7** | 5.06 | 2875 | 52/56 |

Pipeline이 **baseline을 처음으로 넘음** (+0.5%). Preempt 없이는 36.6 tok/s였으니 preempt로 +3%.

#### Timeline (56q, beam=5 preempt, +100ms RTT)

**Early (0-5s):**

Baseline:
![BL early](timeline_bl_preempt_early.png)

Pipeline:
![Pipe early](timeline_pipe_preempt_early.png)

**Mid (200-205s):**

Baseline:
![BL mid](timeline_bl_preempt_mid.png)

Pipeline:
![Pipe mid](timeline_pipe_preempt_mid.png)

**Late (360-365s):**

Baseline:
![BL late](timeline_bl_preempt_late.png)

Pipeline:
![Pipe late](timeline_pipe_preempt_late.png)

### Throughput Analysis: Pipeline vs Baseline

**Why pipeline matches baseline despite smaller trees:**

Pipeline beam=5의 step interval은 25% 빠르지만 (141ms vs 186ms), tok/step이 26% 적음 (5.06 vs 6.83) → 상쇄.

| | Step interval | Tok/step | Throughput |
|---|---|---|---|
| Baseline | 186ms | 6.83 | 37.5 tok/s |
| Pipeline | 141ms | 5.06 | 37.7 tok/s |

Pipeline의 이론적 최대 (0% break): 55 tok/s (+47% over BL).
Break rate ~30% (bonus mismatch)가 주요 bottleneck.

**Wasted edge work:**

| | Baseline | Pipeline |
|---|---|---|
| Useful edge | 58.9% | 72.0% |
| Wasted edge | 34.7% | 27.0% |

Pipeline이 edge를 더 효율적으로 사용하지만, break 시 RTT hiding을 잃어 recovery gap 발생.

### Top-K Bonus Speculation (2026-04-28)

**Problem**: Break rate ~30% (bonus mismatch)가 pipeline throughput 제한. 분석: break 시 n_acc=6 (tree 전체 accept)인 경우가 대부분 — bonus token 예측만 틀림. 4연속 break도 발생.

**Fix**: `_find_predicted_bonus`에서 top-1 대신 **top-K** bonus 후보 선택. Fill tree에 K개 branch를 동시에 성장. Server gate check도 K개 중 하나만 매치하면 accept. `SPECEDGE_BONUS_K` 환경변수로 K 조절.

**5q Beam=5 Sweep (K=1,2,3,4):**

| K | tok/s | avg_acc | break% | topk_hits |
|---|-------|---------|--------|-----------|
| 1 | 35.4 | 4.99 | 34.3% | 0 |
| **2** | **35.9** | 4.89 | **30.8%** | 8 |
| 3 | 34.3 | 4.84 | 33.3% | 16 |
| 4 | 34.2 | 4.81 | 32.5% | 17 |

**K=2 optimal.** K≥3은 topk_hits 증가하지만 budget이 branch에 분산 → avg_acc 하락으로 상쇄.

**56q Partial (27/56q, server crashed mid-run):**

| Config | tok/s | topk_hits | accuracy |
|---|---|---|---|
| Baseline BL12 | 37.5 | — | 52/56 |
| Pipe b5 K=2 | 38.0 | 51 | 25/27 |

**56q Full Results (+100ms RTT, K=2, preempt ON, logit stats skip + bonus output fix):**

| Dataset | Baseline BL12 | Pipe b5 | Delta | Pipe b7 | Delta |
|---|---|---|---|---|---|
| **GSM8K** (56q) | 36.3 | **38.4** | **+6.0%** | 37.4 | +3.1% |
| **MATH500** (56q) | 42.7 | **43.4** | **+1.7%** | 42.2 | -1.1% |
| **SpecBench** (32q) | 23.2 | **24.0** | **+3.3%** | 21.9 | -5.8% |

**Beam=5가 전 dataset에서 baseline을 넘김.** Beam=7은 GSM8K에서만 이기고 MATH500/SpecBench에서 밀림 (break rate 높아서).

이전 대비 개선 (beam=5): GSM8K 36.9→38.4 (+4%), MATH500 43.0→43.4 (+1%), SpecBench 23.0→24.0 (+4%). Logit stats 제거 + bonus output fix 효과.

**MMLU-Pro (56q, +100ms RTT):**

| Config | tok/s | Accuracy | avg_acc |
|---|---|---|---|
| BL12 | 24.0 | 25/56 (45%) | 7.53 |
| **Pipe b5** | **24.4 (+1.7%)** | **25/56 (45%)** | 4.40 |

MMLU-Pro는 multiple choice (짧은 답변). Draft model (1.7B) accuracy 45% — reasoning benchmark에서 draft quality가 낮아 break rate 높음. Throughput 차이 미미.

**Accuracy Summary (전 dataset):**

| Dataset | BL12 | Pipe b5 | Pipe b7 |
|---|---|---|---|
| GSM8K | 52/56 (93%) | 52/56 (93%) | 52/56 (93%) |
| MATH500 | 43/56 (77%) | 42/56 (75%) | 42/56 (75%) |
| MMLU-Pro | 25/56 (45%) | 25/56 (45%) | — |

Pipeline accuracy = baseline (1-2개 차이는 non-determinism).

### Logit Stats Overhead 제거 (2026-04-28)

**Problem**: `_grow_tree` 매 iteration에서 `torch.softmax` + `topk` + 4× `.item()` (CUDA sync) 실행 → ~0.8ms/fwd overhead. Baseline proactive는 `proactive.py`의 별도 loop에서 이 stats 없이 실행 → per-fwd 15.2ms. Pipeline은 16.0ms.

**Fix**: `phase_switching`/`dynamic_offload`/`verbose` 아닐 때 stats skip. 조건: `if self._phase_switching or self._dynamic_offload or self._verbose:`

**Result**: Pipeline per-fwd **16.0→15.2ms** (baseline과 동일). Chain에서 60 fwd GPU time: 912ms (둘 다 동일).

### Bonus Output Fix (2026-04-28)

**Problem**: Valid fill에서 server bonus를 output에 안 넣음 (`output_tokens = actual_fresh` only). Baseline은 매 step bonus 포함 (10 tok = 9 tree + 1 bonus).

**Fix**: `output_tokens = cat([actual_fresh, bonus_token])` + overlap skip (이전 step에서 이미 output한 bonus 중복 방지).

**Result**: Chain 시작 fill에서 +1 tok (6 instead of 5). 전체 +3% (5q test).

### Beam Length Sweep (5q GSM8K, +100ms RTT, nostats + bonus fix + K=2)

| Beam | tok/s | break% | avg_acc | grow_ms |
|---|---|---|---|---|
| 3 | 32.9 | 28% | 3.21 | 44ms |
| 4 | 35.5 | 29% | 4.14 | 55ms |
| **5** | **35.3** | 36% | 5.02 | 77ms |
| 6 | 34.8 | 39% | 5.68 | 85ms |
| **7** | **36.2** | 43% | 6.72 | 91ms |
| 8 | 31.6 | 51% | 6.74 | 89ms |
| 9 | 31.9 | 53% | 7.59 | 100ms |

**5q에서 Beam=7 optimal** (36.2 tok/s). Beam≥8에서 break 50%+ → throughput 급락.

**56q에서는 Beam=5가 최고** (38.4 tok/s). Beam=7 56q = 37.4 tok/s (break=38%). 5q→56q에서 beam=7 성능 하락 — query 다양성이 높아지면 deeper tree의 break 비용 증가.

| Config | GSM8K 56q tok/s | vs BL12 |
|---|---|---|
| Pipe beam=5 | **38.4** | **+2.4%** |
| Pipe beam=7 | 37.4 | -0.3% |
| BL12 | 37.5 | — |

### Forward Efficiency Analysis (2026-04-28)

**Both baseline and pipeline have exactly 1.0 tok/fwd.** Baseline proactive: `_get_best_bonus_token_candidate`(1 fwd) + `draft()`(9 fwd) = 10 fwd → 10 tok. Pipeline fill: `_grow_tree`(5 fwd) → 5 tok.

**Per-fwd time after stats fix**: 15.2ms (both identical). Chain에서 GPU time/tok는 동일. 차이는 per-fill overhead (2.5ms: spec_accept + build_verify) × fill 수.

**Old specbench baseline comparison (RTT +100ms, 32q):**

| Version | tok/s | Notes |
|---|---|---|
| v26 BL12 (current) | 23.2 | proactive budget fix |
| Old ext_lat50_nooff | 21.9 | before budget fix |
| Old dynbudget_lat50 | 22.1 | dynamic budget |
| **Improvement** | **+5.9%** | budget fix effect |

**구현 변경 (4 files):**
1. `specexec.py:_find_predicted_bonus` — top-K 선택, K개 CANDIDATE 마킹, gate token [last_fresh, bonus1, ..., bonusK]
2. `specexec.py:_check_speculation` — top-K 중 하나라도 매치하면 valid
3. `specexec.py:_is_pending_break` — preempt peek에서 K개 모두 체크
4. `grpc.py` gate check — variable-length gate token, any bonus match → accept

---

## 개념

Proactive가 tree를 빌드하는 동안, 중간 결과를 서버에 미리 보내서 RTT 1회 절약.

```
현재:   send tree_N → [server verify_N | proactive] → recv → postprocess → send tree_N+1 → recv
제안:   send tree_N → [server verify_N | proactive → send spec] → recv_N + recv_spec → postprocess
```

## 구현 상태 (초기 single-tree speculative)

| Component | Status |
|---|---|
| Proto: speculative fields | Done |
| Client: send speculative request | Done |
| Server: receive + match check | Done |
| Server: speculative forward | Done |
| Client: latency guard (0ms skip) | Done |
| Client: non-blocking result check | Done |
| Server: response ordering | Done |
| Client: result consumption | Done |

## 초기 결과 (single-tree speculative)

| Latency | Baseline | Pipelined | Diff | Notes |
|---|---|---|---|---|
| 0ms | 42.6 t/s | 43.0 t/s | +0.9% | speculative skipped (latency guard) |
| +25ms | 26.6 t/s | 27.3 t/s | **+2.5%** | response ordering fixed, non-blocking |
| +25ms (old: server delay) | 26.6 t/s | 21.2 t/s | -20% | speculative delayed normal response |

Server speculative match rate: **96%** (171/178 steps)

## 디버깅 히스토리

1. **서버 delay (-20%)**: speculative forward가 normal response 전에 실행 → 수정: response 먼저 보냄
2. **Await blocking (-30%)**: speculative result를 await하면 100ms 추가 대기 → 수정: non-blocking check
3. **+2.5% 개선**: speculative forward가 서버 KV를 미리 업데이트 → 자연 이득 (작음)

## 남은 TODO

**핵심**: speculative verified 결과를 클라이언트가 소비하여 **다음 step의 server verify를 skip**. 이게 실제 RTT 절약.

구현 방안:
1. `_pending_speculative`에 speculative result 저장
2. 다음 `_validate_tree` 시작 시: pending result가 있고 proactive match이면 server call skip
3. speculative selection을 local tree에 적용 (acceptance 판정)
4. server KV는 이미 speculative reorder 완료 → client tree만 sync하면 됨

## 핵심 해결: add_done_callback (2026-04-20)

gRPC task의 `done()` polling과 `asyncio.wait(timeout)` 모두 실패.
**해결**: `speculative_result.add_done_callback(cb)` → callback이 gRPC executor thread에서 직접 호출 → `_spec_callback_result`에 결과 저장 → 다음 step에서 즉시 확인. Zero overhead.

Timeout sweep 결과:
| Timeout | VERIFIED | Throughput | Diff |
|---|---|---|---|
| 5ms | 0 | 22.8 t/s | +1.6% |
| 20ms | 0 | 20.6 t/s | -8.2% |
| 100ms | 395 | 18.9 t/s | -15.5% |
| **callback** | **367** | **23.4 t/s** | **+4.4%** |

## 현재 결과

Dataset: **SpecBench** (8 queries, temperature 0.7)

| Latency | Baseline | Pipelined | Diff | Match rate |
|---|---|---|---|---|
| 0ms | 42.6 t/s | 43.0 t/s | +0.9% | 0 (guard) |
| +25ms (RTT +50ms) | 22.4 t/s | 23.4 t/s | **+4.4%** | 74% |
| +50ms (RTT +100ms) | 17.0 t/s | 17.8 t/s | **+4.8%** | 74% |

Dataset: **GSM8K** (3 samples, temperature 0, greedy)

| Latency | Baseline | Pipelined | Diff |
|---|---|---|---|
| 0ms | 42.6 t/s | 43.0 t/s | +0.9% |
| +25ms | 26.6 t/s | 27.3 t/s | +2.5% |

모든 개선은 서버 KV prefetch 효과 (speculative forward가 다음 step의 KV를 미리 compute).
Verify skip (speculative result 소비)은 미구현 — tree state sync 복잡.

## 상세 동작 예시 (SpecBench +50ms, 실제 로그)

### Step N (정상 flow, speculative 첫 전송)

```
[12:58:51.966] Growing tree: 0/4     ← draft depth 0 (prefill/first fwd)
[12:58:51.981] Growing tree: 1/4     ← draft depth 1 (+15ms)
[12:58:51.998] Growing tree: 2/4     ← draft depth 2 (+17ms)
[12:58:52.015] Growing tree: 3/4     ← draft depth 3 (+17ms)
[12:58:52.033] validate_tree: [1,33] ← tree_N 완성, 서버에 전송
[12:58:52.052] proactive: depth 2    ← 서버 wait 동안 proactive 빌드
[12:58:52.068] Time budget: 33ms > 20ms, stop
[12:58:52.070] PIPELINED: sent speculative (32 tokens, predicted=311)  ← proactive tree를 서버에 추가 전송
[12:58:52.202] accepted: 3           ← tree_N 결과 수신 (서버 RTT ~170ms = 50ms×2 + forward)
```

Timeline:
```
Client: [draft 67ms] → send tree_N → [proactive 37ms → send spec] → [wait 132ms] → recv
Server:                               [latency 50ms] → [forward ~40ms] → [resp] → [spec fwd 5ms] → [spec resp]
```

### Step N+1 (speculative callback 도착)

```
[12:58:52.205] Growing tree: 0/4     ← draft 시작
  ... (draft 동안 gRPC callback이 speculative result를 _spec_callback_result에 저장)
[12:58:52.280] validate_tree: [1,33] ← tree_N+1 전송
[12:58:52.319] PIPELINED: sent speculative (predicted=553)
[12:58:52.438] accepted: 3           ← tree_N+1 결과
```

### 현재 동작의 한계

Step N에서 speculative를 서버에 보내고, 서버가 verify하면:

```
서버 timeline (step N):
  recv tree_N → forward(40ms) → reorder KV → send resp_N → recv spec → forward spec(5ms) → send resp_spec
  
  KV 상태 after step N:
  - tree_N 기준으로 reorder됨 (accepted path의 KV만 남음)
  - speculative forward가 proactive tree 위치에 KV를 써넣음 (추가 entries)
  - 하지만 KV reorder는 안 함 → KV는 tree_N acceptance 기준
```

Step N+1에서 클라이언트는 **tree_N+1을 정상적으로 서버에 보냄** (speculative skip 없음):

```
Client: speculative VERIFIED! 하지만...
  → 서버 KV가 tree_N 기준이라 tree_N+1도 정상 verify 필요
  → speculative result를 소비할 수 없음 (클라이언트 tree와 서버 KV가 다른 상태)
  → +4.8%의 이점: 서버가 proactive tree 위치의 KV를 미리 compute함 → 다음 forward에서 해당 위치의 attention이 약간 빨라짐
```

### 근본 문제: Verify Skip이 어려운 이유

speculative result 소비 (verify skip)를 하려면:

1. **클라이언트가 tree_N의 acceptance를 모름**: speculative는 step N에서 보내고, tree_N result는 아직 안 옴. tree_N의 어떤 path가 accept됐는지 모르면 proactive tree의 어떤 부분이 유효한지 판단 불가.

2. **서버 KV 불일치**: verify skip하면 서버에 tree_N+1을 안 보내는데, 서버 KV는 tree_N 기준. 다음 step에서 서버에 tree_N+2를 보내면 서버 KV가 skip된 step만큼 뒤쳐짐.

3. **proactive match ≠ speculative verified**: speculative verified는 서버가 forward만 한 것. 실제 proactive match는 tree_N의 accepted path 마지막 토큰 == proactive root token일 때만 성립. 이건 tree_N result 수신 후에야 판정 가능.

### 해결 방향

**Option A: Speculative result를 tree_N result와 함께 소비**
- tree_N result 수신 후 proactive match 확인
- match이면: speculative selection을 적용하여 추가 accepted tokens 확보
- 서버 KV는 speculative forward로 이미 올바른 entries를 가짐
- 필요: speculative selection으로 acceptance 판정 + local tree reorder (기존 postprocess 로직 복제)

**Option B: 서버에서 speculative acceptance까지 하고 결과를 tree_N response에 합침**
- 서버가 tree_N verify → proactive match 확인 → speculative acceptance → 합친 결과 반환
- 1 gRPC call에 2 tree 결과
- 필요: 서버 inference pipeline 재구성 (speculative가 tree_N 직후 동기 처리)

**Option C: 현재 +4-5%로 유지하고 latency 높은 환경에서 더 테스트**
- RTT가 높을수록 speculative KV prefetch 효과 증가
- +100ms에서 더 큰 개선 예상

## Speculative Consumption 구현 완료 (2026-04-20)

### 동작 확인된 Flow (SpecBench temp=0, +50ms)

**Step N:**
```
Client: draft tree [A,B,C,D,...] (32 beams) → send to server
        proactive builds tree [E,F,G,H,...] (32 beams, predicting bonus token)
        proactive done → send speculative request [E,F,G,H,...] to server
        await tree_N result...
        
Server: recv [A,B,C,D] → forward → selection = [what 14B predicts for each beam]
        reorder KV → send response (tree_N result)
        recv [E,F,G,H] (speculative) → forward → spec_selection = [14B for each proactive beam]
        send speculative response
```

**Step N postprocess (client receives tree_N result):**
```
1. tree_N acceptance: A,B,C accepted (3 tokens), bonus token = X
2. proactive match check: does X == proactive root E? 
   - Yes (30% of steps) → proactive match!
3. Speculative callback fired? 
   - Yes (80% of steps, arrives in same step via 1ms yield)
4. If BOTH proactive match + speculative verified:
   → Try to consume spec_selection:
     spec_sel[0] = what server predicts after proactive root E
     Check: is spec_sel[0] in proactive tree as child of E?
```

### Consumption 예시 (실제 로그)

**성공 case:**
```
proactive tree: E(root) → [F, G, H, I, J] (children)
spec_sel[0] = 525 (server says next after E is token 525)
proactive child G = token 525 → MATCH!
→ consumed 1 speculative token (G)
→ fresh_tokens = [A, B, C, X, G] instead of [A, B, C, X]
```

로그: `PIPELINED: consumed 1 speculative tokens! chain=[1]`

**실패 case (96% of proactive+spec hits):**
```
proactive tree: E(root) → [F=334, G=97219, H=13, I=11, J=95518] (children)
spec_sel[0] = 2303 (server says next after E is token 2303)
2303 ∉ {334, 97219, 13, 11, 95518} → NO MATCH
→ 0 consumed
```

로그: `PIPELINED: spec verified, 0 chain. sel[0]=2303 pro_tokens=[334, 97219, 13, 11, 95518]`

### 근본 원인: Branch Width 한계

proactive tree는 각 depth에서 **top-5** children만 유지 (max_branch_width=16이지만 budget=32로 trim됨). 서버(14B)가 predict한 #1 token이 draft model(1.7B)의 top-5에 포함될 확률 = **~4%**.

이건 1.7B와 14B의 agreement rate 문제:
- 1.7B top-1 == 14B top-1: ~70% (greedy match → 이게 proactive match rate)
- 1.7B top-5 ∋ 14B top-1: ~85% (tree acceptance → 이게 normal verify accept)
- 14B top-1 ∈ proactive tree children: **~4%** (proactive tree가 매우 좁음)

### 결과 요약

| Metric | Value |
|---|---|
| Dataset | SpecBench (temp=0, 8 queries, +50ms latency) |
| Baseline | 17.6 t/s (485 steps, accept 3.7) |
| Pipelined | 17.6 t/s (494 steps, accept 3.7) |
| Server spec match | 80% same-step |
| Proactive + spec | 30% (155/494) |
| **Chain consumption** | **4% (6/155)** |
| Consumed tokens total | 8 |

### 왜 throughput 개선이 없는가

6/494 steps에서 1-2 tokens 추가 = **8 tokens / 494 steps = 0.016 token/step 추가**.
기존 accept 3.7에서 3.716 → **+0.4% throughput** → noise 수준.

### 개선 방향

1. **Wider proactive tree (branch=32)**: match rate 4% → ~15-20% 예상. 하지만 budget 초과로 tree 깊이 감소 → net effect 불명
2. **서버 prediction hint**: 서버가 tree_N response에 "다음에 이 토큰이 올 거다" hint 포함 → proactive가 이 hint를 root으로 사용 (이미 bonus token으로 하고 있음)
3. **Full async draft**: draft를 서버 결과 없이 **여러 depth** 미리 진행. 서버 결과가 오면 rollback/confirm. speculative consumption보다 근본적 접근. → **구현 완료 (아래 참조)**
4. **포기하고 다른 연구**: pipelined verification의 이론적 이점은 명확하지만, 1.7B↔14B agreement 70%에서 proactive tree의 좁은 branch가 병목. EAGLE head(같은 모델 기반)면 agreement ~95%라 match rate 훨씬 높을 것.

## Continuous Async Draft (2026-04-20) — Full Async 구현

### 아키텍처

Interleaved build+verify: GPU가 항상 다음 tree 빌드 중, 결과 도착 시 pre-built tree 즉시 send.

```
build tree_0 → send → [spec_accept + grow tree_1] → await result_0
  → valid? → send tree_1 즉시! → [spec + grow tree_2] → await result_1
  → invalid? → rollback → grow fresh → send → [spec + grow] → await
```

### 핵심 구현

- `_generate_continuous_async()`: interleaved 메인 루프
- `_build_send_spec()`: async helper (send + spec_accept + grow_next)
- `_build_verify_request()`: preprocess + send (metadata 클론)
- `_process_verify_result()`: cloned metadata로 acceptance 계산
- `_speculative_accept()`: reorder to predicted path
- `_rollback_speculation()`: 실패 시 tree 복원 + KV re-forward
- `_find_predicted_bonus()`: spec tree에서 bonus 추출
- Server gate: `speculative_token_id` vs `_pipeline_bonus` 비교, 불일치 시 skip

### No-strip token accounting

Valid speculation → output `actual_fresh` only (bonus 미포함).  
Bonus는 다음 step의 `actual_fresh` 첫 토큰으로 자연 포함.  
→ `tree.prefix_len`과 `prefix_tokens` 완벽 동기화.

### Beam Length Sweep (SpecBench +50ms, temp=0, 32q×512tok)

End-to-end time (동일 output):
| Beam | E2E Time | vs Baseline |
|---|---|---|
| 2 | 523.8s | +58% |
| 3 | 405.2s | +22% |
| 5 | 329.9s | -0.3% |
| 6 | 322.3s | -2.6% |
| **7** | **320.8s** | **-3.0% (최적)** |
| 8 | 325.9s | -1.5% |
| Baseline(4) | 330.8s | — |

**최적: beam_len=6-7 at +50ms latency.**
- beam<5: accept/step 낮아 step 수 증가 → 느림
- beam=7: RTT 동안 deeper tree 빌드 → accept/step 증가
- beam>7: grow_tree가 RTT 초과 → critical path에 build time

### Fair Comparison: Baseline proactive beam_len=8

Baseline의 adaptive proactive도 budget=142ms에서 depth 6까지 빌드 가능 (원래 config: `proactive.max_beam_len: 8`).

| Config | E2E | Accept/step | Depth |
|---|---|---|---|
| Baseline beam=4 | 330.8s | 4.4 | 4 |
| Baseline beam=8 (adaptive→6) | 330.5s | 5.83 | 6 |
| **Async beam=7** | **320.8s** | **5.75** | **7** |

**Async beam=7이 baseline beam=8 대비 -2.9% (10초 절감).**

Baseline은 proactive depth를 올려도 E2E 불변 (330.8→330.5, -0.1%). 이유:
- Baseline: grow_tree(depth 0-2) + wait 중 proactive(depth 6). **grow_tree가 critical path에 있음** (~46ms).
- Async valid: grow_tree 0 (skip) + wait 중 spec+grow(7 depth). **grow_tree가 critical path에 없음**.

핵심 차이: baseline은 매 step에서 grow_tree(46ms)가 RTT 앞에 직렬. Async는 valid step에서 이걸 skip → RTT만 기다림.

### Pipeline=2 Results (32q×512tok, +50ms)

Pipeline=2: 2 trees in-flight simultaneously. Server gate in inference loop skips tree_1 when tree_0 bonus mismatches.

| Config | E2E | vs Baseline | Valid% |
|---|---|---|---|
| P2 beam=3 | 360.7s | +9.0% | 41.9% |
| P2 beam=4 | 352.7s | +6.6% | 35.2% |
| P2 beam=5 | 362.6s | +9.6% | 30.2% |

P2는 같은 beam에서 P1 대비 ~11% 빠름 (P2-bl3: 360.7 vs P1-bl3: 405.2). 하지만 beam이 작아서 baseline보다 느림. 더 높은 latency (+100ms+)에서 P2 이점 증가 예상.

**3 bugs fixed for pipeline=2:**
1. `get_nowait()` 제거 — pipeline request 탈취 방지
2. Budget trim in `_build_verify_request` — n_input 초과 방지
3. `reorder_by_sequence` 빈 dest 방지 — `new_len > prefix_len` 조건 추가

### +100ms Latency Results (32q×512tok)

| Config | +50ms E2E | +100ms E2E |
|---|---|---|
| Baseline beam=4 | 330.8s | 481.6s |
| P2 beam=3 | 360.7s (+9%) | 495.6s (+3%) |
| P2 beam=4 | 352.7s (+7%) | 470.8s (-2.2%) |
| **P2 beam=5** | 362.6s (+10%) | **457.1s (-5.1%)** |

**Pipeline=2는 latency가 높을수록 이점 증가.** +100ms에서 beam=5가 -5.1% (24.5초 절감). Pipeline의 핵심 이점: tree_1이 tree_0 처리 동안 서버 queue에 대기 → valid시 RTT 1회 절약.

### Correctness

- temp=0에서 8/8 correct (prefix match = overshoot 차이만)
- Server gate: bonus 불일치 시 서버에서 즉시 skip (KV 보호)
- Speculation valid rate: ~38-42% at beam=4

## 환경변수

- `SPECEDGE_PIPELINED=1`: continuous async 모드 활성화
- `SPECEDGE_PIPELINE_DEPTH=N`: pipeline depth (default 2)
- `SPECEDGE_NO_SPEC=1`: speculation 비활성화 (디버깅용)
- `additional_latency_ms > 0`: 0ms에서 async skip (latency guard)

## 파일

- `specedge.proto`: speculative fields (request 12-18, response 7-8)
- `src/specedge/client/specexec.py`: speculative send + result check
- `src/strategy/server_verify/specexec/grpc.py`: server _process_speculative
- `src/specedge/network/grpc.py`: speculative parameter
- `src/script/client_host.py`: env passthrough (PIPELINED, PROFILE, etc)
