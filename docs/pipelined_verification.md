# Pipelined Verification: Async Speculative Verify

## 개념

Proactive가 tree를 빌드하는 동안, 중간 결과를 서버에 미리 보내서 RTT 1회 절약.

```
현재:   send tree_N → [server verify_N | proactive] → recv → postprocess → send tree_N+1 → recv
제안:   send tree_N → [server verify_N | proactive → send spec] → recv_N + recv_spec → postprocess
```

## 구현 상태

| Component | Status |
|---|---|
| Proto: speculative fields | Done |
| Client: send speculative request | Done |
| Server: receive + match check | Done |
| Server: speculative forward | Done |
| Client: latency guard (0ms skip) | Done |
| Client: non-blocking result check | Done |
| **Server: response ordering** | **TODO** |
| **Client: result consumption** | **TODO** |

## 결과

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

## 시도했지만 실패

- `proactive_draft=True` 강제 설정: accept 3.7→2.5 (-21%), speculative verified ≠ proactive match
- Server speculative KV reorder: 효과 없음 (CUDA graph이 매번 전체 forward)
- asyncio.wait/done() polling: gRPC task resolve 너무 느림 → callback으로 해결

## 남은 방향

1. **Option A (speculative consumption)**: tree_N result 수신 후 speculative selection으로 추가 acceptance
2. **+100ms 테스트**: latency 높을수록 효과 증가 추세 확인
3. **현재 +4-5%로 논문 contribution**: "pipelined speculative verification with KV prefetch"

## 환경변수

- `SPECEDGE_PIPELINED=1`: speculative request 활성화
- `additional_latency_ms > 0`: 0ms에서 speculative skip (latency guard)

## 환경변수

- `SPECEDGE_PIPELINED=1`: 클라이언트에서 speculative request 전송 활성화
- `additional_latency_ms > 0`: latency 있을 때만 speculative 전송 (0ms guard)

## 파일

- `specedge.proto`: speculative fields (request 12-18, response 7-8)
- `src/specedge/client/specexec.py`: speculative send + result check
- `src/strategy/server_verify/specexec/grpc.py`: server _process_speculative
- `src/specedge/network/grpc.py`: speculative parameter
- `src/script/client_host.py`: env passthrough (PIPELINED, PROFILE, etc)
