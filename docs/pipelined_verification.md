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

## 디버깅 상태 (2026-04-20)

**Blocking issue**: gRPC asyncio에서 speculative response의 Task resolution이 느림.
- `speculative_result.done()` = False (tree_N await 직후에도)
- gRPC Python은 executor thread에서 response 수신 → asyncio event loop에 전달하는 데 latency
- yield(1-10ms)로도 해결 안 됨

**Potential fixes**:
1. TCP transport로 speculative 보내기 (asyncio StreamReader로 직접 recv)
2. `asyncio.wait([speculative_result], timeout=0.01)` 사용
3. 별도 thread에서 speculative result 수신 → threading.Event로 sync

예상 효과 (speculative skip 작동 시):
- +25ms: baseline 26.6 → ~30-32 t/s (+13-20%)
- +50ms: baseline ~20 → ~26-28 t/s (+30-40%)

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
