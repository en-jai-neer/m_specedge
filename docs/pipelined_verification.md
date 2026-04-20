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

| Latency | Baseline | Pipelined | Issue |
|---|---|---|---|
| 0ms | 42.6 t/s | 43.0 t/s | OK (speculative skipped) |
| +25ms | 26.6 t/s | 21.2 t/s | -20% (server delay) |

## 문제 분석

서버에서 speculative forward가 normal request 응답을 delay:

```
현재 서버 flow:
  recv tree_N → forward_N → reorder → [speculative check → speculative forward(5ms)] → send resp_N
                                       ↑ 이게 resp_N 전에 실행되어서 delay

필요한 flow:
  recv tree_N → forward_N → reorder → send resp_N → [speculative forward(5ms)] → send resp_spec
```

## TODO

1. **서버 response ordering 수정**: normal response 먼저, speculative는 나중에
2. **클라이언트 결과 활용**: speculative verified 시 다음 step server verify skip
3. +50ms latency 테스트

## 환경변수

- `SPECEDGE_PIPELINED=1`: 클라이언트에서 speculative request 전송 활성화
- `additional_latency_ms > 0`: latency 있을 때만 speculative 전송 (0ms guard)

## 파일

- `specedge.proto`: speculative fields (request 12-18, response 7-8)
- `src/specedge/client/specexec.py`: speculative send + result check
- `src/strategy/server_verify/specexec/grpc.py`: server _process_speculative
- `src/specedge/network/grpc.py`: speculative parameter
- `src/script/client_host.py`: env passthrough (PIPELINED, PROFILE, etc)
