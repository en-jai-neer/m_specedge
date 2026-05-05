# Pipeline vs Baseline Experiments (50ms one-way latency)

Configs to reproduce the **Pipeline vs Vanilla SpecEdge baseline** comparison.

> **All `50ms` figures in this directory refer to ONE-WAY latency.**
> The server sleeps `additional_latency_ms` on both send and receive, so
> the simulated round-trip time is `2 × additional_latency_ms` ≈ 100ms,
> plus ~50–70ms of real network → **observed RTT ≈ 150-170ms**.

## Files

| File | Description |
|---|---|
| `baseline_50ms_<dataset>.yaml` | Fixed BL d=9 (m=4, p=9, fixed). Vanilla SpecEdge baseline tuned for 50ms RTT. |
| `pipeline_50ms_<dataset>.yaml` | Async pipeline mode (m=5, p=5 adaptive). Built-in B+C jitter resilience toggleable via env vars. |

Datasets: `gsm8k`, `math500`, `humaneval`, `ifeval`, `mmlu_pro`, `specbench`.

## Quick start

### Server (cloud, deep model)

Same server script for both pipeline and baseline. The pipeline server
auto-detects mode from the client's request (gate token presence).

```bash
# On the server host (e.g., Jetson/A100), with appropriate Python env:
SPECEDGE_SERVER_PORT=9000 \
LD_LIBRARY_PATH=/path/to/conda/lib:$LD_LIBRARY_PATH \
python -O src/script/batch_server_pipeline.py \
    --config config/experiments/baseline_50ms_gsm8k.yaml
```

To simulate network jitter on top of the baseline 50ms:
```bash
SPECEDGE_LATENCY_JITTER_MS=30 SPECEDGE_LATENCY_JITTER_DIST=paretonormal \
python -O src/script/batch_server_pipeline.py --config <config>
```

### Client (edge, draft model)

**Baseline (vanilla SpecEdge)** — sequential, no pipelining:
```bash
python src/script/client_host.py \
    --config config/experiments/baseline_50ms_gsm8k.yaml
```

**Pipeline** — async verification, B+C resilience on:
```bash
SPECEDGE_PIPELINED=1 \
SPECEDGE_USE_BREAK_DEPTH=1 \
SPECEDGE_USE_JITTER_CAP=1 \
python src/script/client_host.py \
    --config config/experiments/pipeline_50ms_gsm8k.yaml
```

Set `USE_BREAK_DEPTH=0` / `USE_JITTER_CAP=0` to disable each resilience
mechanism. They're inactive in stable (no-jitter) conditions anyway.

## Tree configuration differences

| Config | main `max_beam_len` | proactive `max_beam_len` | adaptive | Rationale |
|---|---|---|---|---|
| **Baseline (BL d=9)** | 4 | 9 | **false** | Fixed depth tuned to 50ms RTT — deep proactive maximizes accepted tokens per round-trip. |
| **Pipeline** | 5 | 5 | true | Smaller trees overlap multiple in-flight: build_time < RTT lets next tree start during server verify. |

Pipeline uses smaller trees by design — a deep tree saturates build time,
defeating the overlap benefit.

## Reproducible end-to-end sweep

`script/run_pipeline_vs_baseline_sweep.sh` runs all 6 datasets × {baseline,
pipeline} = 12 experiments. Edit the SLURM job IDs and Python env paths at
the top of the script for your cluster, then:

```bash
bash script/run_pipeline_vs_baseline_sweep.sh
```

Results land in `result/demo/{baseline,pipeline}_50ms_<dataset>/`.

## Reference results (this repo, current commit)

**50ms one-way** (≈170ms observed RTT), no-jitter, server-wall throughput
via `src/metric/specedge.py`:

| Dataset | Baseline (Fixed BL d=9) | Pipeline | Δ |
|---|---|---|---|
| gsm8k | 36.84 tok/s | 38.51 | +4.5% |
| math500 | 43.99 | 43.84 | -0.3% |
| humaneval | 30.78 | 32.25 | +4.8% |
| ifeval | 18.98 | 20.05 | +5.7% |
| mmlu_pro | 23.98 | 24.56 | +2.4% |
| specbench | 23.91 | (not measured this round) | — |
| **AVG (5)** | **30.91** | **31.84** | **+3.0%** |

Accuracy preserved within ±2 queries (fp16 numerical noise range).

Detailed analysis: `docs/jitter_resilience_bc.md`.

## Measurement

Use the official metric tool, which divides accepted tokens by server-side
wall time:

```bash
python -m metric.specedge -d result/demo/<exp_name>
```

This includes inter-query gap and matches the throughput reported in the
table above. Avoid hand-rolled per-query summations — they exclude inter-
query gaps and inflate the headline number.

## Environment

- **Target model**: Qwen3-14B (cloud, A100)
- **Draft model**: Qwen3-1.7B (edge, A100)
- **Latency**: `additional_latency_ms: 50` (**one-way**) — applied on both
  server send and receive paths, so simulated RTT = 100ms; observed RTT
  including real network ≈ 150-170ms
- **Decoding**: temperature=0 (greedy), seed=42, fp16
- **Sample size**: 56 queries per dataset (32 for SpecBench)
