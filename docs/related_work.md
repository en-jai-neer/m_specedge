# Related Work

## A. Adaptive Speculative Decoding (Dynamic Draft Length / Tree Size)

| Paper | Venue | Adaptation Signal | Runtime? | Edge-Cloud? |
|-------|-------|------------------|----------|-------------|
| **EAGLE-2** (Li et al.) | EMNLP 2024 | Model confidence → dynamic tree structure | Yes | No |
| **EAGLE-3** (Li et al.) | NeurIPS 2025 | Confidence-based early draft stopping | Yes | No |
| **Sequoia** (Chen et al.) | NeurIPS 2024 | Hardware-aware DP tree optimizer | **Offline** | No |
| **OPT-Tree** (Wang et al.) | TACL 2025 | DP optimal tree under budget | Offline | No |
| **GammaTune** | arXiv 2025 | EMA of acceptance rate → draft length | Yes | No |
| **AdaEAGLE** | arXiv 2024 | Learned MLP predicts draft count | Yes | No |
| **PEARL** (Li et al.) | ICLR 2025 | Pre/post-verify parallelism | Yes | No |
| **Nightjar** (Li et al.) | arXiv 2025 | Contextual bandit, batch/GPU-aware | Yes | No |
| **AdaSpec** | arXiv 2025 | SLO-aware confidence threshold | Yes | No |
| **HeteroSpec** | arXiv 2025 | Cumulative entropy → adaptive depth | Yes | No |
| **Ours** | - | **EMA of server RTT → time-budget gating** | **Yes** | **Yes** |

**Gap**: All existing adaptive methods adapt to **model-side signals** (confidence, entropy, acceptance rate, batch load). None adapt tree depth to **measured network RTT** at runtime. Sequoia has hardware awareness but is **static/offline** per-platform. Our RTT-based time-budget gating is novel.

**GammaTune** is mechanistically closest (EMA smoothing for adaptation), but smooths acceptance rate (model difficulty), not RTT (network conditions).

## B. Offloading / Routing in LLM Inference

| Paper | Venue | Routing Level | Direction | Classifier? |
|-------|-------|--------------|-----------|-------------|
| **Synera** (Wang et al.) | arXiv 2025 | **Intra-query** (chunk-level) | Hard chunks → cloud | SLM confidence + attention |
| **CARGO** | arXiv 2025 | Query-level | Whole query → LLM or SLM | Confidence-based |
| **SATER** | EMNLP 2025 | Query-level | SLM rejects → LLM | Trained rejection model |
| Confident or Seek Stronger | OpenReview 2025 | Query-level | Uncertainty → route to LLM | Online-learned threshold |
| **Ours** | - | **Intra-query** (token-level) | **Server first → edge later** | **No classifier** |

**Gap**: Query-level routing is well-studied but requires separate classifiers. Intra-query switching is rare.

**Synera** is closest — does chunk-level selective offloading. But the direction is **inverted**: Synera sends hard chunks TO the cloud, we verify first with the cloud THEN offload to edge. Our server-first probe needs no classifier — uses accept rate as implicit signal.

## C. Edge-Cloud Speculative Decoding

| Paper | Venue | Architecture | Adaptive Tree? | Offload? |
|-------|-------|-------------|---------------|----------|
| **SpecEdge** (Park et al.) | NeurIPS 2025 | Edge drafts, cloud verifies | Static calibration | No |
| **SLED** (Li et al.) | arXiv 2025 | Edge drafts, shared server | Confidence-based skip | No |
| Fast Edge-Cloud (Venkatesha et al.) | arXiv 2025 | Server early exit → edge preemptive | No | No |
| **DSSD** | ICML 2025 | Split verification across devices | No | No |
| **DSD** | arXiv 2025 | Multi-device, adaptive window | Throughput-based window | No |
| **WISP** | arXiv 2026 | Multi-client edge serving | SLO-aware dynamic drafting | No |
| Conformal Sparsification | NeurIPS 2025 WS | Bandwidth-efficient SD | No | No |
| EdgeLLM (Xu et al.) | IEEE TMC 2025 | Fully on-device (Jetson) | Self-adaptive fallback | No |
| Decentralized SD | arXiv 2025 | Peer-to-peer | Semantic-aware threshold | No |
| **Ours** | - | Edge drafts, cloud verifies | **RTT-based adaptive** | **Server-first probe** |

**Gap**: Active area with many 2025 papers. None combine **RTT-adaptive tree sizing + intra-query offloading + two-axis routing**.

**SLED** is architecturally closest (edge draft, cloud verify, confidence-based decisions). But SLED doesn't adapt tree depth to RTT, and doesn't have offloading.

## D. Novelty Assessment

### What nobody has done:

1. **RTT-based adaptive tree depth at runtime** — existing adaptive methods all use model-side signals
2. **Two-axis router** (network latency AND hardware speed) — existing routers adapt to one axis only
3. **Server-first probe → edge-only offload** — Synera does intra-query but inverted direction, needs attention-based classifier

### What exists but we extend:

1. **Adaptive draft length** (GammaTune, AdaEAGLE, EAGLE-2) — we add network awareness
2. **Hardware-aware tree selection** (Sequoia) — we make it runtime-adaptive, not offline
3. **Edge-cloud SD** (SpecEdge, SLED) — we add adaptive tree + offloading
4. **Query-level routing** (CARGO, SATER) — we do intra-query, no classifier needed

## E. Competitive Landscape for NeurIPS

### Strengths:
- Novel combination: RTT-adaptive + offload + two-axis router
- Practical: zero-config deployment across heterogeneous environments
- Edge-cloud SD is hot topic (SLED, WISP, DSD, DSSD all 2025)
- Demonstrated on real hardware (Jetson Orin + A100)

### Risks:
- Need stronger baselines (compare with EAGLE-2, Sequoia directly)
- Need more model pairs and benchmarks
- Dynamic offload needs more validation
- Sample sizes need scaling (50 → 200+)

### Key Papers to Cite:
- SpecEdge (Park et al., NeurIPS 2025) — base system
- Sequoia (NeurIPS 2024) — hardware-aware tree (static, we make dynamic)
- EAGLE-2 (EMNLP 2024) — dynamic tree (model-based, we add network)
- Synera (arXiv 2025) — intra-query offload (inverted direction)
- SLED (arXiv 2025) — edge-cloud SD (no adaptive tree)
- GammaTune (arXiv 2025) — EMA-based adaptation (acceptance rate, we use RTT)
