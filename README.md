# SpecEdge \[NeurIPS 2025\]

> Scalable Edge-Assisted Serving Framework for Interactive LLMs

[paper](https://arxiv.org/abs/2505.17052)

SpecEdge is an edge-assisted LLM inference framework that leverages consumer-grade GPUs for cost-effective serving at scale. By splitting workloads between edge and server using speculative decoding, SpecEdge achieves 2.22x server throughput and 11.24% lower latency compared to server-only baselines. The framework features proactive edge drafting and pipeline-aware scheduling to maximize resource utilization and serving efficiency.

![](img/abstract_timeline.jpg)

![](img/performance.jpg)

## Experimental Setup

Our experiments were conducted with the following hardware:

### Server (A100 40GB)

- GCP a2-highgpu-1g
- Ubuntu 24.04 LTS NVIDIA version: 580

### Server (A100 80GB)

- GCP a2-ultragpu-1g
- Ubuntu 24.04 LTS NVIDIA version: 580

### Edge

- Ubuntu 20.04.6 LTS (Focal Fossa)
- Two Intel(R) Xeon(R) Silver 4210R CPU @ 2.40GHz
- 208GiB Memory
- 10GbE network interface

## Setup

```bash
git clone https://github.com/kaist-ina/specedge
cd specedge
uv sync
```

## SpecEdge

### Usage

Before running, ensure that SSH communication is established between the node executing the `client_host.sh` script and other edge nodes. Additionally, the SpecEdge repository must be cloned to identical absolute paths across all edge nodes (e.g., all nodes should have the repository at `/home/user/specedge`).

```bash
# server
./script/batch_server.sh -f config/specedge.example.yaml

# edge
./script/client_host.sh -f config/specedge.example.yaml
```

### Configuration

The `specedge.example.yaml` configuration file contains the following settings:

**Base Settings:**

- `result_path`: Base directory where experiment results are saved
- `exp_name`: Experiment name for folder name and identification
- `dtype`: Model precision (fp16/fp32)
- `seed`: Random seed for reproducibility
- `ssh_key`: SSH key path for remote server access
- `max_len`: Maximum sequence length (max KV Cache length)

**Server Settings:**

- `process_name`: Server process identifier for logging
- `target_model`: HuggingFace model path (e.g., Qwen/Qwen3-14B)
- `device`: CUDA device identifier for the server target model (e.g., cuda:0)
- `temperature`: Sampling temperature for generation
- `max_batch_size`: Maximum batch size for concurrent requests
- `num_clients`: Expected number of concurrent edge clients, must match the number of edge clients
- `batch_type`: Batching strategy (static/dynamic)
- `cache_prefill`: Enable prefill KV cache preloading
  - `true`: Pre-compute and cache all dataset prompts at server startup for benchmark experiments
  - `false`: Perform prefill at runtime using client-provided prompts

**Client Settings:**

- `host`: Server endpoint (e.g., 127.0.0.1:8000)
- `process_name`: Client process identifier for logging
- `draft_model`: HuggingFace model path for draft generation (e.g., Qwen/Qwen3-1.7B)
- `dataset`: Benchmark dataset name (c4, mtbench, oasst, wikitext, specbench, mmlu_pro, math500, gsm8k, humaneval, ifeval)
- `sample_req_cnt`: Sampling frequency of requests from dataset
- `reasoning`: Enable reasoning
- `req_offset`: Offset for request sampling
- `max_n_beams`, `max_beam_len`, `max_branch_width`, `max_budget`: Speculative decoding parameters
- `proactive`: Proactive edge drafting configuration
  - `type`: Proactive drafting mode (excluded/included)
  - `max_n_beams`, `max_beam_len`, `max_branch_width`, `max_budget`: Proactive drafting parameters
  - `confidence_threshold`: Accumulated logprob threshold for depth reduction fallback
  - `max_depth_reduction`: Max levels to fall back (0 to disable, 1-2 typical)
  - `depth_reduction_mode`: `single` (pick best child) or `multi` (use all children at target depth)
  - `adaptive`: Enable adaptive proactive tree sizing (see [Adaptive Proactive](#adaptive-proactive))
- `additional_latency_ms`: Artificial one-way network latency in ms for testing (0 to disable)
- `max_new_tokens`: Maximum tokens to generate per request
- `max_request_num`: Total requests to process (-1 for all)

**Node Settings:**

- `node-name`: Name of each edge node for SSH access (must match the SSH hostname configured in your SSH config or be a resolvable hostname)
  - `device`: CUDA device identifier for the edge process on this node (e.g., cuda:0, cuda:1)

### Metrics

Before running the metric script, you need to collect the JSONL files from both the server and edge into a single location.

```bash
. .venv/bin/activate
python src/metric/specedge.py -d result/demo/specedge --gpu "A100-40" # A100 40GB
python src/metric/specedge.py -d result/demo/specedge --gpu "A100-80" # A100 80GB
```

## Auto Batch

### Usage

```bash
./script/auto_batch.sh -f config/auto_batch.example.yaml
```

### Configuration

The `auto_batch.example.yaml` configuration file contains the following settings:

**Base Settings:**

- `result_path`: Base directory where experiment results are saved
- `exp_name`: Experiment name for folder name and identification
- `seed`: Random seed for reproducibility
- `model`: HuggingFace model path (e.g., Qwen/Qwen3-14B)
- `device`: CUDA device identifier for the model (e.g., cuda:0)
- `dtype`: Model precision (fp16/fp32)
- `temperature`: Sampling temperature for generation
- `dataset`: Benchmark dataset name (c4, mtbench, oasst, wikitext and specbench)
- `batch_size`: Batch size for concurrent request processing
- `max_len`: Maximum sequence length (max KV Cache length)
- `max_new_tokens`: Maximum tokens to generate per request
- `max_request_num`: Total requests to process (-1 for all)
- `sample_req_cnt`: Number of sample requests from dataset

### Get metrics

```bash
. .venv/bin/activate
python src/metric/auto_batch.py -d result/demo/auto_batch --gpu "A100-40" # A100 40GB
python src/metric/auto_batch.py -d result/demo/auto_batch --gpu "A100-80" # A100 80GB
```

## Server-Only

### Usage

```bash
./script/server_only.sh -f config/server_only.example.yaml
```

### Configuration

The `server_only.example.yaml` configuration file contains the following settings:

**Base Settings:**

- `result_path`: Base directory where experiment results are saved
- `exp_name`: Experiment name for folder name and identification
- `dtype`: Model precision (fp16/fp32)
- `seed`: Random seed for reproducibility
- `ssh_key`: SSH key path for remote server access (not required for server_only)
- `max_len`: Maximum sequence length (max KV Cache length)

**Server Settings:**

- `process_name`: Server process identifier for logging
- `target_model`: HuggingFace model path (e.g., Qwen/Qwen3-14B)
- `device`: CUDA device identifier for the server target model (e.g., cuda:0)
- `temperature`: Sampling temperature for generation
- `num_clients`: Expected number of concurrent clients

**Client Settings:**

- `host`: Server endpoint (not required for server_only)
- `process_name`: Client process identifier for logging
- `draft_model`: HuggingFace model path (e.g., Qwen/Qwen3-1.7B)
- `dataset`: Benchmark dataset name (c4, mtbench, oasst, wikitext and specbench)
- `max_n_beams`, `max_beam_len`, `max_branch_width`, `max_budget`: Speculative decoding parameters
- `max_batch_size`: Maximum batch size for requests
- `max_new_tokens`: Maximum tokens to generate per request
- `max_request_num`: Total requests to process (-1 for all)
- `sample_req_cnt`: Number of sample requests from dataset
- `device`: CUDA device identifier for the client draft model (e.g., cuda:0)

### Get metrics

```bash
. .venv/bin/activate
python src/metric/server_only.py -d result/demo/server_only --gpu "A100-40" # A100 40GB
python src/metric/server_only.py -d result/demo/server_only --gpu "A100-80" # A100 80GB
```

## Speculative Decoding Parameters

![](img/param.svg)

SpecEdge uses a tree-based speculative decoding approach to generate multiple candidate tokens efficiently. The following parameters control the structure and size of the speculation tree:

- `max_n_beams`: Maximum number of nodes that can be forwarded through the model in a single iteration. This parameter limits how many tree nodes are selected as candidates for the forward pass. Even if more nodes could potentially be forwarded based on their probabilities, only the top `max_n_beams` nodes are processed to control computational cost.
- `max_beam_len`: Maximum depth of the speculation tree, representing how many sequential token generation steps are performed during one draft phase. The tree grows iteratively for `max_beam_len` steps, with each step expanding the tree by forwarding selected candidate nodes.
- `max_branch_width`: Maximum number of child tokens generated from each parent node in the tree. When processing logits from a forward pass, up to `max_branch_width` tokens with the highest probabilities are selected as potential continuations from each node.
- `max_budget`: Maximum total number of nodes allowed in the speculation tree (excluding the prefix). This parameter controls the overall tree size by pruning nodes with lower probabilities. After tree construction, if the number of nodes exceeds `max_budget`, only the top `max_budget` nodes based on cumulative log probabilities are retained. The budget mechanism uses a priority-based filtering approach with a decay factor (0.9) applied to parent node scores.

This speculative decoding approach is based on the SpecExec algorithm. For more details, please refer to the [SpecExec paper](https://github.com/yandex-research/specexec).

## Adaptive Proactive

When `proactive.adaptive: true`, the proactive draft tree depth is automatically adjusted at runtime to fill the server wait window. Instead of a fixed `max_beam_len`, the system measures server RTT and edge forward cost, then grows the proactive tree until the time budget is exhausted.

### How it works

1. **Server reports verify time** (`server_e2e_ms`) in every gRPC response
2. **Client estimates RTT** = server_e2e + network overhead (EMA-smoothed)
3. **Time budget** = EMA(RTT) is passed to the proactive draft
4. **Growth loop** checks before each forward pass: if `elapsed + est_next_fwd > budget`, stop
5. **Depth compensation** automatically adjusts main draft growth based on actual proactive depth

When combined with depth reduction (`max_depth_reduction: 1`), cached logits allow one extra growth iteration within the same time budget, effectively gaining +1 tree depth for free.

### Configuration

```yaml
proactive:
  type: included
  max_beam_len: 8             # upper bound (adaptive will use less if RTT is short)
  adaptive: true              # enable adaptive sizing
  confidence_threshold: -0.3  # depth reduction threshold
  max_depth_reduction: 1      # enable cached logits (+1 depth)
```

The `max_beam_len` serves as an upper bound. The system starts conservatively (budget=20ms) and converges to the optimal depth within ~7 steps.

### Latency simulation

For testing edge-cloud scenarios on a same-node setup, use `additional_latency_ms` to inject artificial network latency:

```yaml
client:
  additional_latency_ms: 25   # one-way latency in ms (applied bidirectionally on server side)
```

This adds `25ms` delay before and after server verify, simulating 50ms round-trip network overhead. The adaptive system automatically grows a deeper proactive tree to fill the longer wait window.

## Pipelined Verification

Pipelined verification overlaps speculative tree construction with server verification, sending fill trees during the RTT wait instead of idling. This achieves **+3-11% throughput** and **+10-25pp server utilization** over the baseline.

### Running the Pipeline

The pipeline requires a **pipeline-aware server** and **pipeline-enabled client**, controlled via environment variables.

**Server:**

```bash
SPECEDGE_PIPELINED_SERVER=1 SPECEDGE_SERVER_PORT=9000 \
  python -O src/script/batch_server_pipeline.py --config config/v30_final_gsm8k.yaml
```

**Client:**

```bash
SPECEDGE_PIPELINED=1 SPECEDGE_PIPELINE_DEPTH=20 SPECEDGE_PREEMPT=1 SPECEDGE_BONUS_K=2 \
  python src/script/client_host.py --config config/v30_final_gsm8k.yaml
```

### Running the Baseline

The baseline uses the standard server with no pipeline environment variables.

**Server:**

```bash
SPECEDGE_SERVER_PORT=9000 \
  python -O src/script/batch_server_pipeline.py --config config/v30_final_gsm8k.yaml
```

**Client:**

```bash
python src/script/client_host.py --config config/v30_final_gsm8k.yaml
```

### Pipeline Environment Variables

| Variable | Default | Description |
|---|---|---|
| `SPECEDGE_PIPELINED` | `0` | Enable pipeline mode on the client |
| `SPECEDGE_PIPELINED_SERVER` | `0` | Enable pipeline mode on the server (gate check, chain prebreak) |
| `SPECEDGE_PIPELINE_DEPTH` | `20` | Max number of fill trees in flight |
| `SPECEDGE_PREEMPT` | `1` | Preempt current tree build on server response |
| `SPECEDGE_BONUS_K` | `2` | Top-K bonus candidates for gate matching (1=top-1 only) |
| `SPECEDGE_SERVER_PORT` | `8000` | gRPC server port |

### Pipeline Configuration (YAML)

These go under the `client:` section:

```yaml
client:
  break_beam_len: 3          # smaller beam for break recovery (0=disabled)
  chain_max_beam_len: 9      # max beam during valid chain growth (0=disabled)
  chain_grow_threshold: 7    # below: +2 beam, above: +1 beam per valid step
```

- **break_beam_len**: After a pipeline break, use a smaller beam for the recovery tree to minimize rebuild time. Recommended: `3`.
- **chain_max_beam_len / chain_grow_threshold**: Dynamic beam growth during consecutive valid steps (chain beam). Starts at `break_beam_len`, grows toward `chain_max_beam_len`. Set to `0` to disable.

### Sweep Scripts

Batch scripts for running multiple benchmarks sequentially:

```bash
# bb5 (fixed beam=5, break_beam=3) — best single-client config
bash script/run_v30.sh <server_jobid> <client_jobid>

# chain 5789 (dynamic beam 3→5→7→8→9)
bash script/run_v30_chain.sh <server_jobid> <client_jobid>
```

Each script iterates over GSM8K, MATH500, SpecBench, IFEval, HumanEval, MMLU-Pro, restarting the server between benchmarks. Results are saved to `result/demo/v30_final_<dataset>/` or `result/demo/v30_chain_<dataset>/`.

### Timeline Visualization

Generate pipeline timeline plots from experiment JSONL logs:

```bash
# Pipeline timeline (requires both client and server JSONL)
python script/plot_abs_timeline.py result/demo/<exp>/client_0.jsonl result/demo/<exp>/server.jsonl output.png 10 0

# Baseline timeline
python script/plot_abs_timeline.py result/demo/<exp>/client_0.jsonl baseline output.png 10 0

# Arguments: client.jsonl server.jsonl output.png window_seconds start_seconds
```

### Metrics

Analyze experiment results (throughput, server utilization, break rate, accuracy):

```bash
# Single experiment
python src/metric/pipeline.py -d result/demo/v30_final_gsm8k

# Compare multiple experiments
python src/metric/pipeline.py -d result/demo/v30_final_* result/demo/v26_bl12_*

# Sort by throughput
python src/metric/pipeline.py -d result/demo/v30_final_* --sort tps

# Specify server latency for utilization calculation (default: 50ms)
python src/metric/pipeline.py -d result/demo/rtt_bl_100ms_* --latency 100
```

### Comparison Graph

Generate BL12 vs pipeline comparison bar charts (throughput, e2e, server utilization, accuracy):

```bash
python script/plot_v30_comparison.py
# Output: docs/pipeline/v30_bl12_comparison.png
```

## Experiment Results

Detailed analysis documents are in [`docs/`](docs/):

- [**Pipelined Verification Results**](docs/pipeline/pipelined_results_v27.md) — v27-v30 pipeline results, server utilization, break beam, chain beam, KV correction
- [**Pipelined Verification Design**](docs/pipeline/pipelined_verification.md) — Architecture, speculative accept, gate mechanism, rollback design
- [**Slow Edge Analysis**](docs/pipeline/slow_edge_analysis.md) — Pipeline behavior on slow edge devices (Jetson), RTT sweep, crossover analysis
- [**Depth Reduction & Adaptive Proactive**](docs/depth_reduction_analysis.md) — DR throughput tradeoffs, adaptive proactive sizing across latency configs, convergence analysis
- [**Jetson Edge Results**](docs/jetson_results.md) — Jetson Orin with FP16/GPTQ Int8, adaptive behavior on real edge hardware
- [**Benchmark Accuracy**](docs/benchmark_accuracy.md) — Standalone and SpecEdge accuracy on MMLU-Pro, GSM8K, MATH-500, HumanEval
- [**Server-First Probe (Offload)**](docs/offload_analysis.md) — Phase switching throughput/accuracy tradeoffs

## Citation

```
@inproceedings{park2025specedge,
  author = {Jinwoo Park and Seunggeun Cho and Dongsu Han},
  title = {SpecEdge: Scalable Edge-Assisted Serving Framework for Interactive LLMs},
  booktitle = {Annual Conference on Neural Information Processing Systems},
  year = {2025},
  eprint = {2505.17052},
  archivePrefix = {arXiv},
  primaryClass= {cs.CL}
}
```
