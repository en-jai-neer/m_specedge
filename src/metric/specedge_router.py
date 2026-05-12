import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from rich.console import Console
from rich.table import Table

from metric import (  # noqa: F401
    A100_80_GPU_COST,
    A100_GPU_COST,
    MATHEMATICAL_REASONING_OFFSET,
    QUESTION_REASONING_OFFSET,
    RETRIEVAL_OFFSET,
    RTX4090_GPU_COST,
    SUMMARIZATION_OFFSET,
    TRANSLATION_OFFSET,
)


def load_gpu_summary(data_folder_path: Path) -> dict | None:
    """
    Load GPU summaries for server and client (if present).

    Expected filenames (all optional except server):
    - gpu_summary.json                -> server GPU metrics
    - gpu_summary_client_0.json       -> client GPU metrics (edge)
    - gpu_summary_client_host.json    -> host-side client metrics (if collected)
    """
    def _load_if_exists(path: Path) -> dict | None:
        if not path.exists():
            return None
        with open(path, "r") as f:
            return json.load(f)

    server = _load_if_exists(data_folder_path / "gpu_summary.json")
    client = _load_if_exists(data_folder_path / "gpu_summary_client_0.json")
    client_host = _load_if_exists(data_folder_path / "gpu_summary_client_host.json")

    if not any([server, client, client_host]):
        return None

    return {
        "server": server,
        "client": client,
        "client_host": client_host,
    }


def load_router_decisions(data_folder_path: Path) -> dict | None:
    """
    Parse client_*.log for "Router decision" lines emitted by client.py and
    return per-category counts. Returns None if no decisions are found
    (e.g. router was disabled for the run).
    """
    import re

    pattern = re.compile(r"Router decision req_idx=(\d+):\s*(\S+)")
    counts = {"edge_thinking": 0, "edge": 0, "specedge": 0}
    other: dict[str, int] = {}
    req_to_decision: dict[int, str] = {}
    total = 0

    for log_path in sorted(data_folder_path.glob("client_*.log")):
        try:
            text = log_path.read_text(errors="ignore")
        except OSError:
            continue
        for m in pattern.finditer(text):
            req_idx = int(m.group(1))
            decision = m.group(2)
            total += 1
            req_to_decision[req_idx] = decision
            if decision in counts:
                counts[decision] += 1
            else:
                other[decision] = other.get(decision, 0) + 1

    if total == 0:
        return None

    return {
        "counts": counts,
        "other": other,
        "total": total,
        "req_to_decision": req_to_decision,
    }


def _backfill_prompt_tokens_from_generations(
    client_raw_data: list, data_folder_path: Path
) -> None:
    """If prefill entries lack `prompt_tokens`, tokenize prompts from the
    `client_*_generations.jsonl` files (Qwen3 tokenizer) and backfill."""

    def _is_prefill_entry(row: dict) -> bool:
        if row.get("routing_mode") == "edge_only":
            return True
        return row.get("step_idx", -1) == 0

    missing = [
        r for r in client_raw_data
        if _is_prefill_entry(r) and not r.get("prompt_tokens")
    ]
    if not missing:
        return

    gen_files = sorted(data_folder_path.glob("client_*_generations.jsonl"))
    if not gen_files:
        return

    prompts: dict[tuple[int, int], str] = {}
    for gf in gen_files:
        try:
            with open(gf, "r") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = (rec.get("client_idx"), rec.get("req_idx"))
                    if key[0] is None or key[1] is None:
                        continue
                    prompt = rec.get("prompt")
                    if isinstance(prompt, str):
                        prompts[key] = prompt
        except Exception as e:
            print(f"Warning: failed reading {gf}: {e}")

    if not prompts:
        return

    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    except Exception as e:
        print(f"Warning: could not load Qwen3 tokenizer for prompt_tokens backfill: {e}")
        return

    token_counts: dict[tuple[int, int], int] = {}
    for key, text in prompts.items():
        try:
            token_counts[key] = len(tokenizer.encode(text))
        except Exception:
            continue

    filled = 0
    for row in missing:
        key = (row.get("client_idx"), row.get("req_idx"))
        n = token_counts.get(key)
        if n is not None:
            row["prompt_tokens"] = int(n)
            filled += 1

    if filled:
        print(f"ℹ  Backfilled prompt_tokens for {filled} prefill entries via Qwen3 tokenizer.")


def load_data(data_folder_path: Path):
    # Find all client files and the server file
    # NOTE:
    # - `client_*.jsonl` are performance/result logs produced via `ResultLogger`
    # - `client_*_generations.jsonl` are text generation logs and do not contain
    #   latency / token statistics such as `step_idx`, `draft.*`, `target.*`,
    #   or `num_accepted_tokens`.
    # For the metrics below we must ignore the *_generations.jsonl files.
    client_files = [
        fp
        for fp in data_folder_path.glob("client_*.jsonl")
        if not fp.name.endswith("_generations.jsonl")
    ]
    server_file = data_folder_path / "server.jsonl"

    if not client_files:
        print(
            "Error: No data files (client_*.jsonl or server.jsonl) "
            f"found in {data_folder_path}"
        )
        sys.exit(1)

    if not server_file.exists():
        print(f"Error: Server file not found: {server_file}")
        sys.exit(1)

    client_raw_data = []
    for file_path in client_files:
        try:
            with open(file_path, "r") as f:
                # Read and parse each line as JSON
                file_data = [json.loads(line) for line in f.readlines()]
                client_raw_data.extend(file_data)
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON from {file_path}: {e}")
            # Decide how to handle errors - for now, skip the file
            continue
        except Exception as e:
            print(f"Error reading file {file_path}: {e}")
            continue

    if not client_raw_data:
        print("Error: No valid data records found in the specified files.")
        sys.exit(1)

    with open(server_file, "r") as f:
        try:
            server_raw_data = [json.loads(line) for line in f.readlines()]
        except json.JSONDecodeError as e:
            print(f"Error: Error decoding JSON from {server_file}: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Error: Error reading file {server_file}: {e}")
            sys.exit(1)

    _backfill_prompt_tokens_from_generations(client_raw_data, data_folder_path)

    # Guarantee that the dataset has top-level columns without inference issues
    for row in client_raw_data:
        if "routing_mode" not in row:
            row["routing_mode"] = "spec_edge"

        row.setdefault("prefill_time", 0.0)
        row.setdefault("router_time", 0.0)
        if row.get("router_pure_time") is None:
            row["router_pure_time"] = 0.0
        row.setdefault("step_idx", -1)
        row.setdefault("num_accepted_tokens", 0)
        row.setdefault("prompt_tokens", 0)

        if "draft" not in row:
            row["draft"] = {"end_to_end": 0.0}

        if "target" not in row:
            row["target"] = {
                "prefill": 0.0,
                "end_to_end": 0.0,
                "prev_proactive": False,
                "proactive": False
            }

        if "edge_only" in row:
            row["edge_only.n_generated"] = row["edge_only"].get("n_generated", 0)
            row["edge_only.forward_times"] = row["edge_only"].get("forward_times", [])
        else:
            row["edge_only.n_generated"] = 0
            row["edge_only.forward_times"] = []

    # Rest of the processing remains the same, operating on the combined raw_data
    client_df = pl.json_normalize(client_raw_data)
    server_df = pl.json_normalize(server_raw_data)

    if len(server_df) == 0:
        server_df = pl.DataFrame(
            schema={
                "timestamp": pl.Utf8,
                "target.prefill": pl.Float64,
                "target.server_end_to_end_t": pl.Float64
            }
        )

    # Sanity-check that the loaded client logs contain the columns required by
    # `overall_analysis`. This provides a clearer error message when a user
    # accidentally points the script at a directory containing only
    # *_generations.jsonl logs (or other incompatible files).
    required_client_columns = {"timestamp", "client_idx", "req_idx", "step_idx"}
    missing = required_client_columns.difference(set(client_df.columns))
    if missing:
        raise ValueError(
            "Client logs in the provided data directory do not contain the "
            f"required columns for metric computation (missing: {sorted(missing)}). "
            "Make sure you pass a directory with performance result logs "
            "(`client_*.jsonl` produced by the benchmark), not only the "
            "`client_*_generations.jsonl` text logs."
        )

    return client_df, server_df


def overall_analysis(
    server_df: pl.DataFrame,
    client_df: pl.DataFrame,
    subset: str,
    req_to_decision: dict[int, str] | None = None,
):
    if len(server_df) > 0:
        server_start_time = datetime.fromisoformat(
            server_df.select(pl.first("timestamp")).item()
        )
        server_end_time = datetime.fromisoformat(
            server_df.select(pl.last("timestamp")).item()
        )
    else:
        server_start_time = datetime.fromisoformat(
            client_df.select(pl.min("timestamp")).item()
        )
        server_end_time = datetime.fromisoformat(
            client_df.select(pl.max("timestamp")).item()
        )

    # Tag each row with router decision: specedge / edge / edge_thinking.
    # spec_edge routing_mode is always "specedge". edge_only rows are looked up
    # in req_to_decision (from log); default to "edge" if absent.
    if req_to_decision:
        decision_map = pl.DataFrame({
            "req_idx": list(req_to_decision.keys()),
            "_decision_log": list(req_to_decision.values()),
        })
        client_df = client_df.join(decision_map, on="req_idx", how="left")
    else:
        client_df = client_df.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("_decision_log")
        )
    client_df = client_df.with_columns(
        pl.when(pl.col("routing_mode") == "spec_edge")
        .then(pl.lit("specedge"))
        .otherwise(pl.col("_decision_log").fill_null("edge"))
        .alias("decision")
    )

    match subset:
        case "multi_turn":
            client_df = client_df.filter(pl.col("req_idx") < TRANSLATION_OFFSET)
        case "translation":
            client_df = client_df.filter(
                (TRANSLATION_OFFSET <= pl.col("req_idx"))
                & (pl.col("req_idx") < SUMMARIZATION_OFFSET)
            )
        case "summarization":
            client_df = client_df.filter(
                (SUMMARIZATION_OFFSET <= pl.col("req_idx"))
                & (pl.col("req_idx") < QUESTION_REASONING_OFFSET)
            )
        case "question_answering":
            client_df = client_df.filter(
                (QUESTION_REASONING_OFFSET <= pl.col("req_idx"))
                & (pl.col("req_idx") < MATHEMATICAL_REASONING_OFFSET)
            )
        case "mathematical_reasoning":
            client_df = client_df.filter(
                (MATHEMATICAL_REASONING_OFFSET <= pl.col("req_idx"))
                & (pl.col("req_idx") < RETRIEVAL_OFFSET)
            )
        case "retrieval":
            client_df = client_df.filter(RETRIEVAL_OFFSET <= pl.col("req_idx"))
    server_time = server_end_time - server_start_time

    try:
        # Effective prefill time = max(draft_prefill, router) since they run concurrently,
        # plus the first cycle/forward time.
        _max_prefill_router = pl.max_horizontal("prefill_time", "router_time")

        prefill_latencies = pl.concat([
            client_df.filter((pl.col("routing_mode") == "spec_edge") & (pl.col("target.prefill") != 0))
            .select((_max_prefill_router + pl.col("draft.end_to_end") + pl.col("target.end_to_end")).alias("latency")),
            client_df.filter(pl.col("routing_mode") == "edge_only")
            .select((_max_prefill_router).alias("latency"))
        ]).drop_nulls().get_column("latency")
    
        se_req_df = (
            client_df.filter((pl.col("routing_mode") == "spec_edge") & (pl.col("step_idx") != 0) & (pl.col("target.prefill") == 0))
            .group_by("req_idx")
            .agg(t_time=(pl.col("draft.end_to_end") + pl.col("target.end_to_end")).sum(), t_tokens=pl.col("num_accepted_tokens").sum())
            .filter(pl.col("t_tokens") > 0)
        )
        se_req_itl = se_req_df.with_columns(itl=pl.col("t_time") / pl.col("t_tokens")).get_column("itl") if len(se_req_df) > 0 else pl.Series("itl", [], dtype=pl.Float64)

        eo_req_df = (
            client_df.filter(pl.col("routing_mode") == "edge_only")
            .with_columns(t_time=pl.col("edge_only.forward_times").list.sum(), t_tokens=pl.col("edge_only.n_generated") - 1)
            .filter(pl.col("t_tokens") > 0)
        )
        eo_req_itl = eo_req_df.with_columns(itl=pl.col("t_time") / pl.col("t_tokens")).get_column("itl") if len(eo_req_df) > 0 else pl.Series("itl", [], dtype=pl.Float64)
        
        non_prefill_latencies = pl.concat([se_req_itl, eo_req_itl])
    except Exception as e:
        print(f"Warning: Failed to compile integrated latencies: {e}")
        prefill_latencies = pl.Series([0.0])
        non_prefill_latencies = pl.Series([0.0])

    # --- Helper for safe mean/std computation ---
    def _safe_mean_std(series: pl.Series) -> tuple[float, float]:
        if len(series) == 0:
            return (0.0, 0.0)
        return (float(series.mean() or 0.0), float(series.std() or 0.0))

    # --- Edge-only specific metrics ---
    eo_df = client_df.filter(pl.col("routing_mode") == "edge_only")
    if len(eo_df) > 0:
        eo_router = eo_df.get_column("router_time")
        eo_router_pure = eo_df.get_column("router_pure_time")
        eo_prefill = eo_df.get_column("prefill_time")
        eo_ttft_series = eo_df.select(
            (pl.max_horizontal("prefill_time", "router_time")).alias("v")
        ).drop_nulls().get_column("v")
        eo_overall_ttft_series = eo_df.select(
            (pl.max_horizontal("prefill_time", "router_time")).alias("v")
        ).drop_nulls().get_column("v")
        # Serial TTFT = pure router time + pure prefill time (pessimistic
        # bound, assumes the two run sequentially on the same GPU).
        eo_overall_ttft_serial_series = eo_df.select(
            (pl.col("router_pure_time") + pl.col("prefill_time")).alias("v")
        ).drop_nulls().get_column("v")
        eo_itl_series = eo_df.select(
            pl.col("edge_only.forward_times").list.explode().alias("v")
        ).drop_nulls().get_column("v")
    else:
        _empty = pl.Series("v", [], dtype=pl.Float64)
        eo_router = eo_router_pure = eo_prefill = eo_ttft_series = _empty
        eo_overall_ttft_series = eo_overall_ttft_serial_series = _empty
        eo_itl_series = _empty

    # --- SpecEdge specific metrics ---
    se_df = client_df.filter(pl.col("routing_mode") == "spec_edge")
    se_prefill_step = se_df.filter(pl.col("step_idx") == 0)
    if len(se_prefill_step) > 0:
        se_router = se_prefill_step.get_column("router_time")
        se_router_pure = se_prefill_step.get_column("router_pure_time")
        se_prefill_col = se_prefill_step.get_column("prefill_time")
        se_draft_ttft_series = se_prefill_step.select(
            (pl.max_horizontal("prefill_time", "router_time") + pl.col("draft.end_to_end")).alias("v")
        ).drop_nulls().get_column("v")
        se_overall_ttft_series = se_df.filter(pl.col("target.prefill") != 0).select(
            (pl.max_horizontal("prefill_time", "router_time")
             + pl.col("draft.end_to_end") + pl.col("target.end_to_end")).alias("v")
        ).drop_nulls().get_column("v")
        se_overall_ttft_serial_series = se_df.filter(pl.col("target.prefill") != 0).select(
            (pl.col("router_pure_time") + pl.col("prefill_time")
             + pl.col("draft.end_to_end") + pl.col("target.end_to_end")).alias("v")
        ).drop_nulls().get_column("v")
    else:
        _empty = pl.Series("v", [], dtype=pl.Float64)
        se_router = se_router_pure = se_prefill_col = se_draft_ttft_series = _empty
        se_overall_ttft_series = se_overall_ttft_serial_series = _empty

    mean_itl = float(non_prefill_latencies.mean() or 0.0)

    # --- Per-decision prefill / decode throughput (tokens/s) ---
    def _throughput_for(decision: str) -> dict:
        cdf = client_df.filter(pl.col("decision") == decision)
        if len(cdf) == 0:
            return {"prefill": 0.0, "decode": 0.0,
                    "prefill_tokens": 0, "decode_tokens": 0,
                    "prefill_time_s": 0.0, "decode_time_s": 0.0}

        if decision == "specedge":
            pf = cdf.filter(pl.col("step_idx") == 0)
            dec = cdf.filter(pl.col("step_idx") != 0)
            pf_tokens = pf.select("prompt_tokens").sum().item() or 0.0
            pf_time_ms = pf.select(
                pl.max_horizontal("prefill_time", "router_time")
                + pl.col("draft.end_to_end")
                + pl.col("target.end_to_end")
            ).sum().item() or 0.0
            dec_tokens = dec.select("num_accepted_tokens").sum().item() or 0.0
            dec_time_ms = dec.select(
                pl.col("draft.end_to_end") + pl.col("target.end_to_end")
            ).sum().item() or 0.0
        else:  # edge / edge_thinking — edge_only routing
            pf_tokens = cdf.select("prompt_tokens").sum().item() or 0.0
            pf_time_ms = cdf.select(
                pl.max_horizontal("prefill_time", "router_time")
            ).sum().item() or 0.0
            dec_tokens = cdf.select("edge_only.n_generated").sum().item() or 0.0
            dec_time_ms = cdf.select(
                pl.col("edge_only.forward_times").list.sum()
            ).sum().item() or 0.0

        return {
            "prefill": pf_tokens / max(1e-9, pf_time_ms / 1000.0),
            "decode": dec_tokens / max(1e-9, dec_time_ms / 1000.0),
            "prefill_tokens": int(pf_tokens),
            "decode_tokens": int(dec_tokens),
            "prefill_time_s": pf_time_ms / 1000.0,
            "decode_time_s": dec_time_ms / 1000.0,
        }

    throughput_by_decision = {
        "edge": _throughput_for("edge"),
        "edge_thinking": _throughput_for("edge_thinking"),
        "specedge": _throughput_for("specedge"),
    }

    return {
        "draft": {
            "end_to_end": {
                "non-prefill": (
                    client_df.filter(pl.col("step_idx") != 0)
                    .select("draft.end_to_end")
                    .mean()
                    .item() or 0.0,
                    client_df.filter(pl.col("step_idx") != 0)
                    .select("draft.end_to_end")
                    .std()
                    .item() or 0.0,
                ),
                "prefill": (
                    client_df.filter(pl.col("step_idx") == 0)
                    .select("draft.end_to_end")
                    .mean()
                    .item() or 0.0,
                    client_df.filter(pl.col("step_idx") == 0)
                    .select("draft.end_to_end")
                    .std()
                    .item() or 0.0,
                ),
                "proactive": (
                    client_df.filter(
                        pl.col("target.prev_proactive") & (pl.col("step_idx") != 0)
                    )
                    .select("draft.end_to_end")
                    .mean()
                    .item()
                    or 0.0,
                    client_df.filter(
                        pl.col("target.prev_proactive") & (pl.col("step_idx") != 0)
                    )
                    .select("draft.end_to_end")
                    .std()
                    .item()
                    or 0.0,
                ),
            }
        },
        "target": {
            "end_to_end": {
                "non-prefill": (
                    client_df.filter(pl.col("target.prefill") == 0)
                    .select("target.end_to_end")
                    .mean()
                    .item() or 0.0,
                    client_df.filter(pl.col("target.prefill") == 0)
                    .select("target.end_to_end")
                    .std()
                    .item() or 0.0,
                ),
                "prefill": (
                    client_df.filter(pl.col("target.prefill") != 0)
                    .select("target.end_to_end")
                    .mean()
                    .item() or 0.0,
                    client_df.filter(pl.col("target.prefill") != 0)
                    .select("target.end_to_end")
                    .std()
                    .item() or 0.0,
                ),
                "proactive": (
                    client_df.filter(
                        pl.col("target.prev_proactive")
                        & (pl.col("target.prefill") == 0)
                    )
                    .select("target.end_to_end")
                    .mean()
                    .item()
                    or 0.0,
                    client_df.filter(
                        pl.col("target.prev_proactive")
                        & (pl.col("target.prefill") == 0)
                    )
                    .select("target.end_to_end")
                    .std()
                    .item()
                    or 0.0,
                ),
            },
            "server": {
                "non-prefill": (
                    server_df.filter(pl.col("target.prefill") == 0)
                    .select("target.server_end_to_end_t")
                    .mean()
                    .item() or 0.0,
                    server_df.filter(pl.col("target.prefill") == 0)
                    .select("target.server_end_to_end_t")
                    .std()
                    .item() or 0.0,
                ),
                "prefill": (
                    server_df.filter(pl.col("target.prefill") != 0)
                    .select("target.server_end_to_end_t")
                    .mean()
                    .item() or 0.0,
                    server_df.filter(pl.col("target.prefill") != 0)
                    .select("target.server_end_to_end_t")
                    .std()
                    .item() or 0.0,
                ),
            },
        },
        "overall": {
            "non-prefill": (
                float(non_prefill_latencies.mean() or 0.0),
                float(non_prefill_latencies.std() or 0.0),
            ),
            "prefill": (
                float(prefill_latencies.mean() or 0.0),
                float(prefill_latencies.std() or 0.0),
            ),
            "proactive": (
                client_df.filter(
                    pl.col("target.prev_proactive") & (pl.col("target.prefill") == 0)
                )
                .select(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
                .mean()
                .item()
                or 0,
                client_df.filter(
                    pl.col("target.prev_proactive") & (pl.col("target.prefill") == 0)
                )
                .select(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
                .std()
                .item()
                or 0,
            ),
        },
        "edge_only": {
            "router_time": _safe_mean_std(eo_router),
            "router_pure_time": _safe_mean_std(eo_router_pure),
            "prefill_time": _safe_mean_std(eo_prefill),
            "ttft": _safe_mean_std(eo_ttft_series),
            "overall_ttft": _safe_mean_std(eo_overall_ttft_series),
            "overall_ttft_serial": _safe_mean_std(eo_overall_ttft_serial_series),
            "itl": _safe_mean_std(eo_itl_series),
        },
        "spec_edge": {
            "router_time": _safe_mean_std(se_router),
            "router_pure_time": _safe_mean_std(se_router_pure),
            "prefill_time": _safe_mean_std(se_prefill_col),
            "draft_ttft": _safe_mean_std(se_draft_ttft_series),
            "overall_ttft": _safe_mean_std(se_overall_ttft_series),
            "overall_ttft_serial": _safe_mean_std(se_overall_ttft_serial_series),
            "overall_prefill": _safe_mean_std(se_overall_ttft_series),
            "overall_non_prefill": _safe_mean_std(se_req_itl) if 'se_req_itl' in locals() else (0.0, 0.0),
            "overall_proactive": (
                client_df.filter((pl.col("routing_mode") == "spec_edge") & pl.col("target.prev_proactive") & (pl.col("target.prefill") == 0))
                .select(pl.col("draft.end_to_end") + pl.col("target.end_to_end")).mean().item() or 0.0,
                client_df.filter((pl.col("routing_mode") == "spec_edge") & pl.col("target.prev_proactive") & (pl.col("target.prefill") == 0))
                .select(pl.col("draft.end_to_end") + pl.col("target.end_to_end")).std().item() or 0.0,
            ),
        },
        "proactive": {
            "ratio": client_df.filter(pl.col("target.prev_proactive"))
            .select("target.proactive")
            .count()
            .item()
            / client_df.select("target.prev_proactive").count().item(),
        },
        "tokens": {
            "generated": (
                client_df.select(
                    pl.when(pl.col("routing_mode") == "spec_edge")
                    .then(pl.col("num_accepted_tokens"))
                    .otherwise(pl.col("edge_only.n_generated"))
                ).sum().item() or 0
            ),
            "accepted": (
                client_df.filter(pl.col("routing_mode") == "spec_edge").select("num_accepted_tokens").mean().item() or 0.0,
                client_df.filter(pl.col("routing_mode") == "spec_edge").select("num_accepted_tokens").std().item() or 0.0,
            ),
        },
        "latency": {
            "value": mean_itl,
        },
        "running_time": {
            "edge": (
                client_df.select(
                    pl.when(pl.col("routing_mode") == "spec_edge")
                    .then(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
                    .otherwise(pl.col("edge_only.forward_times").list.sum())
                )
                .sum()
                .item() or 0.0
            ),
            "server": server_time.total_seconds(),
        },
        "cost": {
            "server": GPU_COST * server_time.total_seconds(),
            "edge": RTX4090_GPU_COST
            * (client_df.select(
                pl.when(pl.col("routing_mode") == "spec_edge")
                .then(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
                .otherwise(pl.col("edge_only.forward_times").list.sum())
            )
            .sum()
            .item() or 0.0)
            / 1000,
        },
        "throughput": {
            "value": (
                client_df.select(
                    pl.when(pl.col("routing_mode") == "spec_edge")
                    .then(pl.col("num_accepted_tokens"))
                    .otherwise(pl.col("edge_only.n_generated"))
                ).sum().item() or 0.0
            )
            / max(1e-9, server_time.total_seconds())
        },
        "prefill_throughput": {
            "value": (
                (
                    client_df.filter(
                        (pl.col("routing_mode") == "edge_only")
                        | (pl.col("step_idx") == 0)
                    )
                    .select("prompt_tokens")
                    .sum()
                    .item()
                    or 0.0
                )
                / max(
                    1e-9,
                    (
                        (
                            client_df.filter(
                                (pl.col("routing_mode") == "spec_edge")
                                & (pl.col("step_idx") == 0)
                            )
                            .select(
                                pl.max_horizontal("prefill_time", "router_time")
                                + pl.col("draft.end_to_end")
                                + pl.col("target.end_to_end")
                            )
                            .sum()
                            .item()
                            or 0.0
                        )
                        + (
                            client_df.filter(pl.col("routing_mode") == "edge_only")
                            .select(pl.max_horizontal("prefill_time", "router_time"))
                            .sum()
                            .item()
                            or 0.0
                        )
                    )
                    / 1000.0,
                )
            ),
        },
        "throughput_by_decision": throughput_by_decision,
        "decode_throughput": {
            "value": (
                (
                    client_df.select(
                        pl.when(pl.col("routing_mode") == "spec_edge")
                        .then(pl.col("num_accepted_tokens"))
                        .otherwise(pl.col("edge_only.n_generated"))
                    ).sum().item() or 0.0
                )
                / max(
                    1e-9,
                    (
                        client_df.filter(
                            (pl.col("routing_mode") == "spec_edge")
                            & (pl.col("step_idx") != 0)
                        )
                        .select(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
                        .sum()
                        .item()
                        or 0.0
                    )
                    / 1000.0
                    + (
                        client_df.filter(pl.col("routing_mode") == "edge_only")
                        .select(pl.col("edge_only.forward_times").list.sum())
                        .sum()
                        .item()
                        or 0.0
                    )
                    / 1000.0,
                )
            ),
        },
        "cost_efficiency": (
            (client_df.select(
                pl.when(pl.col("routing_mode") == "spec_edge")
                .then(pl.col("num_accepted_tokens"))
                .otherwise(pl.col("edge_only.n_generated"))
            ).sum().item() or 0.0)
            / max(1e-9, (
                GPU_COST * server_time.total_seconds()
                + RTX4090_GPU_COST
                * (client_df.select(
                    pl.when(pl.col("routing_mode") == "spec_edge")
                    .then(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
                    .otherwise(pl.col("edge_only.forward_times").list.sum())
                )
                .sum()
                .item() or 0.0)
                / 1_000  # Convert to seconds
            ))
            / 1_000  # Convert to 1k tokens
        ),
        "routing": {
            "edge_only_requests": (
                client_df.filter(pl.col("routing_mode") == "edge_only")
                .select(pl.col("req_idx").n_unique())
                .item()
            ),
            "spec_edge_requests": (
                client_df.filter(pl.col("routing_mode") == "spec_edge")
                .select(pl.col("req_idx").n_unique())
                .item()
            ),
            "total_requests": client_df.select(pl.col("req_idx").n_unique()).item(),
            "router_percentiles": (
                {
                    f"{p}%": client_df.get_column("router_score").drop_nulls().quantile(p / 100.0)
                    for p in range(10, 100, 10)
                }
                if "router_score" in client_df.columns
                and client_df.get_column("router_score").drop_nulls().len() > 0
                and client_df.get_column("router_score").dtype.is_numeric()
                else None
            ),
            "router_decisions": (
                dict(
                    zip(
                        client_df.get_column("router_score").drop_nulls().value_counts().get_column("router_score").to_list(),
                        client_df.get_column("router_score").drop_nulls().value_counts().get_column("count").to_list(),
                    )
                )
                if "router_score" in client_df.columns
                and client_df.get_column("router_score").drop_nulls().len() > 0
                and not client_df.get_column("router_score").dtype.is_numeric()
                else None
            )
        }
    }


def print_table(client_df: pl.DataFrame, server_df: pl.DataFrame, subset: str, gpu_summary: dict | None = None, router_decisions: dict | None = None, output_dir: Path | None = None):
    console = Console(record=True)
    req_to_decision = router_decisions.get("req_to_decision") if router_decisions else None
    metrics = overall_analysis(server_df, client_df, subset, req_to_decision=req_to_decision)

    # ── Colour helpers ──
    def _fmt_ms(val: float) -> str:
        if val == 0:
            return "[dim]0.000 ms[/dim]"
        if val < 10:
            return f"[green]{val:.3f} ms[/green]"
        if val < 50:
            return f"[yellow]{val:.3f} ms[/yellow]"
        return f"[red]{val:.3f} ms[/red]"

    def _fmt_std(val: float) -> str:
        return f"[dim]±{val:.3f}[/dim]"

    # ════════════════════════════════════════════
    #  Table 1: Latency Breakdown
    # ════════════════════════════════════════════
    lat = Table(
        title="[bold cyan]⏱  Latency Breakdown[/bold cyan]",
        show_header=True,
        header_style="bold",
        border_style="bright_black",
        padding=(0, 1),
    )
    lat.add_column("Metric", style="white", min_width=24)
    lat.add_column("Edge-Only", justify="right", min_width=14)
    lat.add_column("±", justify="right", min_width=10)
    lat.add_column("SpecEdge", justify="right", min_width=14)
    lat.add_column("±", justify="right", min_width=10)

    def _lat_row(label: str, eo_vals: tuple, se_vals: tuple):
        lat.add_row(
            label,
            _fmt_ms(eo_vals[0]), _fmt_std(eo_vals[1]),
            _fmt_ms(se_vals[0]), _fmt_std(se_vals[1]),
        )

    _lat_row("Router time (block)",  metrics["edge_only"]["router_time"],      metrics["spec_edge"]["router_time"])
    _lat_row("Router time (pure)",   metrics["edge_only"]["router_pure_time"], metrics["spec_edge"]["router_pure_time"])
    _lat_row("Prefill time",         metrics["edge_only"]["prefill_time"],     metrics["spec_edge"]["prefill_time"])
    lat.add_section()

    # TTFT — Edge-Only has one, SpecEdge has Draft + Overall
    lat.add_row(
        "TTFT",
        _fmt_ms(metrics["edge_only"]["ttft"][0]), _fmt_std(metrics["edge_only"]["ttft"][1]),
        "[dim]—[/dim]", "",
    )
    lat.add_row(
        "Overall TTFT (max)",
        _fmt_ms(metrics["edge_only"]["overall_ttft"][0]), _fmt_std(metrics["edge_only"]["overall_ttft"][1]),
        _fmt_ms(metrics["spec_edge"]["overall_ttft"][0]), _fmt_std(metrics["spec_edge"]["overall_ttft"][1]),
    )
    lat.add_row(
        "Overall TTFT (serial)",
        _fmt_ms(metrics["edge_only"]["overall_ttft_serial"][0]), _fmt_std(metrics["edge_only"]["overall_ttft_serial"][1]),
        _fmt_ms(metrics["spec_edge"]["overall_ttft_serial"][0]), _fmt_std(metrics["spec_edge"]["overall_ttft_serial"][1]),
    )
    lat.add_row(
        "Draft TTFT",
        "[dim]—[/dim]", "",
        _fmt_ms(metrics["spec_edge"]["draft_ttft"][0]), _fmt_std(metrics["spec_edge"]["draft_ttft"][1]),
    )
    lat.add_section()

    # SpecEdge-only detailed rows (no Edge-Only equivalent)
    lat.add_row("[bold]SpecEdge Detail[/bold]", "", "", "", "")
    for label, key in [
        ("Draft (non-prefill)",       ("draft", "end_to_end", "non-prefill")),
        ("Draft (proactive)",         ("draft", "end_to_end", "proactive")),
    ]:
        v = metrics[key[0]][key[1]][key[2]]
        lat.add_row(label, "[dim]—[/dim]", "", _fmt_ms(v[0]), _fmt_std(v[1]))

    lat.add_section()
    for label, key in [
        ("Target server (prefill)",     ("target", "server", "prefill")),
        ("Target server (non-prefill)", ("target", "server", "non-prefill")),
    ]:
        v = metrics[key[0]][key[1]][key[2]]
        lat.add_row(label, "[dim]—[/dim]", "", _fmt_ms(v[0]), _fmt_std(v[1]))

    lat.add_section()
    for label, key in [
        ("Target e2e (prefill)",     ("target", "end_to_end", "prefill")),
        ("Target e2e (non-prefill)", ("target", "end_to_end", "non-prefill")),
        ("Target e2e (proactive)",   ("target", "end_to_end", "proactive")),
    ]:
        v = metrics[key[0]][key[1]][key[2]]
        lat.add_row(label, "[dim]—[/dim]", "", _fmt_ms(v[0]), _fmt_std(v[1]))

    lat.add_section()

    # Overall latencies (combined across routing modes)
    _z = (0.0, 0.0)
    lat.add_row("[bold]Overall[/bold]", "", "", "", "")
    _lat_row(
        "Overall (prefill)",
        metrics["edge_only"]["overall_ttft"],
        metrics["spec_edge"]["overall_prefill"],
    )
    _lat_row(
        "Overall (non-prefill)",
        metrics["edge_only"]["itl"],
        metrics["spec_edge"]["overall_non_prefill"],
    )
    _lat_row(
        "Overall (proactive)",
        _z,
        metrics["spec_edge"]["overall_proactive"],
    )

    console.print(lat)
    console.print()

    # ════════════════════════════════════════════
    #  Table 2: Combined Performance Metrics
    # ════════════════════════════════════════════
    perf = Table(
        title="[bold cyan]📊  Combined Performance[/bold cyan]",
        show_header=True,
        header_style="bold",
        border_style="bright_black",
        padding=(0, 1),
    )
    perf.add_column("Metric", style="white", min_width=24)
    perf.add_column("Value", justify="right", min_width=18)
    perf.add_column("Detail", justify="right", min_width=18)

    # Combined overall
    perf.add_row("[bold]Overall Latency[/bold]", "", "")
    perf.add_row("  Prefill",      _fmt_ms(metrics["overall"]["prefill"][0]),      _fmt_std(metrics["overall"]["prefill"][1]))
    perf.add_row("  Non-prefill",  _fmt_ms(metrics["overall"]["non-prefill"][0]),  _fmt_std(metrics["overall"]["non-prefill"][1]))
    perf.add_row("  Proactive",    _fmt_ms(metrics["overall"]["proactive"][0]),    _fmt_std(metrics["overall"]["proactive"][1]))
    perf.add_section()

    # Routing
    eo_req = metrics["routing"]["edge_only_requests"]
    se_req = metrics["routing"]["spec_edge_requests"]
    total  = metrics["routing"]["total_requests"]
    perf.add_row("[bold]Routing[/bold]", "", "")
    perf.add_row("  Edge-only requests",  f"[cyan]{eo_req}[/cyan]",  f"[dim]{eo_req/total*100:.1f}%[/dim]" if total > 0 else "")
    perf.add_row("  Spec-edge requests",  f"[cyan]{se_req}[/cyan]",  f"[dim]{se_req/total*100:.1f}%[/dim]" if total > 0 else "")
    perf.add_row("  Total requests",      f"[bold]{total}[/bold]",   "")
    if metrics["routing"].get("router_percentiles"):
        perf.add_row("  [dim]Router Thresholds:[/dim]", "", "")
        for p, val in metrics["routing"]["router_percentiles"].items():
            if val is not None:
                perf.add_row(f"    [dim]{p} route to edge[/dim]", f"[dim]{val:.4f}[/dim]", "")
    if metrics["routing"].get("router_decisions"):
        total_dec = sum(metrics["routing"]["router_decisions"].values())
        perf.add_row("  [dim]Router Decisions:[/dim]", "", "")
        for dec, n in sorted(metrics["routing"]["router_decisions"].items(), key=lambda x: -x[1]):
            share = n / total_dec * 100 if total_dec else 0.0
            perf.add_row(f"    [dim]{dec}[/dim]", f"[cyan]{n}[/cyan]", f"[dim]{share:.1f}%[/dim]")
    perf.add_section()

    # Quality
    itl = metrics["latency"]["value"]
    perf.add_row("[bold]Quality[/bold]", "", "")
    perf.add_row("  Inter-token latency", _fmt_ms(itl).replace(" ms", " ms/tok"), "")
    perf.add_row(
        "  Accept tokens",
        f"[cyan]{metrics['tokens']['accepted'][0]:.2f}[/cyan]",
        _fmt_std(metrics["tokens"]["accepted"][1]),
    )
    perf.add_row("  Proactive ratio", f"{metrics['proactive']['ratio'] * 100:.3f} %", "")
    perf.add_section()

    # Throughput & Cost
    total_cost = metrics["cost"]["server"] + metrics["cost"]["edge"]
    total_gen = metrics["tokens"]["generated"]
    dpm = total_cost / total_gen * 1_000_000 if total_gen > 0 else 0.0

    perf.add_row("[bold]Throughput & Cost[/bold]", "", "")
    perf.add_row("  Generated tokens",    f"[bold cyan]{total_gen:,}[/bold cyan]", "")
    perf.add_row("  Server running time", f"{metrics['running_time']['server']:.3f} s", "")
    perf.add_row("  Edge running time",   f"{metrics['running_time']['edge'] / 1000:.3f} s", "")
    perf.add_row("  Throughput",          f"[bold green]{metrics['throughput']['value']:.3f} tokens/s[/bold green]", "")

    # Per-decision prefill / decode throughput breakdown
    tbd = metrics["throughput_by_decision"]
    for label, key in [
        ("edge-only",          "edge"),
        ("edge-only thinking", "edge_thinking"),
        ("specedge",           "specedge"),
    ]:
        d = tbd[key]
        if d["prefill_tokens"] == 0 and d["decode_tokens"] == 0:
            continue
        perf.add_row(
            f"  Prefill thpt ({label})",
            f"[green]{d['prefill']:.3f} tokens/s[/green]",
            f"[dim]{d['prefill_tokens']:,} tok / {d['prefill_time_s']:.3f} s[/dim]",
        )
        perf.add_row(
            f"  Decode thpt ({label})",
            f"[green]{d['decode']:.3f} tokens/s[/green]",
            f"[dim]{d['decode_tokens']:,} tok / {d['decode_time_s']:.3f} s[/dim]",
        )
    perf.add_row("  Prefill throughput",  f"[bold green]{metrics['prefill_throughput']['value']:.3f} tokens/s[/bold green]", "[dim]overall[/dim]")
    perf.add_row("  Decode throughput",   f"[bold green]{metrics['decode_throughput']['value']:.3f} tokens/s[/bold green]", "[dim]overall[/dim]")
    perf.add_row("  Server cost",         f"${metrics['cost']['server']:.3f}", "")
    perf.add_row("  Edge cost",           f"${metrics['cost']['edge']:.3f}", "")
    perf.add_row("  $/1M tokens",         f"[bold yellow]${dpm:.3f}[/bold yellow]", "")
    perf.add_row("  Cost efficiency",     f"[bold green]{metrics['cost_efficiency']:.3f} 1k tok/$[/bold green]", "")

    console.print(perf)
    console.print()

    # ════════════════════════════════════════════
    #  Table 3: GPU Hardware (side-by-side)
    # ════════════════════════════════════════════
    if gpu_summary:
        # Determine which GPU roles are present
        roles = []
        for key, label in [("server", "Server"), ("client", "Client"), ("client_host", "Client Host")]:
            if gpu_summary.get(key):
                roles.append((key, label))

        if roles:
            gpu = Table(
                title="[bold cyan]🖥  GPU Hardware[/bold cyan]",
                show_header=True,
                header_style="bold",
                border_style="bright_black",
                padding=(0, 1),
            )
            gpu.add_column("Metric", style="white", min_width=20)
            for _, label in roles:
                gpu.add_column(label, justify="right", min_width=18)

            def _gpu_row(label: str, extractor):
                vals = []
                for key, _ in roles:
                    s = gpu_summary[key]
                    vals.append(extractor(s) if s else "[dim]—[/dim]")
                gpu.add_row(label, *vals)

            _gpu_row("GPU",             lambda s: s.get("gpu_name", "N/A"))
            gpu.add_section()
            _gpu_row("Power mean (W)",  lambda s: f"{s['power_w']['mean']:.1f}")
            _gpu_row("Power range (W)", lambda s: f"[dim]{s['power_w']['min']:.1f} – {s['power_w']['max']:.1f}[/dim]")

            gpu.add_section()
            _gpu_row("Energy (J)",      lambda s: f"{s['energy']['integrated_j']:.1f}")
            _gpu_row("Energy HW (J)",   lambda s: f"{s['energy']['hw_counter_j']:.1f}" if "hw_counter_j" in s["energy"] else "[dim]—[/dim]")
            gpu.add_section()
            _gpu_row("Memory mean (MB)", lambda s: f"{s['mem_used_mb']['mean']:.0f}")
            _gpu_row("Memory range (MB)", lambda s: f"[dim]{s['mem_used_mb']['min']:.0f} – {s['mem_used_mb']['max']:.0f}[/dim]")
            gpu.add_section()
            _gpu_row("Temp mean (°C)",  lambda s: f"{s['temp_c']['mean']:.0f}")
            _gpu_row("Temp range (°C)", lambda s: f"[dim]{s['temp_c']['min']} – {s['temp_c']['max']}[/dim]")

            console.print(gpu)

    # ════════════════════════════════════════════
    #  Table 4: Router Decisions
    # ════════════════════════════════════════════
    if router_decisions:
        total = router_decisions["total"]
        counts = router_decisions["counts"]
        other = router_decisions["other"]

        rd = Table(
            title="[bold cyan]🧭 Router Decisions[/bold cyan]",
            show_header=True,
            header_style="bold",
            border_style="bright_black",
            padding=(0, 1),
        )
        rd.add_column("Decision", style="white", min_width=20)
        rd.add_column("Count", justify="right", min_width=8)
        rd.add_column("Share", justify="right", min_width=10)

        def _pct(n: int) -> str:
            return f"{(100.0 * n / total):.1f}%" if total else "—"

        rd.add_row("edge_thinking",   str(counts["edge_thinking"]), _pct(counts["edge_thinking"]))
        rd.add_row("edge",            str(counts["edge"]),          _pct(counts["edge"]))
        rd.add_row("specedge",        str(counts["specedge"]),      _pct(counts["specedge"]))
        for label, n in sorted(other.items()):
            rd.add_row(f"[dim]{label}[/dim]", str(n), _pct(n))
        rd.add_section()
        rd.add_row("[bold]total[/bold]", f"[bold]{total}[/bold]", "")

        console.print(rd)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "results_table.txt").write_text(console.export_text())


def plain_text_print(client_df: pl.DataFrame, server_df: pl.DataFrame, subset: str, output_dir: Path | None = None, router_decisions: dict | None = None):
    """
    Print the metrics in a plain text format.
    Some metrics are not printed in plain text format due to simplification.
    """
    req_to_decision = router_decisions.get("req_to_decision") if router_decisions else None
    metrics = overall_analysis(server_df, client_df, subset, req_to_decision=req_to_decision)

    values = [
        # Client Draft Latency (ms)
        f"{metrics['draft']['end_to_end']['prefill'][0]:.3f}",  # prefill_mean
        f"{metrics['draft']['end_to_end']['prefill'][1]:.3f}",  # prefill_std
        f"{metrics['draft']['end_to_end']['non-prefill'][0]:.3f}",  # non-prefill_mean
        f"{metrics['draft']['end_to_end']['non-prefill'][1]:.3f}",  # non-prefill_std
        f"{metrics['draft']['end_to_end']['proactive'][0]:.3f}",  # proactive_mean
        f"{metrics['draft']['end_to_end']['proactive'][1]:.3f}",  # proactive_std
        # Client Target Latency (ms)
        f"{metrics['target']['end_to_end']['prefill'][0]:.3f}",  # prefill_mean
        f"{metrics['target']['end_to_end']['prefill'][1]:.3f}",  # prefill_std
        f"{metrics['target']['end_to_end']['non-prefill'][0]:.3f}",  # non-prefill_mean
        f"{metrics['target']['end_to_end']['non-prefill'][1]:.3f}",  # non-prefill_std
        f"{metrics['target']['end_to_end']['proactive'][0]:.3f}",  # proactive_mean
        f"{metrics['target']['end_to_end']['proactive'][1]:.3f}",  # proactive_std
        # Server Target Latency (ms)
        f"{metrics['target']['server']['prefill'][0]:.3f}",  # prefill_mean
        f"{metrics['target']['server']['prefill'][1]:.3f}",  # prefill_std
        f"{metrics['target']['server']['non-prefill'][0]:.3f}",  # non-prefill_mean
        f"{metrics['target']['server']['non-prefill'][1]:.3f}",  # non-prefill_std
        # Client Overall Latency (ms)
        f"{metrics['overall']['prefill'][0]:.3f}",  # prefill_mean
        f"{metrics['overall']['prefill'][1]:.3f}",  # prefill_std
        f"{metrics['overall']['non-prefill'][0]:.3f}",  # non-prefill_mean
        f"{metrics['overall']['non-prefill'][1]:.3f}",  # non-prefill_std
        f"{metrics['overall']['proactive'][0]:.3f}",  # proactive_mean
        f"{metrics['overall']['proactive'][1]:.3f}",  # proactive_std
        # Proactive Ratio (%)
        f"{metrics['proactive']['ratio'] * 100:.3f}",
        # Accepted Tokens per step (tokens): mean, std
        f"{metrics['tokens']['accepted'][0]:.2f}",  # mean
        f"{metrics['tokens']['accepted'][1]:.2f}",  # std
        # Client Inter-token Latency (non-prefill) (ms/tok)
        f"{metrics['latency']['value']:.3f}",
        # Server Total Running Time (s)
        f"{metrics['running_time']['server']:.3f}",
        # Server Total Cost (Numeric Value)
        f"{metrics['cost']['server']:.3f}",
        # Client Total Processing Time (s)
        f"{metrics['running_time']['edge'] / 1_000:.3f}",
        # Client Total Cost (Numeric Value)
        f"{metrics['cost']['edge']:.3f}",
        # Total Accepted Tokens (tokens)
        f"{metrics['tokens']['generated']}",
    ]

    # Calculate Overall Cost per 1M Accepted Tokens and append
    total_cost_val = metrics["cost"]["server"] + metrics["cost"]["edge"]
    total_generated_tokens_val = metrics["tokens"]["generated"]
    cost_per_1m_tokens_val = (
        (total_cost_val / total_generated_tokens_val * 1000000)
        if total_generated_tokens_val > 0
        else 0.0
    )
    values.append(f"{cost_per_1m_tokens_val:.3f}")
    # Prefill throughput (tokens/s) — overall
    values.append(f"{metrics['prefill_throughput']['value']:.3f}")
    # Decode throughput (tokens/s) — overall
    values.append(f"{metrics['decode_throughput']['value']:.3f}")
    # Per-decision prefill / decode throughput (tokens/s):
    # edge_prefill, edge_decode, edge_thinking_prefill, edge_thinking_decode,
    # specedge_prefill, specedge_decode
    for key in ("edge", "edge_thinking", "specedge"):
        d = metrics["throughput_by_decision"][key]
        values.append(f"{d['prefill']:.3f}")
        values.append(f"{d['decode']:.3f}")

    line = "\t".join(values)
    print(line)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "results_plain.txt").write_text(line + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--data", help="Path to the data folder")
    parser.add_argument(
        "-s",
        "--subset",
        type=str,
        choices=[
            "multi_turn",
            "translation",
            "summarization",
            "question_answering",
            "mathematical_reasoning",
            "retrieval",
            "overall",
        ],
        default="overall",
    )
    parser.add_argument("--plain", action="store_true", help="Use plain text data")
    parser.add_argument("--gpu", default="A100_80", type=str, choices=["A100_80", "A100_40"])
    args = parser.parse_args()
    
    if args.gpu == "A100_80":
        print("Using A100_80 GPU")
        GPU_COST = A100_80_GPU_COST
    elif args.gpu == "A100_40":
        print("Using A100_40 GPU")
        GPU_COST = A100_GPU_COST
    else:
        raise ValueError("Invalid GPU option")

    data_folder_path = Path(args.data)
    subset = args.subset

    if not data_folder_path.is_dir():
        raise ValueError(f"Data path '{data_folder_path}' is not a valid directory")

    client_df, server_df = load_data(data_folder_path)
    gpu_summary = load_gpu_summary(data_folder_path)
    router_decisions = load_router_decisions(data_folder_path)

    if args.plain:
        plain_text_print(client_df, server_df, subset, output_dir=data_folder_path, router_decisions=router_decisions)
    else:
        print_table(client_df, server_df, subset, gpu_summary=gpu_summary, router_decisions=router_decisions, output_dir=data_folder_path)
