import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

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


def load_data(data_folder_path: Path):
    # Find all client files and the server file
    client_files = list(data_folder_path.glob("client_*.jsonl"))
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

    # Separate step-level metrics from request summaries
    step_data = [r for r in client_raw_data if r.get("type") != "request_summary"]
    summary_data = [r for r in client_raw_data if r.get("type") == "request_summary"]

    if not step_data:
        print("Error: No step-level data found in client files.")
        sys.exit(1)

    client_df = pl.json_normalize(step_data)
    server_df = pl.json_normalize(server_raw_data)

    return client_df, server_df, summary_data


def overall_analysis(server_df: pl.DataFrame, client_df: pl.DataFrame, subset: str):
    server_start_time = datetime.fromisoformat(
        server_df.select(pl.first("timestamp")).item()
    )
    server_end_time = datetime.fromisoformat(
        server_df.select(pl.last("timestamp")).item()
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

    return {
        "draft": {
            "end_to_end": {
                "non-prefill": (
                    client_df.filter(pl.col("step_idx") != 0)
                    .select("draft.end_to_end")
                    .mean()
                    .item(),
                    client_df.filter(pl.col("step_idx") != 0)
                    .select("draft.end_to_end")
                    .std()
                    .item(),
                ),
                "prefill": (
                    client_df.filter(pl.col("step_idx") == 0)
                    .select("draft.end_to_end")
                    .mean()
                    .item(),
                    client_df.filter(pl.col("step_idx") == 0)
                    .select("draft.end_to_end")
                    .std()
                    .item(),
                ),
                "proactive": (
                    client_df.filter(
                        pl.col("target.prev_proactive") & pl.col("step_idx") != 0
                    )
                    .select("draft.end_to_end")
                    .mean()
                    .item()
                    or 0,
                    client_df.filter(
                        pl.col("target.prev_proactive") & pl.col("step_idx") != 0
                    )
                    .select("draft.end_to_end")
                    .std()
                    .item()
                    or 0,
                ),
            }
        },
        "target": {
            "end_to_end": {
                "non-prefill": (
                    client_df.filter(pl.col("target.prefill") == 0)
                    .select("target.end_to_end")
                    .mean()
                    .item(),
                    client_df.filter(pl.col("target.prefill") == 0)
                    .select("target.end_to_end")
                    .std()
                    .item(),
                ),
                "prefill": (
                    client_df.filter(pl.col("target.prefill") != 0)
                    .select("target.end_to_end")
                    .mean()
                    .item(),
                    client_df.filter(pl.col("target.prefill") != 0)
                    .select("target.end_to_end")
                    .std()
                    .item(),
                ),
                "proactive": (
                    client_df.filter(
                        pl.col("target.prev_proactive")
                        & (pl.col("target.prefill") == 0)
                    )
                    .select("target.end_to_end")
                    .mean()
                    .item()
                    or 0,
                    client_df.filter(
                        pl.col("target.prev_proactive")
                        & (pl.col("target.prefill") == 0)
                    )
                    .select("target.end_to_end")
                    .std()
                    .item()
                    or 0,
                ),
            },
            "server": {
                "non-prefill": (
                    server_df.filter(pl.col("target.prefill") == 0)
                    .select("target.server_end_to_end_t")
                    .mean()
                    .item(),
                    server_df.filter(pl.col("target.prefill") == 0)
                    .select("target.server_end_to_end_t")
                    .std()
                    .item(),
                ),
                "prefill": (
                    server_df.filter(pl.col("target.prefill") != 0)
                    .select("target.server_end_to_end_t")
                    .mean()
                    .item(),
                    server_df.filter(pl.col("target.prefill") != 0)
                    .select("target.server_end_to_end_t")
                    .std()
                    .item(),
                ),
            },
        },
        "overall": {
            "non-prefill": (
                client_df.filter(pl.col("target.prefill") == 0)
                .select(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
                .mean()
                .item(),
                client_df.filter(pl.col("target.prefill") == 0)
                .select(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
                .std()
                .item(),
            ),
            "prefill": (
                client_df.filter(pl.col("target.prefill") != 0)
                .select(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
                .mean()
                .item(),
                client_df.filter(pl.col("target.prefill") != 0)
                .select(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
                .std()
                .item(),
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
        "proactive": {
            "ratio": client_df.filter(pl.col("target.prev_proactive"))
            .select("target.proactive")
            .count()
            .item()
            / client_df.select("target.prev_proactive").count().item(),
            "depth_reduction_ratio": client_df.filter(
                pl.col("target.proactive_depth_reduction") > 0
            )
            .select("target.proactive_depth_reduction")
            .count()
            .item()
            / client_df.select("target.proactive_depth_reduction").count().item()
            if "target.proactive_depth_reduction" in client_df.columns
            else 0.0,
        },
        "phase": {
            "edge_only_ratio": client_df.filter(
                pl.col("target.phase") == "A"
            ).select("target.phase").count().item()
            / client_df.select("target.phase").count().item()
            if "target.phase" in client_df.columns
            else 0.0,
        },
        "tokens": {
            "generated": client_df.select("num_accepted_tokens").sum().item(),
            "accepted": (
                client_df.select("num_accepted_tokens").mean().item(),
                client_df.select("num_accepted_tokens").std().item(),
            ),
        },
        "latency": {
            "value": client_df.filter(
                (pl.col("step_idx") != 0) & (pl.col("target.prefill") == 0)
            )
            .select(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
            .sum()
            .item()
            / client_df.filter(
                (pl.col("step_idx") != 0) & (pl.col("target.prefill") == 0)
            )
            .select(pl.col("num_accepted_tokens"))
            .sum()
            .item(),
        },
        "running_time": {
            "edge": client_df.select(
                pl.col("draft.end_to_end") + pl.col("target.end_to_end")
            )
            .sum()
            .item(),
            "server": server_time.total_seconds(),
        },
        "cost": {
            "server": GPU_COST * server_time.total_seconds(),
            "edge": RTX4090_GPU_COST
            * client_df.select(pl.col("draft.end_to_end") + pl.col("target.end_to_end"))
            .sum()
            .item()
            / 1000,
        },
        "throughput": {
            "value": client_df.select("num_accepted_tokens").sum().item()
            / server_time.total_seconds()
        },
        "cost_efficiency": (
            client_df.select("num_accepted_tokens").sum().item()
            / (
                GPU_COST * server_time.total_seconds()
                + RTX4090_GPU_COST
                * client_df.select(
                    pl.col("draft.end_to_end") + pl.col("target.end_to_end")
                )
                .sum()
                .item()
                / 1_000  # Convert to seconds
            )
            / 1_000  # Convert to 1k tokens
        ),
    }


def print_table(client_df: pl.DataFrame, server_df: pl.DataFrame, subset: str):
    console = Console()

    overall_table = Table(title="Overall")

    overall_table.add_column("Metric", justify="left")
    overall_table.add_column("Value", justify="right", min_width=20)
    overall_table.add_column("Std", justify="right", min_width=20)

    metrics = overall_analysis(server_df, client_df, subset)

    overall_table.add_row(
        "Draft (prefill)",
        f"{metrics['draft']['end_to_end']['prefill'][0]:.3f} ms",
        f"{metrics['draft']['end_to_end']['prefill'][1]:.3f}ms",
    )
    overall_table.add_row(
        "Draft (non-prefill)",
        f"{metrics['draft']['end_to_end']['non-prefill'][0]:.3f} ms",
        f"{metrics['draft']['end_to_end']['non-prefill'][1]:.3f}ms",
    )
    overall_table.add_row(
        "Draft (proactive)",
        f"{metrics['draft']['end_to_end']['proactive'][0]:.3f} ms",
        f"{metrics['draft']['end_to_end']['proactive'][1]:.3f}ms",
    )
    overall_table.add_section()
    overall_table.add_row(
        "Target (prefill)",
        f"{metrics['target']['end_to_end']['prefill'][0]:.3f} ms",
        f"{metrics['target']['end_to_end']['prefill'][1]:.3f}ms",
    )
    overall_table.add_row(
        "Target (non-prefill)",
        f"{metrics['target']['end_to_end']['non-prefill'][0]:.3f} ms",
        f"{metrics['target']['end_to_end']['non-prefill'][1]:.3f}ms",
    )
    overall_table.add_row(
        "Target (proactive)",
        f"{metrics['target']['end_to_end']['proactive'][0]:.3f} ms",
        f"{metrics['target']['end_to_end']['proactive'][1]:.3f}ms",
    )

    overall_table.add_section()
    overall_table.add_row(
        "Target (server, prefill)",
        f"{metrics['target']['server']['prefill'][0]:.3f} ms",
        f"{metrics['target']['server']['prefill'][1]:.3f}ms",
    )
    overall_table.add_row(
        "Target (server, non-prefill)",
        f"{metrics['target']['server']['non-prefill'][0]:.3f} ms",
        f"{metrics['target']['server']['non-prefill'][1]:.3f}ms",
    )

    overall_table.add_section()
    overall_table.add_row(
        "Overall (prefill)",
        f"{metrics['overall']['prefill'][0]:.3f} ms",
        f"{metrics['overall']['prefill'][1]:.3f}ms",
    )
    overall_table.add_row(
        "Overall (non-prefill)",
        f"{metrics['overall']['non-prefill'][0]:.3f} ms",
        f"{metrics['overall']['non-prefill'][1]:.3f}ms",
    )
    overall_table.add_row(
        "Overall (proactive)",
        f"{metrics['overall']['proactive'][0]:.3f} ms",
        f"{metrics['overall']['proactive'][1]:.3f}ms",
    )
    overall_table.add_section()
    overall_table.add_row(
        "Proactive Ratio",
        f"{metrics['proactive']['ratio'] * 100:.3f} %",
    )
    overall_table.add_row(
        "Accept Tokens",
        f"{metrics['tokens']['accepted'][0]:.2f}",
        f"{metrics['tokens']['accepted'][1]:.2f}",
    )
    overall_table.add_row(
        "Depth Reduction Ratio",
        f"{metrics['proactive']['depth_reduction_ratio'] * 100:.3f} %",
    )
    if metrics['phase']['edge_only_ratio'] > 0:
        overall_table.add_row(
            "Edge-Only Phase Ratio",
            f"{metrics['phase']['edge_only_ratio'] * 100:.3f} %",
        )
    overall_table.add_section()
    overall_table.add_row(
        "Inter token latency",
        f"{metrics['latency']['value']:.3f} ms/tok",
    )
    overall_table.add_section()
    overall_table.add_row(
        "Server Running Time",
        f"{metrics['running_time']['server']:.3f} s",
    )
    overall_table.add_row(
        "Server cost",
        f"${metrics['cost']['server']:.3f}",
    )
    overall_table.add_row(
        "Edge Running Time",
        f"{metrics['running_time']['edge'] / 1000:.3f} s",
    )
    overall_table.add_row(
        "Edge cost",
        f"${metrics['cost']['edge']:.3f}",
    )
    overall_table.add_row(
        "Generated tokens",
        f"{metrics['tokens']['generated']}",
    )
    # Calculate total cost and total generated tokens for the row
    total_cost = metrics["cost"]["server"] + metrics["cost"]["edge"]
    total_generated_tokens = metrics["tokens"]["generated"]
    dollars_per_1m_token = total_cost / total_generated_tokens * 1_000_000
    overall_table.add_row(
        "Dollars per 1M token",
        f"${dollars_per_1m_token:.3f}",
    )
    overall_table.add_row(
        "Throughput",
        f"{metrics['throughput']['value']:.3f} tokens/s",
    )
    overall_table.add_row(
        "Cost Efficiency",
        f"{metrics['cost_efficiency']:.3f} 1k tokens/$",
    )

    console.print(overall_table)


def plain_text_print(client_df: pl.DataFrame, server_df: pl.DataFrame, subset: str):
    """
    Print the metrics in a plain text format.
    Some metrics are not printed in plain text format due to simplification.
    """
    metrics = overall_analysis(server_df, client_df, subset)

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

    print("\t".join(values))


def print_accuracy(summary_data: list, console=None):
    """Print accuracy metrics from request summary data."""
    if console is None:
        console = Console()

    # Filter entries that have accuracy scores
    scored = [s for s in summary_data if "accuracy" in s]
    if not scored:
        return

    correct = sum(1 for s in scored if s["accuracy"]["correct"])
    total = len(scored)
    acc = correct / total * 100 if total > 0 else 0.0
    bench_type = scored[0]["accuracy"].get("type", "unknown")

    # Count edge-only vs specedge phases
    edge_only = sum(1 for s in summary_data if s.get("switched_to_edge", False))

    table = Table(title="Accuracy")
    table.add_column("Metric", justify="left")
    table.add_column("Value", justify="right", min_width=20)

    table.add_row("Benchmark", bench_type)
    table.add_row("Accuracy", f"{acc:.1f}% ({correct}/{total})")
    table.add_row("Edge-Only Requests", f"{edge_only}/{len(summary_data)}")

    console.print(table)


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

    client_df, server_df, summary_data = load_data(data_folder_path)

    if args.plain:
        plain_text_print(client_df, server_df, subset)
    else:
        print_table(client_df, server_df, subset)

    # Print accuracy metrics if benchmark data is present
    if summary_data:
        print_accuracy(summary_data, console=Console())
