#python timeline_autobatch.py -d demo/auto_batch_real -n 30  

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def parse_timestamp(ts_str):
    dt = datetime.fromisoformat(ts_str)
    return dt.timestamp()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_timeline(entries):
    bars = []
    for entry in entries:
        t_end = parse_timestamp(entry["timestamp"]) * 1000  # ms
        forward_t = entry["forward_t"]
        is_prefill = entry.get("prefill_cnt", 0) > 0

        bars.append({
            "client_idx": entry.get("client_idx", 0),
            "req_idx": entry["req_idx"],
            "step_idx": entry["step_idx"],
            "server_step_idx": entry["server_step_idx"],
            "start": t_end - forward_t,
            "end": t_end,
            "duration": forward_t,
            "prefill": is_prefill,
        })

    return bars


def print_utilization(bars):
    if not bars:
        return

    t_start = min(b["start"] for b in bars)
    t_end = max(b["end"] for b in bars)
    total_time = t_end - t_start

    non_prefill = [b for b in bars if not b["prefill"]]
    prefill = [b for b in bars if b["prefill"]]

    forward_total = sum(b["duration"] for b in non_prefill)
    prefill_total = sum(b["duration"] for b in prefill)
    idle = total_time - forward_total - prefill_total

    avg_forward = forward_total / len(non_prefill) if non_prefill else 0
    num_reqs = len(set(b["req_idx"] for b in bars))

    print(f"\n{'='*60}")
    print(f"  Total time span: {total_time:.1f} ms")
    print(f"  Requests: {num_reqs}, Steps: {len(bars)}")
    print(f"{'='*60}")
    print(f"\n  Server")
    print(f"  {'Prefill':<25} {prefill_total:>8.1f} ms  ({prefill_total/total_time*100:>5.1f}%)")
    print(f"  {'Forward (non-prefill)':<25} {forward_total:>8.1f} ms  ({forward_total/total_time*100:>5.1f}%)  [avg {avg_forward:.1f}ms]")
    print(f"  {'Idle':<25} {idle:>8.1f} ms  ({idle/total_time*100:>5.1f}%)")
    print(f"  {'Throughput':<25} {len(non_prefill) / total_time * 1000:>8.1f} tok/s")
    print(f"\n{'='*60}\n")


def plot_timeline(bars, num_steps=30):
    if not bars:
        print("No data to plot")
        return

    # Skip prefill
    non_prefill = [b for b in bars if not b["prefill"]]
    if not non_prefill:
        print("No non-prefill data to plot")
        return

    t_origin = min(b["start"] for b in non_prefill)

    # Limit steps
    non_prefill = non_prefill[:num_steps]

    fig, ax = plt.subplots(figsize=(16, 3))

    bar_height = 0.6
    colors = {
        "forward": "#2196F3",   # blue
        "idle": "#FFFFFF",      # white (gaps between bars)
    }

    # Single row: server forward
    for bar in non_prefill:
        start = bar["start"] - t_origin
        ax.barh(0, bar["duration"], left=start, height=bar_height,
                color=colors["forward"], edgecolor="white", linewidth=0.5)

    ax.set_yticks([0])
    ax.set_yticklabels(["Server (autoregressive)"])
    ax.set_xlabel("Time (ms)")
    ax.set_title("Auto Batch Execution Timeline")

    legend_patches = [
        mpatches.Patch(color=colors["forward"], label="Forward (1 token)"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=8)

    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("timeline_autobatch.png", dpi=150, bbox_inches="tight")
    print("Saved to timeline_autobatch.png")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot auto batch execution timeline")
    parser.add_argument("-d", "--data", required=True, help="Path to result folder")
    parser.add_argument("-n", "--num-steps", type=int, default=30,
                        help="Number of steps to show (default: 30)")
    args = parser.parse_args()

    data_path = Path(args.data)
    entries = load_jsonl(data_path / "auto.jsonl")

    if not entries:
        print(f"No data found in {data_path}/auto.jsonl")
        exit(1)

    print(f"Loaded {len(entries)} entries")

    bars = build_timeline(entries)
    print_utilization(bars)
    plot_timeline(bars, num_steps=args.num_steps)
