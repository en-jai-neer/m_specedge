# python timeline_server_only.py -d demo/server_only_1client_real -n 30  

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
        if entry.get("prefill", 0) == 1:
            continue

        t_end = parse_timestamp(entry["timestamp"]) * 1000  # ms
        draft_e2e = entry["draft"]["end_to_end"]
        target_e2e = entry["target"]["end_to_end"]

        target_end = t_end
        target_start = target_end - target_e2e
        draft_end = target_start
        draft_start = draft_end - draft_e2e

        bars.append({
            "client_idx": entry.get("client_idx", 0),
            "req_idx": entry["req_idx"],
            "step_idx": entry.get("iter_idx", 0),
            "draft_start": draft_start,
            "draft_end": draft_end,
            "target_start": target_start,
            "target_end": target_end,
            "draft_dur": draft_e2e,
            "target_dur": target_e2e,
            "accepted": entry.get("num_accepted_tokens", 0),
        })

    return bars


def print_utilization(bars):
    if not bars:
        return

    t_start = min(b["draft_start"] for b in bars)
    t_end = max(b["target_end"] for b in bars)
    total_time = t_end - t_start

    draft_total = sum(b["draft_dur"] for b in bars)
    verify_total = sum(b["target_dur"] for b in bars)
    busy = draft_total + verify_total
    idle = total_time - busy

    avg_draft = draft_total / len(bars)
    avg_verify = verify_total / len(bars)
    avg_accepted = sum(b["accepted"] for b in bars) / len(bars)
    total_tokens = sum(b["accepted"] for b in bars)

    client_indices = sorted(set(b["client_idx"] for b in bars))

    print(f"\n{'='*60}")
    print(f"  Total time span: {total_time:.1f} ms")
    print(f"  Steps: {len(bars)}, Clients: {len(client_indices)}")
    print(f"{'='*60}")
    print(f"\n  Server")
    print(f"  {'Draft':<25} {draft_total:>8.1f} ms  ({draft_total/total_time*100:>5.1f}%)  [avg {avg_draft:.1f}ms]")
    print(f"  {'Verify':<25} {verify_total:>8.1f} ms  ({verify_total/total_time*100:>5.1f}%)  [avg {avg_verify:.1f}ms]")
    print(f"  {'Idle':<25} {idle:>8.1f} ms  ({idle/total_time*100:>5.1f}%)")
    print(f"  {'Avg accepted tokens':<25} {avg_accepted:>8.2f}")
    print(f"  {'Throughput':<25} {total_tokens / total_time * 1000:>8.1f} tok/s")
    print(f"\n{'='*60}\n")


def plot_timeline(bars, num_steps=30):
    if not bars:
        print("No data to plot")
        return

    t_origin = min(b["draft_start"] for b in bars)

    client_indices = sorted(set(b["client_idx"] for b in bars))

    # Limit per client
    filtered = []
    for idx in client_indices:
        client_bars = [b for b in bars if b["client_idx"] == idx]
        filtered.extend(client_bars[:num_steps])
    bars = filtered

    num_clients = len(client_indices)
    fig, ax = plt.subplots(figsize=(16, 2 + num_clients * 1.0))

    bar_height = 0.6
    colors = {
        "draft": "#4CAF50",    # green
        "verify": "#2196F3",   # blue
    }

    y_positions = {idx: i for i, idx in enumerate(client_indices)}

    for bar in bars:
        y = y_positions[bar["client_idx"]]

        # Draft
        ax.barh(y, bar["draft_dur"],
                left=bar["draft_start"] - t_origin,
                height=bar_height, color=colors["draft"],
                edgecolor="white", linewidth=0.5)

        # Verify
        ax.barh(y, bar["target_dur"],
                left=bar["target_start"] - t_origin,
                height=bar_height, color=colors["verify"],
                edgecolor="white", linewidth=0.5)

    y_labels = []
    for idx in client_indices:
        y_labels.append(f"Server (client {idx})")

    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Time (ms)")
    ax.set_title("Server-Only Execution Timeline")

    legend_patches = [
        mpatches.Patch(color=colors["draft"], label="Draft"),
        mpatches.Patch(color=colors["verify"], label="Verify"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=8)

    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("timeline_server_only.png", dpi=150, bbox_inches="tight")
    print("Saved to timeline_server_only.png")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot server-only execution timeline")
    parser.add_argument("-d", "--data", required=True, help="Path to result folder")
    parser.add_argument("-n", "--num-steps", type=int, default=30,
                        help="Number of steps to show (default: 30)")
    args = parser.parse_args()

    data_path = Path(args.data)
    entries = load_jsonl(data_path / "server_only.jsonl")

    if not entries:
        print(f"No data found in {data_path}/server_only.jsonl")
        exit(1)

    print(f"Loaded {len(entries)} entries")

    bars = build_timeline(entries)
    print_utilization(bars)
    plot_timeline(bars, num_steps=args.num_steps)
