import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def parse_timestamp(ts_str):
    """Parse ISO timestamp to seconds since epoch."""
    dt = datetime.fromisoformat(ts_str)
    return dt.timestamp()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_client_timeline(entries):
    """Build timeline bars from client JSONL entries.

    Each entry has a timestamp (end of cycle) and durations for each phase.
    We work backwards from the timestamp to reconstruct start/end times.
    """
    bars = []
    for entry in entries:
        if entry.get("step_idx", 0) == 0:
            continue  # skip prefill

        t_end = parse_timestamp(entry["timestamp"]) * 1000  # ms

        draft_e2e = entry["draft"]["end_to_end"]
        target_pre = entry["target"]["client_preprocess"]
        target_wait = entry["target"]["client_wait"]
        target_post = entry["target"]["client_postprocess"]

        # Work backwards from timestamp (end of cycle)
        post_end = t_end
        post_start = post_end - target_post
        wait_end = post_start
        wait_start = wait_end - target_wait
        pre_end = wait_start
        pre_start = pre_end - target_pre
        draft_end = pre_start
        draft_start = draft_end - draft_e2e

        client_idx = entry.get("client_idx", 0)

        bars.append({
            "client_idx": client_idx,
            "step_idx": entry["step_idx"],
            "draft_start": draft_start,
            "draft_end": draft_end,
            "pre_start": pre_start,
            "pre_end": pre_end,
            "wait_start": wait_start,
            "wait_end": wait_end,
            "post_start": post_start,
            "post_end": post_end,
            "did_proactive": entry["target"].get("proactive", False),
            "prev_proactive": entry["target"].get("prev_proactive", False),
            "accepted": entry.get("num_accepted_tokens", 0),
        })

    return bars


def build_server_timeline(entries):
    """Build timeline bars from server JSONL entries."""
    bars = []
    for entry in entries:
        if entry["target"]["prefill"] != 0:
            continue  # skip prefill

        t_end = parse_timestamp(entry["timestamp"]) * 1000  # ms
        server_e2e = entry["target"]["server_end_to_end_t"]

        bars.append({
            "start": t_end - server_e2e,
            "end": t_end,
            "duration": server_e2e,
        })

    return bars


def print_utilization(client_bars, server_bars):
    """Print time utilization breakdown for server and each client."""
    if not client_bars or not server_bars:
        return

    # Global time span
    t_start = min(
        min(b["draft_start"] for b in client_bars),
        min(b["start"] for b in server_bars),
    )
    t_end = max(
        max(b["post_end"] for b in client_bars),
        max(b["end"] for b in server_bars),
    )
    total_time = t_end - t_start

    # Server utilization
    server_busy = sum(b["duration"] for b in server_bars)
    server_idle = total_time - server_busy
    print(f"\n{'='*60}")
    print(f"  Total time span: {total_time:.1f} ms")
    print(f"{'='*60}")
    print(f"\n  Server")
    print(f"  {'Verify':<20} {server_busy:>8.1f} ms  ({server_busy/total_time*100:>5.1f}%)")
    print(f"  {'Idle':<20} {server_idle:>8.1f} ms  ({server_idle/total_time*100:>5.1f}%)")

    # Client utilization
    client_indices = sorted(set(b["client_idx"] for b in client_bars))
    for idx in client_indices:
        bars = [b for b in client_bars if b["client_idx"] == idx]

        # Estimate proactive draft duration:
        # avg normal draft - avg draft after proactive success
        normal_drafts = [b["draft_end"] - b["draft_start"] for b in bars if not b["prev_proactive"]]
        proactive_drafts = [b["draft_end"] - b["draft_start"] for b in bars if b["prev_proactive"]]
        avg_normal = sum(normal_drafts) / len(normal_drafts) if normal_drafts else 0
        avg_after = sum(proactive_drafts) / len(proactive_drafts) if proactive_drafts else 0
        est_proactive_dur = max(avg_normal - avg_after, 0) if proactive_drafts else 0

        draft_normal = sum(b["draft_end"] - b["draft_start"] for b in bars if not b["prev_proactive"])
        draft_after_proactive = sum(b["draft_end"] - b["draft_start"] for b in bars if b["prev_proactive"])
        preprocess = sum(b["pre_end"] - b["pre_start"] for b in bars)
        total_wait = sum(b["wait_end"] - b["wait_start"] for b in bars)
        # Proactive draft happens every cycle during wait
        proactive_in_wait = est_proactive_dur * len(bars)
        pure_wait = total_wait - proactive_in_wait
        postprocess = sum(b["post_end"] - b["post_start"] for b in bars)
        busy = draft_normal + draft_after_proactive + preprocess + total_wait + postprocess
        idle = total_time - busy

        proactive_success = sum(1 for b in bars if b["prev_proactive"])
        print(f"\n  Client {idx}  ({len(bars)} steps, proactive success: {proactive_success})")
        print(f"  {'Draft':<25} {draft_normal:>8.1f} ms  ({draft_normal/total_time*100:>5.1f}%)")
        print(f"  {'Draft (after proactive)':<25} {draft_after_proactive:>8.1f} ms  ({draft_after_proactive/total_time*100:>5.1f}%)")
        print(f"  {'Preprocess':<25} {preprocess:>8.1f} ms  ({preprocess/total_time*100:>5.1f}%)")
        print(f"  {'Proactive draft (wait)':<25} {proactive_in_wait:>8.1f} ms  ({proactive_in_wait/total_time*100:>5.1f}%)  [est. {est_proactive_dur:.1f}ms x {len(bars)}]")
        print(f"  {'Pure wait (RTT+Server)':<25} {pure_wait:>8.1f} ms  ({pure_wait/total_time*100:>5.1f}%)")
        print(f"  {'Postprocess':<25} {postprocess:>8.1f} ms  ({postprocess/total_time*100:>5.1f}%)")
        print(f"  {'Idle':<25} {idle:>8.1f} ms  ({idle/total_time*100:>5.1f}%)")

    print(f"\n{'='*60}\n")


def plot_timeline(client_bars, server_bars, num_steps=30):
    """Plot Gantt-chart style timeline of client draft/verify and server verify."""
    if not client_bars or not server_bars:
        print("No data to plot")
        return

    # Find global time origin
    t_origin = min(
        min(b["draft_start"] for b in client_bars),
        min(b["start"] for b in server_bars),
    )

    # Get unique client indices
    client_indices = sorted(set(b["client_idx"] for b in client_bars))

    # Limit number of steps per client for readability
    filtered_client_bars = []
    for idx in client_indices:
        bars_for_client = [b for b in client_bars if b["client_idx"] == idx]
        filtered_client_bars.extend(bars_for_client[:num_steps])
    client_bars = filtered_client_bars
    server_bars = server_bars[:num_steps * len(client_indices)]
    num_clients = len(client_indices)

    fig, ax = plt.subplots(figsize=(16, 2 + num_clients * 1.5))

    # Estimate proactive draft duration (happens every cycle during wait)
    for idx in client_indices:
        bars_idx = [b for b in client_bars if b["client_idx"] == idx]
        normal = [b["draft_end"] - b["draft_start"] for b in bars_idx if not b["prev_proactive"]]
        after = [b["draft_end"] - b["draft_start"] for b in bars_idx if b["prev_proactive"]]
        avg_n = sum(normal) / len(normal) if normal else 0
        avg_a = sum(after) / len(after) if after else 0
        est = max(avg_n - avg_a, 0) if after else 0
        for b in bars_idx:
            b["est_proactive_dur"] = est

    bar_height = 0.6
    colors = {
        "draft": "#4CAF50",        # green
        "draft_after_proactive": "#8BC34A",  # light green
        "preprocess": "#FF9800",   # orange
        "proactive_draft": "#AB47BC",  # purple
        "wait": "#BDBDBD",         # gray
        "postprocess": "#FF9800",  # orange
        "server": "#2196F3",       # blue
    }

    # Y positions: server at bottom, clients above
    y_server = 0
    y_clients = {idx: i + 1 for i, idx in enumerate(client_indices)}

    # Plot server bars
    for bar in server_bars:
        start = bar["start"] - t_origin
        duration = bar["end"] - bar["start"]
        ax.barh(y_server, duration, left=start, height=bar_height,
                color=colors["server"], edgecolor="white", linewidth=0.5)

    # Plot client bars
    for bar in client_bars:
        y = y_clients[bar["client_idx"]]

        # Draft
        draft_color = colors["draft_after_proactive"] if bar["prev_proactive"] else colors["draft"]
        ax.barh(y, bar["draft_end"] - bar["draft_start"],
                left=bar["draft_start"] - t_origin,
                height=bar_height, color=draft_color,
                edgecolor="white", linewidth=0.5)

        # Preprocess
        ax.barh(y, bar["pre_end"] - bar["pre_start"],
                left=bar["pre_start"] - t_origin,
                height=bar_height, color=colors["preprocess"],
                edgecolor="white", linewidth=0.5)

        # Wait: split into proactive draft + pure wait
        wait_start_rel = bar["wait_start"] - t_origin
        wait_dur = bar["wait_end"] - bar["wait_start"]
        proactive_dur = min(bar.get("est_proactive_dur", 0), wait_dur)

        if proactive_dur > 0:
            # Proactive draft at start of wait
            ax.barh(y, proactive_dur, left=wait_start_rel,
                    height=bar_height, color=colors["proactive_draft"],
                    edgecolor="white", linewidth=0.5)
            # Remaining pure wait
            ax.barh(y, wait_dur - proactive_dur,
                    left=wait_start_rel + proactive_dur,
                    height=bar_height, color=colors["wait"],
                    edgecolor="white", linewidth=0.5)
        else:
            ax.barh(y, wait_dur, left=wait_start_rel,
                    height=bar_height, color=colors["wait"],
                    edgecolor="white", linewidth=0.5)

        # Postprocess
        ax.barh(y, bar["post_end"] - bar["post_start"],
                left=bar["post_start"] - t_origin,
                height=bar_height, color=colors["postprocess"],
                edgecolor="white", linewidth=0.5)

    # Labels
    y_labels = ["Server Verify"]
    for idx in client_indices:
        y_labels.append(f"Client {idx}")

    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Time (ms)")
    ax.set_title("SpecEdge Execution Timeline")

    # Legend
    legend_patches = [
        mpatches.Patch(color=colors["draft"], label="Draft"),
        mpatches.Patch(color=colors["draft_after_proactive"], label="Draft (after proactive)"),
        mpatches.Patch(color=colors["proactive_draft"], label="Proactive draft (during wait)"),
        mpatches.Patch(color=colors["preprocess"], label="Pre/Post process"),
        mpatches.Patch(color=colors["wait"], label="Wait (RTT + Server)"),
        mpatches.Patch(color=colors["server"], label="Server Verify"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=8)

    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("timeline.png", dpi=150, bbox_inches="tight")
    print("Saved to timeline.png")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot SpecEdge execution timeline")
    parser.add_argument("-d", "--data", required=True, help="Path to result folder")
    parser.add_argument("-n", "--num-steps", type=int, default=30,
                        help="Number of steps to show (default: 30)")
    args = parser.parse_args()

    data_path = Path(args.data)

    # Load client data (all client_*.jsonl files)
    client_entries = []
    for f in sorted(data_path.glob("client_*.jsonl")):
        if "host" in f.name:
            continue
        client_entries.extend(load_jsonl(f))

    # Load server data
    server_entries = load_jsonl(data_path / "server.jsonl")

    if not client_entries:
        print(f"No client JSONL files found in {data_path}")
        exit(1)
    if not server_entries:
        print(f"No server data found in {data_path}/server.jsonl")
        exit(1)

    print(f"Loaded {len(client_entries)} client entries, {len(server_entries)} server entries")

    client_bars = build_client_timeline(client_entries)
    server_bars = build_server_timeline(server_entries)

    print_utilization(client_bars, server_bars)
    plot_timeline(client_bars, server_bars, num_steps=args.num_steps)
