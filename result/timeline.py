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

        phase = entry["target"].get("phase", "B")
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
            "proactive_draft_dur": entry["target"].get("proactive_draft", 0),
            "server_e2e_ms": entry["target"].get("server_e2e_ms", 0),
            "phase": phase,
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

        # Proactive draft duration: use actual measurement if available,
        # otherwise estimate from draft time difference
        has_proactive_timing = any(b.get("proactive_draft_dur", 0) > 0 for b in bars)
        if has_proactive_timing:
            proactive_times = [b["proactive_draft_dur"] for b in bars if b.get("proactive_draft_dur", 0) > 0]
            est_proactive_dur = sum(proactive_times) / len(proactive_times) if proactive_times else 0
        else:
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


def plot_timeline(client_bars, server_bars, num_steps=30, start_ms=0):
    """Plot Gantt-chart style timeline of client draft/verify and server verify."""
    if not client_bars or not server_bars:
        print("No data to plot")
        return

    # Use client time as origin (server may be on different machine/timezone)
    t_origin = min(b["draft_start"] for b in client_bars)

    # Get unique client indices
    client_indices = sorted(set(b["client_idx"] for b in client_bars))

    # Filter by start_ms offset, then limit num_steps
    filtered_client_bars = []
    for idx in client_indices:
        bars_for_client = [b for b in client_bars if b["client_idx"] == idx]
        if start_ms > 0:
            bars_for_client = [b for b in bars_for_client
                               if (b["draft_start"] - t_origin) >= start_ms]
        filtered_client_bars.extend(bars_for_client[:num_steps])
    client_bars = filtered_client_bars
    # Also filter server bars by time range
    if start_ms > 0:
        server_bars = [b for b in server_bars if (b["start"] - t_origin) >= start_ms]
    server_bars = server_bars[:num_steps * len(client_indices)]
    num_clients = len(client_indices)

    fig, ax = plt.subplots(figsize=(16, 2 + num_clients * 1.5))

    # proactive_draft_dur already in bars from build_client_timeline

    # Tag A→B return steps (first B after A)
    prev_phase = {}
    for bar in client_bars:
        cid = bar["client_idx"]
        if bar["phase"] == "B" and prev_phase.get(cid) == "A":
            bar["is_return"] = True
        else:
            bar["is_return"] = False
        prev_phase[cid] = bar["phase"]

    bar_height = 0.6
    colors = {
        "draft": "#4CAF50",        # green — normal Phase B draft
        "draft_after_proactive": "#8BC34A",  # light green
        "draft_edge": "#FF9800",   # orange — Phase A edge-only draft
        "draft_return": "#F44336", # red — A→B return (server verify after edge)
        "preprocess": "#FF9800",   # orange
        "proactive_draft": "#AB47BC",  # purple
        "wait": "#BDBDBD",         # gray
        "network": "#FFE082",      # light yellow
        "postprocess": "#FF9800",  # orange
        "server": "#2196F3",       # blue
        "server_return": "#E53935", # dark red — server verify on return
    }

    # Y positions: server at bottom, clients above
    y_server = 0
    y_clients = {idx: i + 1 for i, idx in enumerate(client_indices)}

    # Plot server bars: [net_send] [verify] [net_recv]
    # Positioned within client wait window.
    # wait_dur = network_send + server_verify + network_recv
    # When proactive > RTT (proactive is bottleneck), wait_dur ≈ proactive
    # and server finished somewhere inside. We still show the decomposition
    # centered in the wait window for visualization.
    for i, bar in enumerate(client_bars):
        wait_start_rel = bar["wait_start"] - t_origin
        wait_dur = bar["wait_end"] - bar["wait_start"]

        # Prefer client-side server_e2e_ms (from gRPC response), fall back to server jsonl
        server_verify_dur = bar.get("server_e2e_ms", 0) or (server_bars[i]["duration"] if i < len(server_bars) else 0)
        # Clamp server verify to not exceed wait
        server_verify_dur = min(server_verify_dur, wait_dur)
        network_total = max(0, wait_dur - server_verify_dur)
        net_half = network_total / 2

        # Network send
        if net_half > 0.5:
            ax.barh(y_server, net_half, left=wait_start_rel,
                    height=bar_height, color=colors["network"],
                    edgecolor="white", linewidth=0.5)
        # Server verify (centered)
        srv_color = colors["server_return"] if bar.get("is_return") else colors["server"]
        ax.barh(y_server, server_verify_dur,
                left=wait_start_rel + net_half,
                height=bar_height, color=srv_color,
                edgecolor="white", linewidth=0.5)
        # Network recv
        if net_half > 0.5:
            ax.barh(y_server, net_half,
                    left=wait_start_rel + net_half + server_verify_dur,
                    height=bar_height, color=colors["network"],
                    edgecolor="white", linewidth=0.5)

    # Plot client bars
    for bar in client_bars:
        y = y_clients[bar["client_idx"]]
        phase = bar.get("phase", "B")
        is_return = bar.get("is_return", False)

        if phase == "A":
            # Phase A: edge-only — just draft, no server
            draft_dur = bar["draft_end"] - bar["draft_start"]
            # For Phase A, the entire step is just draft (edge greedy)
            # Use total e2e as the bar since draft_e2e may be the only timing
            total_dur = bar["post_end"] - bar["draft_start"]
            ax.barh(y, max(draft_dur, total_dur),
                    left=bar["draft_start"] - t_origin,
                    height=bar_height, color=colors["draft_edge"],
                    edgecolor="white", linewidth=0.5)
        else:
            # Phase B: normal or return
            if is_return:
                draft_color = colors["draft_return"]
            elif bar["prev_proactive"]:
                draft_color = colors["draft_after_proactive"]
            else:
                draft_color = colors["draft"]

            # Draft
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
            proactive_dur = min(bar.get("proactive_draft_dur", 0), wait_dur)

            if proactive_dur > 0:
                pro_color = colors["proactive_draft"]
                ax.barh(y, proactive_dur, left=wait_start_rel,
                        height=bar_height, color=pro_color,
                        edgecolor="white", linewidth=0.5)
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
        mpatches.Patch(color=colors["draft"], label="Draft (Phase B)"),
        mpatches.Patch(color=colors["draft_after_proactive"], label="Draft (after proactive)"),
        mpatches.Patch(color=colors["draft_edge"], label="Edge-only (Phase A)"),
        mpatches.Patch(color=colors["draft_return"], label="Draft (A→B return)"),
        mpatches.Patch(color=colors["proactive_draft"], label="Proactive draft"),
        mpatches.Patch(color=colors["preprocess"], label="Pre/Post process"),
        mpatches.Patch(color=colors["wait"], label="Wait (RTT + Server)"),
        mpatches.Patch(color=colors["network"], label="Network Latency"),
        mpatches.Patch(color=colors["server"], label="Server Verify"),
        mpatches.Patch(color=colors["server_return"], label="Server Verify (A→B return)"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=8)

    # Limit x-axis to filtered data range
    all_starts = [b["draft_start"] - t_origin for b in client_bars]
    all_ends = [b["post_end"] - t_origin for b in client_bars]
    if all_starts and all_ends:
        x_margin = (max(all_ends) - min(all_starts)) * 0.02
        ax.set_xlim(min(all_starts) - x_margin, max(all_ends) + x_margin)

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
    parser.add_argument("-s", "--start-ms", type=float, default=0,
                        help="Start time offset in ms (default: 0)")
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
    plot_timeline(client_bars, server_bars, num_steps=args.num_steps,
                  start_ms=args.start_ms)
