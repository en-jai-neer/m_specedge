"""Plot timeline of async pipeline execution.

Uses JSONL as authoritative step timeline. Counts sends and gate_skips
between consecutive steps to visualize pipeline behavior.

Usage: python script/plot_async_timeline.py result/demo/.../client_0.log [output.png] [latency_ms]
"""
import json
import re
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def to_s(t):
    h, m, s = t.split(':')
    return int(h)*3600 + int(m)*60 + float(s)


def ts_to_s(ts_str):
    """Parse ISO timestamp to seconds."""
    time_part = ts_str.split('T')[1].split('-')[0].split('+')[0]
    return to_s(time_part)


def parse_all(log_path, jsonl_path=None, max_query=1):
    if jsonl_path is None:
        jsonl_path = log_path.replace('.log', '.jsonl')

    # Parse .log for event timestamps
    with open(log_path) as f:
        lines = f.readlines()

    log_events = []  # (abs_time, type, data)
    gpu_fwds = []
    in_async = False
    query_count = 0

    for line in lines:
        if 'ASYNC: using continuous' in line:
            in_async = True
            query_count += 1
            if query_count > max_query:
                break
        if not in_async:
            continue
        m = re.match(r'.*?(\d+:\d+:\d+\.\d+)', line)
        if not m:
            continue
        t = to_s(m.group(1))
        if 'build_verify' in line:
            pfx_m = re.search(r'prefix=(\d+)', line)
            log_events.append((t, 'send', int(pfx_m.group(1)) if pfx_m else 0))
        elif 'empty selection detected' in line:
            log_events.append((t, 'gate_skip', 0))
        elif 'rollback spec' in line:
            log_events.append((t, 'rollback', 0))
        elif '_process_candidates' in line:
            gpu_fwds.append(t)

    # Parse .jsonl
    with open(jsonl_path) as f:
        steps = [json.loads(l) for l in f if l.strip()]
    first_req = steps[0].get('req_idx') if steps else None
    async_steps = [
        s for s in steps
        if s.get('target', {}).get('phase') == 'async'
        and s.get('req_idx') == first_req
    ]

    return log_events, gpu_fwds, async_steps


def build_step_timeline(log_events, gpu_fwds, async_steps):
    """Build timeline using JSONL steps as anchors.

    For each step:
    - Result time = rollback timestamp (break) or estimated from next rollback (valid)
    - Valid/break from JSONL
    - Server send time = result_time - actual_rtt (from EMA)
    - Gate skips: count log gate_skips between this result and next result
    """
    if not async_steps or not log_events:
        return [], []

    t0 = log_events[0][0]  # first send time

    # Get all rollback times (these are BREAK result processing times)
    rollback_times = [e[0] for e in log_events if e[1] == 'rollback']
    send_times = [(e[0], e[2]) for e in log_events if e[1] == 'send']
    gate_skip_times = [e[0] for e in log_events if e[1] == 'gate_skip']

    # Match rollbacks to break steps and estimate valid step result times
    # Rollbacks are in the same order as break steps
    rollback_idx = 0
    step_results = []  # (t_result_abs, valid, step_data)

    for s in async_steps:
        valid = s['target']['speculation_valid']
        if not valid:
            # Break step → use rollback timestamp
            if rollback_idx < len(rollback_times):
                t_result = rollback_times[rollback_idx]
                rollback_idx += 1
            else:
                t_result = ts_to_s(s['timestamp'])
        else:
            # Valid step: result arrived BEFORE the JSONL timestamp.
            # Estimate: for valid steps, result time ≈ send_time + actual_rtt.
            # But we don't know the exact send_time.
            # Heuristic: the JSONL timestamp minus ~100ms (processing + pipeline fill time)
            # Actually, use the EMA RTT from the step data.
            jsonl_t = ts_to_s(s['timestamp'])
            ema_rtt = s['target'].get('ema_actual_rtt_ms')
            ema_build = s['target'].get('ema_build_ms')
            # Result arrived, then client processes and fills pipeline.
            # Pipeline fill takes ema_build * (adaptive_depth - 1) ms.
            # But for valid chain, fill can be much shorter.
            # Simple estimate: result time ≈ jsonl_t - 50ms (processing overhead)
            t_result = jsonl_t - 0.050
        step_results.append((t_result, valid, s))

    # Build timeline
    timeline = []
    for i, (t_result, valid, s) in enumerate(step_results):
        ema_rtt = s['target'].get('ema_actual_rtt_ms', 270) or 270
        server_fwd = s['target'].get('server_e2e_ms', 50) or 50
        t_send_est = t_result - ema_rtt / 1000

        # Count sends and gate_skips between this result and previous result
        if i == 0:
            t_prev = t0 - 0.5  # before everything
        else:
            t_prev = step_results[i-1][0]

        sends_between = [
            (st - t0, pfx) for st, pfx in send_times
            if t_prev < st <= t_result + 0.05
        ]
        skips_between = [
            st - t0 for st in gate_skip_times
            if t_prev < st <= t_result + 0.05
        ]

        timeline.append({
            't_result': t_result - t0,
            't_send': t_send_est - t0,
            'valid': valid,
            'server_fwd_ms': server_fwd,
            'sends': sends_between,  # (t_rel, prefix) for each send in this step
            'gate_skips': skips_between,
            'adaptive_depth': s['target'].get('adaptive_depth', 1),
            'accepted': s.get('num_accepted_tokens', 0),
        })

    rel_fwds = [f - t0 for f in gpu_fwds]
    return timeline, rel_fwds


def plot_timeline(timeline, gpu_fwds, output_path, latency_ms=50):
    if not timeline:
        print("No events"); return

    latency_s = latency_ms / 1000
    max_t = max(e['t_result'] for e in timeline)

    windows = []
    if max_t > 0:
        windows.append((0, min(2.5, max_t), "Start"))
    if max_t > 3:
        windows.append((3.0, min(5.0, max_t), "Mid t=3s"))
    if max_t > 8:
        windows.append((8.0, min(11.0, max_t), "Late t=8s"))
    if not windows:
        windows = [(0, max_t + 0.1, "Full")]

    fig, axes = plt.subplots(len(windows), 1, figsize=(20, 3.5 * len(windows)),
                              squeeze=False)
    y_client = 1.0
    y_server = 0.0
    bh = 0.35

    for ax_idx, (w_start, w_end, w_title) in enumerate(windows):
        ax = axes[ax_idx, 0]

        # --- Client GPU work ---
        fwds_in = [f for f in gpu_fwds if w_start - 0.2 <= f <= w_end + 0.2]
        if fwds_in:
            blocks = []
            bs, be = fwds_in[0], fwds_in[0] + 0.016
            for f in fwds_in[1:]:
                if f - be < 0.005:
                    be = f + 0.016
                else:
                    blocks.append((bs, be)); bs, be = f, f + 0.016
            blocks.append((bs, be))
            merged = []
            for b_s, b_e in blocks:
                if merged and b_s - merged[-1][1] < 0.003:
                    merged[-1] = (merged[-1][0], b_e)
                else:
                    merged.append((b_s, b_e))

            all_sends = sorted(set(
                t for step in timeline for t, _ in step['sends']
            ))
            for b_s, b_e in merged:
                sends_in = [s for s in all_sends if b_s - 0.005 <= s <= b_e + 0.005]
                if sends_in:
                    fs = sends_in[0]
                    if fs > b_s + 0.003:
                        ax.barh(y_client, fs - b_s, left=b_s,
                                height=bh, color='#2E7D32', edgecolor='none', alpha=0.9)
                    ax.barh(y_client, b_e - fs, left=fs,
                            height=bh, color='#8BC34A', edgecolor='none', alpha=0.7)
                else:
                    ax.barh(y_client, b_e - b_s, left=b_s,
                            height=bh, color='#8BC34A', edgecolor='none', alpha=0.7)

        # --- Server & result markers per step ---
        for step in timeline:
            t_result = step['t_result']
            t_send = step['t_send']
            server_fwd_s = step['server_fwd_ms'] / 1000

            # Server orange block: real verification
            srv_start = t_send + latency_s
            if w_start - 0.2 <= srv_start <= w_end + 0.2:
                ax.barh(y_server, server_fwd_s, left=srv_start,
                        height=bh, color='#FF9800', edgecolor='none', alpha=0.85)

            # Gate skip × for pipeline trees in this step
            # Each send (except the first=verified tree) is a gate-skipped tree
            for j, (st, _) in enumerate(step['sends']):
                if j == 0:
                    continue  # first send = the verified tree
                gs_t = st + latency_s
                if w_start - 0.1 <= gs_t <= w_end + 0.1:
                    ax.plot(gs_t, y_server, 'x', color='#666', markersize=6,
                            markeredgewidth=1.5, zorder=5)

            # Result marker on client
            if w_start - 0.1 <= t_result <= w_end + 0.1:
                if step['valid']:
                    ax.plot(t_result, y_client + bh/2 + 0.08, '^',
                            color='#1565C0', markersize=8, zorder=6)
                else:
                    ax.plot(t_result, y_client + bh/2 + 0.08, 'v',
                            color='#D32F2F', markersize=8, zorder=6)

        ax.set_xlim(w_start - 0.02, w_end)
        ax.set_ylim(-0.5, 1.7)
        ax.set_yticks([y_server, y_client])
        ax.set_yticklabels(['Server', 'Client'])
        ax.set_title(w_title)
        ax.grid(True, alpha=0.2, axis='x')

    axes[-1, 0].set_xlabel('Time (s)')
    fig.suptitle(f'Adaptive Pipeline (+{latency_ms}ms latency)',
                 fontsize=13, fontweight='bold')

    n_valid = sum(1 for s in timeline if s['valid'])
    n_break = sum(1 for s in timeline if not s['valid'])
    legend_patches = [
        mpatches.Patch(color='#2E7D32', label='grow (fresh)'),
        mpatches.Patch(color='#8BC34A', label='spec+grow'),
        mpatches.Patch(color='#FF9800', label='server fwd'),
        plt.Line2D([0], [0], marker='x', color='#666', linestyle='',
                    markersize=7, markeredgewidth=1.5, label='gated (skip)'),
        plt.Line2D([0], [0], marker='^', color='#1565C0', linestyle='',
                    markersize=8, label=f'valid ({n_valid})'),
        plt.Line2D([0], [0], marker='v', color='#D32F2F', linestyle='',
                    markersize=8, label=f'break ({n_break})'),
    ]
    axes[0, 0].legend(handles=legend_patches, loc='upper right', fontsize=8, ncol=3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')


if __name__ == '__main__':
    log_path = sys.argv[1] if len(sys.argv) > 1 else 'result/demo/adaptive_full/client_0.log'
    output = sys.argv[2] if len(sys.argv) > 2 else 'docs/timeline_corrected.png'
    latency = int(sys.argv[3]) if len(sys.argv) > 3 else 50

    log_events, gpu_fwds, async_steps = parse_all(log_path)
    n_sends = sum(1 for e in log_events if e[1] == 'send')
    n_skips = sum(1 for e in log_events if e[1] == 'gate_skip')
    n_valid = sum(1 for s in async_steps if s['target']['speculation_valid'])
    print(f"Parsed: {n_sends} sends, {n_skips} gate_skips, "
          f"{len(async_steps)} steps ({n_valid} valid)")

    timeline, rel_fwds = build_step_timeline(log_events, gpu_fwds, async_steps)
    print(f"Timeline: {len(timeline)} steps")

    plot_timeline(timeline, rel_fwds, output, latency_ms=latency)
