"""Plot timeline using absolute timing from JSONL.

Works for both pipeline (abs_recv, abs_send_start, etc.) and
baseline (abs_draft_start, abs_before_verify, abs_after_verify).

Usage: python script/plot_abs_timeline.py result/demo/EXP/client_0.jsonl [output.png] [window_s] [mode] [start_s]
"""
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def plot_pipeline(jsonl_path, output_path, max_time_s=5.0, net_latency_ms=50, start_time_s=0.0):
    with open(jsonl_path) as f:
        lines = [json.loads(l) for l in f if l.strip()]

    steps = [l for l in lines if l.get('target', {}).get('phase') == 'async']
    if not steps:
        print("No async steps found")
        return

    fig, ax = plt.subplots(figsize=(20, 5))
    y_edge, y_srv, bh = 1.0, 0.0, 0.3

    for s in steps:
        t = s['target']
        recv = t.get('abs_recv', 0) / 1000       # ms → s
        proc = t.get('abs_process_start', 0) / 1000
        send = t.get('abs_send_start', 0) / 1000
        tree_sent = t.get('abs_tree_sent', 0) / 1000
        bsg_end = t.get('abs_bsg_end', 0) / 1000
        log_t = t.get('abs_log', 0) / 1000
        valid = t.get('speculation_valid', False)
        server_ms = t.get('server_e2e_ms', 50)
        rollback_ms = t.get('rollback_ms', 0)
        process_ms = t.get('process_ms', 0)
        grow_ms = t.get('grow_ms', 0)
        fill_count = t.get('fill_count', 0)

        if recv > max_time_s:
            break

        # Edge: process (recv → proc end)
        proc_dur = process_ms / 1000
        if proc_dur > 0.001:
            ax.barh(y_edge, proc_dur, left=recv, height=bh, color='#FF9800', edgecolor='none', alpha=0.9)

        # Edge: rollback
        rb_dur = rollback_ms / 1000
        rb_start = recv + proc_dur
        if rb_dur > 0.001:
            ax.barh(y_edge, rb_dur, left=rb_start, height=bh, color='#E65100', edgecolor='none', alpha=0.9)

        # Edge: grow fresh (break only — between rollback and send)
        if not valid and send > rb_start + rb_dur + 0.002:
            grow_dur = send - (rb_start + rb_dur)
            ax.barh(y_edge, grow_dur, left=rb_start + rb_dur, height=bh, color='#2E7D32', edgecolor='none', alpha=0.9)

        # Edge: build+spec+grow (send phase — first tree)
        if tree_sent > 0 and bsg_end > 0:
            # Build (send_start → tree_sent)
            ax.barh(y_edge, tree_sent - send, left=send, height=bh, color='#4CAF50', edgecolor='none', alpha=0.8)
            # Spec+Grow (tree_sent → bsg_end)
            ax.barh(y_edge, bsg_end - tree_sent, left=tree_sent, height=bh, color='#8BC34A', edgecolor='none', alpha=0.7)

        # Edge: fill trees (bsg_end → log)
        if fill_count > 0 and log_t > bsg_end:
            fill_dur = log_t - bsg_end
            ax.barh(y_edge, fill_dur, left=bsg_end, height=bh, color='#8BC34A', edgecolor='none', alpha=0.5)

        # Server: net → verify → net (from tree_sent)
        if tree_sent > 0:
            net = net_latency_ms / 1000
            srv = server_ms / 1000
            ax.barh(y_srv, net, left=tree_sent, height=bh, color='#FFE082', edgecolor='none', alpha=0.8)
            ax.barh(y_srv, srv, left=tree_sent + net, height=bh, color='#2196F3', edgecolor='none', alpha=0.85)
            ax.barh(y_srv, net, left=tree_sent + net + srv, height=bh, color='#FFE082', edgecolor='none', alpha=0.8)
            # Result arrival line
            result_t = tree_sent + net + srv + net
            ax.plot([result_t, result_t], [y_srv + bh, y_edge - bh/2],
                    color='#2196F3', linewidth=1, linestyle=':', alpha=0.4)

        # Gate skip × marks at recv time
        gate_skips = t.get('gate_skips', [])
        for gs_recv, gs_sent in gate_skips:
            gs_r = gs_recv / 1000
            if start_time_s - 0.1 < gs_r < max_time_s + 0.1:
                ax.plot(gs_r, y_srv + bh/2, 'x', color='#C62828', markersize=8, markeredgewidth=2, zorder=5)

        # Marker
        if valid:
            ax.plot(log_t, y_edge + bh/2 + 0.08, '^', color='#2E7D32', markersize=7, zorder=5)
        else:
            ax.plot(log_t, y_edge + bh/2 + 0.08, 'v', color='#D32F2F', markersize=7, zorder=5)

    ax.set_xlim(start_time_s - 0.05, max_time_s)
    ax.set_ylim(-0.5, 1.8)
    ax.set_yticks([y_srv, y_edge])
    ax.set_yticklabels(['Server', 'Edge'])
    ax.set_xlabel('Time (s)')
    ax.set_title(f'Pipeline Timeline (absolute timing)')
    ax.grid(True, alpha=0.2, axis='x')

    legend = [
        mpatches.Patch(color='#FF9800', label='Process'),
        mpatches.Patch(color='#E65100', label='Rollback'),
        mpatches.Patch(color='#2E7D32', label='Grow fresh'),
        mpatches.Patch(color='#4CAF50', label='Build+Send'),
        mpatches.Patch(color='#8BC34A', label='Spec+Grow+Fill'),
        mpatches.Patch(color='#FFE082', label='Network'),
        mpatches.Patch(color='#2196F3', label='Server verify'),
        plt.Line2D([0], [0], marker='^', color='#2E7D32', linestyle='', markersize=7, label='Valid'),
        plt.Line2D([0], [0], marker='v', color='#D32F2F', linestyle='', markersize=7, label='Break'),
    ]
    ax.legend(handles=legend, loc='upper right', fontsize=7, ncol=5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')


def plot_baseline(jsonl_path, output_path, max_time_s=5.0, net_latency_ms=50, start_time_s=0.0):
    with open(jsonl_path) as f:
        lines = [json.loads(l) for l in f if l.strip()]

    steps = [l for l in lines if l.get('target', {}).get('phase') == 'B']
    if not steps:
        print("No baseline steps found")
        return

    fig, ax = plt.subplots(figsize=(20, 5))
    y_edge, y_srv, bh = 1.0, 0.0, 0.3

    for s in steps:
        t = s['target']
        draft_start = t.get('abs_draft_start', 0) / 1000
        before_verify = t.get('abs_before_verify', 0) / 1000
        after_verify = t.get('abs_after_verify', 0) / 1000
        log_t = t.get('abs_log', 0) / 1000
        server_ms = t.get('server_e2e_ms', 50)
        draft_e2e = s.get('draft', {}).get('end_to_end', 0) / 1000
        proactive_draft = t.get('proactive_draft', 0) / 1000
        prev_proactive = t.get('prev_proactive', False)

        if draft_start > max_time_s:
            break

        # Edge: draft (grow tree)
        if draft_e2e > 0.001:
            color = '#AB47BC' if prev_proactive else '#4CAF50'
            ax.barh(y_edge, draft_e2e, left=draft_start, height=bh, color=color, edgecolor='none', alpha=0.8)

        # Edge: proactive (during RTT wait, after verify sent)
        if proactive_draft > 0.001:
            pro_start = after_verify
            ax.barh(y_edge, proactive_draft, left=pro_start, height=bh, color='#AB47BC', edgecolor='none', alpha=0.6)

        # Server: net → verify → net
        net = net_latency_ms / 1000
        srv = server_ms / 1000
        srv_start = before_verify
        ax.barh(y_srv, net, left=srv_start, height=bh, color='#FFE082', edgecolor='none', alpha=0.8)
        ax.barh(y_srv, srv, left=srv_start + net, height=bh, color='#2196F3', edgecolor='none', alpha=0.85)
        ax.barh(y_srv, net, left=srv_start + net + srv, height=bh, color='#FFE082', edgecolor='none', alpha=0.8)

        # Proactive accepted marker
        if prev_proactive:
            ax.plot(draft_start, y_edge + bh/2 + 0.08, '^', color='#AB47BC', markersize=6, zorder=5)

    ax.set_xlim(start_time_s - 0.05, max_time_s)
    ax.set_ylim(-0.5, 1.8)
    ax.set_yticks([y_srv, y_edge])
    ax.set_yticklabels(['Server', 'Edge'])
    ax.set_xlabel('Time (s)')
    ax.set_title(f'Baseline Timeline (absolute timing)')
    ax.grid(True, alpha=0.2, axis='x')

    legend = [
        mpatches.Patch(color='#4CAF50', label='Draft (fresh)'),
        mpatches.Patch(color='#AB47BC', label='Proactive draft'),
        mpatches.Patch(color='#FFE082', label='Network'),
        mpatches.Patch(color='#2196F3', label='Server verify'),
        plt.Line2D([0], [0], marker='^', color='#AB47BC', linestyle='', markersize=7, label='Proactive accepted'),
    ]
    ax.legend(handles=legend, loc='upper right', fontsize=7, ncol=5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')


if __name__ == '__main__':
    jsonl = sys.argv[1]
    output = sys.argv[2] if len(sys.argv) > 2 else 'docs/timeline_abs.png'
    max_t = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    mode = sys.argv[4] if len(sys.argv) > 4 else 'auto'

    # Auto-detect mode
    if mode == 'auto':
        with open(jsonl) as f:
            sample = [json.loads(l) for l in f if l.strip()][:5]
        if any(s.get('target', {}).get('phase') == 'async' for s in sample):
            mode = 'pipeline'
        else:
            mode = 'baseline'

    start_t = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0

    if mode == 'pipeline':
        plot_pipeline(jsonl, output, start_t + max_t, start_time_s=start_t)
    else:
        plot_baseline(jsonl, output, start_t + max_t, start_time_s=start_t)
