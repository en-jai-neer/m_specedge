"""Plot timeline of async pipeline execution.

Usage: python script/plot_async_timeline.py result/demo/bench_async_bl7/client_0.log [steps] [output]
"""
import re
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

def to_s(t):
    h, m, s = t.split(':')
    return int(h)*3600 + int(m)*60 + float(s)

def parse_log(log_path, max_steps=15):
    with open(log_path) as f:
        lines = f.readlines()

    events = []
    in_async = False
    query_count = 0
    step_count = 0

    for line in lines:
        if 'ASYNC: using continuous' in line:
            in_async = True
            query_count += 1
            if query_count > 1:
                break
        if not in_async:
            continue

        m = re.match(r'(\d+:\d+:\d+\.\d+)', line)
        if not m:
            continue
        t = to_s(m.group(1))

        if 'build_verify' in line:
            events.append((t, 'send'))
            step_count += 1
            if step_count > max_steps:
                break
        elif '_process_candidates' in line:
            events.append((t, 'fwd'))
        elif 'Trimming tree' in line:
            events.append((t, 'trim'))
        elif 'rollback spec' in line:
            actual = re.search(r'actual=(\d+)', line)
            events.append((t, 'break', int(actual.group(1)) if actual else 0))

    return events

def plot_timeline(events, output_path='timeline_async.png', max_steps=15):
    if not events:
        print("No events found")
        return

    t0 = events[0][0]

    # Group events into steps (between consecutive 'send' events)
    sends = [(e[0] - t0) for e in events if e[1] == 'send']
    trims = [(e[0] - t0) for e in events if e[1] == 'trim']
    breaks = [(e[0] - t0) for e in events if e[1] == 'break']
    fwds = [(e[0] - t0) for e in events if e[1] == 'fwd']

    if len(sends) < 2:
        print(f"Only {len(sends)} sends found")
        return

    sends = sends[:max_steps]

    fig, ax = plt.subplots(1, 1, figsize=(16, 3.5))

    server_rtt = 0.151  # 50ms + 51ms fwd + 50ms
    y_gpu = 1.0
    y_srv = 0.0
    bh = 0.35

    for i in range(len(sends)):
        send_t = sends[i]

        # GPU work: from last trim before this send to send time = grow_tree
        # And from send to next trim = spec+grow
        grow_end = send_t
        grow_start = None
        for tr in reversed(trims):
            if tr < send_t - 0.001:
                # Find fwds between this trim and send — that's the grow for THIS tree
                break
        # Actually: fwds between previous send (or start) and this send = GPU work
        prev_send = sends[i-1] if i > 0 else 0
        # GPU busy: from prev result arrival or prev_send through spec+grow until this send
        # Simpler: find fwds in this step's window
        step_fwds = [f for f in fwds if prev_send <= f <= send_t + 0.2]

        if step_fwds:
            gpu_start = step_fwds[0]
            gpu_end = step_fwds[-1] + 0.016  # ~16ms per fwd
            # Before send = grow for current tree
            before_send = [f for f in step_fwds if f < send_t]
            after_send = [f for f in step_fwds if f >= send_t]

            if before_send:
                ax.barh(y_gpu, send_t - before_send[0], left=before_send[0],
                       height=bh, color='#4CAF50', edgecolor='none', alpha=0.8)
            if after_send:
                spec_end = after_send[-1] + 0.016
                ax.barh(y_gpu, spec_end - send_t, left=send_t,
                       height=bh, color='#8BC34A', edgecolor='none', alpha=0.7)

        # Server
        srv_start = send_t + 0.050
        ax.barh(y_srv, 0.051, left=srv_start, height=bh,
               color='#FF9800', edgecolor='none', alpha=0.8)

        # Result arrival
        result_t = send_t + server_rtt

        # Is this a break?
        is_break = any(abs(b - result_t) < 0.05 for b in breaks)
        marker = 'rv' if is_break else 'g^'
        ax.plot(result_t, y_gpu + 0.25, marker[1], color=marker[0], markersize=5)

        # Send arrow
        ax.plot([send_t, send_t], [y_gpu - bh/2, y_srv + bh/2 + 0.05],
               'b-', lw=0.5, alpha=0.5)

    # Idle regions (gaps between GPU work)
    # Format
    max_t = sends[-1] + 0.25
    ax.set_xlim(-0.01, min(max_t, 4.0))
    ax.set_ylim(-0.5, 1.7)
    ax.set_yticks([y_srv, y_gpu])
    ax.set_yticklabels(['Server (14B)', 'Client GPU (1.7B)'])
    ax.set_xlabel('Time (seconds)')
    ax.set_title(f'Async Pipeline Timeline (+50ms latency)')

    legend_patches = [
        mpatches.Patch(color='#4CAF50', label='grow_tree (before send)'),
        mpatches.Patch(color='#8BC34A', label='spec+grow (during wait)'),
        mpatches.Patch(color='#FF9800', label='server forward (51ms)'),
        plt.Line2D([0], [0], marker='^', color='g', linestyle='', markersize=7, label='valid'),
        plt.Line2D([0], [0], marker='v', color='r', linestyle='', markersize=7, label='break'),
    ]
    ax.legend(handles=legend_patches, loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.2, axis='x')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {output_path}')

if __name__ == '__main__':
    log_path = sys.argv[1] if len(sys.argv) > 1 else 'result/demo/bench_async_bl7/client_0.log'
    max_steps = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    output = sys.argv[3] if len(sys.argv) > 3 else 'docs/timeline_async_pipeline.png'

    events = parse_log(log_path, max_steps)
    plot_timeline(events, output, max_steps)
