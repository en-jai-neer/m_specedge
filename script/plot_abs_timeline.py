"""Plot pipeline timeline using BOTH client and server JSONL logs.

Server wall-clock timestamps are directly converted to edge time using NTP-synced clocks:
  edge_ms = (server_wall - pipeline_t0_wall) * 1000

pipeline_t0_wall is computed from client JSONL timestamps and abs_log values.

Usage:
  python script/plot_abs_timeline.py <client.jsonl> <server.jsonl> [output.png] [window_s] [start_s]
  python script/plot_abs_timeline.py <client.jsonl> baseline [output.png] [window_s] [start_s]
"""
import json, sys
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def parse_ts(ts_str):
    return datetime.fromisoformat(ts_str).timestamp()


def compute_pipeline_t0(cli_lines):
    """Compute pipeline start time in wall-clock seconds from client JSONL."""
    estimates = []
    for l in cli_lines:
        t = l.get('target', {})
        phase = t.get('phase')
        if phase in ('bootstrap', 'async'):
            ts_wall = parse_ts(l['timestamp'])
            abs_log = t.get('abs_log', t.get('abs_bsg_end', 0))
            if abs_log > 0:
                estimates.append(ts_wall - abs_log / 1000)
    if not estimates:
        # Fallback: use step 0 (baseline/prefill)
        for l in cli_lines:
            t = l.get('target', {})
            if t.get('phase') == 'B':
                ts_wall = parse_ts(l['timestamp'])
                abs_log = t.get('abs_log', 0)
                if abs_log > 0:
                    return ts_wall - abs_log / 1000
        return parse_ts(cli_lines[0]['timestamp'])
    return sum(estimates) / len(estimates)


def plot_pipeline(cli_path, srv_path, out_path, window_s=5.0, start_s=0.0):
    with open(cli_path) as f:
        cli_lines = [json.loads(l) for l in f if l.strip()]
    with open(srv_path) as f:
        srv_lines = [json.loads(l) for l in f if l.strip()]

    pipeline_t0 = compute_pipeline_t0(cli_lines)

    bootstraps = [l for l in cli_lines if l.get('target', {}).get('phase') == 'bootstrap']
    async_steps = [l for l in cli_lines if l.get('target', {}).get('phase') == 'async']

    # --- Parse server events with edge time ---
    srv_trees = []   # tree events
    srv_targets = [] # verify results
    for sl in srv_lines:
        ts = parse_ts(sl['timestamp'])
        edge_ms = (ts - pipeline_t0) * 1000
        if 'tree' in sl:
            e = sl['tree'].copy()
            e['edge_ms'] = edge_ms
            srv_trees.append(e)
        elif 'target' in sl:
            e = sl['target'].copy()
            e['edge_ms'] = edge_ms
            srv_targets.append(e)

    # --- Build client tree-send list in FIFO order ---
    cli_tree_sends = []  # list of tree_sent_ms
    for bs in bootstraps:
        cli_tree_sends.append(bs['target'].get('abs_tree_sent', 0))
    for s in async_steps:
        t = s['target']
        if t.get('abs_tree_sent', 0) > 0:
            cli_tree_sends.append(t['abs_tree_sent'])
        fc = t.get('fill_count', 0)
        if fc > 0:
            bsg = t.get('abs_bsg_end', 0)
            log = t.get('abs_log', 0)
            fd = (log - bsg) / fc if fc > 0 else 0
            for fi in range(fc):
                cli_tree_sends.append(bsg + fi * fd + 3)

    # --- Skip prefill tree event ---
    skip = 0
    if (srv_trees and srv_trees[0]['action'] == 'accept'
            and not srv_trees[0].get('has_gate', True)):
        skip = 1

    # --- Match server tree events to client tree sends ---
    matched = []  # (srv_tree, cli_sent_ms, srv_target_or_None)
    tgt_idx = 0
    srv_tgt_nopre = [t for t in srv_targets if not t.get('prefill')]
    for i, te in enumerate(srv_trees[skip:]):
        cli_sent = cli_tree_sends[i] if i < len(cli_tree_sends) else None
        tgt = None
        if te['action'] == 'accept' and tgt_idx < len(srv_tgt_nopre):
            tgt = srv_tgt_nopre[tgt_idx]
            tgt_idx += 1
        matched.append((te, cli_sent, tgt))

    # --- Match accepted targets to async steps (epoch-aware) ---
    # After a break, client clears pending → some server targets are discarded.
    # A "no-gate" accept on the server = fresh tree after break = new epoch.
    # Within an epoch, targets match steps 1:1.
    # At epoch boundary, skip server targets that the client discarded.
    tgt_to_step = {}
    step_i = 0
    for tgt_i, tgt in enumerate(srv_tgt_nopre):
        if step_i >= len(async_steps):
            break
        # Find matching server tree event for this target
        # (it's the accept event right before this target in matched[])
        is_no_gate = False
        for te, _, t in matched:
            if t is not None and id(t) == id(tgt):
                is_no_gate = (te['action'] == 'accept' and not te.get('has_gate', True))
                break
        # If this is a no-gate accept AND the current step is the first after a break
        # (or very first step), it starts a new epoch → match normally.
        # If this is a gated accept but the previous step was a break,
        # this target was discarded by the client → skip it.
        if step_i > 0 and is_no_gate:
            # This no-gate accept starts a new epoch.
            # Check if previous step was a break — if so, the targets between
            # the break and this no-gate were discarded.
            pass  # match normally
        elif step_i > 0 and not is_no_gate:
            # Gated accept. Check if it's a discarded result:
            # After a break, client discards ALL pending results.
            # A discarded target comes from the old epoch (before the no-gate accept).
            # To detect: if the previous matched step was a break AND we haven't
            # seen a no-gate accept yet for this epoch, skip this target.
            prev_step = async_steps[step_i - 1] if step_i > 0 else None
            if prev_step and not prev_step['target'].get('speculation_valid', True):
                # Previous step was a break. This gated target is from old epoch.
                # Skip it — don't match to a client step.
                continue

        tgt_to_step[id(tgt)] = async_steps[step_i]
        step_i += 1

    print(f"Matched {len(tgt_to_step)} targets to {step_i} steps (of {len(async_steps)} total)")

    print(f"pipeline_t0 offset check: first srv tree at edge {srv_trees[0]['edge_ms']:.1f}ms")
    print(f"Matched: {len(matched)} tree events, {tgt_idx} accepted")

    # --- Draw ---
    end_s = start_s + window_s
    fig, ax = plt.subplots(figsize=(22, 5))
    y_edge, y_srv, bh = 1.0, 0.0, 0.3

    def ms(v): return v / 1000
    def in_w(t_ms): return start_s * 1000 - 100 <= t_ms <= end_s * 1000 + 100

    # === EDGE: Bootstrap blocks ===
    for i_bs, bs in enumerate(bootstraps):
        bt = bs['target']
        ts_ms = bt.get('abs_tree_sent', 0)
        be_ms = bt.get('abs_bsg_end', 0)
        if not in_w(ts_ms): continue
        if i_bs == 0:
            gs = bt.get('abs_grow_start', 0)
            gd = bt.get('initial_grow_ms', 0)
            if gd > 1:
                ax.barh(y_edge, ms(gd), left=ms(gs), height=bh,
                        color='#2E7D32', edgecolor='#1B5E20', linewidth=0.8, alpha=0.9)
        if be_ms > ts_ms + 1:
            c = '#81C784' if bt.get('gate_token') else '#4CAF50'
            ax.barh(y_edge, ms(be_ms - ts_ms), left=ms(ts_ms), height=bh,
                    color=c, edgecolor='#2E7D32', linewidth=0.8, alpha=0.7)

    # === EDGE: Async step blocks ===
    for s in async_steps:
        t = s['target']
        recv = t.get('abs_recv', 0)
        if not in_w(recv): continue

        recv_s = ms(recv)
        proc_s = ms(t.get('process_ms', 0))
        rb_s = ms(t.get('rollback_ms', 0))
        valid = t.get('speculation_valid', False)
        send_s = ms(t.get('abs_send_start', 0))
        tree_sent_s = ms(t.get('abs_tree_sent', 0))
        bsg_end_s = ms(t.get('abs_bsg_end', 0))
        log_s = ms(t.get('abs_log', 0))
        fill_count = t.get('fill_count', 0)

        # Process (purple)
        if proc_s > 0.001:
            ax.barh(y_edge, proc_s, left=recv_s, height=bh,
                    color='#AB47BC', edgecolor='#7B1FA2', linewidth=0.5, alpha=0.85)
        # Rollback (dark purple)
        rb_left = recv_s + proc_s
        if rb_s > 0.001:
            ax.barh(y_edge, rb_s, left=rb_left, height=bh,
                    color='#7B1FA2', edgecolor='#4A148C', linewidth=0.5, alpha=0.9)
        # Grow fresh (green, break only)
        grow_left = rb_left + rb_s
        if not valid and send_s > grow_left + 0.002:
            ax.barh(y_edge, send_s - grow_left, left=grow_left, height=bh,
                    color='#4CAF50', edgecolor='#2E7D32', linewidth=0.8, alpha=0.9)
        # Build+Send (light purple)
        if tree_sent_s > 0 and tree_sent_s - send_s > 0.0005:
            ax.barh(y_edge, tree_sent_s - send_s, left=send_s, height=bh,
                    color='#CE93D8', edgecolor='#AB47BC', linewidth=0.5, alpha=0.7)
        # Spec+Grow (green)
        if bsg_end_s > tree_sent_s + 0.001:
            ax.barh(y_edge, bsg_end_s - tree_sent_s, left=tree_sent_s, height=bh,
                    color='#81C784', edgecolor='#2E7D32', linewidth=0.8, alpha=0.8)
        # Fill trees
        if fill_count > 0 and log_s > bsg_end_s:
            fd = (log_s - bsg_end_s) / fill_count
            for fi in range(fill_count):
                fl = bsg_end_s + fi * fd
                bp = min(0.005, fd * 0.06)
                ax.barh(y_edge, bp, left=fl, height=bh,
                        color='#CE93D8', edgecolor='#AB47BC', linewidth=0.3, alpha=0.5)
                ax.barh(y_edge, fd - bp, left=fl + bp, height=bh,
                        color='#81C784', edgecolor='#388E3C', linewidth=0.6, alpha=0.65)
        # Recv marker
        mk, mc = ('^', '#2E7D32') if valid else ('v', '#D32F2F')
        ax.plot(recv_s, y_edge + bh / 2 + 0.08, mk, color=mc, markersize=8, zorder=5)

    # === SERVER: All events from wall-clock ===
    accept_idx = 0
    for te, cli_sent, tgt in matched:
        action = te['action']
        te_edge = te['edge_ms']
        if not in_w(te_edge): continue

        if action == 'accept' and tgt is not None:
            e2e = tgt.get('server_end_to_end_t', 50)
            # Server block: from tree_accept to target (= e2e duration)
            srv_start = te_edge
            srv_end_ms = tgt['edge_ms']  # when result was sent
            block_dur = srv_end_ms - srv_start  # actual measured duration

            # Check if this result was used by the client or discarded
            step = tgt_to_step.get(id(tgt))
            is_wasted = (step is None)

            if is_wasted:
                # Wasted verify: server processed but client discarded (break cleared pending)
                ax.barh(y_srv, ms(block_dur), left=ms(srv_start), height=bh,
                        color='#EF5350', edgecolor='#C62828', linewidth=0.8, alpha=0.6)
            else:
                ax.barh(y_srv, ms(block_dur), left=ms(srv_start), height=bh,
                        color='#2196F3', edgecolor='#1565C0', linewidth=0.8, alpha=0.85)

            # SEND arrow: edge tree_sent → server block start
            if cli_sent is not None and cli_sent > 0:
                arrow_color = '#EF9A9A' if is_wasted else '#90CAF9'
                ax.annotate('', xy=(ms(srv_start), y_srv + bh),
                            xytext=(ms(cli_sent), y_edge),
                            arrowprops=dict(arrowstyle='->', color=arrow_color,
                                            linewidth=0.7, alpha=0.35 if is_wasted else 0.45))

            # RETURN arrow: server block end → edge recv (only for used results)
            if step is not None:
                recv_ms = step['target']['abs_recv']
                ax.annotate('', xy=(ms(recv_ms), y_edge),
                            xytext=(ms(srv_end_ms), y_srv + bh),
                            arrowprops=dict(arrowstyle='->', color='#42A5F5',
                                            linewidth=0.7, alpha=0.45))
            accept_idx += 1

        elif action == 'gate_reject':
            ax.barh(y_srv, 0.004, left=ms(te_edge), height=bh,
                    color='#FF5252', edgecolor='#D32F2F', linewidth=0.5, alpha=0.85)
            ax.plot(ms(te_edge) + 0.002, y_srv + bh / 2, 'x',
                    color='#B71C1C', markersize=7, markeredgewidth=2, zorder=5)
            # Send arrow for rejected tree
            if cli_sent is not None and cli_sent > 0:
                ax.annotate('', xy=(ms(te_edge), y_srv + bh),
                            xytext=(ms(cli_sent), y_edge),
                            arrowprops=dict(arrowstyle='->', color='#EF9A9A',
                                            linewidth=0.5, alpha=0.3))

        elif action == 'chain_reject':
            ax.barh(y_srv, 0.003, left=ms(te_edge), height=bh,
                    color='#FF8A65', edgecolor='#E64A19', linewidth=0.3, alpha=0.7)

    # === SERVER: Prefill block ===
    prefill_tree = None
    prefill_tgt = None
    if skip > 0:
        prefill_tree = srv_trees[0]
        prefill_tgt = next((t for t in srv_targets if t.get('prefill')), None)
    if prefill_tree and prefill_tgt and in_w(prefill_tree['edge_ms']):
        pf_start = prefill_tree['edge_ms']
        pf_end = prefill_tgt['edge_ms']
        if pf_end > pf_start:
            ax.barh(y_srv, ms(pf_end - pf_start), left=ms(pf_start), height=bh,
                    color='#64B5F6', edgecolor='#1565C0', linewidth=0.8, alpha=0.6)
            ax.text(ms((pf_start + pf_end) / 2), y_srv + bh / 2, 'PF',
                    ha='center', va='center', fontsize=6, color='white', fontweight='bold')

    # === Labels & legend ===
    ax.set_xlim(start_s - 0.05, end_s)
    ax.set_ylim(-0.5, 1.8)
    ax.set_yticks([y_srv, y_edge])
    ax.set_yticklabels(['Server', 'Edge'])
    ax.set_xlabel('Time (s)')
    ax.set_title('Pipeline Timeline (wall-clock aligned)')
    ax.grid(True, alpha=0.2, axis='x')

    legend = [
        mpatches.Patch(color='#4CAF50', label='Tree build (edge)'),
        mpatches.Patch(color='#81C784', label='Grow/Fill (edge)'),
        mpatches.Patch(color='#AB47BC', label='Process/Rollback'),
        mpatches.Patch(color='#2196F3', label='Verify (used)'),
        mpatches.Patch(color='#EF5350', label='Verify (wasted)'),
        mpatches.Patch(color='#64B5F6', label='Prefill (server)'),
        mpatches.Patch(color='#FF5252', label='Gate reject'),
        mpatches.Patch(color='#FF8A65', label='Chain reject'),
        plt.Line2D([0], [0], marker='^', color='#2E7D32', linestyle='', markersize=7, label='Valid'),
        plt.Line2D([0], [0], marker='v', color='#D32F2F', linestyle='', markersize=7, label='Break'),
        plt.Line2D([0], [0], marker='x', color='#B71C1C', linestyle='', markersize=7,
                   markeredgewidth=2, label='Gate ×'),
    ]
    ax.legend(handles=legend, loc='upper right', fontsize=6.5, ncol=4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {out_path}')


def plot_baseline(cli_path, out_path, window_s=5.0, start_s=0.0):
    with open(cli_path) as f:
        cli_lines = [json.loads(l) for l in f if l.strip()]

    steps = [l for l in cli_lines if l.get('target', {}).get('phase') == 'B']
    if not steps:
        print("No baseline steps found"); return

    end_s = start_s + window_s
    fig, ax = plt.subplots(figsize=(22, 5))
    y_edge, y_srv, bh = 1.0, 0.0, 0.3

    for s in steps:
        t = s['target']
        draft_start = t.get('abs_draft_start', 0) / 1000
        before_verify = t.get('abs_before_verify', 0) / 1000
        after_verify = t.get('abs_after_verify', 0) / 1000
        server_ms = t.get('server_e2e_ms', 50)
        draft_e2e = s.get('draft', {}).get('end_to_end', 0) / 1000
        proactive_draft = t.get('proactive_draft', 0) / 1000
        prev_proactive = t.get('prev_proactive', False)

        if draft_start > end_s: break

        if draft_e2e > 0.001:
            color = '#AB47BC' if prev_proactive else '#4CAF50'
            ax.barh(y_edge, draft_e2e, left=draft_start, height=bh,
                    color=color, edgecolor='none', alpha=0.8)
        if proactive_draft > 0.001:
            ax.barh(y_edge, proactive_draft, left=before_verify, height=bh,
                    color='#AB47BC', edgecolor='none', alpha=0.6)
        # Server: back-calculate symmetric one-way
        rtt = after_verify - before_verify
        ow = (rtt - server_ms / 1000) / 2
        srv_start = before_verify + ow
        srv_end = srv_start + server_ms / 1000
        ax.barh(y_srv, server_ms / 1000, left=srv_start, height=bh,
                color='#2196F3', edgecolor='none', alpha=0.85)
        ax.annotate('', xy=(srv_start, y_srv + bh),
                    xytext=(before_verify, y_edge),
                    arrowprops=dict(arrowstyle='->', color='#90CAF9',
                                   linewidth=0.5, alpha=0.3))
        ax.annotate('', xy=(after_verify, y_edge),
                    xytext=(srv_end, y_srv + bh),
                    arrowprops=dict(arrowstyle='->', color='#42A5F5',
                                   linewidth=0.5, alpha=0.3))
        if prev_proactive:
            ax.plot(draft_start, y_edge + bh / 2 + 0.08, '^',
                    color='#AB47BC', markersize=6, zorder=5)

    ax.set_xlim(start_s - 0.05, end_s)
    ax.set_ylim(-0.5, 1.8)
    ax.set_yticks([y_srv, y_edge])
    ax.set_yticklabels(['Server', 'Edge'])
    ax.set_xlabel('Time (s)')
    ax.set_title('Baseline Timeline')
    ax.grid(True, alpha=0.2, axis='x')
    legend = [
        mpatches.Patch(color='#4CAF50', label='Draft (fresh)'),
        mpatches.Patch(color='#AB47BC', label='Proactive draft'),
        mpatches.Patch(color='#2196F3', label='Server verify'),
    ]
    ax.legend(handles=legend, loc='upper right', fontsize=7, ncol=3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python script/plot_abs_timeline.py <client.jsonl> <server.jsonl|baseline> [out.png] [window_s] [start_s]")
        sys.exit(1)

    cli_path = sys.argv[1]
    srv_arg = sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else 'docs/timeline.png'
    window_s = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
    start_s = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0

    if srv_arg == 'baseline':
        plot_baseline(cli_path, out_path, window_s, start_s)
    else:
        plot_pipeline(cli_path, srv_arg, out_path, window_s, start_s)
