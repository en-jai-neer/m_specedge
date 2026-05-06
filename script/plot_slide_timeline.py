"""Slide-ready timeline plot for baseline and pipeline.

Differences from plot_abs_timeline.py:
- Network RTT shown as yellow blocks next to server verify
- Thicker, more visible arrows
- No cumulative token count labels
- Cleaner legend for presentation

Usage:
  python script/plot_slide_timeline.py <client.jsonl> <server.jsonl> [output.png] [window_s] [start_s]
  python script/plot_slide_timeline.py <client.jsonl> baseline [output.png] [window_s] [start_s]
"""
import json, sys
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def parse_ts(ts_str):
    return datetime.fromisoformat(ts_str).timestamp()


def compute_pipeline_t0(cli_lines, req_idx=None):
    if req_idx is None:
        for l in cli_lines:
            if l.get('target', {}).get('phase') in ('bootstrap', 'async'):
                req_idx = l.get('req_idx', 0)
                break
        if req_idx is None:
            req_idx = 0
    estimates = []
    for l in cli_lines:
        if l.get('req_idx', 0) != req_idx:
            continue
        t = l.get('target', {})
        phase = t.get('phase')
        if phase in ('bootstrap', 'async'):
            ts_wall = parse_ts(l['timestamp'])
            abs_log = t.get('abs_log', t.get('abs_bsg_end', 0))
            if abs_log > 0:
                estimates.append(ts_wall - abs_log / 1000)
    if not estimates:
        for l in cli_lines:
            t = l.get('target', {})
            if t.get('phase') == 'B':
                ts_wall = parse_ts(l['timestamp'])
                abs_log = t.get('abs_log', 0)
                if abs_log > 0:
                    return ts_wall - abs_log / 1000
        return parse_ts(cli_lines[0]['timestamp'])
    return sum(estimates) / len(estimates)


def _globalize_abs(step, pipeline_t0):
    t = step.get('target', {})
    abs_log = t.get('abs_log', t.get('abs_bsg_end', 0))
    if abs_log <= 0:
        return 0.0
    ts_wall = parse_ts(step['timestamp'])
    query_t0 = ts_wall - abs_log / 1000
    return (query_t0 - pipeline_t0) * 1000


def plot_baseline_slide(cli_path, out_path, window_s=5.0, start_s=0.0):
    with open(cli_path) as f:
        cli_lines = [json.loads(l) for l in f if l.strip()]

    steps = [l for l in cli_lines if l.get('target', {}).get('phase') == 'B']
    if not steps:
        print("No baseline steps found"); return

    bl_t0 = compute_pipeline_t0(cli_lines, req_idx=0)
    _bl_offsets = [_globalize_abs(s, bl_t0) for s in steps]

    end_s = start_s + window_s
    fig, ax = plt.subplots(figsize=(28, 6))
    y_edge, y_srv, bh = 1.0, 0.0, 0.35

    # Pre-check proactive usage
    proactive_used = set()
    for i_s in range(len(steps) - 1):
        if steps[i_s + 1].get('target', {}).get('prev_proactive', False):
            proactive_used.add(i_s)

    for i_s, s in enumerate(steps):
        t = s['target']
        off = _bl_offsets[i_s] / 1000
        draft_start = t.get('abs_draft_start', 0) / 1000 + off
        before_verify = t.get('abs_before_verify', 0) / 1000 + off
        after_verify = t.get('abs_after_verify', 0) / 1000 + off
        server_ms = t.get('server_e2e_ms', 50)
        draft_e2e = s.get('draft', {}).get('end_to_end', 0) / 1000
        proactive_draft = t.get('proactive_draft', 0) / 1000
        prev_proactive = t.get('prev_proactive', False)

        if draft_start > end_s or after_verify < start_s:
            continue

        # Edge: draft tree
        if draft_e2e > 0.001:
            color = '#4CAF50'
            ax.barh(y_edge, draft_e2e, left=draft_start, height=bh,
                    color=color, edgecolor='#2E7D32', linewidth=0.5, alpha=0.85)

        # Edge: proactive draft
        if proactive_draft > 0.001:
            pro_wasted = (i_s not in proactive_used)
            alpha = 0.2 if pro_wasted else 0.7
            ax.barh(y_edge, proactive_draft, left=before_verify, height=bh,
                    color='#AB47BC', edgecolor='#7B1FA2', linewidth=0.5, alpha=alpha)

        # Server verify + network RTT blocks
        rtt = after_verify - before_verify
        ow = (rtt - server_ms / 1000) / 2
        srv_start = before_verify + ow
        srv_end = srv_start + server_ms / 1000

        # Network send (yellow): edge → server
        if ow > 0.001:
            ax.barh(y_srv, ow, left=before_verify, height=bh,
                    color='#FFD54F', edgecolor='#F9A825', linewidth=0.5, alpha=0.7)

        # Server verify (blue)
        ax.barh(y_srv, server_ms / 1000, left=srv_start, height=bh,
                color='#2196F3', edgecolor='#1565C0', linewidth=0.8, alpha=0.9)

        # Network return (yellow): server → edge
        if ow > 0.001:
            ax.barh(y_srv, ow, left=srv_end, height=bh,
                    color='#FFD54F', edgecolor='#F9A825', linewidth=0.5, alpha=0.7)

        # Arrows (thick)
        ax.annotate('', xy=(srv_start, y_srv + bh),
                    xytext=(before_verify, y_edge),
                    arrowprops=dict(arrowstyle='->', color='#90CAF9',
                                   linewidth=1.5, alpha=0.6))
        ax.annotate('', xy=(after_verify, y_edge),
                    xytext=(srv_end, y_srv + bh),
                    arrowprops=dict(arrowstyle='->', color='#42A5F5',
                                   linewidth=1.5, alpha=0.6))

        # Proactive accepted marker
        if prev_proactive:
            ax.plot(draft_start, y_edge + bh / 2 + 0.1, '^',
                    color='#7B1FA2', markersize=8, zorder=5)

    # Render prefill server events (orange) — matches what client logged with prefill > 0
    for i_s, s in enumerate(steps):
        t = s['target']
        if t.get('prefill', 0) <= 0:
            continue
        off = _bl_offsets[i_s] / 1000
        before_verify = t.get('abs_before_verify', 0) / 1000 + off
        after_verify = t.get('abs_after_verify', 0) / 1000 + off
        server_ms = t.get('server_e2e_ms', 50)
        if before_verify > end_s or after_verify < start_s:
            continue
        rtt = after_verify - before_verify
        ow = max(0, (rtt - server_ms / 1000) / 2)
        srv_start = before_verify + ow
        ax.barh(y_srv, server_ms / 1000, left=srv_start, height=bh,
                color='#FF9800', edgecolor='#E65100', linewidth=0.8, alpha=0.85)

    # Query boundaries
    _bl_query_tok = {}
    for i_s, s in enumerate(steps):
        req = s.get('req_idx', 0)
        if req not in _bl_query_tok:
            _bl_query_tok[req] = True
            off = _bl_offsets[i_s] / 1000
            av = s['target'].get('abs_after_verify', 0) / 1000 + off
            if start_s - 0.5 < av < end_s + 0.5:
                ax.axvline(x=av, color='#FF9800', linewidth=1.5,
                           linestyle='--', alpha=0.7, zorder=4)
                ax.text(av + 0.03, 0.7, f'q{req}',
                        fontsize=12, color='#E65100', fontweight='bold', va='center',
                        bbox=dict(facecolor='white', edgecolor='#FF9800',
                                 alpha=0.85, pad=2, boxstyle='round,pad=0.3'),
                        zorder=6)

    ax.set_xlim(start_s - 0.05, end_s)
    ax.set_ylim(-0.5, 1.9)
    ax.set_yticks([y_srv, y_edge])
    ax.set_yticklabels(['Server', 'Edge'], fontsize=22, fontweight='bold')
    ax.set_xlabel('Time (s)', fontsize=20)
    # Title omitted — slide title replaces it
    ax.tick_params(axis='x', labelsize=18)
    from matplotlib.ticker import MultipleLocator
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.grid(True, alpha=0.2, axis='x')

    legend = [
        mpatches.Patch(color='#4CAF50', label='Draft tree (edge)'),
        mpatches.Patch(color='#AB47BC', label='Proactive draft'),
        mpatches.Patch(color='#FFD54F', label='Network RTT'),
        mpatches.Patch(color='#FF9800', label='Server prefill'),
        mpatches.Patch(color='#2196F3', label='Server verify'),
    ]
    ax.legend(handles=legend, loc='upper right', fontsize=16, ncol=4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f'Saved: {out_path}')


def _get_abs(step, key, offset_ms):
    """Get abs_* value adjusted to global time."""
    v = step.get('target', {}).get(key, 0)
    return v + offset_ms if v > 0 else 0


def plot_pipeline_slide(cli_path, srv_path, out_path, window_s=5.0, start_s=0.0):
    """Pipeline timeline with slide-ready visuals.

    Uses same matching logic as plot_abs_timeline.py (proven correct),
    with slide-style additions: yellow RTT blocks, thicker arrows,
    no cumulative token counts, cleaner legend.
    """
    with open(cli_path) as f:
        cli_lines = [json.loads(l) for l in f if l.strip()]
    with open(srv_path) as f:
        srv_lines = [json.loads(l) for l in f if l.strip()]

    pipeline_t0 = compute_pipeline_t0(cli_lines)

    bootstraps = [l for l in cli_lines if l.get('target', {}).get('phase') == 'bootstrap']
    async_steps = [l for l in cli_lines if l.get('target', {}).get('phase') == 'async']
    _bs_offsets = [_globalize_abs(bs, pipeline_t0) for bs in bootstraps]
    _as_offsets = [_globalize_abs(s, pipeline_t0) for s in async_steps]

    # --- Parse server events with edge time ---
    srv_trees = []
    srv_targets = []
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
    cli_tree_sends = []
    for i_bs, bs in enumerate(bootstraps):
        off = _bs_offsets[i_bs]
        cli_tree_sends.append(bs['target'].get('abs_tree_sent', 0) + off)
    for i_s, s in enumerate(async_steps):
        t = s['target']
        off = _as_offsets[i_s]
        if t.get('abs_tree_sent', 0) > 0:
            cli_tree_sends.append(t['abs_tree_sent'] + off)
        fc = t.get('fill_count', 0)
        if fc > 0:
            bsg = t.get('abs_bsg_end', 0) + off
            log = t.get('abs_log', 0) + off
            fd = (log - bsg) / fc if fc > 0 else 0
            for fi in range(fc):
                cli_tree_sends.append(bsg + fi * fd + 3)

    # --- Match server tree events to server target events ---
    matched = []
    tgt_queue = list(srv_targets)
    tgt_qi = 0
    cli_send_i = 0

    for i, te in enumerate(srv_trees):
        tgt = None
        is_prefill_tree = False
        if te['action'] == 'accept' and tgt_qi < len(tgt_queue):
            tgt = tgt_queue[tgt_qi]
            tgt_qi += 1
            is_prefill_tree = tgt.get('prefill', False)
        cli_sent = cli_tree_sends[cli_send_i] if cli_send_i < len(cli_tree_sends) else None
        cli_send_i += 1
        matched.append((te, cli_sent, tgt))

    srv_tgt_nopre = [t for t in srv_targets if not t.get('prefill')]

    # --- Match accepted targets to async steps by TEMPORAL proximity per-query ---
    # Each step's recv is ~50-150ms after its corresponding server target ends.
    # We pair greedily within each query: for each step, find the closest
    # earlier-or-equal target within ±300ms that hasn't been used yet.
    tgt_to_step = {}
    prefill_indices = [i for i, t in enumerate(srv_targets) if t.get('prefill')]
    query_targets = []
    for qi, p_idx in enumerate(prefill_indices):
        next_p = prefill_indices[qi + 1] if qi + 1 < len(prefill_indices) else len(srv_targets)
        slice_targets = [t for t in srv_targets[p_idx + 1:next_p] if not t.get('prefill')]
        query_targets.append(slice_targets)

    from collections import OrderedDict
    steps_by_req = OrderedDict()
    for s in async_steps:
        steps_by_req.setdefault(s.get('req_idx', 0), []).append(s)
    req_id_order = list(steps_by_req.keys())

    for qi, qts in enumerate(query_targets):
        if qi >= len(req_id_order):
            break
        qsteps = steps_by_req[req_id_order[qi]]
        # Compute step recv_ms in same frame
        step_recv = []
        for s in qsteps:
            off = _globalize_abs(s, pipeline_t0)
            step_recv.append(s['target'].get('abs_recv', 0) + off)
        # Greedy: for each step (in order), find best target (still unused, recv-target gap in [10, 300])
        used = set()
        for si, recv in enumerate(step_recv):
            best_ti = None; best_diff = 9999
            for ti, tgt in enumerate(qts):
                if ti in used: continue
                gap = recv - tgt['edge_ms']
                if 10 <= gap <= 400 and gap < best_diff:
                    best_diff = gap
                    best_ti = ti
            if best_ti is not None:
                tgt_to_step[id(qts[best_ti])] = qsteps[si]
                used.add(best_ti)

    # --- Draw ---
    end_s = start_s + window_s
    fig, ax = plt.subplots(figsize=(28, 6))
    y_edge, y_srv, bh = 1.0, 0.0, 0.35

    def ms(v): return v / 1000
    def in_w(v_ms): return start_s * 1000 - 100 <= v_ms <= end_s * 1000 + 100

    # Pre-check which steps' fills are wasted
    _fills_wasted = set()
    for i_s in range(len(async_steps) - 1):
        next_valid = async_steps[i_s + 1].get('target', {}).get('speculation_valid', True)
        if not next_valid:
            _fills_wasted.add(i_s)

    # === EDGE: Bootstrap blocks (per-query initial trees) ===
    for i_bs, bs in enumerate(bootstraps):
        t = bs['target']
        off = _bs_offsets[i_bs]
        send_s = ms(t.get('abs_send_start', 0) + off)
        tree_sent_s = ms(t.get('abs_tree_sent', 0) + off)
        bsg_end_s = ms(t.get('abs_bsg_end', 0) + off)
        if not in_w(send_s * 1000) and not in_w(bsg_end_s * 1000):
            continue
        # Build+Send (light green)
        if tree_sent_s > send_s + 0.0005:
            ax.barh(y_edge, tree_sent_s - send_s, left=send_s, height=bh,
                    color='#81C784', edgecolor='#388E3C', linewidth=0.5, alpha=0.7)
        # Spec+Grow (green)
        if bsg_end_s > tree_sent_s + 0.001:
            ax.barh(y_edge, bsg_end_s - tree_sent_s, left=tree_sent_s, height=bh,
                    color='#81C784', edgecolor='#2E7D32', linewidth=0.8, alpha=0.8)

    # === EDGE: Prefill draft blocks (phase=B prefill steps) ===
    # Pipeline mode logs prefill steps with phase=B (baseline-style). They contain
    # the actual draft prefill work at query boundaries. Without rendering them
    # the edge bar looks empty when really it's running draft prefill.
    prefill_steps = [l for l in cli_lines if l.get('target', {}).get('prefill') == 1
                     and l.get('target', {}).get('phase') == 'B']
    for ps in prefill_steps:
        t = ps['target']
        d_e2e = ps.get('draft', {}).get('end_to_end', 0)
        ts_wall = parse_ts(ps['timestamp'])
        log_ms = (ts_wall - pipeline_t0) * 1000
        t_e2e = t.get('end_to_end', 0)
        draft_end_ms = log_ms - t_e2e
        draft_start_ms = draft_end_ms - d_e2e
        # Draft prefill block (orange)
        if d_e2e > 0.5 and (in_w(draft_start_ms) or in_w(draft_end_ms)):
            ax.barh(y_edge, ms(d_e2e), left=ms(draft_start_ms), height=bh,
                    color='#FFB74D', edgecolor='#EF6C00', linewidth=0.8, alpha=0.95,
                    zorder=3)
        # Proactive draft block (purple) — runs in parallel with prefill verify roundtrip
        pd = t.get('proactive_draft', 0)
        if pd > 0.5:
            # Starts after prefill draft completes (= when verify request sent)
            pd_start_ms = draft_end_ms
            pd_end_ms = pd_start_ms + pd
            if in_w(pd_start_ms) or in_w(pd_end_ms):
                ax.barh(y_edge, ms(pd), left=ms(pd_start_ms), height=bh,
                        color='#AB47BC', edgecolor='#7B1FA2', linewidth=0.5, alpha=0.7,
                        zorder=3)

    # === EDGE: Async step blocks ===
    for i_s, s in enumerate(async_steps):
        t = s['target']
        off = _as_offsets[i_s]
        recv = t.get('abs_recv', 0) + off
        if not in_w(recv): continue

        recv_s = ms(recv)
        proc_s = ms(t.get('process_ms', 0))
        rb_s = ms(t.get('rollback_ms', 0))
        valid = t.get('speculation_valid', False)
        send_s = ms(t.get('abs_send_start', 0) + off)
        tree_sent_s = ms(t.get('abs_tree_sent', 0) + off)
        bsg_end_s = ms(t.get('abs_bsg_end', 0) + off)
        log_s = ms(t.get('abs_log', 0) + off)
        fill_count = t.get('fill_count', 0)
        fills_wasted = (i_s in _fills_wasted)

        # Rollback (RED) — KV cache update after break. Actual width is tiny (~1ms),
        # use min 3ms for visibility.
        if rb_s > 0.0001:
            rb_draw = max(rb_s, 0.003)
            ax.barh(y_edge, rb_draw, left=recv_s + proc_s, height=bh,
                    color='#E53935', edgecolor='#B71C1C', linewidth=1.0, alpha=1.0,
                    zorder=4)
        # Build+Send block — for break, this is FRESH TREE build (depth 3, purple).
        # For valid, it's just build_verify_request (light green).
        if tree_sent_s > 0 and tree_sent_s - send_s > 0.0005:
            if not valid:
                # break: this gap is fresh tree (grow + build_verify), color PURPLE
                ax.barh(y_edge, tree_sent_s - send_s, left=send_s, height=bh,
                        color='#AB47BC', edgecolor='#6A1B9A', linewidth=0.8, alpha=0.95)
            else:
                ax.barh(y_edge, tree_sent_s - send_s, left=send_s, height=bh,
                        color='#81C784', edgecolor='#388E3C', linewidth=0.5,
                        alpha=0.2 if fills_wasted else 0.7)
        # Spec+Grow (green)
        if bsg_end_s > tree_sent_s + 0.001:
            ax.barh(y_edge, bsg_end_s - tree_sent_s, left=tree_sent_s, height=bh,
                    color='#81C784', edgecolor='#2E7D32', linewidth=0.8,
                    alpha=0.2 if fills_wasted else 0.8)
        # Fill trees
        if fill_count > 0 and log_s > bsg_end_s:
            fd = (log_s - bsg_end_s) / fill_count
            for fi in range(fill_count):
                fl = bsg_end_s + fi * fd
                bp = min(0.005, fd * 0.06)
                ax.barh(y_edge, fd, left=fl, height=bh,
                        color='#81C784', edgecolor='#388E3C', linewidth=0.6,
                        alpha=0.15 if fills_wasted else 0.65)
        # Valid/Break markers
        mk, mc = ('^', '#2E7D32') if valid else ('v', '#D32F2F')
        ax.plot(recv_s, y_edge + bh / 2 + 0.12, mk, color=mc, markersize=9, zorder=5)

    # === SERVER: All events from wall-clock ===
    # Pre-build per-query async step lookup for prefill return arrow
    from collections import OrderedDict
    _steps_by_q = OrderedDict()
    for _i, _s in enumerate(async_steps):
        _steps_by_q.setdefault(_s.get('req_idx'), []).append((_i, _s))
    _q_keys = list(_steps_by_q.keys())

    _prefill_starts = []
    _pf_seen = 0  # ALL prefills counted (in/out of window) for query alignment
    for te, cli_sent, tgt in matched:
        action = te['action']
        te_edge = te['edge_ms']

        # Prefill: orange block on server. Pipeline mode sends prefill via async
        # path so render send/return arrows like fills.
        # Also use prefill start as query boundary marker.
        if action == 'accept' and tgt is not None and tgt.get('prefill'):
            _pf_idx = _pf_seen  # this prefill's index across ALL queries
            _pf_seen += 1
            srv_start = te_edge
            srv_end_ms = tgt['edge_ms']
            block_dur = srv_end_ms - srv_start

            # Skip rendering if entirely out of window, but counter already advanced
            if not (in_w(srv_start) or in_w(srv_end_ms)):
                continue

            ax.barh(y_srv, ms(max(1, block_dur)), left=ms(srv_start), height=bh,
                    color='#FF9800', edgecolor='#E65100', linewidth=0.8, alpha=0.85)
            _prefill_starts.append(ms(srv_start))

            # Network send RTT (yellow) + send arrow (edge → server)
            best_cli = None
            best_diff = 999
            for cs in cli_tree_sends:
                d = srv_start - cs
                if 10 < d < 500 and d < best_diff:
                    best_diff = d
                    best_cli = cs
            if best_cli is not None and (in_w(best_cli) or in_w(srv_start)):
                send_dur = srv_start - best_cli
                ax.barh(y_srv, ms(send_dur), left=ms(best_cli), height=bh,
                        color='#FFD54F', edgecolor='#F9A825', linewidth=0.5, alpha=0.7)
                ax.annotate('', xy=(ms(srv_start), y_srv + bh),
                            xytext=(ms(best_cli), y_edge),
                            arrowprops=dict(arrowstyle='->', color='#90CAF9',
                                           linewidth=1.5, alpha=0.5),
                            annotation_clip=True)

            # Return arrow + RTT block: Nth prefill ↔ Nth query in async_steps order.
            if _pf_idx < len(_q_keys):
                _i, _first_async_for_q = _steps_by_q[_q_keys[_pf_idx]][0]
                _first_async_off = _as_offsets[_i]
                recv_ms = _first_async_for_q['target'].get('abs_recv', 0) + _first_async_off
                if (in_w(recv_ms) or in_w(srv_end_ms)) and 0 < recv_ms - srv_end_ms < 500:
                    ret_dur = recv_ms - srv_end_ms
                    ax.barh(y_srv, ms(ret_dur), left=ms(srv_end_ms), height=bh,
                            color='#FFD54F', edgecolor='#F9A825', linewidth=0.5, alpha=0.7)
                    ax.annotate('', xy=(ms(recv_ms), y_edge),
                                xytext=(ms(srv_end_ms), y_srv + bh),
                                arrowprops=dict(arrowstyle='->', color='#42A5F5',
                                               linewidth=1.5, alpha=0.6),
                                annotation_clip=True)
            continue

        # Non-prefill: apply window filter
        if not in_w(te_edge): continue

        if action == 'accept' and tgt is not None and not tgt.get('prefill'):
            srv_start = te_edge
            srv_end_ms = tgt['edge_ms']
            block_dur = srv_end_ms - srv_start

            step = tgt_to_step.get(id(tgt))
            is_wasted = (step is None)

            # Server verify block with gap
            gap_ms = 2
            draw_start = srv_start + gap_ms / 2
            draw_dur = max(1, block_dur - gap_ms)
            srv_color = '#EF5350' if is_wasted else '#2196F3'
            srv_alpha = 0.5 if is_wasted else 0.9
            ax.barh(y_srv, ms(draw_dur), left=ms(draw_start), height=bh,
                    color=srv_color, edgecolor='#1565C0', linewidth=0.8, alpha=srv_alpha)

            # Network send RTT (yellow block before server)
            best_cli = None
            best_diff = 999
            for cs in cli_tree_sends:
                d = srv_start - cs
                if 10 < d < 500 and d < best_diff:
                    best_diff = d
                    best_cli = cs
            if best_cli is not None and (in_w(best_cli) or in_w(srv_start)):
                send_dur = srv_start - best_cli
                ax.barh(y_srv, ms(send_dur), left=ms(best_cli), height=bh,
                        color='#FFD54F', edgecolor='#F9A825', linewidth=0.5, alpha=0.7)
                arrow_color = '#EF9A9A' if is_wasted else '#90CAF9'
                ax.annotate('', xy=(ms(srv_start), y_srv + bh),
                            xytext=(ms(best_cli), y_edge),
                            arrowprops=dict(arrowstyle='->', color=arrow_color,
                                           linewidth=1.5, alpha=0.4 if is_wasted else 0.5),
                            annotation_clip=True)

            # Return arrow + RTT block (only for used results)
            if step is not None:
                step_idx_in_async = next(
                    (i for i, s in enumerate(async_steps) if id(s) == id(step)), None)
                step_off = _as_offsets[step_idx_in_async] if step_idx_in_async is not None else 0
                recv_ms = step['target']['abs_recv'] + step_off
                if (in_w(recv_ms) or in_w(srv_end_ms)) and 0 < recv_ms - srv_end_ms < 300:
                    ret_dur = recv_ms - srv_end_ms
                    ax.barh(y_srv, ms(ret_dur), left=ms(srv_end_ms), height=bh,
                            color='#FFD54F', edgecolor='#F9A825', linewidth=0.5, alpha=0.7)
                    ax.annotate('', xy=(ms(recv_ms), y_edge),
                                xytext=(ms(srv_end_ms), y_srv + bh),
                                arrowprops=dict(arrowstyle='->', color='#42A5F5',
                                               linewidth=1.5, alpha=0.6),
                                annotation_clip=True)

        elif action == 'gate_reject':
            ax.barh(y_srv, 0.004, left=ms(te_edge), height=bh,
                    color='#FF5252', edgecolor='#D32F2F', linewidth=0.5, alpha=0.85)
            ax.plot(ms(te_edge) + 0.002, y_srv + bh / 2, 'x',
                    color='#B71C1C', markersize=9, markeredgewidth=2.5, zorder=5)
            best_cli = None
            best_diff = 999
            for cs in cli_tree_sends:
                d = te_edge - cs
                if 10 < d < 500 and d < best_diff:
                    best_diff = d
                    best_cli = cs
            if best_cli is not None and (in_w(best_cli) or in_w(te_edge)):
                ax.annotate('', xy=(ms(te_edge), y_srv + bh),
                            xytext=(ms(best_cli), y_edge),
                            arrowprops=dict(arrowstyle='->', color='#EF9A9A',
                                           linewidth=0.8, alpha=0.3),
                            annotation_clip=True)

        elif action == 'chain_reject':
            ax.barh(y_srv, 0.003, left=ms(te_edge), height=bh,
                    color='#FF8A65', edgecolor='#E64A19', linewidth=0.3, alpha=0.7)

    # Query boundaries — anchored at EDGE prefill start (= bootstrap.abs_grow_start).
    # Phase2 pipeline mode: bootstrap IS the prefill, so abs_grow_start = first edge work.
    # Earlier modes: bootstrap follows _cycle(prefill=True), still close to query start.
    _edge_q_starts = []
    for bs in bootstraps:
        ags = bs['target'].get('abs_grow_start', None)
        if ags is None:
            continue
        off = _globalize_abs(bs, pipeline_t0)
        _edge_q_starts.append((ms(ags + off), bs.get('req_idx', None)))
    # Dedupe per req (some configs log multiple bootstraps per query)
    _seen_req = set()
    _q_starts_unique = []
    for s, ri in _edge_q_starts:
        if ri in _seen_req:
            continue
        _seen_req.add(ri)
        _q_starts_unique.append((s, ri))
    for ps, req in _q_starts_unique:
        if not in_w(ps * 1000):
            continue
        ax.axvline(x=ps, color='#FF9800', linewidth=1.5,
                   linestyle='--', alpha=0.7, zorder=4)
        label = f'q{req}' if req is not None else 'q?'
        ax.text(ps + 0.03, 0.7, label,
                fontsize=12, color='#E65100', fontweight='bold', va='center',
                bbox=dict(facecolor='white', edgecolor='#FF9800',
                         alpha=0.85, pad=2, boxstyle='round,pad=0.3'),
                zorder=6)

    ax.set_xlim(start_s - 0.05, end_s)
    ax.set_ylim(-0.5, 1.9)
    ax.set_yticks([y_srv, y_edge])
    ax.set_yticklabels(['Server', 'Edge'], fontsize=22, fontweight='bold')
    ax.set_xlabel('Time (s)', fontsize=20)
    # Title omitted — slide title replaces it
    ax.tick_params(axis='x', labelsize=18)
    from matplotlib.ticker import MultipleLocator
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.grid(True, alpha=0.2, axis='x')

    legend = [
        mpatches.Patch(color='#4CAF50', label='Tree build (edge)'),
        mpatches.Patch(color='#81C784', label='Grow/Fill (edge)'),
        mpatches.Patch(color='#FFB74D', label='Draft prefill (edge)'),
        mpatches.Patch(color='#E53935', label='Rollback'),
        mpatches.Patch(color='#AB47BC', label='Fresh tree (after break)'),
        mpatches.Patch(color='#FFD54F', label='Network RTT'),
        mpatches.Patch(color='#FF9800', label='Server prefill'),
        mpatches.Patch(color='#2196F3', label='Server verify'),
        mpatches.Patch(color='#EF5350', label='Verify (wasted)'),
        plt.Line2D([0], [0], marker='^', color='#2E7D32', linestyle='', markersize=12, label='Valid'),
        plt.Line2D([0], [0], marker='v', color='#D32F2F', linestyle='', markersize=12, label='Break'),
        plt.Line2D([0], [0], marker='x', color='#B71C1C', linestyle='', markersize=12,
                   markeredgewidth=2.5, label='Gate reject'),
    ]
    ax.legend(handles=legend, loc='upper right', fontsize=11, ncol=5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python script/plot_slide_timeline.py <client.jsonl> <server.jsonl|baseline> [out.png] [window_s] [start_s]")
        sys.exit(1)

    cli_path = sys.argv[1]
    srv_arg = sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else 'docs/slide_timeline.png'
    window_s = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
    start_s = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0

    if srv_arg == 'baseline':
        plot_baseline_slide(cli_path, out_path, window_s, start_s)
    else:
        plot_pipeline_slide(cli_path, srv_arg, out_path, window_s, start_s)
