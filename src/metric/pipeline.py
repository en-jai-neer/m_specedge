"""Pipeline verification metrics.

Usage:
  python src/metric/pipeline.py -d result/demo/v30_final_gsm8k
  python src/metric/pipeline.py -d result/demo/v30_final_gsm8k result/demo/v26_bl12_gsm8k
  python src/metric/pipeline.py -d result/demo/v30_final_* --sort tps
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ADD_LAT_S = 0.050


def parse_ts(t):
    if isinstance(t, (int, float)):
        return float(t)
    return datetime.fromisoformat(t).timestamp()


def analyze_client(result_dir: Path):
    cli_path = result_dir / "client_0.jsonl"
    log_path = result_dir / "client_0.log"
    if not cli_path.exists():
        return None

    steps = [json.loads(l) for l in open(cli_path)]
    step_entries = [s for s in steps if "step_idx" in s]
    if len(step_entries) < 2:
        return None

    total_tok = sum(s.get("num_accepted_tokens", 0) for s in step_entries)

    # Per-query wall time (excludes inter-query gaps)
    by_req = defaultdict(list)
    for s in step_entries:
        ri = s.get("req_idx", -1)
        if ri < 0:
            continue
        by_req[ri].append(parse_ts(s["timestamp"]))
    wall_sum = sum(max(ts) - min(ts) for ts in by_req.values() if len(ts) > 1)
    tps = total_tok / wall_sum if wall_sum > 0 else 0

    # E2E (includes inter-query gaps)
    all_ts = [parse_ts(s["timestamp"]) for s in step_entries]
    e2e = max(all_ts) - min(all_ts)

    # Accuracy
    acc_entries = [s for s in steps if "accuracy" in s]
    correct = sum(1 for a in acc_entries if a.get("accuracy", {}).get("correct"))

    # Break stats from log
    miss = partial = branch = topk = kv_corr = 0
    beam_dist = Counter()
    if log_path.exists():
        with open(log_path) as f:
            for line in f:
                if "SPEC_MISS" in line and "TOPK" not in line:
                    miss += 1
                elif "SPEC_PARTIAL" in line:
                    partial += 1
                elif "SPEC_BRANCH" in line:
                    branch += 1
                elif "SPEC_TOPK_MATCH" in line:
                    topk += 1
                elif "KV_CORRECT" in line:
                    kv_corr += 1
                m = re.search(r"Growing tree: 0 / (\d+)", line)
                if m:
                    beam_dist[int(m.group(1))] += 1

    total_breaks = miss + partial + branch
    break_rate = total_breaks / len(step_entries) * 100 if step_entries else 0

    return {
        "nq": len(by_req),
        "tok": total_tok,
        "tps": tps,
        "e2e": e2e,
        "tok_step": total_tok / len(step_entries) if step_entries else 0,
        "steps": len(step_entries),
        "acc_correct": correct,
        "acc_total": len(acc_entries),
        "break_rate": break_rate,
        "miss": miss,
        "partial": partial,
        "branch": branch,
        "topk": topk,
        "kv_corr": kv_corr,
        "beam_dist": dict(sorted(beam_dist.items())),
    }


def analyze_server(result_dir: Path, add_lat_s=None):
    srv_path = result_dir / "server.jsonl"
    if not srv_path.exists():
        return None

    if add_lat_s is None:
        add_lat_s = ADD_LAT_S

    lines = [json.loads(l) for l in open(srv_path)]
    if not lines:
        return None

    all_ts = [parse_ts(l["timestamp"]) for l in lines]
    wall_s = max(all_ts) - min(all_ts)

    fwd_entries = [l for l in lines if "target" in l]
    tree_entries = [l for l in lines if "tree" in l]
    n_prefill = sum(1 for l in fwd_entries if l["target"].get("prefill"))
    n_decode = len(fwd_entries) - n_prefill
    gate_rej = sum(
        1
        for l in tree_entries
        if l["tree"].get("action") in ("gate_reject", "chain_reject")
    )

    # Forward stats
    fwd_times = [l["target"]["forward_t"] for l in fwd_entries if not l["target"].get("prefill")]
    avg_fwd = sum(fwd_times) / len(fwd_times) if fwd_times else 0

    # Cost-based utilization (busy spans)
    spans = []
    for l in fwd_entries:
        ts_end = parse_ts(l["timestamp"])
        e2e_s = l["target"]["server_end_to_end_t"] / 1000
        spans.append((ts_end - add_lat_s - e2e_s, ts_end))
    for l in tree_entries:
        if l["tree"].get("action") in ("gate_reject", "chain_reject"):
            ts = parse_ts(l["timestamp"])
            gate_ms = l["tree"].get("gate_ms", 1.0) / 1000
            parse_ms = l["tree"].get("parse_ms", 0.5) / 1000
            spans.append((ts - add_lat_s - gate_ms - parse_ms, ts))

    spans.sort()
    if spans:
        merged = [list(spans[0])]
        for s, e in spans[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        total_busy = sum(e - s for s, e in merged)
        util = total_busy / wall_s * 100
    else:
        util = 0

    return {
        "util": util,
        "n_decode": n_decode,
        "gate_rej": gate_rej,
        "avg_fwd_ms": avg_fwd,
        "wall": wall_s,
    }


def print_results(results: list[tuple[str, dict, dict | None]], sort_key: str = None):
    if sort_key and results:
        results.sort(key=lambda r: r[1].get(sort_key, 0), reverse=True)

    # Header
    has_server = any(s is not None for _, _, s in results)
    has_breaks = any(c.get("miss", 0) > 0 for _, c, _ in results)

    hdr = f"{'Experiment':<35} {'Queries':>7} {'Tokens':>7} {'tok/s':>7} {'e2e(s)':>7} {'tok/step':>8}"
    if has_breaks:
        hdr += f" {'brk%':>6} {'miss':>5} {'part':>5} {'brnch':>5}"
    if has_server:
        hdr += f" {'util%':>6} {'trees':>6} {'g_rej':>6}"
    hdr += f" {'acc':>8}"
    print(hdr)
    print("-" * len(hdr))

    for name, c, s in results:
        acc_str = f"{c['acc_correct']}/{c['acc_total']}" if c["acc_total"] > 0 else "—"
        line = f"{name:<35} {c['nq']:>7} {c['tok']:>7} {c['tps']:>7.1f} {c['e2e']:>7.1f} {c['tok_step']:>8.2f}"
        if has_breaks:
            line += f" {c['break_rate']:>5.1f}% {c['miss']:>5} {c['partial']:>5} {c['branch']:>5}"
        if has_server:
            if s:
                line += f" {s['util']:>5.1f}% {s['n_decode']:>6} {s['gate_rej']:>6}"
            else:
                line += f" {'—':>6} {'—':>6} {'—':>6}"
        line += f" {acc_str:>8}"
        print(line)

    if c.get("beam_dist"):
        print(f"\nBeam distribution (last): {results[-1][1]['beam_dist']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline verification metrics")
    parser.add_argument(
        "-d", "--data", nargs="+", required=True,
        help="Result directory path(s) (supports glob via shell expansion)",
    )
    parser.add_argument(
        "--sort", default=None, choices=["tps", "e2e", "tok", "nq", "break_rate", "util"],
        help="Sort results by metric",
    )
    parser.add_argument(
        "--latency", type=float, default=50.0,
        help="Server additional_latency_ms for utilization calculation (default: 50)",
    )
    args = parser.parse_args()

    results = []
    for data_path in args.data:
        p = Path(data_path)
        if not p.is_dir():
            print(f"Warning: {p} is not a directory, skipping", file=sys.stderr)
            continue
        c = analyze_client(p)
        if c is None:
            print(f"Warning: {p} has no valid client data, skipping", file=sys.stderr)
            continue
        s = analyze_server(p, add_lat_s=args.latency / 1000)
        results.append((p.name, c, s))

    if not results:
        print("No valid results found.")
        sys.exit(1)

    if args.sort:
        sort_key = args.sort
        if sort_key == "util":
            results.sort(key=lambda r: r[2]["util"] if r[2] else 0, reverse=True)
        else:
            results.sort(key=lambda r: r[1].get(sort_key, 0), reverse=True)
        print_results(results)
    else:
        print_results(results)
