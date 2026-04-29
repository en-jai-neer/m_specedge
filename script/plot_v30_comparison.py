"""Plot BL12 vs v30 Final comparison bar charts.

Generates 4 subplots: Throughput, End-to-End time, Server Utilization, Accuracy.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

datasets = ['GSM8K', 'MATH500', 'SpecBench', 'IFEval', 'HumanEval', 'MMLU-Pro']

# BL12 data
bl12_tps   = [37.6, 44.1, 23.9, 19.2, 38.3, 31.8]
bl12_e2e   = [399.7, 466.4, 287.7, 778.6, 76.9, 59.2]
bl12_acc   = [92.9, 76.8, None, 100.0, 51.8, 44.6]
bl12_util  = [56.4, 58.1, 53.6, 53.2, 54.6, 53.2]  # cost-based: fwd + lat + gate

# v30 data
v30_tps    = [40.2, 45.5, 26.5, 20.6, 41.2, 33.3]
v30_e2e    = [377.9, 457.1, 265.0, 726.6, 74.5, 63.2]
v30_acc    = [91.1, 73.2, None, 100.0, 53.6, 44.6]
v30_util   = [78.5, 83.0, 68.9, 66.9, 68.2, 63.0]
v30_rej    = [20, 15, 35, 42, 21, 30]  # gate reject rate %

# Deltas
delta_tps = [(v - b) / b * 100 for v, b in zip(v30_tps, bl12_tps)]
delta_e2e = [(v - b) / b * 100 for v, b in zip(v30_e2e, bl12_e2e)]
delta_util = [v - b for v, b in zip(v30_util, bl12_util)]

x = np.arange(len(datasets))
width = 0.35

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# --- Throughput ---
ax = axes[0, 0]
bars1 = ax.bar(x - width/2, bl12_tps, width, label='BL12 (baseline)', color='#4A90D9', edgecolor='white')
bars2 = ax.bar(x + width/2, v30_tps, width, label='v30 Pipeline', color='#E85D4A', edgecolor='white')
for bar, d in zip(bars2, delta_tps):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'+{d:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold',
            color='#2d8a2d')
ax.set_ylabel('Throughput (tok/s)', fontsize=12)
ax.set_title('Throughput', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=10)
ax.legend(fontsize=10)
ax.set_ylim(0, max(max(bl12_tps), max(v30_tps)) * 1.18)
ax.grid(axis='y', alpha=0.3)

# --- End-to-End Time ---
ax = axes[0, 1]
bars1 = ax.bar(x - width/2, bl12_e2e, width, label='BL12 (baseline)', color='#4A90D9', edgecolor='white')
bars2 = ax.bar(x + width/2, v30_e2e, width, label='v30 Pipeline', color='#E85D4A', edgecolor='white')
for bar, d in zip(bars2, delta_e2e):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f'{d:+.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold',
            color='#2d8a2d' if d < 0 else '#cc0000')
ax.set_ylabel('End-to-End Time (s)', fontsize=12)
ax.set_title('End-to-End Time', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=10)
ax.legend(fontsize=10)
ax.set_ylim(0, max(max(bl12_e2e), max(v30_e2e)) * 1.15)
ax.grid(axis='y', alpha=0.3)

# --- Server Utilization ---
ax = axes[1, 0]
bars1 = ax.bar(x - width/2, bl12_util, width, label='BL12 (baseline)', color='#4A90D9', edgecolor='white')
bars2 = ax.bar(x + width/2, v30_util, width, label='v30 Pipeline', color='#E85D4A', edgecolor='white')
for bar, d, r in zip(bars2, delta_util, v30_rej):
    color = '#2d8a2d' if d > 0 else '#cc0000'
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{d:+.1f}pp', ha='center', va='bottom', fontsize=9, fontweight='bold',
            color=color)
# Add gate reject rate as text below bars
for i, (bar, r) in enumerate(zip(bars2, v30_rej)):
    ax.text(bar.get_x() + bar.get_width()/2, 1.5,
            f'rej:{r}%', ha='center', va='bottom', fontsize=7, color='#666',
            fontstyle='italic')
ax.set_ylabel('Server Utilization (%)', fontsize=12)
ax.set_title('Server Utilization (cost-based)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=10)
ax.legend(fontsize=10)
ax.set_ylim(0, 100)
ax.grid(axis='y', alpha=0.3)

# --- Accuracy ---
ax = axes[1, 1]
acc_ds = [d for d, a in zip(datasets, bl12_acc) if a is not None]
acc_x = np.arange(len(acc_ds))
acc_bl = [a for a in bl12_acc if a is not None]
acc_v30 = [a for a in v30_acc if a is not None]

bars1 = ax.bar(acc_x - width/2, acc_bl, width, label='BL12 (baseline)', color='#4A90D9', edgecolor='white')
bars2 = ax.bar(acc_x + width/2, acc_v30, width, label='v30 Pipeline', color='#E85D4A', edgecolor='white')
for bar, v in zip(bars1, acc_bl):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{v:.1f}', ha='center', va='bottom', fontsize=8, color='#4A90D9')
for bar, v in zip(bars2, acc_v30):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{v:.1f}', ha='center', va='bottom', fontsize=8, color='#E85D4A')
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Accuracy', fontsize=14, fontweight='bold')
ax.set_xticks(acc_x)
ax.set_xticklabels(acc_ds, fontsize=10)
ax.legend(fontsize=10)
ax.set_ylim(0, 110)
ax.grid(axis='y', alpha=0.3)

plt.suptitle('SpecEdge: BL12 Baseline vs v30 Pipeline (beam=5, bb3, +50ms latency)',
             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('docs/v30_bl12_comparison.png', dpi=150, bbox_inches='tight')
print("Saved docs/v30_bl12_comparison.png")
