"""Plot BL12 vs v30 comparison: bb5, chain 567, chain 5789.

Generates 2x2: Throughput, End-to-End, Server Utilization, Accuracy.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

datasets = ['GSM8K', 'MATH500', 'SpecBench', 'IFEval', 'HumanEval', 'MMLU-Pro']

# Data
bl12_tps   = [37.6, 44.1, 23.9, 14.5, 38.3, 29.7]
bb5_tps    = [40.2, 45.5, 26.5, 20.6, 41.2, 33.3]
c567_tps   = [40.5, 45.4, 26.5, 20.6, 40.5, 33.1]
c5789_tps  = [39.7, 45.0, 26.4, 20.6, 39.3, 32.8]

bl12_e2e   = [399.7, 466.4, 287.7, 778.6, 76.9, 59.2]
bb5_e2e    = [377.9, 457.1, 265.0, 726.6, 74.5, 63.2]

bl12_util  = [56.4, 58.1, 53.6, 53.2, 54.6, 53.2]
bb5_util   = [78.5, 83.0, 68.9, 66.9, 68.2, 63.0]
c567_util  = [74.9, 77.3, 68.6, 67.0, 66.6, 61.3]
c5789_util = [70.8, 71.5, 67.6, 66.7, 64.2, 59.5]

bl12_acc   = [92.9, 76.8, None, 100.0, 51.8, 44.6]
bb5_acc    = [91.1, 73.2, None, 100.0, 53.6, 44.6]

x = np.arange(len(datasets))
width = 0.2

colors = {'BL12': '#4A90D9', 'bb5': '#E85D4A', 'c567': '#2ECC71', 'c5789': '#F39C12'}

fig, axes = plt.subplots(2, 2, figsize=(18, 13))

# --- Throughput ---
ax = axes[0, 0]
ax.bar(x - 1.5*width, bl12_tps, width, label='BL12', color=colors['BL12'], edgecolor='white')
b2 = ax.bar(x - 0.5*width, bb5_tps, width, label='bb5 (fixed)', color=colors['bb5'], edgecolor='white')
b3 = ax.bar(x + 0.5*width, c567_tps, width, label='chain 567', color=colors['c567'], edgecolor='white')
b4 = ax.bar(x + 1.5*width, c5789_tps, width, label='chain 5789', color=colors['c5789'], edgecolor='white')
for bar, bl in zip(b2, bl12_tps):
    d = (bar.get_height() - bl) / bl * 100
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'+{d:.0f}%', ha='center', va='bottom', fontsize=7, fontweight='bold', color=colors['bb5'])
ax.set_ylabel('Throughput (tok/s)', fontsize=12)
ax.set_title('Throughput', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=10)
ax.legend(fontsize=9, loc='upper left')
ax.set_ylim(0, max(bb5_tps) * 1.18)
ax.grid(axis='y', alpha=0.3)

# --- End-to-End Time (bb5 only vs BL12) ---
ax = axes[0, 1]
delta_e2e = [(v - b) / b * 100 for v, b in zip(bb5_e2e, bl12_e2e)]
b1 = ax.bar(x - width/2, bl12_e2e, width*2, label='BL12', color=colors['BL12'], edgecolor='white')
b2 = ax.bar(x + width/2, bb5_e2e, width*2, label='bb5 Pipeline', color=colors['bb5'], edgecolor='white')
for bar, d in zip(b2, delta_e2e):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            f'{d:+.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold',
            color='#2d8a2d' if d < 0 else '#cc0000')
ax.set_ylabel('End-to-End Time (s)', fontsize=12)
ax.set_title('End-to-End Time', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=10)
ax.legend(fontsize=10)
ax.set_ylim(0, max(bl12_e2e) * 1.15)
ax.grid(axis='y', alpha=0.3)

# --- Server Utilization ---
ax = axes[1, 0]
ax.bar(x - 1.5*width, bl12_util, width, label='BL12', color=colors['BL12'], edgecolor='white')
b2 = ax.bar(x - 0.5*width, bb5_util, width, label='bb5 (fixed)', color=colors['bb5'], edgecolor='white')
b3 = ax.bar(x + 0.5*width, c567_util, width, label='chain 567', color=colors['c567'], edgecolor='white')
b4 = ax.bar(x + 1.5*width, c5789_util, width, label='chain 5789', color=colors['c5789'], edgecolor='white')
for bar, bl in zip(b2, bl12_util):
    d = bar.get_height() - bl
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'+{d:.0f}', ha='center', va='bottom', fontsize=7, fontweight='bold', color=colors['bb5'])
ax.set_ylabel('Server Utilization (%)', fontsize=12)
ax.set_title('Server Utilization (cost-based)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=10)
ax.legend(fontsize=9, loc='upper left')
ax.set_ylim(0, 100)
ax.grid(axis='y', alpha=0.3)

# --- Accuracy (bb5 only vs BL12) ---
ax = axes[1, 1]
acc_ds = [d for d, a in zip(datasets, bl12_acc) if a is not None]
acc_x = np.arange(len(acc_ds))
acc_bl = [a for a in bl12_acc if a is not None]
acc_bb = [a for a in bb5_acc if a is not None]
b1 = ax.bar(acc_x - width, acc_bl, width*2, label='BL12', color=colors['BL12'], edgecolor='white')
b2 = ax.bar(acc_x + width, acc_bb, width*2, label='bb5 Pipeline', color=colors['bb5'], edgecolor='white')
for bar, v in zip(b1, acc_bl):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{v:.1f}', ha='center', va='bottom', fontsize=8, color=colors['BL12'])
for bar, v in zip(b2, acc_bb):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{v:.1f}', ha='center', va='bottom', fontsize=8, color=colors['bb5'])
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Accuracy', fontsize=14, fontweight='bold')
ax.set_xticks(acc_x)
ax.set_xticklabels(acc_ds, fontsize=10)
ax.legend(fontsize=10)
ax.set_ylim(0, 110)
ax.grid(axis='y', alpha=0.3)

plt.suptitle('SpecEdge: BL12 vs Pipeline Configs (beam=5, bb3, +50ms latency)',
             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('docs/pipeline/v30_bl12_comparison.png', dpi=150, bbox_inches='tight')
print("Saved docs/pipeline/v30_bl12_comparison.png")
