"""
Draw depth reduction comparison diagrams for slides.
Left: Original proactive (anchor at depth 4)
Right: Depth-reduced proactive (anchor at depth 3)
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Colors
C_PREFIX = "#4A90D9"      # blue - prefix/accepted
C_TREE = "#7BC67E"        # green - draft tree nodes
C_ANCHOR = "#FF6B6B"      # red - proactive anchor
C_PROACTIVE = "#B07CD8"   # purple - proactive tree
C_BONUS = "#FFB347"       # orange - bonus token
C_EDGE = "#555555"
C_LEAF = "#A8D8A8"        # light green - leaf nodes

def draw_node(ax, x, y, color, label="", size=0.3, fontsize=9, bold=False):
    circle = plt.Circle((x, y), size, color=color, ec=C_EDGE, linewidth=1.5, zorder=3)
    ax.add_patch(circle)
    if label:
        weight = "bold" if bold else "normal"
        ax.text(x, y, label, ha="center", va="center", fontsize=fontsize,
                fontweight=weight, zorder=4)

def draw_edge(ax, x1, y1, x2, y2, style="-", color=C_EDGE, lw=1.5):
    ax.plot([x1, x2], [y1, y2], style, color=color, linewidth=lw, zorder=1)

def draw_bracket(ax, x, y1, y2, label, side="left"):
    offset = -0.6 if side == "left" else 0.6
    ax.annotate("", xy=(x + offset, y1), xytext=(x + offset, y2),
                arrowprops=dict(arrowstyle="<->", color="#333", lw=1.5))
    ax.text(x + offset - 0.3 if side == "left" else x + offset + 0.3,
            (y1 + y2) / 2, label, ha="center", va="center", fontsize=9,
            rotation=90, color="#333")


# ============================================================
# Left: Original Proactive (depth_reduction=0)
# ============================================================
ax1.set_title("Original Proactive\n(anchor at deepest leaf)", fontsize=13, fontweight="bold", pad=15)

# Depth labels
depths_y = [6, 4.8, 3.6, 2.4, 1.2]
depth_labels = ["Prefix", "Depth 1", "Depth 2", "Depth 3", "Depth 4"]

for i, (y, label) in enumerate(zip(depths_y, depth_labels)):
    ax1.text(-1.8, y, label, ha="right", va="center", fontsize=10, color="#666")

# Prefix
draw_node(ax1, 0, 6, C_PREFIX, "P", 0.28)

# Draft tree - depth 1
for i, x in enumerate([-1.2, 0, 1.2]):
    draw_node(ax1, x, 4.8, C_TREE, f"d1.{i+1}", 0.28, fontsize=8)
    draw_edge(ax1, 0, 6 - 0.28, x, 4.8 + 0.28)

# Draft tree - depth 2
positions_d2 = [-1.8, -0.6, 0.6, 1.8]
for i, x in enumerate(positions_d2):
    draw_node(ax1, x, 3.6, C_TREE, f"d2.{i+1}", 0.28, fontsize=8)
parents_d2 = [-1.2, -1.2, 1.2, 1.2]
for i, (x, px) in enumerate(zip(positions_d2, parents_d2)):
    draw_edge(ax1, px, 4.8 - 0.28, x, 3.6 + 0.28)

# Draft tree - depth 3
positions_d3 = [-2.1, -0.9, 0.3, 1.5]
for i, x in enumerate(positions_d3):
    draw_node(ax1, x, 2.4, C_TREE, f"d3.{i+1}", 0.28, fontsize=8)
parents_d3 = [-1.8, -0.6, 0.6, 1.8]
for i, (x, px) in enumerate(zip(positions_d3, parents_d3)):
    draw_edge(ax1, px, 3.6 - 0.28, x, 2.4 + 0.28)

# Draft tree - depth 4 (leaves)
positions_d4 = [-2.4, -1.2, 0.0, 1.2]
for i, x in enumerate(positions_d4):
    c = C_ANCHOR if i == 2 else C_LEAF
    label = "ANCHOR" if i == 2 else f"d4.{i+1}"
    fs = 7 if i == 2 else 8
    draw_node(ax1, x, 1.2, c, label, 0.28, fontsize=fs, bold=(i == 2))
parents_d4 = [-2.1, -0.9, 0.3, 1.5]
for i, (x, px) in enumerate(zip(positions_d4, parents_d4)):
    draw_edge(ax1, px, 2.4 - 0.28, x, 1.2 + 0.28)

# Proactive tree from anchor (depth 4, node at x=0)
draw_node(ax1, 0, -0.1, C_BONUS, "Bonus\nToken", 0.32, fontsize=7, bold=True)
draw_edge(ax1, 0, 1.2 - 0.28, 0, -0.1 + 0.32, style="--", color=C_PROACTIVE, lw=2)

proactive_d1 = [-0.8, 0, 0.8]
for i, x in enumerate(proactive_d1):
    draw_node(ax1, x, -1.3, C_PROACTIVE, f"p.{i+1}", 0.25, fontsize=8)
    draw_edge(ax1, 0, -0.1 - 0.32, x, -1.3 + 0.25, style="--", color=C_PROACTIVE, lw=1.5)

# Label
ax1.text(2.5, -0.7, "Proactive\nTree", fontsize=11, color=C_PROACTIVE, fontweight="bold",
         ha="left", va="center")

# Match condition
ax1.text(0, -2.2, "Match: anchor == last_accepted\n       AND bonus == server_prediction",
         ha="center", va="center", fontsize=9, fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3E0", edgecolor="#FFB347"))

ax1.set_xlim(-3.5, 4)
ax1.set_ylim(-3, 7)
ax1.set_aspect("equal")
ax1.axis("off")


# ============================================================
# Right: Depth-Reduced Proactive (depth_reduction=1)
# ============================================================
ax2.set_title("Depth-Reduced Proactive\n(anchor at depth 3, confidence < threshold)", fontsize=13, fontweight="bold", pad=15)

# Depth labels
for i, (y, label) in enumerate(zip(depths_y, depth_labels)):
    ax2.text(-1.8, y, label, ha="right", va="center", fontsize=10, color="#666")

# Prefix
draw_node(ax2, 0, 6, C_PREFIX, "P", 0.28)

# Draft tree - depth 1
for i, x in enumerate([-1.2, 0, 1.2]):
    draw_node(ax2, x, 4.8, C_TREE, f"d1.{i+1}", 0.28, fontsize=8)
    draw_edge(ax2, 0, 6 - 0.28, x, 4.8 + 0.28)

# Draft tree - depth 2
for i, x in enumerate(positions_d2):
    draw_node(ax2, x, 3.6, C_TREE, f"d2.{i+1}", 0.28, fontsize=8)
for i, (x, px) in enumerate(zip(positions_d2, parents_d2)):
    draw_edge(ax2, px, 4.8 - 0.28, x, 3.6 + 0.28)

# Draft tree - depth 3 (anchor is here now)
for i, x in enumerate(positions_d3):
    c = C_ANCHOR if i == 2 else C_TREE
    label = "ANCHOR" if i == 2 else f"d3.{i+1}"
    fs = 7 if i == 2 else 8
    draw_node(ax2, x, 2.4, c, label, 0.28, fontsize=fs, bold=(i == 2))
for i, (x, px) in enumerate(zip(positions_d3, parents_d3)):
    draw_edge(ax2, px, 3.6 - 0.28, x, 2.4 + 0.28)

# Draft tree - depth 4 (existing child used as first proactive node)
for i, x in enumerate(positions_d4):
    if i == 2:
        draw_node(ax2, x, 1.2, C_PROACTIVE, "Existing\nChild", 0.32, fontsize=7, bold=True)
    else:
        draw_node(ax2, x, 1.2, C_LEAF, f"d4.{i+1}", 0.28, fontsize=8)
for i, (x, px) in enumerate(zip(positions_d4, parents_d4)):
    style = "--" if i == 2 else "-"
    color = C_PROACTIVE if i == 2 else C_EDGE
    lw = 2 if i == 2 else 1.5
    draw_edge(ax2, px, 2.4 - 0.28, x, 1.2 + 0.28, style=style, color=color, lw=lw)

# Proactive tree continues from existing child
proactive_d1 = [-0.8, 0, 0.8]
for i, x in enumerate(proactive_d1):
    draw_node(ax2, x, -0.1, C_PROACTIVE, f"p.{i+1}", 0.25, fontsize=8)
    draw_edge(ax2, 0, 1.2 - 0.32, x, -0.1 + 0.25, style="--", color=C_PROACTIVE, lw=1.5)

# Bonus token added separately
draw_node(ax2, 2.2, -0.1, C_BONUS, "Bonus\n(added)", 0.32, fontsize=7, bold=True)
draw_edge(ax2, 0, 1.2 - 0.32, 2.2, -0.1 + 0.32, style=":", color=C_BONUS, lw=1.5)

# Label
ax2.text(2.8, -0.7, "Proactive\nTree", fontsize=11, color=C_PROACTIVE, fontweight="bold",
         ha="left", va="center")

# Match condition
ax2.text(0, -1.5, "Match: anchor == 2nd-to-last accepted\n       AND child_token == existing node",
         ha="center", va="center", fontsize=9, fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.4", facecolor="#F3E5F5", edgecolor="#B07CD8"))

# Confidence annotation
ax2.annotate("confidence\n< threshold",
             xy=(0.3, 2.4), xytext=(2.5, 3.5),
             fontsize=9, color="#FF6B6B", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#FF6B6B", lw=1.5),
             ha="center")

ax2.set_xlim(-3.5, 4.5)
ax2.set_ylim(-2.5, 7)
ax2.set_aspect("equal")
ax2.axis("off")

# Legend
legend_elements = [
    mpatches.Patch(color=C_PREFIX, label="Prefix"),
    mpatches.Patch(color=C_TREE, label="Draft Tree"),
    mpatches.Patch(color=C_ANCHOR, label="Proactive Anchor"),
    mpatches.Patch(color=C_PROACTIVE, label="Proactive Tree"),
    mpatches.Patch(color=C_BONUS, label="Bonus Token"),
    mpatches.Patch(color=C_LEAF, label="Leaf Nodes"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=6, fontsize=10,
           frameon=True, fancybox=True, shadow=True, bbox_to_anchor=(0.5, -0.02))

plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig("/nethome/cahn45/USERSCRATCH/specedge/slides/depth_reduction_diagram.png",
            dpi=200, bbox_inches="tight", facecolor="white")
plt.savefig("/nethome/cahn45/USERSCRATCH/specedge/slides/depth_reduction_diagram.pdf",
            bbox_inches="tight", facecolor="white")
print("Saved to slides/depth_reduction_diagram.png and .pdf")
