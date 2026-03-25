"""
Draw multi-child depth reduction diagram for slides.
Left: Single child (current best)
Right: Multi child (experimental)
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Colors
C_PREFIX = "#4A90D9"
C_TREE = "#7BC67E"
C_ANCHOR = "#FF6B6B"
C_PROACTIVE = "#B07CD8"
C_BONUS = "#FFB347"
C_EDGE = "#555555"
C_LEAF = "#A8D8A8"

def draw_node(ax, x, y, color, label="", size=0.28, fontsize=8, bold=False):
    circle = plt.Circle((x, y), size, color=color, ec=C_EDGE, linewidth=1.5, zorder=3)
    ax.add_patch(circle)
    if label:
        weight = "bold" if bold else "normal"
        ax.text(x, y, label, ha="center", va="center", fontsize=fontsize,
                fontweight=weight, zorder=4)

def draw_edge(ax, x1, y1, x2, y2, style="-", color=C_EDGE, lw=1.5):
    ax.plot([x1, x2], [y1, y2], style, color=color, linewidth=lw, zorder=1)


# ============================================================
# Left: Single Child Depth Reduction
# ============================================================
ax1.set_title("Single Child Depth Reduction\n(current best)", fontsize=13, fontweight="bold", pad=15)

depths_y = [6, 4.8, 3.6, 2.4, 1.2]
depth_labels = ["Prefix", "Depth 1", "Depth 2", "Depth 3\n(anchor)", "Depth 4"]

for y, label in zip(depths_y, depth_labels):
    ax1.text(-2.2, y, label, ha="right", va="center", fontsize=9, color="#666")

# Prefix
draw_node(ax1, 0, 6, C_PREFIX, "P")

# Depth 1-2 (simplified)
draw_node(ax1, 0, 4.8, C_TREE, "...")
draw_edge(ax1, 0, 6-0.28, 0, 4.8+0.28)
draw_node(ax1, 0, 3.6, C_TREE, "...")
draw_edge(ax1, 0, 4.8-0.28, 0, 3.6+0.28)

# Depth 3 (anchor)
draw_node(ax1, 0, 2.4, C_ANCHOR, "ANCHOR", fontsize=7, bold=True)
draw_edge(ax1, 0, 3.6-0.28, 0, 2.4+0.28)

# Depth 4 - multiple children exist but only 1 selected
children_x = [-1.5, -0.5, 0.5, 1.5]
for i, x in enumerate(children_x):
    if i == 1:  # selected one
        draw_node(ax1, x, 1.2, C_PROACTIVE, "BEST", fontsize=7, bold=True)
        draw_edge(ax1, 0, 2.4-0.28, x, 1.2+0.28, style="--", color=C_PROACTIVE, lw=2)
    else:
        draw_node(ax1, x, 1.2, C_LEAF, f"d4.{i+1}", fontsize=7)
        draw_edge(ax1, 0, 2.4-0.28, x, 1.2+0.28, color="#AAAAAA")

# Proactive growth from single child (deep)
proactive_y = [0.0, -1.0, -2.0]
for j, y in enumerate(proactive_y):
    for i, dx in enumerate([-0.8, 0, 0.8]):
        x = -0.5 + dx * (0.6 ** j)
        draw_node(ax1, x, y, C_PROACTIVE, f"p{j+1}.{i+1}", fontsize=6, size=0.22)
    if j == 0:
        for dx in [-0.8, 0, 0.8]:
            draw_edge(ax1, -0.5, 1.2-0.28, -0.5+dx*1, y+0.22, style="--", color=C_PROACTIVE)

# Bonus token
draw_node(ax1, 1.8, 0.0, C_BONUS, "Bonus", fontsize=7, bold=True, size=0.25)
draw_edge(ax1, 0, 2.4-0.28, 1.8, 0.0+0.25, style=":", color=C_BONUS, lw=1.5)

# Annotations
ax1.text(2.5, -1.0, "Deep\ngrowth\n(3 levels)", fontsize=10, color=C_PROACTIVE,
         fontweight="bold", ha="center")

ax1.annotate("only 1\nselected", xy=(-0.5, 1.2), xytext=(-2.5, 0.5),
             fontsize=9, color=C_PROACTIVE, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_PROACTIVE, lw=1.5),
             ha="center")

ax1.set_xlim(-3.5, 3.5)
ax1.set_ylim(-2.8, 7)
ax1.set_aspect("equal")
ax1.axis("off")


# ============================================================
# Right: Multi Child Depth Reduction
# ============================================================
ax2.set_title("Multi Child Depth Reduction\n(experimental)", fontsize=13, fontweight="bold", pad=15)

depth_labels2 = ["Prefix", "Depth 1", "Depth 2", "Depth 3\n(anchor)", "Depth 4"]
for y, label in zip(depths_y, depth_labels2):
    ax2.text(-2.2, y, label, ha="right", va="center", fontsize=9, color="#666")

# Prefix
draw_node(ax2, 0, 6, C_PREFIX, "P")

# Depth 1-2
draw_node(ax2, 0, 4.8, C_TREE, "...")
draw_edge(ax2, 0, 6-0.28, 0, 4.8+0.28)
draw_node(ax2, 0, 3.6, C_TREE, "...")
draw_edge(ax2, 0, 4.8-0.28, 0, 3.6+0.28)

# Depth 3 (anchor)
draw_node(ax2, 0, 2.4, C_ANCHOR, "ANCHOR", fontsize=7, bold=True)
draw_edge(ax2, 0, 3.6-0.28, 0, 2.4+0.28)

# Depth 4 - ALL children selected
for i, x in enumerate(children_x):
    draw_node(ax2, x, 1.2, C_PROACTIVE, f"c{i+1}", fontsize=7, bold=True)
    draw_edge(ax2, 0, 2.4-0.28, x, 1.2+0.28, style="--", color=C_PROACTIVE, lw=2)

# Proactive growth from all children (shallow - budget spread thin)
for ci, cx in enumerate(children_x):
    for i, dx in enumerate([-0.3, 0.3]):
        x = cx + dx
        draw_node(ax2, x, 0.0, C_PROACTIVE, "", fontsize=5, size=0.18)
        draw_edge(ax2, cx, 1.2-0.28, x, 0.0+0.18, style="--", color=C_PROACTIVE, lw=1)

# Bonus token
draw_node(ax2, 2.5, 0.0, C_BONUS, "Bonus", fontsize=7, bold=True, size=0.25)
draw_edge(ax2, 0, 2.4-0.28, 2.5, 0.0+0.25, style=":", color=C_BONUS, lw=1.5)

# Annotations
ax2.text(2.8, -0.8, "Shallow\ngrowth\n(1 level)", fontsize=10, color=C_PROACTIVE,
         fontweight="bold", ha="center")

ax2.annotate("ALL 4\nselected", xy=(0, 1.2), xytext=(-2.5, 0.5),
             fontsize=9, color=C_PROACTIVE, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=C_PROACTIVE, lw=1.5),
             ha="center")

# Budget annotation
ax2.text(0, -1.2,
         "Budget=32 spread across 4 branches\n→ shallow tree, fewer accept tokens",
         ha="center", fontsize=9, style="italic", color="#666",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF9C4", edgecolor="#FFB347"))

ax2.set_xlim(-3.5, 3.5)
ax2.set_ylim(-2.2, 7)
ax2.set_aspect("equal")
ax2.axis("off")


# Legend
legend_elements = [
    mpatches.Patch(color=C_PREFIX, label="Prefix"),
    mpatches.Patch(color=C_TREE, label="Draft Tree"),
    mpatches.Patch(color=C_ANCHOR, label="Anchor"),
    mpatches.Patch(color=C_PROACTIVE, label="Proactive Tree"),
    mpatches.Patch(color=C_BONUS, label="Bonus Token"),
    mpatches.Patch(color=C_LEAF, label="Unselected"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=6, fontsize=10,
           frameon=True, fancybox=True, shadow=True, bbox_to_anchor=(0.5, -0.02))

plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig("/nethome/cahn45/USERSCRATCH/specedge/slides/multi_child_diagram.png",
            dpi=200, bbox_inches="tight", facecolor="white")
plt.savefig("/nethome/cahn45/USERSCRATCH/specedge/slides/multi_child_diagram.pdf",
            bbox_inches="tight", facecolor="white")
print("Saved to slides/multi_child_diagram.png and .pdf")
