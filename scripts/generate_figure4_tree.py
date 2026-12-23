"""
Generate Figure 4: Tree Diagram of the 72 Hydrodynamic Features grouped into Seven Physical Categories.
Widescreen 16:9 ratio, graphical-first, minimal text, bold visual hierarchy for small-scale readability.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = FIG_DIR / "figure4_feature_tree_hierarchy.png"

# Setup Figure
fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')
fig.patch.set_facecolor('#FFFFFF')

# Header
ax.text(
    50, 96.5,
    "Figure 4: Hierarchical Taxonomy of Hydrodynamic Predictors (72 Features)",
    ha='center', va='center', fontsize=18, fontweight='bold', color='#0F172A'
)
ax.text(
    50, 93.2,
    "Seven Physical Sub-Systems Engineered for Multi-Scale Flood Progression & Inception Genesis",
    ha='center', va='center', fontsize=11.5, color='#475569', fontweight='medium'
)

# ------------------------------------------------------------------------------
# 1. ROOT NODE (Left Center: x=3.5 to 21.5, y=36 to 64)
# ------------------------------------------------------------------------------
rx, ry, rw, rh = 3.5, 36.0, 18.0, 28.0
root_box = patches.FancyBboxPatch(
    (rx, ry), rw, rh,
    boxstyle="round,pad=0.2,rounding_size=2.0",
    edgecolor="#1E293B", facecolor="#F8FAFC", linewidth=3.0, zorder=4
)
ax.add_patch(root_box)

# Root Content
ax.text(rx + rw/2, ry + rh - 4.5, "FEATURE STORE", ha='center', va='center',
        fontsize=13, fontweight='bold', color="#64748B", zorder=5)
ax.text(rx + rw/2, ry + rh - 9.0, "72 Physical\nVariables", ha='center', va='center',
        fontsize=18, fontweight='black', color="#0F172A", zorder=5)

# Pill inside root
root_pill = patches.FancyBboxPatch(
    (rx + 2.5, ry + 3.5), rw - 5.0, 6.5,
    boxstyle="round,pad=0.1,rounding_size=0.8",
    edgecolor="#2563EB", facecolor="#EFF6FF", linewidth=1.5, zorder=5
)
ax.add_patch(root_pill)
ax.text(rx + rw/2, ry + 7.8, "Multi-Source Fusion", ha='center', va='center',
        fontsize=10.5, fontweight='bold', color="#1E40AF", zorder=6)
ax.text(rx + rw/2, ry + 5.2, "ERA5 + CWC + SRTM 30m", ha='center', va='center',
        fontsize=9.0, color="#3B82F6", zorder=6)

root_exit_x = rx + rw
root_exit_y = ry + rh / 2

# ------------------------------------------------------------------------------
# 2. SEVEN PHYSICAL CATEGORIES (Branches)
# ------------------------------------------------------------------------------
categories = [
    {
        "title": "1. Multi-Scale Precipitation Memory",
        "count": "12 Vars",
        "color": "#2563EB",
        "bg": "#EFF6FF",
        "tags": ["rain_1d to 30d lags", "API index (k=0.88)", "peak bursts (max 3d, 7d, 14d)"]
    },
    {
        "title": "2. Sub-Basin Catchment Routing",
        "count": "11 Vars",
        "color": "#7C3AED",
        "bg": "#F5F3FF",
        "tags": ["tributary inflow (1d, 7d, 14d)", "upstream neighbor flood (Ud,t)", "runoff routing (3d, 7d, 14d)"]
    },
    {
        "title": "3. Channel Hydraulics & River Stage",
        "count": "5 Vars",
        "color": "#0D9488",
        "bg": "#F0FDFA",
        "tags": ["river stage proxy (H)", "bankfull trigger (>1.25)", "snowmelt equivalent"]
    },
    {
        "title": "4. Soil Physics & Column Saturation",
        "count": "9 Vars",
        "color": "#0284C7",
        "bg": "#F0F9FF",
        "tags": ["4-layer moisture (0–289cm)", "soil saturation ratio", "runoff excess potential"]
    },
    {
        "title": "5. Atmospheric & Convective Storms",
        "count": "11 Vars",
        "color": "#D97706",
        "bg": "#FFFBEB",
        "tags": ["cloudburst potential", "3h peak burst rate", "vapor pressure deficit (VPD)", "wind & pressure"]
    },
    {
        "title": "6. Topographic Geomorphology & GIS",
        "count": "8 Vars",
        "color": "#059669",
        "bg": "#ECFDF5",
        "tags": ["topographic wetness (TWI)", "NASA SRTM elevation", "terrain slope & river dist"]
    },
    {
        "title": "7. Temporal, Cyclical & State History",
        "count": "10 Vars",
        "color": "#E11D48",
        "bg": "#FFF1F2",
        "tags": ["sin / cos day-of-year", "monsoon window mask", "autoregressive flood lags (t-1, t-2)"]
    }
]

# Calculate vertical positions for 7 branch boxes
bx = 36.0
bw = 60.5
bh = 9.8
spacing = 2.2
total_h = 7 * bh + 6 * spacing
start_y = (90.0 - total_h) / 2 + total_h - bh  # top box y position

for i, cat in enumerate(categories):
    by = start_y - i * (bh + spacing)
    entry_y = by + bh / 2
    
    # Smooth Tree Branch Spline from Root to Branch Box
    # Cubic Bézier curve via annotate / connectionstyle
    ax.annotate(
        "", xy=(bx, entry_y), xytext=(root_exit_x, root_exit_y),
        arrowprops=dict(
            arrowstyle="-", color=cat["color"], lw=2.4,
            connectionstyle="arc3,rad=" + str(-0.28 + i * 0.09)
        ),
        zorder=2
    )
    # Connector joint dot
    ax.scatter([bx], [entry_y], color=cat["color"], s=45, zorder=4)
    
    # Branch Card
    card = patches.FancyBboxPatch(
        (bx, by), bw, bh,
        boxstyle="round,pad=0.2,rounding_size=1.2",
        edgecolor=cat["color"], facecolor=cat["bg"], linewidth=2.0, zorder=3
    )
    ax.add_patch(card)
    
    # Branch Title
    ax.text(
        bx + 2.5, by + bh - 2.8, cat["title"],
        ha='left', va='center', fontsize=12.5, fontweight='bold', color='#0F172A', zorder=4
    )
    
    # Count Badge Pill
    badge_w = 6.2
    badge_box = patches.FancyBboxPatch(
        (bx + bw - badge_w - 2.0, by + bh - 4.2), badge_w, 2.6,
        boxstyle="round,pad=0.1,rounding_size=0.6",
        edgecolor=cat["color"], facecolor="white", linewidth=1.2, zorder=4
    )
    ax.add_patch(badge_box)
    ax.text(
        bx + bw - badge_w/2 - 2.0, by + bh - 2.9, cat["count"],
        ha='center', va='center', fontsize=9.8, fontweight='bold', color=cat["color"], zorder=5
    )
    
    # Feature Pill Chips (Graphical representation of features)
    tag_x = bx + 2.5
    for tag in cat["tags"]:
        tw = len(tag) * 0.44 + 1.6
        tpill = patches.FancyBboxPatch(
            (tag_x, by + 1.4), tw, 2.8,
            boxstyle="round,pad=0.1,rounding_size=0.5",
            edgecolor=cat["color"], facecolor="white", linewidth=1.0, zorder=4
        )
        ax.add_patch(tpill)
        ax.text(
            tag_x + tw/2, by + 2.8, tag,
            ha='center', va='center', fontsize=9.2, fontweight='medium', color="#334155", zorder=5
        )
        tag_x += tw + 1.4

plt.tight_layout()
fig.savefig(OUTPUT_FILE, dpi=300)
plt.close(fig)
print(f"Saved Figure 4 to: {OUTPUT_FILE}")
