"""
Generate Table-Like Visual for False Alarm Reduction via Physical River Gauge Telemetry Gating.
Ratio: 16:9, graphical-first, clean table layout, bold metrics.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = FIG_DIR / "figure12_gauge_gating_false_alarm_reduction.png"

fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')
fig.patch.set_facecolor('#FFFFFF')

# -------------------------------------------------------------
# 1. HEADER
# -------------------------------------------------------------
ax.text(
    50, 96.0,
    "Impact of In-Situ River Gauge Telemetry on Downstream False Alarms",
    ha='center', va='center', fontsize=18, fontweight='bold', color='#0F172A'
)
ax.text(
    50, 92.5,
    "Evaluation across 33 Assam Districts (27,039 observations, 2019–2023) using CWC Station ESTL303",
    ha='center', va='center', fontsize=11.5, color='#475569'
)

# -------------------------------------------------------------
# 2. HYDRODYNAMIC CORRIDOR BANNER (x: 6.0 to 94.0, y: 77.0 to 88.5)
# -------------------------------------------------------------
corridor_box = patches.FancyBboxPatch(
    (6.0, 76.5), 88.0, 12.0,
    boxstyle="round,pad=0.2,rounding_size=1.2",
    edgecolor="#0284C7", facecolor="#F0F9FF", linewidth=1.8, zorder=2
)
ax.add_patch(corridor_box)

ax.text(
    50, 85.8, "DOWNSTREAM RIVER CORRIDOR GATING (8 DISTRICTS)",
    fontsize=11.5, fontweight='black', color="#0369A1", ha='center', va='center'
)
ax.text(
    50, 82.5, "Sonitpur (Choke Gauge)  ➔  Biswanath  ➔  Nagaon  ➔  Morigaon  ➔  Kamrup  ➔  Goalpara  ➔  Barpeta  ➔  Dhubri",
    fontsize=11.0, fontweight='bold', color="#0F172A", ha='center', va='center'
)

# Two rules side-by-side underneath
r1 = patches.FancyBboxPatch((10.0, 77.6), 38.0, 3.4, boxstyle="round,pad=0.1,rounding_size=0.5",
                           facecolor="#DCFCE7", edgecolor="#16A34A", lw=1.2)
ax.add_patch(r1)
ax.text(29.0, 79.3, "dH/dt < 0  ➔  Suppress Local Cloudburst False Alarms", ha='center', va='center',
        fontsize=9.5, fontweight='bold', color="#15803D")

r2 = patches.FancyBboxPatch((52.0, 77.6), 38.0, 3.4, boxstyle="round,pad=0.1,rounding_size=0.5",
                           facecolor="#FEE2E2", edgecolor="#DC2626", lw=1.2)
ax.add_patch(r2)
ax.text(71.0, 79.3, "H ≥ 77.0 m  ➔  Amplify Downstream Flood Alert", ha='center', va='center',
        fontsize=9.5, fontweight='bold', color="#B91C1C")


# -------------------------------------------------------------
# 3. TABLE-LIKE STRUCTURE: 3 PROMINENT TIERS
# -------------------------------------------------------------
# Table Column Headers (4 Spacious Columns)
headers = [
    (18.0, "OPERATING THRESHOLD"),
    (38.0, "CIVIL DEFENSE TIER"),
    (60.0, "FALSE ALARMS ELIMINATED"),
    (81.0, "DETECTION RECALL & IMPACT")
]

table_header_bg = patches.FancyBboxPatch(
    (6.0, 69.5), 88.0, 4.8,
    boxstyle="round,pad=0.1,rounding_size=0.6",
    facecolor="#1E293B", edgecolor="#0F172A", linewidth=1.5, zorder=2
)
ax.add_patch(table_header_bg)

for hx, htext in headers:
    ax.text(hx, 71.9, htext, ha='center', va='center', fontsize=11.0, fontweight='bold', color="#FFFFFF", zorder=3)

# Data Rows for the 3 Thresholds
table_data = [
    {
        "y": 50.0, "h": 16.5,
        "th": "θ = 0.50", "th_sub": "Strict Emergency Tier",
        "tier": "RED EMERGENCY", "tier_color": "#DC2626", "tier_bg": "#FEF2F2",
        "elim": "- 476 Days", "elim_sub": "False alarm days completely eliminated",
        "perf": "Accuracy: 74.90% ➔ 76.59%", "perf_sub": "+1.69% Net District Accuracy Gain",
        "border": "#DC2626"
    },
    {
        "y": 30.0, "h": 16.5,
        "th": "θ = 0.35", "th_sub": "Recommended Operational Cutoff",
        "tier": "ORANGE WARNING", "tier_color": "#D97706", "tier_bg": "#FFFBEB",
        "elim": "- 342 Days", "elim_sub": "Downstream false alarms cut",
        "perf": "69.1% Inceptions Detected", "perf_sub": "Maintains 7 out of 10 new flood starts",
        "border": "#D97706"
    },
    {
        "y": 10.0, "h": 16.5,
        "th": "θ = 0.30", "th_sub": "High-Sensitivity Advisory",
        "tier": "YELLOW WATCH", "tier_color": "#CA8A04", "tier_bg": "#FEFCE8",
        "elim": "- 289 Days", "elim_sub": "Cloudburst ghost alarms pruned",
        "perf": "75.1% Inceptions Detected", "perf_sub": "299 of 398 Flood Onsets Detected",
        "border": "#CA8A04"
    }
]

for row in table_data:
    ry = row["y"]
    rh = row["h"]
    
    # Outer row card
    rcard = patches.FancyBboxPatch(
        (6.0, ry), 88.0, rh,
        boxstyle="round,pad=0.2,rounding_size=1.0",
        facecolor="#FFFFFF", edgecolor=row["border"], linewidth=2.2, zorder=2
    )
    ax.add_patch(rcard)
    
    # Col 1: Threshold
    ax.text(18.0, ry + rh*0.62, row["th"], ha='center', va='center', fontsize=17, fontweight='black', color="#0F172A")
    ax.text(18.0, ry + rh*0.28, row["th_sub"], ha='center', va='center', fontsize=10.0, fontweight='bold', color="#64748B")
    
    # Col 2: Alert Tier Pill
    tpill = patches.FancyBboxPatch(
        (28.0, ry + rh*0.32), 20.0, 6.2,
        boxstyle="round,pad=0.1,rounding_size=0.6",
        facecolor=row["tier_bg"], edgecolor=row["tier_color"], linewidth=1.6
    )
    ax.add_patch(tpill)
    ax.text(38.0, ry + rh*0.50, row["tier"], ha='center', va='center', fontsize=12.5, fontweight='bold', color=row["tier_color"])
    
    # Col 3: False Alarms Eliminated (Large Bold Callout)
    ax.text(60.0, ry + rh*0.64, row["elim"], ha='center', va='center', fontsize=20, fontweight='black', color="#16A34A")
    ax.text(60.0, ry + rh*0.28, row["elim_sub"], ha='center', va='center', fontsize=10.0, fontweight='semibold', color="#475569")
    
    # Col 4: Performance / Recall
    ax.text(81.0, ry + rh*0.64, row["perf"], ha='center', va='center', fontsize=14.5, fontweight='black', color="#1E40AF")
    ax.text(81.0, ry + rh*0.28, row["perf_sub"], ha='center', va='center', fontsize=10.0, fontweight='semibold', color="#64748B")

# Bottom Summary Footnote
ax.text(
    50, 4.2,
    "Key Takeaway: Physical river gauge gating cuts hundreds of false alarms from local downpours while preserving high flood detection recall (up to 75.1%).",
    ha='center', va='center', fontsize=11, fontweight='semibold', color='#334155'
)

plt.tight_layout()
fig.savefig(OUTPUT_FILE, dpi=300)
plt.close(fig)
print(f"Saved Figure to: {OUTPUT_FILE}")
