"""
Generate a high-visibility, simplified 2-column flowchart for Figure 5.
Focuses strictly on:
Column 1: Dual Specialized Models (State Tracker vs Genesis Detector)
Column 2: Tiered Civil Defense Alerts (Red, Orange, Yellow, Green)

Optimized with large fonts, minimal text, and high contrast for publication
where the figure is printed or embedded at small scale.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = ROOT_DIR / "reports" / "figures" / "figure5_dual_architecture_compact.png"
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# Canvas setup - standard 16:9.5 ratio
fig, ax = plt.subplots(figsize=(16, 9.5), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Color Palette (Tailwind / Modern Flat)
c_bg_lane = "#F8FAFC"
c_border_lane = "#CBD5E1"
c_title = "#0F172A"
c_subtitle = "#475569"

c_blue_box = "#EFF6FF"
c_blue_border = "#2563EB"
c_rose_box = "#FFF1F2"
c_rose_border = "#E11D48"

c_red_box = "#FEF2F2"
c_red_border = "#DC2626"
c_orange_box = "#FFFBEB"
c_orange_border = "#D97706"
c_yellow_box = "#FEFCE8"
c_yellow_border = "#CA8A04"
c_green_box = "#F0FDF4"
c_green_border = "#16A34A"

# -------------------------------------------------------------
# 1. HEADER
# -------------------------------------------------------------
ax.text(
    50, 96.0,
    "Dual-Architecture Flood Prediction & Tiered Civil Alert Pipeline",
    ha='center', va='center', fontsize=20, fontweight='bold', color=c_title
)
ax.text(
    50, 92.5,
    "Specialized ML Inference Core → Operational Civil Defense Thresholds",
    ha='center', va='center', fontsize=13, color=c_subtitle, fontweight='medium'
)

# -------------------------------------------------------------
# 2. SWIMLANE COLUMNS
# -------------------------------------------------------------
# Lane 1: Dual Models (x: 5.0 to 48.0)
lane1 = patches.FancyBboxPatch(
    (5.0, 4.0), 43.0, 85.0,
    boxstyle="round,pad=0.2,rounding_size=2.0",
    edgecolor=c_border_lane, facecolor=c_bg_lane, linewidth=1.5, zorder=1
)
ax.add_patch(lane1)
ax.text(
    26.5, 86.0, "STAGE 1: DUAL SPECIALIZED ML CORE",
    ha='center', va='center', fontsize=14, fontweight='bold', color="#334155", zorder=2
)

# Lane 2: Civil Alerts (x: 52.0 to 95.0)
lane2 = patches.FancyBboxPatch(
    (52.0, 4.0), 43.0, 85.0,
    boxstyle="round,pad=0.2,rounding_size=2.0",
    edgecolor=c_border_lane, facecolor=c_bg_lane, linewidth=1.5, zorder=1
)
ax.add_patch(lane2)
ax.text(
    73.5, 86.0, "STAGE 2: TIERED CIVIL DEFENSE ALERTS",
    ha='center', va='center', fontsize=14, fontweight='bold', color="#334155", zorder=2
)

# -------------------------------------------------------------
# 3. HELPER FUNCTION TO DRAW MINIMAL, LARGE-FONT CARDS
# -------------------------------------------------------------
def draw_simple_card(x, y, w, h, title, stat_text, desc_text, bg, border, title_color="#0F172A", stat_color="#1E293B"):
    # Main card
    card = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.2,rounding_size=1.5",
        edgecolor=border, facecolor=bg, linewidth=2.5, zorder=3
    )
    ax.add_patch(card)
    
    # 3 clear vertical lines with ample spacing
    # Line 1: Title (Bold, Large)
    ax.text(
        x + w/2, y + h * 0.73, title,
        ha='center', va='center', fontsize=16, fontweight='bold', color=title_color, zorder=4
    )
    
    # Line 2: Stat / Probability Pill or Highlight Text (Bold)
    ax.text(
        x + w/2, y + h * 0.44, stat_text,
        ha='center', va='center', fontsize=13.5, fontweight='bold', color=stat_color, zorder=4
    )
    
    # Line 3: Short Description / Action
    ax.text(
        x + w/2, y + h * 0.18, desc_text,
        ha='center', va='center', fontsize=12, fontweight='medium', color="#475569", zorder=4
    )

# -------------------------------------------------------------
# 4. COLUMN 1: DUAL SPECIALIZED MODELS
# -------------------------------------------------------------
# Feature Store Header Card
feat_box = patches.FancyBboxPatch(
    (11.0, 72.5), 34.5, 9.5,
    boxstyle="round,pad=0.1,rounding_size=1.0",
    edgecolor="#475569", facecolor="#FFFFFF", linewidth=2.0, zorder=3
)
ax.add_patch(feat_box)
ax.text(
    28.25, 78.5, "Hydrodynamic Feature Store (72 Features)",
    ha='center', va='center', fontsize=13.5, fontweight='bold', color="#0F172A", zorder=4
)
ax.text(
    28.25, 75.0, "Rainfall Lags • River Network • Soil Saturation • Telemetry",
    ha='center', va='center', fontsize=10.5, color="#64748B", zorder=4
)

# Model 1 Card
draw_simple_card(
    x=11.0, y=42.0, w=34.5, h=23.5,
    title="MODEL 1: STATE TRACKER",
    stat_text="ROC-AUC: 0.992  •  Accuracy: 98.1%",
    desc_text="Flood Persistence (LGBM + CatBoost + XGBoost)",
    bg="#EFF6FF", border="#2563EB",
    title_color="#1E40AF", stat_color="#1D4ED8"
)

# Model 2 Card
draw_simple_card(
    x=11.0, y=9.5, w=34.5, h=23.5,
    title="MODEL 2: GENESIS DETECTOR",
    stat_text="Catches 75.1% Fresh Inundations",
    desc_text="Dry Starts Only (t = 0) • Zero Autoregressive Lags",
    bg="#FFF1F2", border="#E11D48",
    title_color="#BE123C", stat_color="#B91C1C"
)

# Connectors from Feature Store -> Model 1 (Direct down)
ax.annotate(
    "", xy=(28.25, 66.0), xytext=(28.25, 72.5),
    arrowprops=dict(arrowstyle="-|>", color="#2563EB", lw=2.8, mutation_scale=16),
    zorder=2
)
ax.text(
    29.5, 69.2, "All Days + Lags",
    fontsize=11, fontweight='bold', color="#2563EB"
)

# Connector from Feature Store -> Model 2 (Clean left bypass corridor)
ax.annotate(
    "", xy=(11.0, 21.25), xytext=(11.0, 77.0),
    arrowprops=dict(
        arrowstyle="-|>", color="#E11D48", lw=2.4, linestyle='--',
        connectionstyle="arc3,rad=-0.35", mutation_scale=16
    ),
    zorder=2
)
ax.text(
    6.8, 48.0, "Dry Days Only\n(No Lags)",
    fontsize=9.5, fontweight='bold', color="#E11D48", ha='center',
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=1.2)
)

# -------------------------------------------------------------
# 5. COLUMN 2: TIERED CIVIL DEFENSE ALERTS
# -------------------------------------------------------------
# Red Tier
draw_simple_card(
    x=55.0, y=69.0, w=37.0, h=14.5,
    title="RED ALERT",
    stat_text="Probability ≥ 50%",
    desc_text="Immediate Evacuation of Riverbanks & Bundhs",
    bg="#FEF2F2", border="#DC2626",
    title_color="#B91C1C", stat_color="#991B1B"
)

# Orange Tier
draw_simple_card(
    x=55.0, y=49.5, w=37.0, h=15.5,
    title="ORANGE WARNING",
    stat_text="35% ≤ Probability < 50%",
    desc_text="Civil Warning • Clear Low Canals • Alert Gaon Burhas",
    bg="#FFFBEB", border="#D97706",
    title_color="#B45309", stat_color="#92400E"
)

# Yellow Tier
draw_simple_card(
    x=55.0, y=29.5, w=37.0, h=15.5,
    title="YELLOW WATCH",
    stat_text="10% ≤ Probability < 35%",
    desc_text="Advisory Monitoring • Pre-position SDRF/NDRF Boats",
    bg="#FEFCE8", border="#CA8A04",
    title_color="#A16207", stat_color="#854D0E"
)

# Green Tier
draw_simple_card(
    x=55.0, y=9.5, w=37.0, h=15.5,
    title="GREEN CLEAR",
    stat_text="Probability < 10%",
    desc_text="Normal Stand-Down • Routine River Gauge Telemetry",
    bg="#F0FDF4", border="#16A34A",
    title_color="#15803D", stat_color="#166534"
)

# -------------------------------------------------------------
# 6. CONNECTORS & OPERATIONAL CUTOFF PILL
# -------------------------------------------------------------
# Arrows from Model 1 -> Alerts
ax.annotate(
    "", xy=(55.0, 76.0), xytext=(45.5, 56.0),
    arrowprops=dict(arrowstyle="-|>", color="#DC2626", lw=2.4, mutation_scale=15),
    zorder=2
)
ax.annotate(
    "", xy=(55.0, 58.0), xytext=(45.5, 52.0),
    arrowprops=dict(arrowstyle="-|>", color="#D97706", lw=2.4, mutation_scale=15),
    zorder=2
)

# Arrows from Model 2 -> Alerts
ax.annotate(
    "", xy=(55.0, 54.0), xytext=(45.5, 23.0),
    arrowprops=dict(arrowstyle="-|>", color="#D97706", lw=2.8, mutation_scale=16),
    zorder=2
)
ax.annotate(
    "", xy=(55.0, 37.0), xytext=(45.5, 20.0),
    arrowprops=dict(arrowstyle="-|>", color="#CA8A04", lw=2.8, mutation_scale=16),
    zorder=2
)
ax.annotate(
    "", xy=(55.0, 17.5), xytext=(45.5, 16.0),
    arrowprops=dict(arrowstyle="-|>", color="#16A34A", lw=2.2, mutation_scale=15),
    zorder=2
)

# Operational Cutoff Pill in the Center Gap
cutoff_pill = patches.FancyBboxPatch(
    (46.5, 36.5), 6.0, 7.8,
    boxstyle="round,pad=0.1,rounding_size=0.9",
    edgecolor="#B45309", facecolor="#FEF3C7", linewidth=2.2, zorder=7
)
ax.add_patch(cutoff_pill)
ax.text(
    49.5, 41.7, "CUTOFF",
    ha='center', va='center', fontsize=9.5, fontweight='bold', color="#92400E", zorder=8
)
ax.text(
    49.5, 39.0, "θ = 0.35",
    ha='center', va='center', fontsize=12.5, fontweight='black', color="#B45309", zorder=8
)

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=300)
print(f"Successfully generated compact Figure 5 at: {OUTPUT_FILE}")
