"""
Generate Figure 5: Architecture Block Diagram of the Dual ML System:
Data Fusion -> Feature Engineering -> Model 1 / Model 2 -> Tiered Operational Alerts
"""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "figure5_dual_architecture_diagram.png"

# Setup Figure
fig, ax = plt.subplots(figsize=(16, 9.5), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Color Palette
c_bg_layer = "#F8FAFC"
c_box_border = "#CBD5E1"
c_blue = "#1E40AF"
c_blue_light = "#EFF6FF"
c_teal = "#0F766E"
c_teal_light = "#F0FDFA"
c_purple = "#6B21A8"
c_purple_light = "#FAF5FF"
c_amber = "#B45309"
c_amber_light = "#FFFBEB"
c_rose = "#BE123C"
c_rose_light = "#FFF1F2"
c_emerald = "#047857"
c_emerald_light = "#ECFDF5"

def draw_box(x, y, w, h, title, subtitle=None, badge=None, bg=c_blue_light, border=c_blue, lw=1.5, radius=1.8):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.2,rounding_size={radius}",
        edgecolor=border,
        facecolor=bg,
        linewidth=lw,
        zorder=3
    )
    ax.add_patch(box)
    
    # Title - centered or top-aligned with clear clearance
    if subtitle:
        title_y = y + h - 2.8
        sub_y = y + (h - 3.8)/2
    else:
        title_y = y + h/2
        sub_y = None

    ax.text(
        x + w/2, title_y, title,
        ha='center', va='center',
        fontsize=9.8, fontweight='bold', color='#0F172A',
        zorder=4
    )
    
    # Subtitle
    if subtitle:
        ax.text(
            x + w/2, sub_y, subtitle,
            ha='center', va='center',
            fontsize=8.2, color='#334155',
            zorder=4
        )
        
    # Badge (Pill at top center or top right without colliding)
    if badge:
        b_w, b_h = len(badge)*0.68 + 1.2, 1.8
        badge_box = patches.FancyBboxPatch(
            (x + (w - b_w)/2, y + h - 1.2), b_w, b_h,
            boxstyle="round,pad=0.1,rounding_size=0.6",
            edgecolor=border, facecolor="white", linewidth=1.0, zorder=6
        )
        ax.add_patch(badge_box)
        ax.text(
            x + w/2, y + h - 0.3, badge,
            ha='center', va='center', fontsize=7.2, fontweight='bold', color=border, zorder=7
        )

def draw_arrow(x1, y1, x2, y2, color="#64748B", style="-|>", lw=1.8, dashed=False):
    ls = '--' if dashed else '-'
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style, color=color, lw=lw,
            linestyle=ls, mutation_scale=14, shrinkA=0, shrinkB=0
        ),
        zorder=2
    )

# -------------------------------------------------------------
# 0. HEADER & SECTION DIVIDERS
# -------------------------------------------------------------
ax.text(
    50, 97.5,
    "Figure 5: Operational Dual-Architecture Flood Prediction & Inundation Genesis Framework",
    ha='center', va='center', fontsize=15.5, fontweight='bold', color='#0F172A'
)
ax.text(
    50, 95.0,
    "End-to-End Pipeline: Multi-Source Heterogeneous Ingestion → Hydrodynamic Feature Engine → Dual Specialized ML Models → Multi-Tier Public Early Warnings",
    ha='center', va='center', fontsize=10.0, color='#64748B'
)

# Background Swimlane Boxes (Columns)
swimlanes = [
    (1.5, 3.5, 21.0, 89.0, "STAGE 1: DATA INGESTION & AUDIT", "#F8FAFC", "#E2E8F0"),
    (24.5, 3.5, 24.5, 89.0, "STAGE 2: HYDRODYNAMIC FEATURE ENGINE", "#F8FAFC", "#E2E8F0"),
    (51.0, 3.5, 24.0, 89.0, "STAGE 3: DUAL SPECIALIZED ML CORE", "#F8FAFC", "#E2E8F0"),
    (77.0, 3.5, 21.5, 89.0, "STAGE 4: TIERED PUBLIC CIVIL ALERTS", "#F8FAFC", "#E2E8F0"),
]
for sx, sy, sw, sh, stitle, sbg, sbd in swimlanes:
    lane = patches.FancyBboxPatch(
        (sx, sy), sw, sh,
        boxstyle="round,pad=0.2,rounding_size=2.0",
        edgecolor=sbd, facecolor=sbg, linewidth=1.2, zorder=1
    )
    ax.add_patch(lane)
    ax.text(
        sx + sw/2, sy + sh - 2.2, stitle,
        ha='center', va='center', fontsize=9.2, fontweight='bold', color='#475569', zorder=2
    )

# -------------------------------------------------------------
# STAGE 1: DATA INGESTION BOXES (x: 3.5 to 21.0, w: 17.0)
# -------------------------------------------------------------
draw_box(
    3.5, 66.0, 17.0, 18.5,
    "IIT Delhi Disaster Inventory",
    "• 1967–2023 Historical Records\n• 33 Assam District Ground Truth\n• Pre-2000 Under-Reporting Audit\n• Alias & Border Normalization",
    badge="TARGET LABELS",
    bg=c_rose_light, border=c_rose
)

draw_box(
    3.5, 39.5, 17.0, 23.5,
    "Copernicus ERA5-Land",
    "• 0.1° (~9 km) Gridded Satellite\n• Precipitation & Temperature\n• 4-Layer Soil Moisture Profile\n• Glacial Snowmelt & Runoff\n• NASA SRTM Elevation Matching",
    badge="WEATHER & SOIL",
    bg=c_blue_light, border=c_blue
)

draw_box(
    3.5, 12.5, 17.0, 24.0,
    "CWC / India-WRIS River Stage",
    "• Ultrasonic In-Situ Gauges\n• Station ESTL303 (Jia Bharali)\n• Real-Time Water Level (H, meters)\n• Daily Surge Delta (dH/dt)\n• 77.0m Danger Level Telemetry",
    badge="RIVER TELEMETRY",
    bg=c_teal_light, border=c_teal
)

# -------------------------------------------------------------
# STAGE 2: HYDRODYNAMIC FEATURE ENGINE (x: 26.5 to 47.0, w: 20.5)
# -------------------------------------------------------------
draw_box(
    26.5, 70.0, 20.5, 14.5,
    "Multi-Scale Antecedent Moisture",
    "• Daily Precipitation Lags: 1d to 30d\n• Peak Burstiness: rain_max_3d, 7d, 14d\n• Antecedent Precipitation Index (API, k=0.88)",
    bg=c_amber_light, border=c_amber
)

draw_box(
    26.5, 49.0, 20.5, 18.0,
    "Sub-Basin Catchment Routing",
    "• Directed River Adjacency Network (U_{d,t})\n• Feeder Inflow: Subansiri, Manas, Bharali\n• Transboundary 7d & 14d Water Volume\n• Did Upstream Neighbor Flood Yesterday?",
    bg=c_purple_light, border=c_purple
)

draw_box(
    26.5, 28.0, 20.5, 18.0,
    "Soil Saturation & Runoff Excess",
    "• 4 ECMWF Vertical Soil Layers (0–289 cm)\n• Horton Infiltration Excess Generation\n• Topsoil Rate-of-Wetting (3-day Diff)\n• Column Saturation Ratio vs Porosity (0.45)",
    bg=c_blue_light, border=c_blue
)

draw_box(
    26.5, 7.0, 20.5, 18.0,
    "Stage Proxies & Terrain GIS",
    "• Hydraulic Channel Proxy (Rain+Runoff+Snow)\n• Bankfull Channel Capacity Trigger (>1.25)\n• Topographic Wetness Index (TWI Index)\n• Elevation, Terrain Slope & River Distance",
    bg=c_teal_light, border=c_teal
)

# Connect Stage 1 -> Stage 2
draw_arrow(20.5, 75.0, 26.5, 77.0, color="#E11D48")
draw_arrow(20.5, 51.0, 26.5, 58.0, color="#2563EB")
draw_arrow(20.5, 45.0, 26.5, 37.0, color="#2563EB")
draw_arrow(20.5, 24.5, 26.5, 16.0, color="#0D9488")

# -------------------------------------------------------------
# STAGE 3: DUAL SPECIALIZED MODEL CORE (x: 53.0 to 73.0, w: 20.0)
# -------------------------------------------------------------
# Branching Point
draw_box(
    53.0, 77.0, 20.0, 8.5,
    "Full Feature Store (72 Variables)",
    "Strict 0-Leakage Temporal Partitions\nTrain: 2000–2017 | Test: 2018–2023",
    bg="#FFFFFF", border="#475569"
)

# Connect Stage 2 -> Feature Store
draw_arrow(47.0, 77.0, 53.0, 82.5, color="#D97706")
draw_arrow(47.0, 58.0, 53.0, 81.5, color="#9333EA")
draw_arrow(47.0, 37.0, 53.0, 80.5, color="#2563EB")
draw_arrow(47.0, 16.0, 53.0, 79.5, color="#0D9488")

# Model 1 Box (Top Branch)
draw_box(
    53.0, 46.5, 20.0, 27.5,
    "MODEL 1: STATE TRACKER",
    "Task: 'Is ongoing flood continuing?'\n\n• Stacking Ensemble (LGBM+CatB+XGB)\n• Uses Autoregressive Flood Lags\n• Evaluated on all 72,303 Days\n\nROC-AUC: 0.9924 | PR-AUC: 0.9807\nAccuracy: 98.07% | Recall: 96.65%",
    badge="STATE TRACKER",
    bg=c_blue_light, border=c_blue, lw=2.0
)

# Model 2 Box (Bottom Branch)
draw_box(
    53.0, 7.5, 20.0, 35.5,
    "MODEL 2: ONSET GENESIS",
    "Task: 'Will dry day start a flood?'\n\n• Trained ONLY on Dry Starts (t=0)\n• Zero Flood Persistence Allowed\n• Clean 29 Physical Drivers (Exp 2)\n• Hard Negative Mining (Exp 4)\n• CWC River Telemetry (Exp 6)\n\nCatches: 74.0% – 75.1% New Floods\nEliminated 476 False Alarms",
    badge="GENESIS ALARM",
    bg=c_rose_light, border=c_rose, lw=2.0
)

# Connect Feature Store -> Model 1 & Model 2
draw_arrow(63.0, 77.0, 63.0, 74.0, color="#1E40AF", lw=2.0)
ax.text(64.0, 75.5, "All Days + Lags", fontsize=7.5, color="#1E40AF", fontweight='bold')

draw_arrow(63.0, 77.0, 63.0, 43.0, color="#BE123C", lw=2.0, dashed=True)
ax.text(64.0, 44.5, "Dry Days Only (No Lags)", fontsize=7.5, color="#BE123C", fontweight='bold')

# -------------------------------------------------------------
# STAGE 4: TIERED OPERATIONAL CIVIL ALERTS (x: 79.0 to 96.5, w: 17.5)
# -------------------------------------------------------------
draw_box(
    79.0, 69.5, 17.5, 15.5,
    "EMERGENCY EVACUATION",
    "Probability >= 50%\n\n• Evacuate riverbanks & bundhs\n• Zero false-alarm confidence\n• High life-safety priority",
    badge="RED TIER",
    bg="#FEF2F2", border="#DC2626", lw=2.0
)

draw_box(
    79.0, 48.5, 17.5, 18.0,
    "ORANGE WARNING",
    "Probability: 35% – 50%\n\n• Recommended Operating Cutoff\n• Alert village Gaon Burhas\n• Clear low-lying drainage canals\n• Catches 62%–69% Inceptions",
    badge="ORANGE TIER",
    bg="#FFFBEB", border="#D97706", lw=2.0
)

draw_box(
    79.0, 27.5, 17.5, 18.0,
    "ADVISORY WATCH",
    "Probability: 10% – 35%\n\n• High Sensitivity Detection\n• Catches 75%–80% Inceptions\n• Pre-position SDRF/NDRF boats\n• Mobilize food & medical relief",
    badge="YELLOW TIER",
    bg="#FEFCE8", border="#CA8A04", lw=1.5
)

draw_box(
    79.0, 7.5, 17.5, 17.0,
    "NORMAL / DRY CLEARANCE",
    "Probability < 10%\n\n• Stand-down condition\n• 84%+ Normal Day Specificity\n• Regular monitoring active",
    badge="GREEN TIER",
    bg="#F0FDF4", border="#16A34A", lw=1.5
)

# Connect Models -> Alert Tiers
draw_arrow(73.0, 60.0, 79.0, 77.0, color="#DC2626")
draw_arrow(73.0, 60.0, 79.0, 57.5, color="#D97706")
draw_arrow(73.0, 25.0, 79.0, 56.5, color="#D97706", lw=2.0)
draw_arrow(73.0, 25.0, 79.0, 36.5, color="#CA8A04", lw=2.0)
draw_arrow(73.0, 25.0, 79.0, 16.0, color="#16A34A")

# Decision Threshold Annotation Box
dt_box = patches.FancyBboxPatch(
    (74.0, 43.5), 4.0, 5.0,
    boxstyle="round,pad=0.1,rounding_size=0.8",
    edgecolor="#B45309", facecolor="#FEF3C7", linewidth=1.0, zorder=7
)
ax.add_patch(dt_box)
ax.text(
    76.0, 46.0, "θ = 0.35\nCutoff",
    ha='center', va='center', fontsize=7.2, fontweight='bold', color="#B45309", zorder=8
)

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=300)
print(f"Successfully generated Figure 5 and saved to: {OUTPUT_FILE}")
