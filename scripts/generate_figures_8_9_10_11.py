"""
Generate Figures 8, 9, 10, and 11 for the Assam Flood Prediction Case Study.
All figures formatted in 16:9 widescreen ratio, publication-ready 300 DPI,
graphical-first, high contrast, and minimal text clutter for small-scale readability.

Figure 8: Horizontal bar chart of top feature importances (Baseline vs Exp 2).
Figure 9: Grouped bar chart of Recall and FAR at theta = 0.35 and 0.30 across Base and Exp 1-6.
Figure 10: Confusion matrices for Baseline vs Exp 5 at theta = 0.35.
Figure 11: Hydrograph of daily mean stage at station ESTL303 with 77.0m danger level & observed flood onsets.
"""

import sys
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

FIG_DIR = ROOT_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# FIGURE 8: FEATURE IMPORTANCE COMPARISON (BASELINE VS EXP 2)
# ==============================================================================
print("Generating Figure 8...")
base_fi = pd.read_csv(ROOT_DIR / "experiments" / "base" / "models" / "feature_importances.csv")
top_base = base_fi.head(10).copy()

# Load Exp 2 Model importances
exp2_model = joblib.load(ROOT_DIR / "experiments" / "exp2_selected_features_full_year" / "models" / "onset_alarm_calibrated.joblib")
exp2_fi = pd.DataFrame({
    'feature': exp2_model.feature_name_,
    'importance': exp2_model.feature_importances_
}).sort_values('importance', ascending=False)
top_exp2 = exp2_fi.head(10).copy()

# Nicely format feature names
def clean_feat_name(name):
    clean = name.replace('_', ' ').title()
    clean = clean.replace('Sin Doy', 'Sin(Day of Year) [Calendar]')
    clean = clean.replace('Cos Doy', 'Cos(Day of Year) [Calendar]')
    clean = clean.replace('Api', 'API')
    clean = clean.replace('Twi', 'TWI')
    clean = clean.replace('Mm', 'mm')
    clean = clean.replace('Km', 'km')
    return clean

top_base['display_name'] = top_base['feature'].apply(clean_feat_name)
top_exp2['display_name'] = top_exp2['feature'].apply(clean_feat_name)

fig8, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), dpi=300)
fig8.patch.set_facecolor('#FFFFFF')

# Panel 1: Baseline
y_pos1 = np.arange(len(top_base))
base_colors = ['#E11D48' if 'Calendar' in name else '#64748B' for name in top_base['display_name']]
bars1 = ax1.barh(y_pos1, top_base['importance'], color=base_colors, height=0.68, edgecolor='#0F172A', lw=1.2)
ax1.set_yticks(y_pos1)
ax1.set_yticklabels(top_base['display_name'], fontsize=11, fontweight='semibold')
ax1.invert_yaxis()
ax1.set_xlabel("Split Importance (Number of Tree Splits)", fontsize=12, fontweight='bold')
ax1.set_title("A. Baseline Model (Spurious Calendar Dominance)", fontsize=14, fontweight='bold', color='#0F172A', pad=12)
ax1.grid(axis='x', linestyle='--', alpha=0.5)

# Value labels on bars
for bar in bars1:
    w = bar.get_width()
    ax1.text(w + 45, bar.get_y() + bar.get_height()/2, f'{int(w)}', va='center', fontsize=10.5, fontweight='bold', color='#1E293B')
ax1.set_xlim(0, 3800)

# Annotation for calendar shortcut
ax1.annotate("Calendar Shortcuts\nTake >50% of Splits!", xy=(3354, 0), xytext=(2200, 1.8),
             arrowprops=dict(arrowstyle="->", color="#E11D48", lw=2.0),
             fontsize=11.5, fontweight='bold', color="#BE123C",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF1F2", edgecolor="#FDA4AF", lw=1.5))

# Panel 2: Exp 2
y_pos2 = np.arange(len(top_exp2))
exp2_colors = ['#0D9488' if 'Snowmelt' in name or 'Inflow' in name or 'Stage' in name or 'Capacity' in name else '#2563EB' for name in top_exp2['display_name']]
bars2 = ax2.barh(y_pos2, top_exp2['importance'], color=exp2_colors, height=0.68, edgecolor='#0F172A', lw=1.2)
ax2.set_yticks(y_pos2)
ax2.set_yticklabels(top_exp2['display_name'], fontsize=11, fontweight='semibold')
ax2.invert_yaxis()
ax2.set_xlabel("Split Importance (Number of Tree Splits)", fontsize=12, fontweight='bold')
ax2.set_title("B. Exp 2: Selected 29 Physical Features", fontsize=14, fontweight='bold', color='#0F172A', pad=12)
ax2.grid(axis='x', linestyle='--', alpha=0.5)

for bar in bars2:
    w = bar.get_width()
    ax2.text(w + 12, bar.get_y() + bar.get_height()/2, f'{int(w)}', va='center', fontsize=10.5, fontweight='bold', color='#1E293B')
ax2.set_xlim(0, 960)

# Annotation for physical drivers (positioned in open lower-right whitespace)
ax2.annotate("Physical Routing & Snowmelt\nLead Prediction Splits", xy=(724, 0), xytext=(540, 7.6),
             arrowprops=dict(arrowstyle="->", color="#0D9488", lw=2.0, connectionstyle="arc3,rad=0.22"),
             fontsize=10.2, fontweight='bold', color="#0F766E",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor="#5EEAD4", lw=1.5))

fig8.suptitle("Figure 8: Feature Importance Shift — Baseline vs. Physical Hydrodynamic Feature Selection",
              fontsize=17, fontweight='bold', y=0.98, color='#0F172A')

plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.94])
fig8_path = FIG_DIR / "figure8_feature_importance_shift.png"
fig8.savefig(fig8_path, dpi=300)
plt.close(fig8)
print(f"Saved Figure 8 to: {fig8_path}")


# ==============================================================================
# FIGURE 9: GROUPED BAR CHART OF RECALL & FAR ACROSS BASE AND EXP 1-6
# ==============================================================================
print("Generating Figure 9...")
# Data extracted from benchmark summaries
exp_labels = [
    "Base\n(Full Yr)",
    "Exp 1\n(Monsoon)",
    "Exp 2\n(29 Feats)",
    "Exp 3\n(29F Mon.)",
    "Exp 4\n(FPR Pen.)",
    "Exp 5\n(Stacking)",
    "Exp 6\n(Gauge)"
]

# Metrics at theta = 0.35
recall_35 = [56.8, 53.2, 62.4, 60.3, 16.2, 66.2, 28.6]
far_35    = [16.1, 21.8, 26.2, 32.9,  4.6, 35.8, 15.6]

# Metrics at theta = 0.30
recall_30 = [60.6, 57.6, 66.0, 67.9, 18.1, 74.0, 35.7]
far_30    = [17.9, 24.9, 28.8, 37.5,  5.8, 41.4, 26.2]

fig9, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), dpi=300)
fig9.patch.set_facecolor('#FFFFFF')

x = np.arange(len(exp_labels))
w = 0.38

# Panel A: Operating Cutoff theta = 0.35
b1 = ax1.bar(x - w/2, recall_35, width=w, label='Recall (% Inceptions Caught)', color='#2563EB', edgecolor='#1E3A8A', lw=1.2)
b2 = ax1.bar(x + w/2, far_35, width=w, label='False Alarm Rate (FAR %)', color='#DC2626', edgecolor='#7F1D1D', lw=1.2)
ax1.set_xticks(x)
ax1.set_xticklabels(exp_labels, fontsize=9.5, fontweight='bold')
ax1.set_ylabel("Percentage (%)", fontsize=12, fontweight='bold')
ax1.set_title("A. Performance at Operating Cutoff (θ = 0.35)", fontsize=14, fontweight='bold', color='#0F172A', pad=12)
ax1.set_ylim(0, 95)
ax1.grid(axis='y', linestyle='--', alpha=0.5)
ax1.legend(loc='upper left', fontsize=11, frameon=True, facecolor='white', framealpha=0.95)

for bar in b1:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2, f'{h:.1f}%', ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#1E40AF')
for bar in b2:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.2, f'{h:.1f}%', ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#991B1B')

# Highlight Exp 5
ax1.annotate("Best Recall\n(66.2%)", xy=(5 - w/2, 70.5), xytext=(4.2, 79),
             arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.8),
             fontsize=10, fontweight='bold', color="#1E40AF",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#93C5FD"))

# Panel B: High Sensitivity Cutoff theta = 0.30
b3 = ax2.bar(x - w/2, recall_30, width=w, label='Recall (% Inceptions Caught)', color='#3B82F6', edgecolor='#1E3A8A', lw=1.2)
b4 = ax2.bar(x + w/2, far_30, width=w, label='False Alarm Rate (FAR %)', color='#F87171', edgecolor='#7F1D1D', lw=1.2)
ax2.set_xticks(x)
ax2.set_xticklabels(exp_labels, fontsize=9.5, fontweight='bold')
ax2.set_ylabel("Percentage (%)", fontsize=12, fontweight='bold')
ax2.set_title("B. Performance at High-Sensitivity Cutoff (θ = 0.30)", fontsize=14, fontweight='bold', color='#0F172A', pad=12)
ax2.set_ylim(0, 95)
ax2.grid(axis='y', linestyle='--', alpha=0.5)
ax2.legend(loc='upper left', fontsize=11, frameon=True, facecolor='white', framealpha=0.95)

for bar in b3:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, h + 1.2, f'{h:.1f}%', ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#1E40AF')
for bar in b4:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, h + 1.2, f'{h:.1f}%', ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#991B1B')

ax2.annotate("74.0% Inceptions\nDetected!", xy=(5 - w/2, 78.2), xytext=(4.1, 85),
             arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.8),
             fontsize=10, fontweight='bold', color="#1E40AF",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#93C5FD"))

fig9.suptitle("Figure 9: Inundation Recall vs. False Alarm Rate (FAR) Across Experimental Suite (Base & Exp 1–6)",
              fontsize=17, fontweight='bold', y=0.98, color='#0F172A')

plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.94])
fig9_path = FIG_DIR / "figure9_benchmark_recall_far_comparison.png"
fig9.savefig(fig9_path, dpi=300)
plt.close(fig9)
print(f"Saved Figure 9 to: {fig9_path}")


# ==============================================================================
# FIGURE 10: CONFUSION MATRICES (BASELINE VS EXP 5 AT THETA = 0.35)
# ==============================================================================
print("Generating Figure 10...")
fig10, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), dpi=300)
fig10.patch.set_facecolor('#FFFFFF')

def draw_cm(ax, tp, fp, fn, tn, title, subtitle, bg_color):
    total = tp + fp + fn + tn
    # Matrix layout:
    # Top-Left: TN, Top-Right: FP
    # Bottom-Left: FN, Bottom-Right: TP
    matrix = np.array([[tn, fp], [fn, tp]])
    
    # Custom color maps or custom blocks
    ax.imshow([[0, 1], [2, 3]], cmap='coolwarm', alpha=0.0) # dummy for limits
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(1.5, -0.5)
    
    # Coordinates and cell colors
    cells = [
        (0, 0, tn, "True Negative (TN)", "#F0FDF4", "#16A34A", f"{tn:,}", f"{(tn/total)*100:.1f}% of total"),
        (1, 0, fp, "False Alarm (FP)", "#FEF2F2", "#DC2626", f"{fp:,}", f"{(fp/total)*100:.1f}% of total"),
        (0, 1, fn, "Missed Flood (FN)", "#FFFBEB", "#D97706", f"{fn:,}", f"{(fn/total)*100:.1f}% of total"),
        (1, 1, tp, "Flood Caught (TP)", "#EFF6FF", "#2563EB", f"{tp:,}", f"{(tp/total)*100:.1f}% of total"),
    ]
    
    for cx, cy, val, label, bg, border, val_str, pct_str in cells:
        rect = patches.FancyBboxPatch(
            (cx - 0.46, cy - 0.46), 0.92, 0.92,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=bg, edgecolor=border, linewidth=2.4
        )
        ax.add_patch(rect)
        ax.text(cx, cy - 0.18, label, ha='center', va='center', fontsize=12, fontweight='bold', color=border)
        ax.text(cx, cy + 0.04, val_str, ha='center', va='center', fontsize=22, fontweight='black', color='#0F172A')
        ax.text(cx, cy + 0.24, pct_str, ha='center', va='center', fontsize=11, fontweight='semibold', color='#64748B')
        
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted No Flood\n(Negative)", "Predicted Flood\n(Positive)"], fontsize=12, fontweight='bold')
    ax.set_yticklabels(["Actual Dry Day\n(Negative)", "Actual Flood Start\n(Positive)"], fontsize=12, fontweight='bold')
    ax.set_title(f"{title}\n{subtitle}", fontsize=14, fontweight='bold', pad=14, color='#0F172A')
    ax.grid(False)

# Baseline
draw_cm(ax1, tp=294, fp=9046, fn=224, tn=47329,
        title="A. Baseline LightGBM (θ = 0.35, Full Year)",
        subtitle="Recall: 56.8% | Accuracy: 83.7%\nFalse Alarm Rate (FAR): 16.1%",
        bg_color="#EFF6FF")

# Exp 5
draw_cm(ax2, tp=270, fp=11159, fn=138, tn=19998,
        title="B. Exp 5: 3-Way Stacking Ensemble (θ = 0.35, Monsoon)",
        subtitle="Recall: 66.2% | Accuracy: 64.2%\nMissed Floods Reduced by 38.4% vs Baseline",
        bg_color="#FDF2F8")

fig10.suptitle("Figure 10: Operational Confusion Matrices at Civil Warning Cutoff (θ = 0.35)",
               fontsize=17, fontweight='bold', y=0.98, color='#0F172A')

plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.94])
fig10_path = FIG_DIR / "figure10_confusion_matrices_baseline_exp5.png"
fig10.savefig(fig10_path, dpi=300)
plt.close(fig10)
print(f"Saved Figure 10 to: {fig10_path}")


# ==============================================================================
# FIGURE 11: HYDROGRAPH OF ESTL303 WITH 77.0M DANGER LEVEL
# ==============================================================================
print("Generating Figure 11...")
cwc_df = pd.read_csv(ROOT_DIR / "data" / "processed" / "cwc_sonitpur_daily_wl.csv")
cwc_df['date'] = pd.to_datetime(cwc_df['date'])

# Load Sonitpur observed floods
era5_df = pd.read_csv(ROOT_DIR / "data" / "processed" / "era5_land_flood_features.csv", low_memory=False)
era5_df['date'] = pd.to_datetime(era5_df['date'])
son_df = era5_df[(era5_df['district'] == 'Sonitpur') & (era5_df['date'] >= cwc_df['date'].min()) & (era5_df['date'] <= cwc_df['date'].max())]
flood_onsets = son_df[(son_df['flood_same_day'] == 1) & (son_df['flood_lag_1d'] == 0)]

fig11, ax = plt.subplots(figsize=(16, 9), dpi=300)
fig11.patch.set_facecolor('#FFFFFF')

# Hydrograph water level line
ax.plot(cwc_df['date'], cwc_df['cwc_gauge_wl_mean'], color='#0284C7', lw=2.4, label='Daily Mean River Stage (m)')

# Danger Level Line at 77.0 m
danger_level = 77.0
ax.axhline(danger_level, color='#DC2626', lw=2.6, linestyle='--', label=f'CWC Danger Level ({danger_level:.1f} m)')

# Shaded breach zone above danger level
ax.fill_between(cwc_df['date'], cwc_df['cwc_gauge_wl_mean'], danger_level,
                where=(cwc_df['cwc_gauge_wl_mean'] >= danger_level),
                color='#DC2626', alpha=0.35, label='Danger Level Exceedance Inundation Zone')

# Mark observed flood onsets
onsets_merged = pd.merge(flood_onsets[['date', 'flood_same_day']], cwc_df[['date', 'cwc_gauge_wl_mean']], on='date', how='inner')
if len(onsets_merged) > 0:
    ax.scatter(onsets_merged['date'], onsets_merged['cwc_gauge_wl_mean'],
               color='#B91C1C', s=160, zorder=6, edgecolors='black', linewidth=1.8, label='Observed Ground Flood Inception')
    for _, row in onsets_merged.iterrows():
        ax.annotate(
            f"Flood Onset\n{row['date'].strftime('%b %d, %Y')}",
            xy=(row['date'], row['cwc_gauge_wl_mean']),
            xytext=(row['date'], row['cwc_gauge_wl_mean'] - 1.2),
            arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.8),
            fontsize=10.5, fontweight='bold', color="#991B1B", ha='center',
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=1.2)
        )

# Axis labels & title
ax.set_title("Figure 11: Real-Time River Telemetry Hydrograph — CWC Station ESTL303 (Jia Bharali, Sonitpur)",
             fontsize=17, fontweight='bold', pad=16, color='#0F172A')
ax.set_xlabel("Observation Date (2019 – 2023 Monsoon Campaigns)", fontsize=13, fontweight='bold', labelpad=10)
ax.set_ylabel("River Water Level Above Mean Sea Level (Meters)", fontsize=13, fontweight='bold', labelpad=10)
ax.set_ylim(73.5, 80.2)
ax.tick_params(labelsize=11)
ax.grid(True, linestyle='--', alpha=0.5)

# Prominent Danger Level Callout
ax.annotate(
    "CRITICAL DANGER LEVEL: 77.00 m\nHigh Embankment Overtopping Risk",
    xy=(cwc_df['date'].iloc[len(cwc_df)//3], 77.0),
    xytext=(cwc_df['date'].iloc[len(cwc_df)//3], 78.6),
    arrowprops=dict(arrowstyle="->", color="#DC2626", lw=2.2),
    fontsize=11.5, fontweight='bold', color="#991B1B",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#EF4444", lw=1.5)
)

ax.legend(loc='lower left', fontsize=12, frameon=True, facecolor='white', framealpha=0.95, edgecolor='#CBD5E1')

plt.tight_layout()
fig11_path = FIG_DIR / "figure11_cwc_hydrograph_danger_level.png"
fig11.savefig(fig11_path, dpi=300)
plt.close(fig11)
print(f"Saved Figure 11 to: {fig11_path}")
