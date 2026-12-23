"""
Generate Figure 6 and Figure 7 for the Assam Flood Prediction Case Study.

Figure 6:
- ROC Curve and Precision-Recall Curve for Model 2 (Baseline Onset Detector)
- Exact ROC-AUC = 0.8183, PR-AUC = 0.0372
- Ratio: 16:9, graphical-first, minimal clutter, large fonts for small-scale readability

Figure 7:
- Operational Threshold Performance: Recall, FAR (False Alarm Rate), and Accuracy vs Threshold theta
- Vertical line at theta = 0.35 (Civil Warning Cutoff)
- Shaded Alert Tiers: Green (<0.10), Yellow (0.10-0.35), Orange (0.35-0.50), Red (>=0.50)
- Ratio: 16:9, graphical-first, large fonts for small-scale readability
"""

import sys
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

BASE_DIR = ROOT_DIR / "experiments" / "base"
FIG_DIR = ROOT_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FIG6_PATH = FIG_DIR / "figure6_roc_pr_curve_model2.png"
FIG7_PATH = FIG_DIR / "figure7_threshold_tradeoff_tiers.png"

# Load Features and Model
print("Loading data and model...")
from src.config import ERA5_FEATURES_FILE
from src.model_trainer import FEATURE_COLUMNS, TARGET_COL

df = pd.read_csv(ERA5_FEATURES_FILE, low_memory=False)
avail_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
df[avail_cols] = df[avail_cols].fillna(df[avail_cols].median())

test_df = df[(df['year'] >= 2018) & (df['year'] <= 2023)].copy()
onset_mask = (test_df['flood_lag_1d'] == 0)
test_onset = test_df[onset_mask]
y_true = test_onset[TARGET_COL].values

on_features = [c for c in avail_cols if 'flood_lag' not in c]
X_onset = test_onset[on_features]

model = joblib.load(BASE_DIR / 'models' / 'onset_alarm_calibrated.joblib')
probs = model.predict_proba(X_onset)[:, 1]

roc_val = roc_auc_score(y_true, probs)
pr_val = average_precision_score(y_true, probs)
print(f"Model 2 Evaluation -> ROC-AUC: {roc_val:.4f}, PR-AUC: {pr_val:.4f}")

# Prevalent positive rate
pos_rate = np.mean(y_true)

# ==============================================================================
# FIGURE 6: ROC & PR CURVES (16:9, High Graphic Punch, Minimal Text)
# ==============================================================================
print("Generating Figure 6...")
fpr, tpr, roc_thresholds = roc_curve(y_true, probs)
precision, recall, pr_thresholds = precision_recall_curve(y_true, probs)

# Find operating point at theta = 0.35
idx_035 = np.argmin(np.abs(roc_thresholds - 0.35))
fpr_035 = fpr[idx_035]
tpr_035 = tpr[idx_035]

# Interpolate precision/recall at theta = 0.35
pr_idx_035 = np.argmin(np.abs(pr_thresholds - 0.35))
rec_035 = recall[pr_idx_035]
prec_035 = precision[pr_idx_035]

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig6, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), dpi=300)
fig6.patch.set_facecolor('#FFFFFF')

# Panel 1: ROC Curve
ax1.plot(fpr, tpr, color='#BE123C', lw=3.2, label=f'Model 2 (AUC = {roc_val:.4f})')
ax1.fill_between(fpr, tpr, alpha=0.15, color='#BE123C')
ax1.plot([0, 1], [0, 1], color='#94A3B8', lw=2.0, linestyle='--', label='Random Chance (AUC = 0.50)')

# Highlight operating point theta = 0.35
ax1.scatter([fpr_035], [tpr_035], color='#B45309', s=140, zorder=5, edgecolors='black', linewidth=1.5)
ax1.annotate(
    f'θ = 0.35 Cutoff\nRecall: {tpr_035*100:.1f}%\nFPR: {fpr_035*100:.1f}%',
    xy=(fpr_035, tpr_035), xytext=(fpr_035 + 0.12, tpr_035 - 0.16),
    arrowprops=dict(arrowstyle='->', color='#B45309', lw=2.0),
    fontsize=12, fontweight='bold', color='#B45309',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF3C7', edgecolor='#D97706', lw=1.5)
)

ax1.set_title("A. Receiver Operating Characteristic (ROC)", fontsize=16, fontweight='bold', pad=14, color='#0F172A')
ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=13, fontweight='semibold', labelpad=8)
ax1.set_ylabel("True Positive Rate (Recall)", fontsize=13, fontweight='semibold', labelpad=8)
ax1.set_xlim(-0.02, 1.02)
ax1.set_ylim(-0.02, 1.02)
ax1.tick_params(labelsize=11)
ax1.legend(loc='lower right', fontsize=12, frameon=True, facecolor='white', framealpha=0.95)

# Panel 2: Precision-Recall Curve
ax2.plot(recall, precision, color='#2563EB', lw=3.2, label=f'Model 2 (PR-AUC = {pr_val:.4f})')
ax2.fill_between(recall, precision, alpha=0.15, color='#2563EB')
ax2.axhline(pos_rate, color='#94A3B8', lw=2.0, linestyle='--', label=f'Base Inundation Prevalence ({pos_rate*100:.2f}%)')

# Highlight operating point theta = 0.35
ax2.scatter([rec_035], [prec_035], color='#B45309', s=140, zorder=5, edgecolors='black', linewidth=1.5)
ax2.annotate(
    f'θ = 0.35 Cutoff\nRecall: {rec_035*100:.1f}%\nPrecision: {prec_035*100:.2f}%',
    xy=(rec_035, prec_035), xytext=(rec_035 - 0.32, prec_035 + 0.035),
    arrowprops=dict(arrowstyle='->', color='#B45309', lw=2.0),
    fontsize=12, fontweight='bold', color='#B45309',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#FEF3C7', edgecolor='#D97706', lw=1.5)
)

ax2.set_title("B. Precision–Recall Characteristic", fontsize=16, fontweight='bold', pad=14, color='#0F172A')
ax2.set_xlabel("Recall (Detection Coverage)", fontsize=13, fontweight='semibold', labelpad=8)
ax2.set_ylabel("Precision (Positive Predictive Value)", fontsize=13, fontweight='semibold', labelpad=8)
ax2.set_xlim(-0.02, 1.02)
ax2.set_ylim(-0.005, 0.16)
ax2.tick_params(labelsize=11)
ax2.legend(loc='upper right', fontsize=12, frameon=True, facecolor='white', framealpha=0.95)

fig6.suptitle("Figure 6: Model 2 Inundation Genesis Discrimination Power (Strict Out-of-Time Test 2018–2023)",
              fontsize=18, fontweight='bold', y=0.98, color='#0F172A')

plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.94])
fig6.savefig(FIG6_PATH, dpi=300)
plt.close(fig6)
print(f"Saved Figure 6 to: {FIG6_PATH}")


# ==============================================================================
# FIGURE 7: THRESHOLD TRADEOFF & ALERT TIERS (16:9, Graphical, Shaded Tiers)
# ==============================================================================
print("Generating Figure 7...")
# Evaluate metrics across fine-grained threshold grid
ths = np.linspace(0.02, 0.85, 120)
rec_list = []
far_list = []
acc_list = []

N_tot = len(y_true)
N_pos = np.sum(y_true)
N_neg = N_tot - N_pos

for th in ths:
    preds = (probs >= th)
    tp = np.sum(preds & (y_true == 1))
    fp = np.sum(preds & (y_true == 0))
    tn = np.sum((~preds) & (y_true == 0))
    
    rec_list.append(tp / N_pos * 100)
    far_list.append(fp / N_neg * 100)
    acc_list.append((tp + tn) / N_tot * 100)

rec_arr = np.array(rec_list)
far_arr = np.array(far_list)
acc_arr = np.array(acc_list)

fig7, ax = plt.subplots(figsize=(16, 9), dpi=300)
fig7.patch.set_facecolor('#FFFFFF')

# Shaded Alert Tiers as background spans
# Green Tier: theta < 0.10
ax.axvspan(0.0, 0.10, color='#22C55E', alpha=0.12, label='Normal / Green Tier (< 10%)')
# Yellow Tier: 0.10 <= theta < 0.35
ax.axvspan(0.10, 0.35, color='#EAB308', alpha=0.14, label='Advisory / Yellow Tier (10% – 35%)')
# Orange Tier: 0.35 <= theta < 0.50
ax.axvspan(0.35, 0.50, color='#F97316', alpha=0.15, label='Warning / Orange Tier (35% – 50%)')
# Red Tier: theta >= 0.50
ax.axvspan(0.50, 0.85, color='#EF4444', alpha=0.14, label='Emergency / Red Tier (≥ 50%)')

# Plot the 3 Main Curves (Thick, vibrant, distinctive styles)
line_rec, = ax.plot(ths, rec_arr, color='#2563EB', lw=3.8, label='Recall (% Flood Inceptions Caught)')
line_acc, = ax.plot(ths, acc_arr, color='#15803D', lw=3.8, linestyle='-', label='Accuracy (% Overall Correct Days)')
line_far, = ax.plot(ths, far_arr, color='#DC2626', lw=3.8, linestyle='--', label='False Alarm Rate (FAR %)')

# Marked Vertical Line at Operational Cutoff theta = 0.35
ax.axvline(0.35, color='#B45309', lw=2.8, linestyle=':')

# Values at theta = 0.35
val_rec_35 = np.interp(0.35, ths, rec_arr)
val_far_35 = np.interp(0.35, ths, far_arr)
val_acc_35 = np.interp(0.35, ths, acc_arr)

# Mark points at theta = 0.35
ax.scatter([0.35], [val_rec_35], color='#2563EB', s=120, zorder=6, edgecolors='black')
ax.scatter([0.35], [val_acc_35], color='#15803D', s=120, zorder=6, edgecolors='black')
ax.scatter([0.35], [val_far_35], color='#DC2626', s=120, zorder=6, edgecolors='black')

# Operational Cutoff Callout Box
ax.annotate(
    "OPERATIONAL CUTOFF (θ = 0.35)\n"
    f"• Recall: {val_rec_35:.1f}%\n"
    f"• Accuracy: {val_acc_35:.1f}%\n"
    f"• False Alarm Rate: {val_far_35:.1f}%",
    xy=(0.35, val_rec_35), xytext=(0.40, 68),
    arrowprops=dict(arrowstyle='->', color='#B45309', lw=2.2),
    fontsize=13, fontweight='bold', color='#78350F',
    bbox=dict(boxstyle='round,pad=0.4', facecolor='#FEF3C7', edgecolor='#D97706', lw=1.8),
    zorder=7
)

# Tier Label Banners at the Top of Shaded Regions
ax.text(0.05, 102.5, "GREEN\nCLEAR", ha='center', va='center', fontsize=12, fontweight='black', color='#166534')
ax.text(0.225, 102.5, "YELLOW\nWATCH", ha='center', va='center', fontsize=12, fontweight='black', color='#854D0E')
ax.text(0.425, 102.5, "ORANGE\nWARNING", ha='center', va='center', fontsize=12, fontweight='black', color='#9A3412')
ax.text(0.675, 102.5, "RED\nEMERGENCY", ha='center', va='center', fontsize=12, fontweight='black', color='#991B1B')

# Axis limits and labels
ax.set_xlim(0.0, 0.85)
ax.set_ylim(-2, 108)
ax.set_xlabel("Decision Probability Threshold (θ)", fontsize=14, fontweight='bold', labelpad=10)
ax.set_ylabel("Metric Rate (%)", fontsize=14, fontweight='bold', labelpad=10)
ax.tick_params(labelsize=12)

# Title & Legend
ax.set_title("Figure 7: Operational Civil Defense Trade-Off Across Decision Thresholds (θ)",
             fontsize=17, fontweight='bold', pad=16, color='#0F172A')

# Clean consolidated legend at lower left
ax.legend(loc='lower left', fontsize=12.5, frameon=True, facecolor='white', framealpha=0.95, edgecolor='#CBD5E1')

plt.tight_layout()
fig7.savefig(FIG7_PATH, dpi=300)
plt.close(fig7)
print(f"Saved Figure 7 to: {FIG7_PATH}")
