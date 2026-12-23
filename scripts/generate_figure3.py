"""
Generate Figure 3: Timeline of Historical Flood-Day Counts Overlaid with
Train/Test Partitions and Pre-2000 Under-Reporting Regimes.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
ERA5_FEATURES_FILE = ROOT_DIR / "data" / "processed" / "era5_land_flood_features.csv"
OUTPUT_DIR = ROOT_DIR / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "figure3_timeline_train_test_split.png"

# 1. Load Data
print("Loading annual flood counts...")
df = pd.read_csv(ERA5_FEATURES_FILE, usecols=['year', 'flood_same_day'])
yearly = df.groupby('year')['flood_same_day'].sum().reset_index()
yearly.columns = ['year', 'flood_days']

# 2. Plotting Style & Setup
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, ax = plt.subplots(figsize=(14, 7), dpi=300)

years = yearly['year'].values
counts = yearly['flood_days'].values

# Bar plot of annual flood-days
bars = ax.bar(
    years, counts, 
    color='#1f77b4', 
    edgecolor='#0f4c81', 
    linewidth=0.8, 
    width=0.75, 
    alpha=0.85, 
    label='Recorded District Flood-Days (Annual Sum)',
    zorder=3
)

# 3. Add Partition Background Highlights
# Era 1: Pre-2000 Historical / Under-reporting
ax.axvspan(1966.5, 1999.5, color='#fee0d2', alpha=0.45, zorder=1, label='Historical Era (1967–1999): Sparse Telegraphic Reporting')

# Era 2: Training Set (2000–2017)
ax.axvspan(1999.5, 2017.5, color='#deebf7', alpha=0.55, zorder=1, label='Training Partition (2000–2017): Modern Satellite/ASDMA Era')

# Era 3: Holdout Test Set (2018–2023)
ax.axvspan(2017.5, 2023.5, color='#e5f5e0', alpha=0.65, zorder=1, label='Strict Holdout Test Set (2018–2023): Out-of-Time Future Evaluation')

# Boundary Divider Lines
ax.axvline(1999.5, color='#cb181d', linestyle='--', linewidth=2.0, zorder=4)
ax.axvline(2017.5, color='#238b45', linestyle='--', linewidth=2.0, zorder=4)

# 4. Annotations & Explanatory Text Callouts
max_val = max(counts)

# Annotation for Pre-2000 Regime
ax.text(
    1983.5, max_val * 0.72,
    "PRE-2000 REGIME (1967–1999)\n• Sparse paper/telegraph reporting\n• High artificial zero-inflation\n• Excluded from modern training\n  to prevent distribution bias",
    fontsize=9.8, fontweight='bold', color='#a50f15',
    bbox=dict(boxstyle='round,pad=0.5', facecolor='#fff5f0', edgecolor='#fc9272', alpha=0.92),
    ha='center', va='center', zorder=5
)

# Annotation for Modern Training Partition
ax.text(
    2008.5, max_val * 0.88,
    "MODERN TRAINING PARTITION\n(2000–2017: 201,658 Obs)\n• Standardized reporting post-ASDMA\n• Dense multi-layer soil & rainfall signal\n• Calibrated Soft-Voting Ensembles",
    fontsize=10.0, fontweight='bold', color='#08519c',
    bbox=dict(boxstyle='round,pad=0.5', facecolor='#eff3ff', edgecolor='#9ecae1', alpha=0.92),
    ha='center', va='center', zorder=5
)

# Annotation for Strict Future Holdout Test
ax.text(
    2020.5, max_val * 0.28,
    "STRICT FUTURE\nHOLDOUT TEST\n(2018–2023: 72,303 Obs)\n• 100% Out-of-Time\n• Zero lookahead leakage",
    fontsize=9.5, fontweight='bold', color='#006d2c',
    bbox=dict(boxstyle='round,pad=0.5', facecolor='#f7fcf5', edgecolor='#a1d99b', alpha=0.95),
    ha='center', va='center', zorder=5
)

# Peak Year Callout (2020)
peak_idx = np.argmax(counts)
peak_year = years[peak_idx]
peak_count = counts[peak_idx]
ax.annotate(
    f'Historic 2020 Surge\n({peak_count:,} district-days)',
    xy=(peak_year, peak_count),
    xytext=(peak_year - 6.5, peak_count * 0.95),
    arrowprops=dict(facecolor='#252525', shrink=0.08, width=1.5, headwidth=6, edgecolor='#252525'),
    fontsize=9.5, fontweight='bold', color='#1a1a1a',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#999999', alpha=0.9),
    zorder=6
)

# 5. Axis Formatting & Labels
ax.set_title(
    "Figure 3: Multi-Decadal Historical Flood-Day Trajectory in Assam (1967–2023)\nwith Chronological Train/Test Partitioning & Pre-2000 Reporting Drift",
    fontsize=13.5, fontweight='bold', pad=16, color='#1a1a1a'
)
ax.set_xlabel("Calendar Year", fontsize=11.5, fontweight='bold', labelpad=8)
ax.set_ylabel("Total Annual Recorded District Flood-Days", fontsize=11.5, fontweight='bold', labelpad=8)

ax.set_xlim(1966.0, 2024.0)
ax.set_ylim(0, max_val * 1.08)

ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f'{int(x):,}'))

ax.tick_params(axis='both', which='major', labelsize=10)
ax.grid(True, linestyle=':', alpha=0.6, zorder=0)

# Legend Setup
ax.legend(
    loc='upper left', 
    frameon=True, 
    facecolor='white', 
    framealpha=0.95, 
    edgecolor='#cccccc', 
    fontsize=9.5
)

plt.tight_layout()

# Save figure in high resolution
plt.savefig(OUTPUT_FILE, dpi=300)
print(f"Successfully generated Figure 3 and saved to: {OUTPUT_FILE}")
