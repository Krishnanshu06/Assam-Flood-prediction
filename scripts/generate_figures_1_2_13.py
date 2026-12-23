"""
Generate Figures 1, 2, and 13 for the Assam Flood Prediction Repository & Case Study:
- Figure 1: Spatial Map of the 33 Assam Districts, Hydrodynamic River Network & CWC Gauge ESTL303
- Figure 2: District Flood Climatology & Monsoon Seasonality EDA (2000–2023)
- Figure 13: Model 1 Progression Tracker Benchmark & Model 2 Multi-Experiment ROC Suite
"""
import os
import sys
import warnings
warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    ASSAM_DISTRICT_PROFILES,
    DISTRICT_RIVER_NETWORK,
    ERA5_FEATURES_FILE,
    MODELS_DIR,
)
from src.model_trainer import FEATURE_COLUMNS, TARGET_COL, EnsemblePredictor

FIG_DIR = ROOT_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def generate_figure1():
    """Generate Figure 1: Spatial Map of 33 Assam Districts & Directed River Adjacency Network."""
    print("Generating Figure 1...")
    fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    # Color by broad sub-basin group
    basin_palette = {
        "Upper_Dibang_Lohit": "#0284C7",
        "Subansiri_Siang": "#0D9488",
        "Upper_Brahmaputra_Main": "#2563EB",
        "Jia_Bharali_Basin": "#7C3AED",
        "Middle_Brahmaputra": "#4F46E5",
        "Kapili_Basin": "#6366F1",
        "Mangaldai_Basin": "#9333EA",
        "Dhansiri_North_Basin": "#A855F7",
        "Dhansiri_Basin": "#3B82F6",
        "Guwahati_Reach": "#E11D48",
        "Lower_Brahmaputra": "#DC2626",
        "Pagladiya_Basin": "#EA580C",
        "Manas_Beki_Basin": "#D97706",
        "Sankosh_Champamati": "#CA8A04",
        "Lower_Confluence": "#B91C1C",
        "Karbi_Hills": "#64748B",
        "Barak_Headwaters": "#475569",
        "Barak_Floodplain": "#059669",
    }

    # Draw subtle 0.5-degree ERA5-Land reference grid
    for lon_g in np.arange(89.5, 96.1, 0.5):
        ax.axvline(lon_g, color="#E2E8F0", lw=0.7, zorder=0)
    for lat_g in np.arange(24.0, 28.5, 0.5):
        ax.axhline(lat_g, color="#E2E8F0", lw=0.7, zorder=0)

    # Draw directed upstream -> downstream river adjacency edges
    for district, (sub_basin, upstream) in DISTRICT_RIVER_NETWORK.items():
        if district not in ASSAM_DISTRICT_PROFILES or upstream not in ASSAM_DISTRICT_PROFILES:
            continue
        # Avoid bidirectional loop visual clutter between Tinsukia and Dibrugarh
        if district == "Tinsukia" and upstream == "Dibrugarh":
            continue
        lat_d, lon_d = ASSAM_DISTRICT_PROFILES[district][:2]
        lat_u, lon_u = ASSAM_DISTRICT_PROFILES[upstream][:2]
        ax.annotate(
            "",
            xy=(lon_d, lat_d),
            xytext=(lon_u, lat_u),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#64748B",
                lw=1.35,
                alpha=0.55,
                shrinkA=8,
                shrinkB=9,
                connectionstyle="arc3,rad=0.08",
            ),
            zorder=2,
        )

    # Custom label offsets to eliminate text collisions in dense corridors
    label_offsets = {
        "Tinsukia": (0.07, 0.06),
        "Dibrugarh": (0.06, -0.10),
        "Charaideo": (0.08, -0.05),
        "Sivasagar": (-0.06, 0.10),
        "Dhemaji": (-0.08, 0.11),
        "Lakhimpur": (-0.16, 0.10),
        "Majuli": (0.06, 0.06),
        "Jorhat": (0.07, -0.07),
        "Golaghat": (-0.05, -0.11),
        "Biswanath": (0.06, 0.08),
        "Sonitpur": (-0.06, -0.10),
        "Nagaon": (0.06, 0.05),
        "Morigaon": (-0.08, 0.08),
        "Hojai": (0.07, -0.07),
        "Darrang": (-0.05, -0.11),
        "Udalguri": (0.0, 0.10),
        "Kamrup Metro": (0.08, -0.09),
        "Kamrup": (0.05, 0.09),
        "Nalbari": (0.05, 0.08),
        "Baksa": (0.0, 0.10),
        "Barpeta": (-0.04, -0.12),
        "Chirang": (0.04, 0.10),
        "Bongaigaon": (-0.10, -0.11),
        "Kokrajhar": (-0.15, 0.09),
        "Goalpara": (0.06, -0.09),
        "Dhubri": (-0.12, 0.09),
        "South Salmara Mancachar": (-0.05, -0.14),
        "Karbi Anglong": (0.08, -0.06),
        "West Karbi Anglong": (-0.22, -0.08),
        "Dima Hasao": (0.09, 0.05),
        "Cachar": (0.08, 0.05),
        "Hailakandi": (0.06, -0.10),
        "Karimganj": (-0.16, -0.08),
    }

    # Plot district centroids
    for district, vals in ASSAM_DISTRICT_PROFILES.items():
        lat, lon, elev, slope, dist_river, twi, is_fp = vals
        sub_basin, _ = DISTRICT_RIVER_NETWORK.get(district, ("Middle_Brahmaputra", ""))
        color = basin_palette.get(sub_basin, "#2563EB")
        marker = "o" if is_fp == 1 else "^"
        size = 95 + (twi - 8.0) * 18.0

        ax.scatter(
            lon,
            lat,
            s=size,
            c=color,
            marker=marker,
            edgecolors="#0F172A",
            linewidths=1.3,
            alpha=0.92,
            zorder=4,
        )

        dx, dy = label_offsets.get(district, (0.05, 0.05))
        short_name = district.replace("South Salmara Mancachar", "S. Salmara")
        ax.text(
            lon + dx,
            lat + dy,
            short_name,
            fontsize=8.3,
            fontweight="semibold",
            color="#0F172A",
            ha="center" if dx == 0 else ("left" if dx > 0 else "right"),
            va="center",
            zorder=5,
        )

    # Plot CWC Physical Gauge Station ESTL303 (Jia Bharali, Sonitpur)
    ax.scatter(
        [92.8789],
        [26.8097],
        s=320,
        marker="*",
        c="#FACC15",
        edgecolors="#B91C1C",
        linewidths=1.6,
        zorder=7,
    )
    ax.annotate(
        "CWC Gauge ESTL303\n(Jia Bharali, 77.0 m Danger Level)",
        xy=(92.8789, 26.8097),
        xytext=(92.25, 27.62),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.8),
        fontsize=9.5,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#DC2626", lw=1.4),
        zorder=8,
    )

    # Transboundary inflow annotations
    ax.annotate(
        "Upper Himalayas & Tibet\n(Yarlung Tsangpo / Siang Inflow)",
        xy=(94.9, 27.85),
        xytext=(94.3, 28.12),
        arrowprops=dict(arrowstyle="->", color="#0284C7", lw=2.2),
        fontsize=9.8,
        fontweight="bold",
        color="#0369A1",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#E0F2FE", edgecolor="#0284C7", lw=1.2),
        zorder=6,
    )
    ax.annotate(
        "Bhutan Catchments\n(Manas / Sankosh)",
        xy=(90.9, 27.15),
        xytext=(90.9, 27.82),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=2.2),
        fontsize=9.8,
        fontweight="bold",
        color="#92400E",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF3C7", edgecolor="#D97706", lw=1.2),
        zorder=6,
    )

    ax.set_xlim(89.3, 96.0)
    ax.set_ylim(24.3, 28.45)
    ax.set_xlabel("Longitude (°E)", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_ylabel("Latitude (°N)", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_title(
        "Figure 1: Assam Study Region — 33 Administrative Districts, Directed River Adjacency Network & CWC Telemetry",
        fontsize=15.5,
        fontweight="bold",
        pad=14,
        color="#0F172A",
    )
    ax.tick_params(labelsize=10.5)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Floodplain District (Marker Size ∝ TWI)", markerfacecolor="#2563EB", markeredgecolor="#0F172A", markersize=10),
        Line2D([0], [0], marker="^", color="w", label="Highland / Hill District (Non-Floodplain)", markerfacecolor="#64748B", markeredgecolor="#0F172A", markersize=10),
        Line2D([0], [0], color="#64748B", lw=1.8, label="Directed Upstream → Downstream River Edge"),
        Line2D([0], [0], marker="*", color="w", label="CWC River Gauge ESTL303 (India-WRIS)", markerfacecolor="#FACC15", markeredgecolor="#B91C1C", markersize=14),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=10.2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E1",
    )

    plt.tight_layout()
    out_path = FIG_DIR / "figure1_assam_basin_spatial_network.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Figure 1 to: {out_path}")


def generate_figure2(df_modern):
    """Generate Figure 2: District Flood Burden & Monthly Rainfall/Flood Seasonality (2000–2023)."""
    print("Generating Figure 2...")
    df_modern = df_modern.copy()
    df_modern["is_onset"] = ((df_modern["flood_same_day"] == 1) & (df_modern["flood_lag_1d"] == 0)).astype(int)

    dist_stats = (
        df_modern.groupby("district")
        .agg(total_flood_days=("flood_same_day", "sum"), onset_events=("is_onset", "sum"))
        .sort_values("total_flood_days", ascending=False)
        .head(15)
    )

    monthly_stats = (
        df_modern.groupby("month")
        .agg(flood_days=("flood_same_day", "sum"), mean_rain=("precipitation_mm", "mean"))
        .reindex(range(1, 13))
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Top 15 Flood-Prone Districts
    y_pos = np.arange(len(dist_stats))
    bars = ax1.barh(
        y_pos,
        dist_stats["total_flood_days"],
        color="#2563EB",
        edgecolor="#1E3A8A",
        height=0.68,
        lw=1.1,
        label="Total Flood-Days (2000–2023)",
    )
    ax1.barh(
        y_pos,
        dist_stats["onset_events"],
        color="#F59E0B",
        edgecolor="#B45309",
        height=0.68,
        lw=1.0,
        label="New Flood Onsets (0 → 1)",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(dist_stats.index, fontsize=10.5, fontweight="semibold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Cumulative District Flood-Days (2000–2023)", fontsize=11.5, fontweight="bold")
    ax1.set_title("A. Top 15 Most Flood-Affected Districts (2000–2023)", fontsize=13.5, fontweight="bold", pad=12, color="#0F172A")
    ax1.grid(axis="x", linestyle="--", alpha=0.5)
    ax1.set_xlim(0, dist_stats["total_flood_days"].max() * 1.32)

    for idx, (tot, onset) in enumerate(zip(dist_stats["total_flood_days"], dist_stats["onset_events"])):
        ax1.text(tot + 35, idx, f"{int(tot):,} ({int(onset)} onsets)", va="center", fontsize=9.2, fontweight="bold", color="#1E293B")
    ax1.legend(loc="lower right", fontsize=10.0, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Monthly Flood Seasonality & Mean Rainfall
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    x_m = np.arange(12)

    ax2.axvspan(2.5, 9.5, color="#DBEAFE", alpha=0.45, label="Monsoon Experiment Window (Apr–Oct)", zorder=0)
    bar_colors = ["#0284C7" if 3 <= i <= 9 else "#94A3B8" for i in range(12)]
    ax2.bar(x_m, monthly_stats["flood_days"], color=bar_colors, edgecolor="#0F172A", width=0.62, lw=1.0, zorder=3, label="Recorded Flood-Days")
    ax2.set_xticks(x_m)
    ax2.set_xticklabels(months, fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Total Recorded Flood-Days (2000–2023)", fontsize=11.5, fontweight="bold", color="#0369A1")
    ax2.set_title("B. Monthly Flood Concentration vs. Mean Daily Rainfall", fontsize=13.5, fontweight="bold", pad=12, color="#0F172A")
    ax2.grid(axis="y", linestyle="--", alpha=0.5, zorder=1)
    ax2.set_ylim(0, monthly_stats["flood_days"].max() * 1.18)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        x_m,
        monthly_stats["mean_rain"],
        color="#DC2626",
        marker="o",
        lw=2.8,
        markersize=7,
        label="Mean Daily Rainfall (mm/day)",
        zorder=5,
    )
    ax2_r.set_ylabel("Mean Daily Precipitation (mm/day)", fontsize=11.5, fontweight="bold", color="#B91C1C")
    ax2_r.set_ylim(0, monthly_stats["mean_rain"].max() * 1.25)

    # Combined legend
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9.8, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle(
        "Figure 2: Assam District-Level Flood Burden & Monsoon Seasonality (Modern ASDMA Era, 2000–2023)",
        fontsize=16.5,
        fontweight="bold",
        y=0.98,
        color="#0F172A",
    )
    plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.94])
    out_path = FIG_DIR / "figure2_district_flood_climatology_eda.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Figure 2 to: {out_path}")


def generate_figure13(df_test):
    """Generate Figure 13: Model 1 Benchmark & Model 2 Multi-Experiment ROC Suite."""
    print("Generating Figure 13...")
    avail_cols = [c for c in FEATURE_COLUMNS if c in df_test.columns]
    X_test = df_test[avail_cols]
    y_test = df_test[TARGET_COL].values

    # Panel A: Model 1 Benchmark across saved calibrated models
    model1_specs = [
        ("Ensemble Stack", MODELS_DIR / "ensemble_calibrated.joblib"),
        ("CatBoost", MODELS_DIR / "catboost_calibrated.joblib"),
        ("XGBoost", MODELS_DIR / "xgboost_calibrated.joblib"),
        ("LightGBM", MODELS_DIR / "lightgbm_calibrated.joblib"),
        ("Random Forest", MODELS_DIR / "randomforest_calibrated.joblib"),
    ]

    m1_rows = []
    for name, path in model1_specs:
        if not path.exists():
            continue
        m = joblib.load(path)
        probs = m.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.35).astype(int)
        m1_rows.append(
            {
                "name": name,
                "Accuracy": accuracy_score(y_test, preds) * 100.0,
                "ROC-AUC": roc_auc_score(y_test, probs) * 100.0,
                "PR-AUC": average_precision_score(y_test, probs) * 100.0,
                "F1-Score": f1_score(y_test, preds, zero_division=0) * 100.0,
            }
        )
    df_m1 = pd.DataFrame(m1_rows)

    # Panel B: Model 2 Multi-Experiment ROC Curves
    onset_full = df_test[df_test["flood_lag_1d"] == 0].copy()
    onset_monsoon = onset_full[onset_full["month"].between(4, 10)].copy()

    from experiments.exp2_selected_features_full_year.run_exp2 import SELECTED_FEATURES as EXP2_FEATS

    exp_specs = [
        ("Base (Full Yr, 50+ Feats)", ROOT_DIR / "experiments/base/models/onset_alarm_calibrated.joblib", onset_full, [c for c in avail_cols if "flood_lag" not in c], "#0F172A", "-"),
        ("Exp 1 (Monsoon, 50+ Feats)", ROOT_DIR / "experiments/exp1_monsoon_only/models/onset_alarm_calibrated.joblib", onset_monsoon, [c for c in avail_cols if "flood_lag" not in c], "#64748B", "--"),
        ("Exp 2 (Full Yr, 29 Feats)", ROOT_DIR / "experiments/exp2_selected_features_full_year/models/onset_alarm_calibrated.joblib", onset_full, [c for c in EXP2_FEATS if c in onset_full.columns], "#0D9488", "-"),
        ("Exp 3 (Monsoon, 29 Feats)", ROOT_DIR / "experiments/exp3_selected_features_monsoon/models/onset_alarm_calibrated.joblib", onset_monsoon, [c for c in EXP2_FEATS if c in onset_monsoon.columns], "#7C3AED", "-."),
        ("Exp 4 (FPR Penalty, 29F)", ROOT_DIR / "experiments/exp4_cost_sensitive_fpr_penalty/models/onset_alarm_calibrated.joblib", onset_monsoon, [c for c in EXP2_FEATS if c in onset_monsoon.columns], "#D97706", ":"),
        ("Exp 5 (3-Way Ensemble)", ROOT_DIR / "experiments/exp5_multimodel_stacking_monsoon/models/onset_ensemble.joblib", onset_monsoon, [c for c in EXP2_FEATS if c in onset_monsoon.columns], "#DC2626", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Plot Panel A
    x = np.arange(len(df_m1))
    w = 0.20
    metrics_cfg = [
        ("Accuracy", "#2563EB"),
        ("ROC-AUC", "#0D9488"),
        ("PR-AUC", "#7C3AED"),
        ("F1-Score", "#D97706"),
    ]
    for i, (col, color) in enumerate(metrics_cfg):
        offset = (i - 1.5) * w
        bars = ax1.bar(x + offset, df_m1[col], width=w, label=col, color=color, edgecolor="#0F172A", lw=0.8)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(df_m1["name"], fontsize=10.2, fontweight="bold")
    ax1.set_ylabel("Score (% / ×100)", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(80, 106)
    ax1.set_title("A. Model 1 (State Tracker) Multi-Metric Benchmark (2018–2023)", fontsize=13.5, fontweight="bold", pad=12, color="#0F172A")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right", ncol=2, fontsize=9.8, frameon=True, facecolor="white", framealpha=0.95)

    # Plot Panel B
    for label, m_path, sub_df, cols, color, ls in exp_specs:
        if not m_path.exists():
            continue
        loaded = joblib.load(m_path)
        y_sub = sub_df[TARGET_COL].values
        X_sub = sub_df[cols]
        if isinstance(loaded, dict) and "lightgbm" in loaded:
            weights = loaded.get("weights", [0.40, 0.35, 0.25])
            f_cols = loaded.get("features", cols)
            X_sub = sub_df[f_cols]
            probs = (
                loaded["lightgbm"].predict_proba(X_sub)[:, 1] * weights[0]
                + loaded["catboost"].predict_proba(X_sub)[:, 1] * weights[1]
                + loaded["xgboost"].predict_proba(X_sub)[:, 1] * weights[2]
            )
        else:
            probs = loaded.predict_proba(X_sub)[:, 1]

        auc_val = roc_auc_score(y_sub, probs)
        fpr, tpr, _ = roc_curve(y_sub, probs)
        ax2.plot(fpr, tpr, color=color, linestyle=ls, lw=2.4, label=f"{label} (AUC={auc_val:.4f})")

    ax2.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", lw=1.6, label="Random Baseline (AUC=0.50)")
    ax2.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("True Positive Rate (Recall)", fontsize=11.5, fontweight="bold")
    ax2.set_title("B. Model 2 (Onset Detector) ROC Curves Across Experiments", fontsize=13.5, fontweight="bold", pad=12, color="#0F172A")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle(
        "Figure 13: Comprehensive Model Evaluation — Progression Tracker Benchmark & Onset ROC Comparison",
        fontsize=16.5,
        fontweight="bold",
        y=0.98,
        color="#0F172A",
    )
    plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.94])
    out_path = FIG_DIR / "figure13_model1_benchmark_and_roc_suite.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Figure 13 to: {out_path}")


if __name__ == "__main__":
    generate_figure1()

    print("Loading feature dataset for Figures 2 & 13...")
    df = pd.read_csv(ERA5_FEATURES_FILE, low_memory=False)
    avail_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    df[avail_cols] = df[avail_cols].fillna(df[avail_cols].median())

    df_modern = df[(df["year"] >= 2000) & (df["year"] <= 2023)]
    generate_figure2(df_modern)

    df_test = df[(df["year"] >= 2018) & (df["year"] <= 2023)].copy()
    generate_figure13(df_test)
