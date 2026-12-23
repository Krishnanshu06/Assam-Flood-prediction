"""
Master Experiment Comparison & Leaderboard Generator
Loads metrics from all experiments (base, exp1, exp2, exp3, exp4, exp5)
and generates a benchmark table and comprehensive comparative analysis.
"""
import os, sys, json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

EXP_DIR = Path(__file__).resolve().parent

def compare():
    experiments = [
        ('base', 'Baseline (Full Year, 50+ features, Default Weighting)'),
        ('exp1_monsoon_only', 'Exp 1: Monsoon-Only (Apr–Oct, 50+ features)'),
        ('exp2_selected_features_full_year', 'Exp 2: Selected 29 Features (Full Year)'),
        ('exp3_selected_features_monsoon', 'Exp 3: Selected 29 Features (Monsoon Apr–Oct)'),
        ('exp4_cost_sensitive_fpr_penalty', 'Exp 4: Cost-Sensitive Hard Negative Mining (False Alarm Cut)'),
        ('exp5_multimodel_stacking_monsoon', 'Exp 5: 3-Way Ensemble (LGBM + CatBoost + XGBoost on Monsoon)'),
        ('exp6_ground_gauge_telemetry', 'Exp 6: Real CWC Ground Gauge Telemetry Fusion (India-WRIS)'),
    ]
    
    data = []
    for exp_id, desc in experiments:
        path = EXP_DIR / exp_id / 'metrics_summary.json'
        if path.exists():
            with open(path, 'r') as f:
                res = json.load(f)
                data.append((exp_id, desc, res))
        else:
            print(f"Warning: {path} not found!")

    print("=" * 110)
    print("                      ASSAM FLOOD MODEL 2 (NEW ONSET DETECTOR) — EXPERIMENTAL BENCHMARK")
    print("=" * 110)
    print(f"{'Experiment':<22} {'Dataset':<14} {'Features':<10} {'ROC-AUC':<9} {'PR-AUC':<9} {'Acc @ 0.35':<12} {'FAR @ 0.35':<12} {'Recall @ 0.35':<14}")
    print("-" * 110)

    rows = []
    for exp_id, desc, res in data:
        dataset_name = "Full Year" if "full_year" in exp_id or exp_id == "base" else "Apr–Oct"
        n_feats = "29 feats" if "selected" in exp_id or "exp4" in exp_id or "exp5" in exp_id else "50+ feats"
        if exp_id == 'exp6_ground_gauge_telemetry':
            wg = res.get('with_gauge', {})
            roc = wg.get('roc_auc', 0)
            pr = wg.get('pr_auc', 0)
            acc = wg.get('accuracy', 0)
            far = wg.get('far', 0)
            rec = wg.get('recall', 0)
            tp = int(res.get('floods_count', 14) * rec / 100)
            fn = res.get('floods_count', 14) - tp
            fp = wg.get('false_alarms', 0)
            tn = res.get('records_evaluated', 681) - res.get('floods_count', 14) - fp
            th35 = {'accuracy': acc, 'far': far, 'recall': rec, 'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn}
        else:
            roc = res.get('roc_auc', 0)
            pr = res.get('pr_auc', 0)
            # Look up metrics at threshold 0.35
            th35 = res.get('thresholds', {}).get('0.35', {})
            acc = th35.get('accuracy', 0)
            far = th35.get('far', 0)
            rec = th35.get('recall', 0)
            tp = th35.get('tp', 0)
            fn = th35.get('fn', 0)
            fp = th35.get('fp', 0)
            tn = th35.get('tn', 0)
        
        print(f"{exp_id:<22} {dataset_name:<14} {n_feats:<10} {roc:>7.4f}  {pr:>7.4f}  {acc:>9.2f}%   {far:>9.2f}%   {rec:>6.1f}% ({tp}/{tp+fn})")
        rows.append({
            'exp_id': exp_id,
            'desc': desc,
            'dataset': dataset_name,
            'features': n_feats,
            'roc': roc,
            'pr': pr,
            'th35': th35,
            'all_thresholds': res.get('thresholds', {})
        })
    print("-" * 110)

    # Generate Markdown Summary
    md_content = """# Assam Flood Prediction — Model 2 (Onset Detector) Experimental Results

**Objective:** Systematically improve new flood inception detection ($t+1$) while reducing false alarms on non-flood days.

---

## 1. Experimental Summary Table (Evaluated at Operating Threshold = 0.35)

| Experiment | Configuration | Test Dataset | Features | ROC-AUC | Overall Accuracy | False Alarm Rate (FAR) | False Alarms (FP) | Floods Caught (Recall) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in rows:
        t = r['th35']
        md_content += f"| **{r['exp_id']}** | {r['desc']} | `{r['dataset']}` | `{r['features']}` | **{r['roc']:.4f}** | **{t.get('accuracy', 0):.2f}%** | **{t.get('far', 0):.2f}%** | {t.get('fp', 0):,} / {t.get('fp', 0)+t.get('tn', 0):,} | **{t.get('recall', 0):.1f}%** ({t.get('tp', 0)}/{t.get('tp', 0)+t.get('fn', 0)}) |\n"

    md_content += """
---

## 2. Threshold Comparison Matrix (0.50 vs 0.35 vs 0.20)

| Experiment | Metric | Th = 0.50 (Conservative) | Th = 0.35 (Recommended) | Th = 0.20 (High Recall) |
| :--- | :--- | :---: | :---: | :---: |
"""
    for r in rows:
        th_dict = r['all_thresholds']
        if not th_dict:
            t35 = r['th35']
            md_content += (
                f"| **{r['exp_id']}** | Recall (Floods Caught)<br>False Alarm Rate (FAR)<br>Accuracy | "
                f"— (Evaluated at θ = 0.35) | "
                f"{t35.get('recall', 0):.1f}% ({t35.get('tp',0)} floods)<br>{t35.get('far', 0):.2f}% ({t35.get('fp',0)} alarms)<br>{t35.get('accuracy', 0):.2f}% | "
                f"— (Evaluated at θ = 0.35) |\n"
            )
            continue
        t50 = th_dict.get('0.5', th_dict.get('0.50', {}))
        t35 = th_dict.get('0.35', {})
        t20 = th_dict.get('0.2', th_dict.get('0.20', {}))
        
        md_content += f"| **{r['exp_id']}** | Recall (Floods Caught)<br>False Alarm Rate (FAR)<br>Accuracy | {t50.get('recall', 0):.1f}% ({t50.get('tp',0)} floods)<br>{t50.get('far', 0):.2f}% ({t50.get('fp',0)} alarms)<br>{t50.get('accuracy', 0):.2f}% | {t35.get('recall', 0):.1f}% ({t35.get('tp',0)} floods)<br>{t35.get('far', 0):.2f}% ({t35.get('fp',0)} alarms)<br>{t35.get('accuracy', 0):.2f}% | {t20.get('recall', 0):.1f}% ({t20.get('tp',0)} floods)<br>{t20.get('far', 0):.2f}% ({t20.get('fp',0)} alarms)<br>{t20.get('accuracy', 0):.2f}% |\n"

    with open(EXP_DIR / 'EXPERIMENT_RESULTS_REPORT.md', 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"\nComprehensive report written to {EXP_DIR / 'EXPERIMENT_RESULTS_REPORT.md'}")

if __name__ == '__main__':
    compare()
