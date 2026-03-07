import argparse
import glob
import os
import numpy as np
import pandas as pd

from calibration_analysis import (
    platt_recalibrate,
    _short_dataset_name,
)


THRESHOLDS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]  # top k%

DATASET_DISPLAY_NAMES = {
    "sliding_2": "SLIDE-2",
    "sliding_4": "SLIDE-4",
    "sliding_6": "SLIDE-6",
    "sliding_12": "SLIDE-12",
    "expanding_None": "EXPAND",
    "frozen_None": "FROZEN",
    "recent_None": "RECENT",
}

OUTCOME_DISPLAY_NAMES = {
    "ERorHosp": "Healthcare Utilization",
    "symp_burden": "Symptom Burden",
}


def load_oof(oof_dir):
    files = sorted(glob.glob(os.path.join(oof_dir, "oof_*.csv")))
    if not files:
        raise FileNotFoundError(f"No OOF files in {oof_dir}")
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        dfs.append(df)
        print(f"  Loaded {f}: {len(df):,} rows")
    combined = pd.concat(dfs, ignore_index=True)
    combined["y_true"] = combined["y_true"].astype(int)
    combined["y_proba"] = combined["y_proba"].astype(float)
    print(f"\nTotal rows: {len(combined):,}")
    return combined


def compute_at_threshold(y_true, y_prob, k, n_unique_patients):
    """
    Compute metrics when flagging the top k fraction of observations.

    Returns dict with precision, recall, n_flagged, n_tp, enrichment.
    """
    n = len(y_true)
    n_flagged = int(np.ceil(n * k))
    if n_flagged == 0:
        return None

    # Top-k by predicted risk
    top_idx = np.argsort(y_prob)[::-1][:n_flagged]
    y_flagged = y_true[top_idx]

    tp = y_flagged.sum()
    total_positives = y_true.sum()
    prevalence = y_true.mean()

    precision = tp / n_flagged if n_flagged > 0 else 0.0
    recall = tp / total_positives if total_positives > 0 else 0.0
    enrichment = precision / prevalence if prevalence > 0 else 0.0

    # Approximate per-month numbers
    # Total observation-months / 36 months ≈ monthly volume
    n_months = 36
    monthly_obs = n / n_months
    monthly_flagged = n_flagged / n_months
    monthly_tp = tp / n_months
    monthly_events = total_positives / n_months

    # Patient-level approximation: unique patients in top-k
    # (across all 36 months, each patient flagged potentially multiple times)

    return {
        "precision": precision,
        "recall": recall,
        "enrichment": enrichment,
        "n_flagged": n_flagged,
        "n_tp": int(tp),
        "n_total_positive": int(total_positives),
        "monthly_flagged": monthly_flagged,
        "monthly_tp": monthly_tp,
        "monthly_events": monthly_events,
    }


def process_config(keys, grp, group_keys, thresholds, use_platt=True):
    """Process one config across all thresholds."""
    key_dict = dict(zip(group_keys, keys))
    y_true = grp["y_true"].values
    y_prob = grp["y_proba"].values

    if len(np.unique(y_true)) < 2:
        return [], None

    prevalence = float(y_true.mean())
    n = len(y_true)
    n_patients = grp["MRN"].nunique() if "MRN" in grp.columns else n

    config = {
        **key_dict,
        "dataset_short": _short_dataset_name(key_dict.get("dataset", "")),
        "outcome_label": OUTCOME_DISPLAY_NAMES.get(key_dict.get("outcome", ""), key_dict.get("outcome", "")),
    }

    # Optionally use Platt-scaled probabilities for thresholding
    if use_platt:
        print("using platt")
        mrn_groups = grp["MRN"].values if "MRN" in grp.columns else None
        y_prob_cal = platt_recalibrate(y_true, y_prob, groups=mrn_groups)
    else:
        y_prob_cal = y_prob

    rows = []
    for k in thresholds:
        metrics = compute_at_threshold(y_true, y_prob_cal, k, n_patients)
        if metrics is None:
            continue
        rows.append({
            **config,
            "n": n,
            "n_patients": n_patients,
            "prevalence": prevalence,
            "threshold_pct": k * 100,
            "prob_type": "platt" if use_platt else "raw",
            **metrics,
        })

    # Summary row: AP context
    from sklearn.metrics import average_precision_score, roc_auc_score
    ap = average_precision_score(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    ap_enrichment = ap / prevalence

    summary = {
        **config,
        "n": n,
        "n_patients": n_patients,
        "prevalence": prevalence,
        "ap": ap,
        "auc": auc,
        "ap_enrichment": ap_enrichment,
    }

    return rows, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof_dir", required=True)
    parser.add_argument("--out_dir", default="results_new/clinical_utility")
    parser.add_argument("--ablation", default=None,
                        help="Filter to single ablation (e.g., 'D+P+H+T')")
    parser.add_argument("--thresholds", default="1,2,5,10,15,20",
                        help="Comma-separated top-k percentages (default: 1,2,5,10,15,20)")
    parser.add_argument("--use_platt", action="store_true", default=True,
                        help="Use Platt-scaled probabilities for thresholding")
    parser.add_argument("--no_platt", action="store_true",
                        help="Use raw probabilities for thresholding")

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    thresholds = [float(x) / 100 for x in args.thresholds.split(",")]
    use_platt = not args.no_platt

    oof_df = load_oof(args.oof_dir)
    if args.ablation:
        oof_df = oof_df[oof_df["ablation"] == args.ablation].copy()
        print(f"\nFiltered to ablation={args.ablation}: {len(oof_df):,} rows")

    group_keys = ["outcome", "dataset", "model", "ablation"]
    group_keys = [k for k in group_keys if k in oof_df.columns]

    all_threshold_rows = []
    all_summary_rows = []

    for keys, grp in oof_df.groupby(group_keys):
        thresh_rows, summary = process_config(
            keys, grp, group_keys, thresholds, use_platt=use_platt
        )
        all_threshold_rows.extend(thresh_rows)
        if summary is not None:
            all_summary_rows.append(summary)

    # Save threshold-level results
    thresh_df = pd.DataFrame(all_threshold_rows)
    thresh_csv = os.path.join(args.out_dir, "clinical_utility_thresholds.csv")
    thresh_df.to_csv(thresh_csv, index=False)
    print(f"\nSaved: {thresh_csv}  ({len(thresh_df)} rows)")

    # Save summary
    summary_df = pd.DataFrame(all_summary_rows)
    summary_csv = os.path.join(args.out_dir, "clinical_utility_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved: {summary_csv}  ({len(summary_df)} rows)")

    # Top configs: best model × best windowing per outcome
    top_configs = [
        ("ERorHosp", "CATBOOST", "sliding_4"),
        ("symp_burden", "CATBOOST", "sliding_12"),
    ]

    for outcome, model, dataset in top_configs:
        mask = (
            (thresh_df["outcome"] == outcome) &
            (thresh_df["model"] == model) &
            (thresh_df["dataset"].str.contains(dataset.replace("sliding_", "sliding_")))
        )
        subset = thresh_df[mask].copy()
        if subset.empty:
            raise ValueError('ok')

        prev = subset["prevalence"].iloc[0]
        label = OUTCOME_DISPLAY_NAMES.get(outcome, outcome)
        ds = subset["dataset_short"].iloc[0]

        print(f"\n{label} ({model}, {ds}) — Prevalence: {prev:.1%}")
        print(f"{'Top-k%':>8} {'Precision':>10} {'Recall':>8} {'Enrichment':>12} "
              f"{'Mo.Flagged':>12} {'Mo.TP':>8} {'Mo.Events':>10}")
        print("-" * 72)
        for _, row in subset.sort_values("threshold_pct").iterrows():
            print(f"{row['threshold_pct']:>7.0f}% "
                  f"{row['precision']:>10.1%} "
                  f"{row['recall']:>8.1%} "
                  f"{row['enrichment']:>11.1f}× "
                  f"{row['monthly_flagged']:>12.0f} "
                  f"{row['monthly_tp']:>8.0f} "
                  f"{row['monthly_events']:>10.0f}")

    # AP enrichment summary
    print("\n\nAP ENRICHMENT (AP / prevalence):")
    for _, row in summary_df.sort_values(["outcome", "model"]).iterrows():
        print(f"  {row['outcome_label']:>35} | {row['model']:>8} | {row['dataset_short']:>10} | "
              f"AP={row['ap']:.3f}  prev={row['prevalence']:.3f}  enrichment={row['ap_enrichment']:.1f}×")


if __name__ == "__main__":
    main()
