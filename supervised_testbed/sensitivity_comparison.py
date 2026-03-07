import argparse
import glob
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from tqdm_joblib import tqdm_joblib  
from joblib import Parallel, delayed

from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from calibration_analysis import (
    expected_calibration_error,
    platt_recalibrate,
    bootstrap_metrics,
    _short_dataset_name,
    _calibration_curve_df,
    _prob_histogram_df,
    OUTCOME_DISPLAY_NAMES,
)


def load_sensitivity_oof(oof_dir):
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

    if "balance_mode" not in combined.columns:
        print("WARNING: balance_mode column not found — assuming 'undersample'")
        combined["balance_mode"] = "undersample"
    if "sampling_strategy" not in combined.columns:
        combined["sampling_strategy"] = 0.1

    print(f"\nTotal rows: {len(combined):,}")
    return combined


def strategy_label(row):
    mode = row["balance_mode"]
    ratio = row["sampling_strategy"]
    if mode == "undersample":
        return f"Undersample {ratio:.0%}"
    elif mode == "class_weight":
        return "Class-weight balanced"
    elif mode == "none":
        return "No correction"
    return f"{mode} ({ratio})"


def _process_one_sensitivity_config(keys, grp, group_keys, n_bins,
                                    n_boot, boot_n_jobs, seed):
    key_dict = dict(zip(group_keys, keys))
    y_true = grp["y_true"].values
    y_prob = grp["y_proba"].values

    if len(np.unique(y_true)) < 2:
        return None

    config = {
        **key_dict,
        "dataset_short": _short_dataset_name(key_dict.get("dataset", "")),
        "strategy_label": strategy_label(key_dict),
    }

    # Platt recalibration
    mrn_groups = grp["MRN"].values if "MRN" in grp.columns else None
    y_platt = platt_recalibrate(y_true, y_prob, groups=mrn_groups, seed=seed)

    # Bootstrap CIs
    mrns = grp["MRN"].values if "MRN" in grp.columns else np.arange(len(y_true))
    boot = bootstrap_metrics(
        y_true, y_prob, y_platt, mrns,
        n_boot=n_boot, seed=seed, n_bins=n_bins, n_jobs=boot_n_jobs
    )

    summary_row = {
        **config,
        "n": len(y_true),
        "prevalence": float(y_true.mean()),
        **boot,
    }

    print(f"  {config['outcome']} | {config.get('model','')} | {config['strategy_label']}"
          f"  AP={boot['ap_raw']:.4f} [{boot['ap_raw_lo']:.4f},{boot['ap_raw_hi']:.4f}]")

    # Calibration curves
    curve_dfs = []
    for cal_type, probs in [("raw", y_prob), ("platt", y_platt)]:
        for bin_strategy in ["uniform", "quantile"]:
            curve_df = _calibration_curve_df(
                y_true, probs, n_bins=n_bins, strategy=bin_strategy
            )
            curve_df["calibration"] = cal_type
            curve_df["bin_strategy"] = bin_strategy
            curve_df["prevalence"] = float(y_true.mean())
            for k, v in config.items():
                curve_df[k] = v
            curve_dfs.append(curve_df)

    # Histograms
    hist_dfs = []
    for cal_type, probs in [("raw", y_prob), ("platt", y_platt)]:
        hist_df = _prob_histogram_df(probs)
        hist_df["calibration"] = cal_type
        for k, v in config.items():
            hist_df[k] = v
        hist_dfs.append(hist_df)

    return summary_row, curve_dfs, hist_dfs


def compute_comparison(oof_df, ablation_filter=None, n_bins=10,
                       n_boot=1000, seed=42, n_jobs=1):
    """Compute metrics with bootstrap CIs, parallelized across configs."""
    if ablation_filter:
        oof_df = oof_df[oof_df["ablation"] == ablation_filter].copy()

    group_keys = ["outcome", "dataset", "model", "balance_mode",
                  "sampling_strategy", "ablation"]
    group_keys = [k for k in group_keys if k in oof_df.columns]

    groups = list(oof_df.groupby(group_keys))
    print(f"\nProcessing {len(groups)} configs with n_jobs={n_jobs}, "
          f"n_boot={n_boot}...")

    boot_n_jobs = 4 if n_jobs == 1 else 1

    if n_jobs == 1:
        results = []
        for keys, grp in groups:
            r = _process_one_sensitivity_config(
                keys, grp, group_keys, n_bins, n_boot, boot_n_jobs, seed
            )
            if r is not None:
                results.append(r)
    else:
        with tqdm_joblib(tqdm(desc="Sensitivity configs", total=len(groups))):
            raw_results = Parallel(n_jobs=n_jobs, verbose=0)(
                delayed(_process_one_sensitivity_config)(
                    keys, grp, group_keys, n_bins, n_boot, boot_n_jobs, seed
                )
                for keys, grp in groups
            )
        results = [r for r in raw_results if r is not None]

    summary_rows = [r[0] for r in results]
    curve_frames = [df for r in results for df in r[1]]
    hist_frames = [df for r in results for df in r[2]]

    summary_df = pd.DataFrame(summary_rows)
    curves_df = pd.concat(curve_frames, ignore_index=True) if curve_frames else pd.DataFrame()
    hists_df = pd.concat(hist_frames, ignore_index=True) if hist_frames else pd.DataFrame()

    return summary_df, curves_df, hists_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof_dir", required=True,
                        help="Directory containing sensitivity OOF CSVs")
    parser.add_argument("--out_dir", default="results_new/sensitivity_results")
    parser.add_argument("--ablation", default=None,
                        help="Filter to a single ablation (e.g., 'D+P+H+T')")
    parser.add_argument("--n_bins", type=int, default=10)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--n_jobs", type=int, default=1,
                        help="Parallel configs. Use -1 for all cores, or e.g. 10")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    oof_df = load_sensitivity_oof(args.oof_dir)
    summary_df, curves_df, hists_df = compute_comparison(
        oof_df, ablation_filter=args.ablation,
        n_bins=args.n_bins, n_boot=args.n_boot, seed=args.seed,
        n_jobs=args.n_jobs,
    )

    summary_csv = os.path.join(args.out_dir, "sensitivity_table.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved: {summary_csv}  ({len(summary_df)} configs)")

    curves_csv = os.path.join(args.out_dir, "sensitivity_curves.csv")
    curves_df.to_csv(curves_csv, index=False)
    print(f"Saved: {curves_csv}  ({len(curves_df)} bin rows)")

    hists_csv = os.path.join(args.out_dir, "sensitivity_histograms.csv")
    hists_df.to_csv(hists_csv, index=False)
    print(f"Saved: {hists_csv}  ({len(hists_df)} histogram rows)")
