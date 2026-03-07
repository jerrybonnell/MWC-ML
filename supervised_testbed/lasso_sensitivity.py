import argparse
import glob
import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sklearn.metrics import roc_auc_score, average_precision_score

from calibration_analysis import (
    bootstrap_metrics,
    platt_recalibrate,
    _short_dataset_name,
)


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

    # Fill lasso_C for CatBoost rows (reference)
    if "lasso_C" not in combined.columns:
        combined["lasso_C"] = np.nan
    combined.loc[combined["model"] == "CATBOOST", "lasso_C"] = np.nan

    print(f"\nTotal rows: {len(combined):,}")
    print(f"Models: {sorted(combined['model'].unique())}")
    if "lasso_C" in combined.columns:
        print(f"LASSO C values: {sorted(combined.loc[combined['model']=='LASSO', 'lasso_C'].dropna().unique())}")

    return combined


def _process_one(keys, grp, group_keys, n_bins, n_boot, boot_n_jobs, seed):
    """Process one config."""
    key_dict = dict(zip(group_keys, keys))
    y_true = grp["y_true"].values
    y_prob = grp["y_proba"].values

    if len(np.unique(y_true)) < 2:
        return None

    config = {
        **key_dict,
        "dataset_short": _short_dataset_name(key_dict.get("dataset", "")),
    }

    # Label for display
    if key_dict.get("model") == "CATBOOST":
        config["C_label"] = "CatBoost (default)"
    else:
        config["C_label"] = f"C = {key_dict.get('lasso_C', 0.1)}"

    # Platt recalibration
    mrn_groups = grp["MRN"].values if "MRN" in grp.columns else None
    y_platt = platt_recalibrate(y_true, y_prob, groups=mrn_groups, seed=seed)

    # Bootstrap
    mrns = grp["MRN"].values if "MRN" in grp.columns else np.arange(len(y_true))
    boot = bootstrap_metrics(
        y_true, y_prob, y_platt, mrns,
        n_boot=n_boot, seed=seed, n_bins=n_bins, n_jobs=boot_n_jobs
    )

    row = {
        **config,
        "n": len(y_true),
        "prevalence": float(y_true.mean()),
        **boot,
    }

    print(f"  {config['outcome']} | {config.get('model','')} | {config['C_label']}"
          f"  AP={boot['ap_raw']:.4f} [{boot['ap_raw_lo']:.4f},{boot['ap_raw_hi']:.4f}]")

    return row


def compute(oof_df, ablation_filter=None, n_bins=10, n_boot=1000,
            seed=42, n_jobs=1):
    if ablation_filter:
        oof_df = oof_df[oof_df["ablation"] == ablation_filter].copy()

    group_keys = ["outcome", "dataset", "model", "ablation", "lasso_C"]
    group_keys = [k for k in group_keys if k in oof_df.columns]

    groups = list(oof_df.groupby(group_keys, dropna=False))
    print(f"\nProcessing {len(groups)} configs with n_jobs={n_jobs}, n_boot={n_boot}...")

    boot_n_jobs = 4 if n_jobs == 1 else 1

    if n_jobs == 1:
        results = []
        for keys, grp in groups:
            r = _process_one(keys, grp, group_keys, n_bins, n_boot, boot_n_jobs, seed)
            if r is not None:
                results.append(r)
    else:
        raw = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(_process_one)(keys, grp, group_keys, n_bins, n_boot, boot_n_jobs, seed)
            for keys, grp in groups
        )
        results = [r for r in raw if r is not None]

    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof_dir", required=True)
    parser.add_argument("--out_dir", default="results_new/lasso_sensitivity")
    parser.add_argument("--ablation", default="D+P+H+T")
    parser.add_argument("--n_bins", type=int, default=10)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    oof_df = load_oof(args.oof_dir)
    summary_df = compute(
        oof_df, ablation_filter=args.ablation,
        n_bins=args.n_bins, n_boot=args.n_boot,
        seed=args.seed, n_jobs=args.n_jobs,
    )

    out_csv = os.path.join(args.out_dir, "lasso_C_sensitivity.csv")
    summary_df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}  ({len(summary_df)} rows)")
    print(summary_df[["outcome", "model", "C_label", "ap_raw",
                       "ap_raw_lo", "ap_raw_hi"]].to_string(index=False))
