import argparse
import glob
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedGroupKFold


def expected_calibration_error(y_true, y_prob, n_bins=10, strategy="uniform"):
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy=strategy
    )
    if strategy == "uniform":
        bins = np.linspace(0, 1, n_bins + 1)
    else:
        bins = np.percentile(y_prob, np.linspace(0, 100, n_bins + 1))
    bin_indices = np.digitize(y_prob, bins[1:-1])
    bin_counts = np.array([np.sum(bin_indices == i) for i in range(n_bins)])
    non_empty = bin_counts > 0
    bin_counts_ne = bin_counts[non_empty]
    ece = np.sum(
        (bin_counts_ne / len(y_prob)) * np.abs(prob_true - prob_pred)
    )
    return ece, prob_true, prob_pred, bin_counts_ne


def platt_recalibrate(y_true, y_prob, groups=None, n_splits=5, seed=42):
    y_recal = np.zeros_like(y_prob, dtype=float)

    if groups is not None:
        cv = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        splits = cv.split(y_prob, y_true, groups)
    else:
        raise ValueError('ok')
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = kf.split(y_prob)

    for cal_idx, eval_idx in splits:
        lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=5000)
        lr.fit(y_prob[cal_idx].reshape(-1, 1), y_true[cal_idx])
        y_recal[eval_idx] = lr.predict_proba(
            y_prob[eval_idx].reshape(-1, 1)
        )[:, 1]

    return y_recal


def _calibration_curve_df(y_true, y_prob, n_bins=10, strategy="uniform"):
    """One row per non-empty calibration bin."""
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy=strategy
    )
    if strategy == "uniform":
        bins = np.linspace(0, 1, n_bins + 1)
    else:
        bins = np.percentile(y_prob, np.linspace(0, 100, n_bins + 1))

    bin_indices = np.digitize(y_prob, bins[1:-1])
    bin_counts = np.array([np.sum(bin_indices == i) for i in range(n_bins)])
    non_empty = bin_counts > 0
    midpoints = 0.5 * (bins[:-1] + bins[1:])

    return pd.DataFrame({
        "bin_midpoint": midpoints[non_empty],
        "mean_predicted": prob_pred,
        "fraction_positive": prob_true,
        "bin_count": bin_counts[non_empty],
    })


def _prob_histogram_df(y_prob, n_hist_bins=50):
    """Histogram of predicted probabilities."""
    counts, edges = np.histogram(y_prob, bins=n_hist_bins, range=(0, 1))
    midpoints = 0.5 * (edges[:-1] + edges[1:])
    return pd.DataFrame({
        "bin_midpoint": midpoints,
        "bin_lo": edges[:-1],
        "bin_hi": edges[1:],
        "count": counts,
    })


def _compute_metrics_on_sample(y_true, y_prob_raw, y_prob_platt, n_bins=10):
    """Compute all scalar metrics on a single (resampled) dataset."""
    if len(np.unique(y_true)) < 2:
        return None

    auc_raw = roc_auc_score(y_true, y_prob_raw)
    ap_raw = average_precision_score(y_true, y_prob_raw)
    brier_raw = brier_score_loss(y_true, y_prob_raw)
    ece_raw, _, _, _ = expected_calibration_error(
        y_true, y_prob_raw, n_bins, strategy="quantile"
    )
    auc_platt = roc_auc_score(y_true, y_prob_platt)
    ap_platt = average_precision_score(y_true, y_prob_platt)
    brier_platt = brier_score_loss(y_true, y_prob_platt)
    ece_platt, _, _, _ = expected_calibration_error(
        y_true, y_prob_platt, n_bins, strategy="quantile"
    )

    return (auc_raw, ap_raw, brier_raw, ece_raw,
            auc_platt, ap_platt, brier_platt, ece_platt)


METRIC_NAMES = [
    "auc_raw", "ap_raw", "brier_raw", "ece_raw_quantile",
    "auc_platt", "ap_platt", "brier_platt", "ece_platt_quantile",
]


def _single_boot_iter(b, rng_seed, n,
                      y_true, y_prob_raw, y_prob_platt, n_bins):
    """Run one bootstrap iteration (row-level resampling)."""
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=n)

    return _compute_metrics_on_sample(
        y_true[idx], y_prob_raw[idx], y_prob_platt[idx], n_bins
    )


def bootstrap_metrics(y_true, y_prob_raw, y_prob_platt, mrns=None,
                      n_boot=1000, seed=42, n_bins=10, n_jobs=1):
    n = len(y_true)

    # Point estimates
    point = _compute_metrics_on_sample(y_true, y_prob_raw, y_prob_platt, n_bins)

    # Generate deterministic per-iteration seeds
    rng = np.random.default_rng(seed)
    iter_seeds = rng.integers(0, 2**63, size=n_boot)

    # Run bootstrap (parallel or serial)
    if n_jobs == 1:
        results = []
        for b in range(n_boot):
            r = _single_boot_iter(
                b, iter_seeds[b], n,
                y_true, y_prob_raw, y_prob_platt, n_bins
            )
            if r is not None:
                results.append(r)
    else:
        raw_results = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_single_boot_iter)(
                b, iter_seeds[b], n,
                y_true, y_prob_raw, y_prob_platt, n_bins
            )
            for b in range(n_boot)
        )
        results = [r for r in raw_results if r is not None]

    # Assemble output
    boot_arr = np.array(results)  # shape (n_valid_boot, 8)
    out = {}
    for i, name in enumerate(METRIC_NAMES):
        out[name] = point[i]
        out[f"{name}_lo"] = float(np.percentile(boot_arr[:, i], 2.5))
        out[f"{name}_hi"] = float(np.percentile(boot_arr[:, i], 97.5))

    return out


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


def _short_dataset_name(ds):
    for key, label in DATASET_DISPLAY_NAMES.items():
        if key in ds:
            return label
    return ds


def load_oof_data(oof_dir=None, oof_glob=None):
    """Load and concatenate all OOF CSVs."""
    if oof_glob:
        files = sorted(glob.glob(oof_glob))
    elif oof_dir:
        files = sorted(glob.glob(os.path.join(oof_dir, "oof_*.csv")))
    else:
        raise ValueError("Must provide --oof_dir or --oof_glob")

    if not files:
        raise FileNotFoundError(f"No OOF files found in {oof_dir or oof_glob}")

    dfs = []
    for f in files:
        df = pd.read_csv(f)
        df["y_true"] = df["y_true"].astype(int)
        df["y_proba"] = df["y_proba"].astype(float)
        dfs.append(df)
        print(f"  Loaded {f}: {len(df):,} rows")

    combined = pd.concat(dfs, ignore_index=True)

    if "run_id" in combined.columns:
        latest_run = combined.groupby(
            ["outcome", "model", "dataset", "ablation"]
        )["run_id"].transform("max")
        n_before = len(combined)
        combined = combined[combined["run_id"] == latest_run].copy()
        n_after = len(combined)
        if n_before != n_after:
            print(f"  Deduplicated: {n_before:,} -> {n_after:,} rows")

    print(f"\nTotal OOF rows: {len(combined):,}")
    print(f"Outcomes: {sorted(combined['outcome'].unique())}")
    print(f"Models: {sorted(combined['model'].unique())}")
    print(f"Datasets: {sorted(combined['dataset'].unique())}")
    print(f"Ablations: {sorted(combined['ablation'].unique())}")

    return combined


def _process_one_config(keys, grp, n_bins, n_boot, boot_n_jobs, seed):
    outcome, dataset, model, ablation = keys
    y_true = grp["y_true"].values
    y_prob = grp["y_proba"].values

    if len(np.unique(y_true)) < 2:
        return None

    prevalence = float(y_true.mean())
    n = len(y_true)

    config = {
        "outcome": outcome,
        "dataset": dataset,
        "dataset_short": _short_dataset_name(dataset),
        "model": model,
        "ablation": ablation,
    }

    # Platt recalibration
    mrn_groups = grp["MRN"].values if "MRN" in grp.columns else None
    y_platt = platt_recalibrate(y_true, y_prob, groups=mrn_groups, seed=seed)

    # Bootstrap CIs
    mrns = grp["MRN"].values if "MRN" in grp.columns else np.arange(n)
    boot = bootstrap_metrics(
        y_true, y_prob, y_platt, mrns,
        n_boot=n_boot, seed=seed, n_bins=n_bins, n_jobs=boot_n_jobs
    )

    summary_row = {**config, "n": n, "prevalence": prevalence, **boot}

    print(f"  {outcome} | {_short_dataset_name(dataset)} | {model} | {ablation}"
          f"  AP={boot['ap_raw']:.4f} [{boot['ap_raw_lo']:.4f},{boot['ap_raw_hi']:.4f}]"
          f"  ECE(q)={boot['ece_raw_quantile']:.4f}->{boot['ece_platt_quantile']:.4f}")

    # Calibration curves
    curve_dfs = []
    for cal_type, probs in [("raw", y_prob), ("platt", y_platt)]:
        for bin_strategy in ["uniform", "quantile"]:
            curve_df = _calibration_curve_df(y_true, probs, n_bins=n_bins, strategy=bin_strategy)
            curve_df["calibration"] = cal_type
            curve_df["bin_strategy"] = bin_strategy
            curve_df["prevalence"] = prevalence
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


# ─────────────────────────────────────────
#  Main pipeline
# ─────────────────────────────────────────

def run_calibration_analysis(oof_all, out_dir, ablation_filter=None,
                             n_bins=10, n_boot=1000,
                             seed=42, n_jobs=1):
    os.makedirs(out_dir, exist_ok=True)

    if ablation_filter:
        oof_all = oof_all[oof_all["ablation"] == ablation_filter].copy()
        print(f"\nFiltered to ablation={ablation_filter}: {len(oof_all):,} rows")

    group_keys = ["outcome", "dataset", "model", "ablation"]
    groups = list(oof_all.groupby(group_keys))

    print(f"\nProcessing {len(groups)} configs with n_jobs={n_jobs}, "
          f"n_boot={n_boot}...")

    boot_n_jobs = 4 if n_jobs == 1 else 1

    if n_jobs == 1:
        raise ValueError('ok')
    else:
        raw_results = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(_process_one_config)(keys, grp, n_bins, n_boot, boot_n_jobs, seed)
            for keys, grp in groups
        )
        results = [r for r in raw_results if r is not None]

    summary_rows = [r[0] for r in results]
    curve_frames = [df for r in results for df in r[1]]
    hist_frames = [df for r in results for df in r[2]]

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(out_dir, "calibration_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved: {summary_csv}  ({len(summary_df)} configs)")

    curves_df = pd.concat(curve_frames, ignore_index=True)
    curves_csv = os.path.join(out_dir, "calibration_curves.csv")
    curves_df.to_csv(curves_csv, index=False)
    print(f"Saved: {curves_csv}  ({len(curves_df)} bin rows)")

    hists_df = pd.concat(hist_frames, ignore_index=True)
    hists_csv = os.path.join(out_dir, "predicted_prob_histograms.csv")
    hists_df.to_csv(hists_csv, index=False)
    print(f"Saved: {hists_csv}  ({len(hists_df)} histogram rows)")

    return summary_df, curves_df, hists_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Post-hoc calibration analysis on saved OOF predictions."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--oof_dir", help="Directory containing oof_*.csv files")
    group.add_argument("--oof_glob", help="Glob pattern for OOF CSVs")

    parser.add_argument("--out_dir", default="results_new/calibration",
                        help="Output directory for CSVs")
    parser.add_argument("--ablation", default=None,
                        help="Filter to a single ablation (e.g., 'D+P+H+T')")
    parser.add_argument("--n_bins", type=int, default=10)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--n_jobs", type=int, default=1,
                        help="Parallel configs. Use -1 for all cores, or e.g. 10")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    oof_all = load_oof_data(oof_dir=args.oof_dir, oof_glob=args.oof_glob)

    run_calibration_analysis(
        oof_all,
        out_dir=args.out_dir,
        ablation_filter=args.ablation,
        n_bins=args.n_bins,
        n_boot=args.n_boot,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )
